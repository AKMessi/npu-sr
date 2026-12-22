"""Student-readable command line interface; backend failures are always visible."""

import argparse
import logging
import os
import sys
from pathlib import Path
from time import perf_counter

from . import __version__
from .errors import SRException
from .model import MODELS, model_directory, model_spec, resolve_model

VIDEO_PRESETS = (
    "quality",
    "balanced",
    "realtime",
    "turbo",
    "rgb-quality",
    "4x",
    "anime",
    "restore",
    "fast-quality",
    "ultra",
    "cinema",
    "ceiling",
    "restore-2x",
    "4x-fast",
    "4x-quality",
    "4x-ultra",
    "4x-ceiling",
    "anime-2x",
    "anime-pro",
    "restore-pro",
    "restore-cinema",
    "restore-fast",
    "restore-soft",
    "restore-filmic",
    "denoise-pro",
    "deh264",
)


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="npu-sr", description="Image and video enhancement on Snapdragon X NPUs"
    )
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check system and run strict NPU proof inference")
    doctor.add_argument("--ffmpeg", type=Path)
    doctor.add_argument("--json", type=Path)
    doctor.add_argument(
        "--image-only", action="store_true", help="Skip executed video codec probes"
    )
    doctor.add_argument("--gpu", action="store_true", help="Also run a strict GPU proof")
    setup = commands.add_parser(
        "setup", help="Acquire verified models and prove local capabilities"
    )
    setup.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        default=["quicksrnet-small-y-x2", "quicksrnet-medium-y-x2"],
    )
    setup.add_argument("--device", choices=["npu", "cpu"], default="npu")
    setup.add_argument(
        "--download-ffmpeg",
        action="store_true",
        help="Acquire pinned GPL FFmpeg from its upstream builder (Windows)",
    )
    setup.add_argument("--ffmpeg", type=Path)
    setup.add_argument("--json", type=Path)
    setup.add_argument("--verbose", action="store_true")
    upscale = commands.add_parser("upscale", help="Upscale an image (2x or 4x)")
    denoise = commands.add_parser(
        "denoise", help="Denoise or deblock an image (1x neural restoration)"
    )
    models = commands.add_parser("models", help="List, inspect or download a model")
    models.add_argument("action", choices=["list", "info", "download"])
    models.add_argument("identifier", nargs="?")
    models.add_argument("--verbose", action="store_true")
    bench = commands.add_parser("benchmark", help="Measure CPU vs NPU warm inference")
    evaluate = commands.add_parser(
        "evaluate", help="Compare against a real high-resolution reference"
    )
    for sub in (doctor, upscale, denoise, bench, evaluate):
        sub.add_argument(
            "--model", default=None, help="Registry identifier or ONNX path with JSON manifest"
        )
        sub.add_argument(
            "--verbose", action="store_true", help="ORT logging, evidence, and tracebacks"
        )
    for sub in (upscale, denoise, bench, evaluate):
        sub.add_argument("input", type=Path)
    for sub in (upscale, denoise, evaluate):
        sub.add_argument("--device", choices=["auto", "npu", "cpu", "gpu"], default="auto")
        sub.add_argument("--cache-dir", type=Path, help="Local QNN compiled context cache")
        sub.add_argument(
            "--precision",
            choices=["fp16", "w8a16", "w8a8"],
            default="fp16",
            help="NPU HTP execution precision (fp16=exact, w8a16=1.5x mixed, w8a8=3-4.8x INT8)",
        )
    for sub in (upscale, denoise):
        sub.add_argument("-o", "--output", type=Path, default=Path("output.png"))
        sub.add_argument("--comparison-dir", type=Path, help="Save original and enhanced PNGs")
        sub.add_argument(
            "--face-restore",
            type=float,
            default=0.0,
            help="100%%-NPU YuNet+GFPGANv1.4 face restoration fidelity weight (0.0=off to 1.0)",
        )
    upscale.add_argument(
        "--denoise-strength",
        type=float,
        help="Real-ESRGAN DNI denoise blend 0.0-1.0 (realesr-general-x4v3 or realesrgan-x4plus)",
    )
    for sub in (upscale, evaluate):
        sub.add_argument(
            "--ensemble",
            type=int,
            choices=[1, 2, 4],
            default=1,
            help="Geometric flip self-ensemble passes on the warm session (1=off, 2=H, 4=H+V)",
        )
    bench.add_argument("--runs", type=positive, default=30)
    bench.add_argument("--warmups", type=positive, default=5)
    bench.add_argument("--json", type=Path)
    bench.add_argument("--gpu", action="store_true", help="Also require a strict GPU measurement")
    suite = commands.add_parser(
        "benchmark-suite", help="Reproducible model performance/quality matrix"
    )
    suite.add_argument(
        "input", type=Path, help="Image directory for quality, image file for performance"
    )
    suite.add_argument("--quality", action="store_true")
    suite.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        default=[name for name, spec in MODELS.items() if spec.input_channels == 1],
    )
    suite.add_argument(
        "--devices", nargs="+", choices=["cpu", "npu", "gpu"], default=["cpu", "npu", "gpu"]
    )
    suite.add_argument("--runs", type=positive, default=10)
    suite.add_argument("--warmups", type=positive, default=3)
    suite.add_argument("--trials", type=positive, default=3)
    suite.add_argument("--json", type=Path, required=True)
    suite.add_argument("--verbose", action="store_true")
    suite.add_argument("--cache-dir", type=Path, help="Local QNN compiled context cache")
    evaluate.add_argument("reference", type=Path)
    video = commands.add_parser(
        "video", help="Stream 2x/4x video through one persistent model session"
    )
    video.add_argument("input", type=Path)
    video.add_argument("-o", "--output", type=Path, required=True)
    video.add_argument("--model")
    video.add_argument(
        "--stage2-model",
        default=None,
        help="Optional second-stage RGB model chained in RAM (e.g. realesrgan-x2plus -> span-ch52)",
    )
    video.add_argument(
        "--target",
        default=None,
        help="Exact aspect-preserving target resolution (720p, 1080p, 1440p, 4k, or WxH)",
    )
    video.add_argument(
        "--pillarbox",
        action="store_true",
        help="Pad non-matching aspect ratios with clean black bars to fill --target canvas",
    )
    video.add_argument(
        "--color-standard",
        choices=["preserve", "bt709"],
        default=None,
        help="Output color standard (preserve=keep source, bt709=convert SD/full-range to BT.709)",
    )
    video.add_argument(
        "--precision",
        choices=["fp16", "w8a16", "w8a8"],
        default=None,
        help="NPU HTP precision (fp16=exact, w8a16=1.5x mixed-precision, w8a8=3-4.8x INT8)",
    )
    video.add_argument(
        "--stage2-precision",
        choices=["fp16", "w8a16", "w8a8"],
        default=None,
        help="Optional NPU HTP precision override for --stage2-model (e.g. w8a16 or w8a8 on SPAN)",
    )
    video.add_argument("--device", choices=["auto", "npu", "gpu", "cpu"])
    video.add_argument("--decode", choices=["auto", "hardware", "software"])
    video.add_argument("--encode", choices=["auto", "hardware", "software"])
    video.add_argument("--codec", choices=["h264", "hevc", "av1"])
    video.add_argument("--bit-depth", type=int, choices=[8, 10], default=8)
    video.add_argument("--audio", choices=["copy", "all", "aac", "auto", "none"], default="copy")
    video.add_argument("--subtitles", choices=["none", "copy"], default="none")
    video.add_argument(
        "--keep-metadata",
        action="store_true",
        help="Copy source container metadata and chapter markers",
    )
    video.add_argument(
        "--auto-rotate",
        action="store_true",
        help="Apply display rotation metadata (90/180/270 deg) cleanly to upright pixels",
    )
    video.add_argument(
        "--preserve-sar",
        action="store_true",
        help="Allow non-square sample aspect ratio and preserve SAR tag on output",
    )
    video.add_argument(
        "--allow-vfr",
        action="store_true",
        help="Normalize variable-framerate input to constant framerate instead of failing",
    )
    video.add_argument(
        "--hdr-to-sdr",
        action="store_true",
        help="Tone-map HDR10/HLG input (Hable -> BT.709 SDR) before neural enhancement",
    )
    video.add_argument(
        "--bitrate",
        default=None,
        help="Hardware encoder target rate (e.g. 8M, 20M, or 'auto' for resolution/fps scaling)",
    )
    video.add_argument(
        "--quality", type=int, default=20, help="Software CRF, 0–51 (lower is better)"
    )
    video.add_argument(
        "--encode-preset",
        choices=["fast", "medium", "slow"],
        default=None,
        help="Software encoder speed/efficiency preset (fast=default, medium, slow=archival)",
    )
    video.add_argument("--ffmpeg", type=Path)
    video.add_argument("--cache-dir", type=Path)
    video.add_argument("--json", type=Path)
    video.add_argument("--overwrite", action="store_true")
    video.add_argument("--verbose", action="store_true")
    video.add_argument(
        "--verify-full",
        action="store_true",
        help="Decode every frame again for a forensic timestamp/count audit (slower)",
    )
    video.add_argument("--preset", choices=list(VIDEO_PRESETS))
    video.add_argument("--frame-format", choices=["rgb24", "nv12"])
    video.add_argument(
        "--npu-performance",
        choices=["default", "sustained_high_performance", "burst"],
    )
    video.add_argument("--pipeline-depth", type=int, choices=range(5))
    video.add_argument(
        "--neural-strength", type=float, help="Fixed NV12 neural/bicubic blend (0 < x <= 1)"
    )
    video.add_argument(
        "--denoise-strength",
        type=float,
        help="Real-ESRGAN DNI denoise blend 0.0-1.0 (realesr-general-x4v3 or realesrgan-x4plus)",
    )
    video.add_argument(
        "--ensemble",
        type=int,
        choices=[1, 2, 4],
        help="Geometric flip self-ensemble passes on the warm NPU session (1=off, 2=H, 4=H+V)",
    )
    video.add_argument(
        "--temporal-stabilize",
        type=float,
        help="Zero-ghosting motion-gated temporal anti-flicker strength (0.0=off to 0.5)",
    )
    video.add_argument(
        "--multi-frame",
        type=float,
        help="Motion-compensated 3-frame [t-1,t,t+1] VSR burst fusion strength (0.0=off to 1.0)",
    )
    video.add_argument(
        "--face-restore",
        type=float,
        help="100%%-NPU YuNet+GFPGANv1.4 face restoration fidelity weight (0.0=off to 1.0)",
    )
    video.add_argument(
        "--resume",
        action="store_true",
        help="Crash-safe keyframe-aligned segmented processing with atomic resume checkpoints",
    )
    video.add_argument(
        "--segment-seconds",
        type=positive,
        default=60,
        help="Target segment duration in seconds when --resume is enabled (default: 60)",
    )
    batch = commands.add_parser(
        "batch", help="Batch upscale directories/files while keeping warm NPU sessions alive"
    )
    batch.add_argument("inputs", nargs="+", type=Path, help="Input files or directories")
    batch.add_argument("-o", "--output-dir", type=Path, required=True)
    batch.add_argument("--type", choices=["auto", "image", "video"], default="auto")
    batch.add_argument("-r", "--recursive", action="store_true")
    batch.add_argument("--skip-existing", action="store_true")
    batch.add_argument("--overwrite", action="store_true")
    batch.add_argument("--suffix", default="", help="Filename suffix before extension (e.g. _2x)")
    batch.add_argument("--image-ext", choices=[".png", ".jpg", ".jpeg", ".webp"])
    batch.add_argument("--video-ext", choices=[".mp4", ".mkv"])
    batch.add_argument("--model", default=None)
    batch.add_argument("--stage2-model", default=None)
    batch.add_argument("--target", default=None)
    batch.add_argument("--pillarbox", action="store_true")
    batch.add_argument("--color-standard", choices=["preserve", "bt709"], default=None)
    batch.add_argument("--precision", choices=["fp16", "w8a16", "w8a8"], default="fp16")
    batch.add_argument("--stage2-precision", choices=["fp16", "w8a16", "w8a8"], default=None)
    batch.add_argument("--preset", choices=list(VIDEO_PRESETS))
    batch.add_argument("--device", choices=["auto", "npu", "gpu", "cpu"], default="auto")
    batch.add_argument("--codec", choices=["h264", "hevc", "av1"])
    batch.add_argument("--bitrate", default=None)
    batch.add_argument("--encode-preset", choices=["fast", "medium", "slow"], default=None)
    batch.add_argument("--bit-depth", type=int, choices=[8, 10], default=8)
    batch.add_argument("--audio", choices=["copy", "all", "aac", "auto", "none"], default="copy")
    batch.add_argument("--subtitles", choices=["none", "copy"], default="none")
    batch.add_argument("--keep-metadata", action="store_true")
    batch.add_argument("--denoise-strength", type=float)
    batch.add_argument("--ensemble", type=int, choices=[1, 2, 4])
    batch.add_argument("--temporal-stabilize", type=float)
    batch.add_argument("--multi-frame", type=float)
    batch.add_argument("--face-restore", type=float, default=0.0)
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--segment-seconds", type=positive, default=60)
    batch.add_argument("--ffmpeg", type=Path)
    batch.add_argument("--cache-dir", type=Path)
    batch.add_argument("--json", type=Path)
    batch.add_argument("--verbose", action="store_true")
    video_bench = commands.add_parser(
        "benchmark-video",
        parents=[video],
        add_help=False,
        help="Run multiple complete video processing trials",
    )
    video_bench.add_argument("--trials", type=positive, default=3)
    commands.add_parser(
        "benchmark-realtime",
        parents=[video_bench],
        add_help=False,
        help="Validate a useful 30 FPS profile with >=60 seconds processing per trial",
    )
    video_quality = commands.add_parser(
        "evaluate-video", help="Compare with an aligned HR reference video"
    )
    video_quality.add_argument("input", type=Path)
    video_quality.add_argument("reference", type=Path)
    video_quality.add_argument("--ffmpeg", type=Path)
    video_quality.add_argument("--stride", type=positive, default=12)
    video_quality.add_argument("--json", type=Path, required=True)
    video_quality.add_argument("--verbose", action="store_true")
    video_quality.add_argument(
        "--vmaf", action="store_true", help="Require native libvmaf measurement"
    )
    return root


def _doctor(args: argparse.Namespace) -> int:
    from .diagnostics import diagnose

    path = resolve_model(args.model or "quicksrnet-small-y-x2")
    _protect_report(args.json, [path, path.with_suffix(".json"), args.ffmpeg])
    report = diagnose(
        path,
        args.verbose,
        video=not args.image_only,
        ffmpeg=args.ffmpeg,
        gpu=args.gpu,
    )
    _print_diagnostics(report)
    if args.json:
        from .benchmark import save_report

        save_report(report, args.json)
    return 0 if report["ready"] else 1


def _print_diagnostics(report: dict) -> None:
    print("NPU-SR diagnostics\n")
    fields = [
        ("OS", report["os"]),
        ("Architecture", report["architecture"]),
        ("Windows build", report["windows_build"]),
        ("Processor", report["processor"]),
        ("NPU driver", report["npu_driver"]),
        ("Windows ML", report["windows_ml"]),
        ("QNN status", report["qnn_status"]),
        ("ONNX Runtime", report.get("ort_version", "missing")),
        ("CPU backend", report["cpu_backend"]),
        ("Model", report["model"]),
        ("Model status", report["model_status"]),
    ]
    for label, value in fields:
        print(f"{label}: {value}")
    if "gpu" in report:
        print(f"GPU proof: {report['gpu']['status']}")
    if "video" in report:
        video = report["video"]
        print(f"FFmpeg: {video.get('ffmpeg_version', 'unavailable')}")
        for kind in ("decode", "encode"):
            for codec, result in video[kind].items():
                print(f"{codec.upper()} hardware {kind}: {result['status']}")
        for error in video["errors"]:
            print(f"  Video: {error}")
    for model, result in report.get("models", {}).items():
        print(f"Model {model}: {result['status']}")
    if report["ready"]:
        print("\nResult: system ready for NPU inference (strict QNN proof passed)")
    else:
        print("\nResult: system not ready for NPU inference")
    for error in report["errors"]:
        print(f"  Error: {error}")
    if not report["ready"]:
        print("See: docs/troubleshooting.md")


def _setup(args: argparse.Namespace) -> int:
    from .benchmark import save_report
    from .setup import prepare

    models = [resolve_model(name) for name in args.models]
    _protect_report(
        args.json, [*models, *(path.with_suffix(".json") for path in models), args.ffmpeg]
    )

    if args.download_ffmpeg:
        print("Acquiring the pinned upstream GPL FFmpeg build; licenses remain in its cache.")
    print("Preparing models and proving capabilities. First-time provider setup may take a minute.")
    report = prepare(args.models, args.device, args.download_ffmpeg, args.ffmpeg, args.verbose)
    _print_diagnostics(report)
    if args.json:
        save_report(report, args.json)
    if report["setup_ready"]:
        print(f"\nSetup ready ({args.device}).")
    else:
        print("\nVideo setup incomplete; inspect the diagnostics above. See docs/installation.md")
    return 0 if report["setup_ready"] else 1


def _protect_report(destination: Path | None, sources: list[Path | None]) -> None:
    if destination is None:
        return
    # Protect other acquired registry models too, including filesystem aliases.
    directory = model_directory()
    assets = [directory / f"{name}.{suffix}" for name in MODELS for suffix in ("onnx", "json")]
    for source in [*sources, *assets]:
        if source is not None and (
            destination.resolve() == source.resolve()
            or (destination.exists() and source.exists() and destination.samefile(source))
        ):
            raise SRException(
                "Output/report would overwrite input, output, model, manifest or executable."
            )


def _upscale(args: argparse.Namespace) -> int:
    from .image import create_image_runtime, enhance_image, load_image, save_image

    if args.input.resolve() == args.output.resolve():
        raise SRException(
            "Output must differ from input; the source image will not be overwritten."
        )
    started = perf_counter()
    denoise_strength = getattr(args, "denoise_strength", None)
    if denoise_strength is not None:
        if args.model == "realesr-general-x4v3":
            from .acquire_models import acquire_blended_general

            model = acquire_blended_general(model_directory(), denoise_strength)
        elif args.model == "realesrgan-x4plus":
            from .acquire_models import acquire_blended_rrdb

            model = acquire_blended_rrdb(model_directory(), denoise_strength)
        else:
            raise SRException(
                "--denoise-strength is supported with realesr-general-x4v3 or realesrgan-x4plus."
            )
    else:
        model = resolve_model(args.model, args.command)
    _protect_report(args.output, [args.input, model, model.with_suffix(".json")])
    phase_started = perf_counter()
    image = load_image(args.input)
    load_ms = (perf_counter() - phase_started) * 1000
    ensemble = getattr(args, "ensemble", 1) or 1
    precision = getattr(args, "precision", "fp16") or "fp16"
    runtime, fast_plan = create_image_runtime(
        model,
        args.device,
        image.size,
        verbose=args.verbose,
        cache_dir=args.cache_dir,
        ensemble=ensemble,
        precision=precision,
    )
    if runtime.spec.task != args.command:
        raise SRException(
            f"Model {runtime.spec.identifier} is for {runtime.spec.task}, not {args.command}."
        )
    phases: dict[str, float] = {}
    output, tile_count = enhance_image(
        image, runtime, fast_plan=fast_plan, timings=phases, ensemble=ensemble
    )
    face_restore = getattr(args, "face_restore", 0.0) or 0.0
    face_ms = 0.0
    face_restorer = None
    if face_restore > 0.0:
        import numpy as np
        from PIL import Image

        from .face_restore import FaceRestorer

        face_started = perf_counter()
        face_restorer = FaceRestorer(
            weight=face_restore,
            device=args.device,
            cache_dir=args.cache_dir,
            verbose=args.verbose,
        )
        alpha_ch = output.getchannel("A") if "A" in output.getbands() else None
        rgb_arr = np.asarray(output.convert("RGB"), dtype=np.uint8)
        output = Image.fromarray(face_restorer.restore_rgb(rgb_arr), mode="RGB")
        if alpha_ch is not None:
            output.putalpha(alpha_ch)
        face_ms = (perf_counter() - face_started) * 1000
    preprocessing_ms = phases.get("preprocessing_ms", 0.0)
    inference_ms = phases.get("inference_ms", 0.0)
    postprocessing_ms = phases.get("postprocessing_ms", 0.0)
    phase_started = perf_counter()
    save_image(output, args.output)
    save_ms = (perf_counter() - phase_started) * 1000
    total_ms = (perf_counter() - started) * 1000
    if args.comparison_dir:
        from PIL import Image

        scale = runtime.spec.scale
        names = (
            ("original.png", "denoised.png")
            if args.command == "denoise"
            else ("original.png", f"bicubic_{scale}x.png", f"npu_sr_{scale}x.png")
        )
        paths = [args.comparison_dir / name for name in names]
        if any(path.resolve() == args.input.resolve() for path in paths):
            raise SRException("Comparison directory would overwrite the source image.")
        for path in paths:
            _protect_report(path, [args.input, model, model.with_suffix(".json")])
        save_image(image, paths[0])
        if args.command == "upscale":
            save_image(image.resize(output.size, Image.Resampling.BICUBIC), paths[1])
        save_image(output, paths[-1])
    print(f"Input:      {image.width} × {image.height}")
    print(f"Output:     {output.width} × {output.height}")
    print(f"Scale:      {runtime.spec.scale}×")
    print(f"Model:      {runtime.manifest['name']}")
    print(
        f"Backend:    {runtime.label} ({runtime.layout.upper()} {runtime.io_dtype}, "
        f"{runtime.precision.upper()})"
    )
    if ensemble > 1:
        print(f"Ensemble:   {ensemble}× geometric self-ensemble")
    if face_restorer is not None:
        print(
            f"Faces:      {face_restorer.faces_restored} restored "
            f"({face_ms:.1f} ms, {face_restorer.backend.upper()}, weight={face_restore})"
        )
    print(f"Inference:  {inference_ms:.1f} ms ({tile_count} tiles)")
    print(f"Startup:    {runtime.startup_ms:.0f} ms (includes NPU proof when selected)")
    print(f"Load:       {load_ms:.1f} ms")
    print(f"Preprocess: {preprocessing_ms:.1f} ms")
    print(f"Tile copy:  {phases.get('tile_extraction_ms', 0.0):.1f} ms")
    print(f"Stitch:     {phases.get('stitching_ms', 0.0):.1f} ms")
    print(f"Postprocess:{postprocessing_ms:8.1f} ms")
    print(f"Save:       {save_ms:.1f} ms")
    print(f"Total:      {total_ms:.0f} ms (load through save, includes startup)")
    print(f"Saved:      {args.output}")
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    from .benchmark import benchmark, save_report
    from .image import load_image, preprocess

    if args.json and args.json.resolve() == args.input.resolve():
        raise SRException("JSON report must differ from the input image.")
    from .model import manifest_spec, validate_model

    path = resolve_model(args.model)
    _protect_report(args.json, [args.input, path, path.with_suffix(".json")])
    prepared = preprocess(load_image(args.input), manifest_spec(validate_model(path)))
    report = benchmark(prepared, path, args.runs, args.warmups, args.verbose, args.gpu)
    print("Backend       Median      Mean       p95       Theoretical images/sec")
    print("------------------------------------------------------------")
    for result in report["results"]:
        latency = result["latency"]
        print(
            f"{result['backend'].upper():<10} {latency['median_ms']:8.1f} ms "
            f"{latency['mean_ms']:7.1f} ms {latency['p95_ms']:7.1f} ms "
            f"{latency['fps_equivalent']:9.1f}"
        )
        print(f"  Backend: {result['label']}; startup: {result['startup_ms']:.0f} ms")
    if report["npu_unavailable"]:
        available = "CPU/GPU" if args.gpu else "CPU"
        print(f"\nNPU unavailable — {available} measurements only: {report['npu_unavailable']}")
    else:
        print(f"\nNPU speedup: {report['npu_speedup']:.2f}×")
    print(f"{args.runs} measured images; {args.warmups} warmups; {prepared.tile_count} tiles/image")
    print("Inference timings exclude startup, image IO, preprocessing, and tile stitching.")
    if args.json:
        save_report(report, args.json)
        print(f"Saved: {args.json}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from PIL import Image

    from .evaluate import psnr, quality_metrics
    from .image import create_image_runtime, enhance_image, load_image

    source = load_image(args.input)
    reference = load_image(args.reference)
    ensemble = getattr(args, "ensemble", 1) or 1
    precision = getattr(args, "precision", "fp16") or "fp16"
    runtime, fast_plan = create_image_runtime(
        resolve_model(args.model),
        args.device,
        source.size,
        verbose=args.verbose,
        cache_dir=args.cache_dir,
        ensemble=ensemble,
        precision=precision,
    )
    scale = runtime.spec.scale
    expected = (source.width * scale, source.height * scale)
    if reference.size != expected:
        raise SRException(
            f"Ground truth must be exactly {scale}x the input dimensions (after EXIF rotation)."
        )
    output, _ = enhance_image(source, runtime, fast_plan=fast_plan, ensemble=ensemble)
    bicubic = source.convert("RGB").resize(output.size, Image.Resampling.BICUBIC)
    print(f"Backend: {runtime.label}")
    print(f"SR RGB PSNR:      {psnr(output, reference):.2f} dB")
    print(f"Bicubic RGB PSNR: {psnr(bicubic, reference):.2f} dB")
    print(f"SR luminance: {quality_metrics(output, reference)}")
    print(f"Bicubic luminance: {quality_metrics(bicubic, reference)}")
    return 0


def _models(args: argparse.Namespace) -> int:
    import json

    from .acquire_models import SOURCES, acquire_model

    if args.action == "list":
        for spec in MODELS.values():
            color = "RGB" if spec.color_space == "rgb" else "Y  "
            prec = "INT8" if spec.quantized else "FP16"
            print(
                f"{spec.identifier:<29} {spec.task:<7} {spec.scale}x  "
                f"{color} {prec}  {spec.category:<8} {spec.license}"
            )
        return 0
    if not args.identifier:
        raise SRException("Supply a model identifier. Run: npu-sr models list")
    spec = model_spec(args.identifier)
    if args.action == "download":
        print(f"Model ready: {acquire_model(spec.identifier, model_directory())}")
    else:
        source, digest = SOURCES[spec.architecture]
        print(json.dumps(spec.info() | {"source": source, "source_sha256": digest}, indent=2))
    return 0


def _suite(args: argparse.Namespace) -> int:
    from .benchmark import save_report
    from .suite import performance_suite, quality_suite

    if args.json.resolve() == args.input.resolve() or (
        args.quality and args.json.is_file() and args.json.parent.resolve() == args.input.resolve()
    ):
        raise SRException("JSON report would overwrite benchmark input data.")
    paths = [resolve_model(name) for name in args.models]
    _protect_report(args.json, [args.input, *paths, *(path.with_suffix(".json") for path in paths)])
    if args.quality:
        report = quality_suite(args.input, args.models, args.devices)
    else:
        report = performance_suite(
            args.input,
            args.models,
            args.devices,
            args.runs,
            args.warmups,
            args.trials,
            cache_dir=args.cache_dir,
            checkpoint=args.json,
        )
    save_report(report, args.json)
    print(f"Saved measured results: {args.json}")
    return 0


def _video(args: argparse.Namespace) -> int:
    from . import __version__
    from .benchmark import save_report
    from .video import VideoSettings, process_video, settings_for_preset

    print(f"npu-sr {__version__}")

    if args.json and args.json.resolve() in {args.input.resolve(), args.output.resolve()}:
        raise SRException("Video JSON would overwrite input or output.")
    preset = args.preset
    if preset is None:
        if args.command == "benchmark-realtime":
            preset = "realtime"
        elif args.command == "video" and not any(
            getattr(args, field) is not None
            for field in ("model", "frame_format", "npu_performance", "neural_strength")
        ):
            from .qnn import platform_problem

            preset = (
                "realtime"
                if platform_problem() is None and args.device not in {"cpu", "gpu"}
                else "balanced"
            )
    overrides = {
        key: getattr(args, key)
        for key in VideoSettings.__dataclass_fields__
        if key not in {"preset", "include_audit_hashes"}
    } | (
        {"include_audit_hashes": bool(args.json)}
        if args.command == "video"
        else {"include_audit_hashes": True}
    )
    if overrides.get("frame_format") is None and (
        (overrides.get("model") in MODELS and MODELS[overrides["model"]].color_space == "rgb")
        or (overrides.get("face_restore") or 0.0) > 0.0
    ):
        overrides["frame_format"] = "rgb24"
    settings = settings_for_preset(preset, overrides)
    model = resolve_model(settings.model)
    protected = [args.input, args.output, model, model.with_suffix(".json"), settings.ffmpeg]
    if args.command in {"benchmark-video", "benchmark-realtime"}:
        if not 1 <= args.trials <= 20:
            raise SRException("Video benchmark trials must be 1–20.")
        protected.extend(args.output / f"trial-{index + 1}.mp4" for index in range(args.trials))
    _protect_report(args.json, protected)
    _protect_report(args.output, [model, model.with_suffix(".json"), settings.ffmpeg])
    if settings.cache_dir is None and settings.device != "cpu":
        from dataclasses import replace

        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
        settings = replace(settings, cache_dir=root / "npu-sr" / "contexts")
    extras = []
    if settings.stage2_model:
        extras.append(f"stage2={settings.stage2_model}")
    if settings.target:
        extras.append(f"target={settings.target}{'+pillarbox' if settings.pillarbox else ''}")
    if settings.color_standard != "preserve":
        extras.append(f"color={settings.color_standard}")
    if settings.precision != "fp16" or settings.stage2_precision is not None:
        p_str = (
            f"{settings.precision}->{settings.stage2_precision}"
            if settings.stage2_precision is not None
            else settings.precision
        )
        extras.append(f"precision={p_str}")
    if settings.multi_frame > 0.0:
        extras.append(f"multi_frame={settings.multi_frame}")
    if settings.face_restore > 0.0:
        extras.append(f"face_restore={settings.face_restore}")
    extra_str = ("; " + "; ".join(extras)) if extras else ""
    print(
        f"Configuration: {settings.preset or 'custom/default'}; model={settings.model}{extra_str}; "
        f"frames={settings.frame_format}; neural strength={settings.neural_strength}; "
        f"ensemble={settings.ensemble}x; temporal_stabilize={settings.temporal_stabilize}; "
        f"pipeline={settings.pipeline_depth}; "
        f"NPU mode={settings.npu_performance}; decode={settings.decode}; "
        f"encode={settings.encode}; codec={settings.codec}"
    )

    from .progress import VideoProgress

    progress = VideoProgress()

    if args.command in {"benchmark-video", "benchmark-realtime"}:
        from .video_benchmark import benchmark_video

        report = benchmark_video(args.input, args.output, settings, args.trials, args.json)
        if args.command == "benchmark-realtime":
            from .video_benchmark import realtime_acceptance

            report["realtime_acceptance"] = realtime_acceptance(report)
        if args.json:
            save_report(report, args.json)
        if args.command == "benchmark-realtime":
            print(f"Sustained real-time gate: {report['realtime_acceptance']}")
            return 0 if report["realtime_acceptance"]["passed"] else 1
        return 0
    if getattr(args, "resume", False):
        from .resumable import process_video_resumable

        report = process_video_resumable(
            args.input,
            args.output,
            settings,
            segment_seconds=args.segment_seconds,
            progress=progress,
            initialized=progress.initialize,
        )
    else:
        report = process_video(args.input, args.output, settings, progress, progress.initialize)
    width, height = report["input"]["resolution"]
    out_width, out_height = report["output"]["resolution"]
    print(f"Input:       {width} × {height} @ {report['input']['frame_rate']} FPS")
    print(f"Output:      {out_width} × {out_height} @ {report['output']['frame_rate']} FPS")
    print(f"Frames:      {report['frames_processed']}")
    backend = {
        "npu": "Qualcomm QNN / Hexagon NPU",
        "gpu": "ONNX Runtime DirectML / GPU",
        "cpu": "ONNX Runtime CPU",
    }[report["backend"]]
    print(f"SR backend:  {backend} ({report['model']})")
    for kind in ("decode", "encode"):
        evidence = report["codec_evidence"][kind]
        print(f"{kind.title()}:      {evidence['method']}")
        if args.verbose:
            print(evidence)
    print(f"Startup:     {report['startup_ms']:.0f} ms (NPU/session + codec probes)")
    print(f"Streaming:   {report['end_to_end_fps']:.1f} FPS (decode through encode flush)")
    print(f"Including setup/audit: {report['whole_command_fps']:.1f} FPS (function scope)")
    accel = report.get("resources", {}).get("accelerators")
    if isinstance(accel, dict) and accel:
        parts = []
        if "npu_percent" in accel:
            npu = accel["npu_percent"]
            parts.append(f"NPU {npu['mean']:.0f}% avg ({npu['peak']:.0f}% peak)")
        if "decode_percent" in accel and accel["decode_percent"]["peak"] > 0:
            parts.append(f"Decode {accel['decode_percent']['mean']:.0f}%")
        if "encode_percent" in accel and accel["encode_percent"]["peak"] > 0:
            parts.append(f"Encode {accel['encode_percent']['mean']:.0f}%")
        if parts:
            print(f"Hardware:    {' | '.join(parts)}")
    print(f"Audit:       {'full decoded frames' if report['verify_full'] else 'packet timeline'}")
    print(f"Validation:  {report['output_validation_seconds']:.1f} s (after codec processing)")
    print(f"Elapsed:     {report['total_seconds']:.1f} s (including startup and validation)")
    print(f"Real-time factor: {report['real_time_factor']:.2f} (processing / source duration)")
    if report.get("resumable"):
        print(
            f"Resumable:   {report['segments_total']} segments "
            f"({report['segments_reused']} reused, {report['segments_processed']} processed)"
        )
    print(f"Saved:       {args.output}")
    if args.json:
        save_report(report, args.json)
    return 0


def _batch(args: argparse.Namespace) -> int:
    from .batch import process_batch
    from .benchmark import save_report
    from .video import VideoSettings, settings_for_preset

    video_preset = args.preset
    if video_preset is None and args.model is None:
        from .qnn import platform_problem

        video_preset = (
            "realtime"
            if platform_problem() is None and args.device not in {"cpu", "gpu"}
            else "balanced"
        )
    v_overrides: dict = {
        "model": args.model,
        "stage2_model": args.stage2_model,
        "target": args.target,
        "pillarbox": args.pillarbox,
        "color_standard": args.color_standard,
        "precision": args.precision,
        "stage2_precision": args.stage2_precision,
        "device": args.device,
        "codec": args.codec,
        "bitrate": args.bitrate,
        "encode_preset": args.encode_preset,
        "bit_depth": args.bit_depth,
        "audio": args.audio,
        "subtitles": args.subtitles,
        "keep_metadata": args.keep_metadata,
        "denoise_strength": args.denoise_strength,
        "ensemble": args.ensemble,
        "temporal_stabilize": args.temporal_stabilize,
        "multi_frame": args.multi_frame,
        "face_restore": args.face_restore if args.face_restore > 0.0 else None,
        "ffmpeg": args.ffmpeg,
        "cache_dir": args.cache_dir,
        "include_audit_hashes": False,
    }
    if v_overrides.get("model") in MODELS and MODELS[v_overrides["model"]].color_space == "rgb":
        v_overrides["frame_format"] = "rgb24"
    video_settings = settings_for_preset(video_preset, v_overrides)
    if video_settings.cache_dir is None and video_settings.device != "cpu":
        from dataclasses import replace

        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
        video_settings = replace(video_settings, cache_dir=root / "npu-sr" / "contexts")

    def _log_item(index: int, total: int, row: dict) -> None:
        name = Path(row["input"]).name
        status = row["status"]
        if status == "ok" and row["kind"] == "image":
            print(
                f"[{index}/{total}] {name} -> OK "
                f"({row['elapsed_ms']:.0f} ms, inf {row['inference_ms']:.1f} ms)"
            )
        elif status == "ok":
            print(
                f"[{index}/{total}] {name} -> OK "
                f"({row['end_to_end_fps']:.1f} FPS, {row['frames']} frames)"
            )
        elif status == "skipped":
            print(f"[{index}/{total}] {name} -> skipped (exists)")
        else:
            print(f"[{index}/{total}] {name} -> FAILED: {row.get('error', 'unknown')}")

    report = process_batch(
        args.inputs,
        args.output_dir,
        media_type=args.type,
        recursive=args.recursive,
        skip_existing=args.skip_existing,
        overwrite=args.overwrite,
        suffix=args.suffix,
        image_ext=args.image_ext,
        video_ext=args.video_ext,
        image_model=args.model,
        device=args.device,
        cache_dir=args.cache_dir,
        denoise_strength=args.denoise_strength,
        ensemble=args.ensemble or video_settings.ensemble,
        precision=args.precision,
        face_restore=args.face_restore,
        video_settings=video_settings if isinstance(video_settings, VideoSettings) else None,
        resume_video=args.resume,
        segment_seconds=args.segment_seconds,
        verbose=args.verbose,
        on_item=_log_item,
    )
    print(
        f"\nBatch complete: {report['succeeded']} succeeded, {report['skipped']} skipped, "
        f"{report['failed']} failed in {report['total_seconds']:.2f} s "
        f"(warm sessions: {report['warm_sessions_created']} created, "
        f"{report['warm_sessions_reused']} reused)"
    )
    if args.json:
        save_report(report, args.json)
    return 0 if report["failed"] == 0 else 1


def _video_quality(args: argparse.Namespace) -> int:
    from .benchmark import save_report
    from .video_benchmark import evaluate_video

    if args.json.resolve() in {args.input.resolve(), args.reference.resolve()}:
        raise SRException("Quality JSON would overwrite video input.")
    _protect_report(args.json, [args.input, args.reference, args.ffmpeg])
    report = evaluate_video(args.input, args.reference, args.ffmpeg, args.stride, args.vmaf)
    save_report(report, args.json)
    print(f"PSNR Y: {report['mean_psnr_y_db']} dB; SSIM Y: {report['mean_ssim_y']:.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Windows redirected Python streams can use cp1252 while PowerShell reads
    # UTF-8. Keep diagnostics and dimension symbols readable in pipes/log files.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
            except (OSError, ValueError):
                pass
    args = parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s"
    )
    try:
        return {
            "doctor": _doctor,
            "setup": _setup,
            "upscale": _upscale,
            "denoise": _upscale,
            "models": _models,
            "benchmark-suite": _suite,
            "benchmark": _benchmark,
            "evaluate": _evaluate,
            "video": _video,
            "benchmark-video": _video,
            "benchmark-realtime": _video,
            "evaluate-video": _video_quality,
            "batch": _batch,
        }[args.command](args)
    except KeyboardInterrupt:
        print("Cancelled; child processes cleaned up.", file=sys.stderr)
        return 130
    except (SRException, OSError, ValueError, ImportError) as exc:
        print(f"Error: {exc}\n\nRun: npu-sr doctor\nSee: docs/troubleshooting.md", file=sys.stderr)
        if args.verbose:
            logging.exception("Detailed failure")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
