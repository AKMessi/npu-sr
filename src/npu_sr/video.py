"""Ordered raw-frame streaming with one enhancement session for the whole video."""

import logging
import os
import threading
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from PIL import Image

from .enhance_ops import TemporalStabilizer, validate_ensemble, validate_temporal_stabilize
from .errors import SRException
from .ffmpeg import (
    PipeProcess,
    VideoInfo,
    decode_args,
    decode_evidence,
    encode_args,
    encode_evidence,
    hardware_decode_probe,
    hardware_encode_probe,
    probe,
    read_frame,
    resolve_audio_mode,
    resolve_bitrate,
    resolve_target_dimensions,
    run_tool,
    software_av1_encoder,
    tool_path,
    write_frame,
)
from .image import enhance_image, infer_y, postprocess, preprocess
from .model import manifest_spec, model_directory, resolve_model, sha256, validate_model
from .monitoring import AcceleratorTelemetry, memory_usage, power_state
from .runtime import Runtime
from .stream import Frame, process_stream
from .video_stats import LatencyHistogram, SustainedStatistics, resource_summary
from .video_validation import inspect_timeline

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoSettings:
    model: str = "espcn-x2-256"
    device: str = "auto"
    decode: str = "auto"
    encode: str = "auto"
    codec: str = "h264"
    audio: str = "copy"
    bitrate: str = "8M"
    quality: int = 20
    ffmpeg: Path | None = None
    cache_dir: Path | None = None
    overwrite: bool = False
    verbose: bool = False
    frame_format: str = "rgb24"
    npu_performance: str = "default"
    pipeline_depth: int = 0
    preset: str | None = None
    neural_strength: float = 1.0
    verify_full: bool = False
    include_audit_hashes: bool = True
    denoise_strength: float | None = None
    bit_depth: int = 8
    subtitles: str = "none"
    keep_metadata: bool = False
    auto_rotate: bool = False
    preserve_sar: bool = False
    allow_vfr: bool = False
    hdr_to_sdr: bool = False
    ensemble: int = 1
    temporal_stabilize: float = 0.0
    encode_preset: str = "fast"
    stage2_model: str | None = None
    target: str | None = None
    pillarbox: bool = False
    color_standard: str = "preserve"
    precision: str = "fp16"
    stage2_precision: str | None = None
    multi_frame: float = 0.0
    face_restore: float = 0.0


PRESETS = {
    "quality": {
        "model": "quicksrnet-medium-y-x2",
        "frame_format": "nv12",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
    },
    "balanced": {
        "model": "quicksrnet-small-y-x2",
        "frame_format": "nv12",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
    },
    "realtime": {
        "model": "quicksrnet-small-y-x2",
        "frame_format": "nv12",
        "npu_performance": "burst",
        "neural_strength": 1.0,
        "pipeline_depth": 2,
        "device": "npu",
        "decode": "hardware",
        "encode": "hardware",
        "codec": "av1",
    },
    "turbo": {
        "model": "quicksrnet-small-rgb-x2-int8",
        "frame_format": "rgb24",
        "npu_performance": "burst",
        "neural_strength": 1.0,
        "pipeline_depth": 2,
        "device": "npu",
        "decode": "hardware",
        "encode": "hardware",
        "codec": "av1",
    },
    "rgb-quality": {
        "model": "quicksrnet-medium-rgb-x2",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
    },
    "4x": {
        "model": "quicksrnet-medium-rgb-x4",
        "frame_format": "rgb24",
        "npu_performance": "burst",
        "pipeline_depth": 2,
        "codec": "av1",
    },
    "anime": {
        "model": "realesr-animevideov3-x4",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
    },
    "restore": {
        "model": "realesr-general-x4v3",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
    },
    "fast-quality": {
        "model": "quicksrnet-large-rgb-x2-int8",
        "frame_format": "rgb24",
        "npu_performance": "burst",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "ultra": {
        "model": "span-ch52-x2",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "cinema": {
        "model": "safmn-l-x2",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "ensemble": 2,
        "bitrate": "auto",
    },
    "ceiling": {
        "model": "realplksr-ln-x2",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "ensemble": 2,
        "bitrate": "auto",
    },
    "restore-2x": {
        "model": "span-nomos-x2",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "4x-fast": {
        "model": "quicksrnet-large-rgb-x4-int8",
        "frame_format": "rgb24",
        "npu_performance": "burst",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "4x-quality": {
        "model": "span-ch52-x4",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "4x-ultra": {
        "model": "safmn-l-x4",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "4x-ceiling": {
        "model": "realplksr-ln-x4",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "ensemble": 4,
        "bitrate": "auto",
    },
    "anime-2x": {
        "model": "realesr-animevideo-x2",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "anime-pro": {
        "model": "realesrgan-x4-anime-6b",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "restore-pro": {
        "model": "realesrgan-x4plus",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "restore-cinema": {
        "model": "realesrgan-x2plus",
        "stage2_model": "span-ch52-x2",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "temporal_stabilize": 0.25,
        "codec": "av1",
        "bitrate": "auto",
    },
    "restore-fast": {
        "model": "clear-reality-x4",
        "frame_format": "rgb24",
        "npu_performance": "burst",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "restore-soft": {
        "model": "clear-reality-soft-x4",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "restore-filmic": {
        "model": "nomos2-esrgan-x4",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "denoise-pro": {
        "model": "denoise-plksr-x1",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
    "deh264": {
        "model": "deh264-plksr-x1",
        "frame_format": "rgb24",
        "npu_performance": "sustained_high_performance",
        "pipeline_depth": 2,
        "codec": "av1",
        "bitrate": "auto",
    },
}


def settings_for_preset(preset: str | None, overrides: dict) -> VideoSettings:
    """Materialize a transparent CLI preset, then apply explicit user options."""
    if preset is not None and preset not in PRESETS:
        raise SRException(f"Unknown video preset: {preset}")
    settings = replace(VideoSettings(), **PRESETS.get(preset, {}), preset=preset)
    return replace(
        settings, **{key: value for key, value in overrides.items() if value is not None}
    )


def select_codecs(
    ffmpeg: Path,
    source: Path,
    info: VideoInfo,
    settings: VideoSettings,
    scale: int,
    container: str = ".mp4",
    *,
    out_size: tuple[int, int] | None = None,
) -> tuple[bool, bool, dict]:
    for kind in ("decode", "encode"):
        mode = getattr(settings, kind)
        if mode not in {"auto", "hardware", "software"}:
            raise SRException(f"Invalid {kind} mode: {mode}")

    eff_w, eff_h = out_size if out_size is not None else (info.width * scale, info.height * scale)
    effective_bitrate = resolve_bitrate(settings.bitrate, eff_w, eff_h, info.fps, settings.codec)

    def _probe_one(kind: str) -> tuple[bool, dict]:
        mode = getattr(settings, kind)
        if kind == "encode" and settings.bit_depth == 10:
            if mode == "hardware":
                raise SRException(
                    "10-bit output requires --encode software with --codec hevc or av1 "
                    "(Media Foundation hardware encoders are 8-bit only)."
                )
            return False, {
                "method": "software",
                "auto_fallback": mode == "auto",
                "reason": "10-bit output requires software encoder",
            }
        if mode == "software":
            return False, {"method": "software", "auto_fallback": False}
        try:
            if kind == "decode":
                result = hardware_decode_probe(ffmpeg, source)
            else:
                probe_kw = (
                    {"out_size": (eff_w, eff_h)}
                    if (eff_w, eff_h) != (info.width * scale, info.height * scale)
                    else {}
                )
                result = hardware_encode_probe(
                    ffmpeg,
                    info,
                    scale,
                    settings.codec,
                    effective_bitrate,
                    container,
                    **probe_kw,
                )
            return True, result
        except SRException as exc:
            if mode == "hardware":
                raise SRException(f"Strict hardware {kind} unavailable: {exc}") from exc
            log.warning("Hardware %s unavailable — using software: %s", kind, exc)
            return False, {"method": "software", "auto_fallback": True}

    if settings.decode != "software" and settings.encode != "software":
        with ThreadPoolExecutor(max_workers=2) as pool:
            dec_future = pool.submit(_probe_one, "decode")
            enc_future = pool.submit(_probe_one, "encode")
            dec_hw, dec_ev = dec_future.result()
            enc_hw, enc_ev = enc_future.result()
    else:
        dec_hw, dec_ev = _probe_one("decode")
        enc_hw, enc_ev = _probe_one("encode")
    return dec_hw, enc_hw, {"decode": dec_ev, "encode": enc_ev}


def frames(
    process: PipeProcess,
    info: VideoInfo,
    pixel_format: str = "rgb24",
    *,
    ring_size: int | None = None,
) -> Iterator[Frame]:
    """A sequential source today; no seeking or known frame count is required."""
    assert process.process.stdout is not None
    frame_size = info.bytes_for(pixel_format)
    ring = [bytearray(frame_size) for _ in range(ring_size)] if ring_size else None
    index = 0
    while True:
        started = perf_counter()
        target = ring[index % len(ring)] if ring is not None else None
        frame = read_frame(process.process.stdout, frame_size, target)
        if frame is None:
            return
        yield Frame(index, frame, (perf_counter() - started) * 1000, started)
        index += 1


def _statistics(samples: deque[float]) -> dict:
    values = np.asarray(samples, np.float64)
    return {
        "median_ms": float(np.median(values)),
        "mean_ms": float(np.mean(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
    }


def process_video(
    source: Path,
    output: Path,
    settings: VideoSettings,
    progress: Callable[[int], None] | None = None,
    initialized: Callable[[dict], None] | None = None,
) -> dict:
    if not source.is_file():
        raise SRException("Input video is missing.")
    if output.resolve() == source.resolve():
        raise SRException("Video output would overwrite its input.")
    if output.exists() and not settings.overwrite:
        raise SRException("Video output already exists. Use --overwrite deliberately.")
    if output.suffix.lower() not in {".mp4", ".mkv"}:
        raise SRException("Video output must be MP4 or MKV.")
    if settings.audio not in {"copy", "all", "aac", "auto", "none"}:
        raise SRException("Audio mode must be copy, all, aac, auto, or none.")
    if settings.color_standard not in {"preserve", "bt709"}:
        raise SRException("Color standard must be preserve or bt709.")
    if settings.subtitles not in {"none", "copy"}:
        raise SRException("Subtitles mode must be copy or none.")
    if settings.bit_depth not in {8, 10}:
        raise SRException("Bit depth must be 8 or 10.")
    if settings.encode_preset not in {"fast", "medium", "slow"}:
        raise SRException("Encode preset must be fast, medium, or slow.")
    validate_ensemble(settings.ensemble)
    validate_temporal_stabilize(settings.temporal_stabilize)
    from .face_restore import validate_face_restore
    from .multiframe import MultiFrameFuser, multiframe_stream, validate_multi_frame
    from .quantize import validate_precision

    validate_multi_frame(settings.multi_frame)
    validate_face_restore(settings.face_restore)

    prec1 = validate_precision(settings.precision)
    prec2 = (
        validate_precision(settings.stage2_precision)
        if settings.stage2_precision is not None
        else prec1
    )
    if (prec1 != "fp16" or (settings.stage2_model is not None and prec2 != "fp16")) and (
        settings.device not in {"npu", "auto"}
    ):
        raise SRException(
            "--precision w8a16/w8a8 targets Qualcomm Hexagon NPU (--device npu or auto)."
        )
    if settings.bit_depth == 10:
        if settings.codec == "h264":
            raise SRException("10-bit output requires --codec hevc or av1.")
        if settings.encode == "hardware":
            raise SRException(
                "10-bit output requires --encode software with --codec hevc or av1 "
                "(Media Foundation hardware encoders are 8-bit only)."
            )
    initialization = perf_counter()
    environment_start = {
        "timestamp": datetime.now(UTC).isoformat(),
        "power_state": power_state(),
        "scope": "power state at command start; full software/hardware environment recorded at end",
    }
    ffmpeg = tool_path(settings.ffmpeg)
    info = probe(
        source,
        ffmpeg,
        auto_rotate=settings.auto_rotate,
        preserve_sar=settings.preserve_sar,
        allow_vfr=settings.allow_vfr,
        hdr_to_sdr=settings.hdr_to_sdr,
    )
    if settings.denoise_strength is not None:
        if settings.model == "realesr-general-x4v3":
            from .acquire_models import acquire_blended_general

            model_file = acquire_blended_general(model_directory(), settings.denoise_strength)
        elif settings.model == "realesrgan-x4plus":
            from .acquire_models import acquire_blended_rrdb

            model_file = acquire_blended_rrdb(model_directory(), settings.denoise_strength)
        else:
            raise SRException(
                "--denoise-strength is supported with realesr-general-x4v3 or realesrgan-x4plus."
            )
    else:
        model_file = resolve_model(settings.model)
    preview_manifest = validate_model(model_file)
    preview_spec = manifest_spec(preview_manifest)
    if preview_spec.scale not in {1, 2, 4}:
        raise SRException("Video requires a 1x, 2x, or 4x enhancement model.")
    if preview_spec.task not in {"upscale", "denoise"}:
        raise SRException("Video requires a super-resolution or denoising model.")
    if settings.ensemble > 1 and preview_spec.input_channels in {2, 6}:
        raise SRException("Geometric self-ensemble (--ensemble > 1) requires a spatial model.")

    stage2_file: Path | None = None
    stage2_manifest: dict | None = None
    stage2_spec = None
    if settings.stage2_model is not None:
        stage2_file = resolve_model(settings.stage2_model)
        stage2_manifest = validate_model(stage2_file)
        stage2_spec = manifest_spec(stage2_manifest)
        if preview_spec.color_space != "rgb" or stage2_spec.color_space != "rgb":
            raise SRException("Chained --stage2-model requires native RGB models for both stages.")
        if stage2_spec.scale not in {1, 2, 4}:
            raise SRException("Stage 2 model must be a 1x, 2x, or 4x model.")

    scale1 = preview_spec.scale
    scale2 = stage2_spec.scale if stage2_spec is not None else 1
    scale = scale1 * scale2
    raw_out_w, raw_out_h = info.width * scale, info.height * scale
    target_w, target_h, pad_box = resolve_target_dimensions(
        settings.target,
        raw_out_w,
        raw_out_h,
        pillarbox=settings.pillarbox,
        sar=info.sample_aspect_ratio if settings.preserve_sar else None,
    )
    final_size = pad_box if pad_box is not None else (target_w, target_h)
    effective_bitrate = resolve_bitrate(
        settings.bitrate, final_size[0], final_size[1], info.fps, settings.codec
    )

    frame_format = settings.frame_format
    if preview_spec.color_space == "rgb" and frame_format == "nv12":
        raise SRException("Native RGB models require --frame-format rgb24.")
    if stage2_spec is not None and frame_format != "rgb24":
        raise SRException("Chained --stage2-model requires --frame-format rgb24.")
    if settings.face_restore > 0.0:
        if frame_format != "rgb24":
            raise SRException("Face restoration (--face-restore) requires --frame-format rgb24.")
        if settings.bit_depth != 8:
            raise SRException(
                "Face restoration (--face-restore) requires 8-bit output (--bit-depth 8)."
            )

    # Decide if we can activate the zero-copy NHWC uint8-I/O QNN HTP fast path.
    fast_plan = None
    derived_graph = None
    derived_key = None
    stage2_fast_plan = None
    stage2_derived_graph = None
    stage2_derived_key = None
    apply_hdr_tonemap = settings.hdr_to_sdr and info.is_hdr
    nv12_limited_range = True if apply_hdr_tonemap else (info.color_range != "pc")
    use_fast_nv12 = (
        settings.device in {"npu", "auto"}
        and frame_format == "nv12"
        and settings.neural_strength == 1.0
        and preview_spec.input_channels == 1
        and preview_spec.color_space == "luminance"
        and info.color_range in {"unknown", "tv", "pc"}
    )
    use_fast_rgb = (
        settings.device in {"npu", "auto"}
        and frame_format == "rgb24"
        and settings.neural_strength == 1.0
        and preview_spec.color_space == "rgb"
        and preview_spec.input_channels == 3
    )
    final_spec = stage2_spec if stage2_spec is not None else preview_spec
    final_prec = prec2 if stage2_spec is not None else prec1
    if settings.bit_depth == 10 and final_prec == "w8a8":
        raise SRException(
            "10-bit output requires --precision fp16 or --precision w8a16 "
            "(w8a8 uses 8-bit activations)."
        )
    high_bit_out = settings.bit_depth == 10 and not final_spec.quantized
    want_u16_stage1 = (
        (high_bit_out or settings.ensemble > 1)
        and stage2_spec is None
        and not preview_spec.quantized
        and prec1 != "w8a8"
    )
    want_u16_stage2 = (
        stage2_spec is not None
        and (high_bit_out or settings.ensemble > 1)
        and not stage2_spec.quantized
        and prec2 != "w8a8"
    )
    graph_out_bits = 8
    stage2_graph_out_bits = 8
    if use_fast_nv12 or use_fast_rgb:
        from .fast_graph import build_nhwc_onnx, can_specialize_nhwc, plan_nhwc_geometry
        from .quantize import build_quantized_nhwc_onnx

        graph_cache_root = settings.cache_dir or (
            Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "npu-sr" / "contexts"
        )
        if can_specialize_nhwc(model_file):
            fast_plan = plan_nhwc_geometry(info.width, info.height, preview_spec)
            graph_out_bits = (16 if use_fast_rgb else 10) if want_u16_stage1 else 8
            use_qdq1 = prec1 != "fp16" and not (preview_spec.quantized and prec1 == "w8a8")
            if use_qdq1:
                derived_graph, derived_key = build_quantized_nhwc_onnx(
                    model_file,
                    preview_manifest["sha256"],
                    preview_spec,
                    fast_plan.tile_height,
                    fast_plan.tile_width,
                    graph_cache_root,
                    precision=prec1,
                    limited_range=nv12_limited_range if use_fast_nv12 else False,
                    out_bit_depth=graph_out_bits,
                )
            else:
                derived_graph, derived_key = build_nhwc_onnx(
                    model_file,
                    preview_manifest["sha256"],
                    preview_spec,
                    fast_plan.tile_height,
                    fast_plan.tile_width,
                    graph_cache_root,
                    io_dtype="uint8",
                    limited_range=nv12_limited_range if use_fast_nv12 else False,
                    out_bit_depth=graph_out_bits,
                )
        elif prec1 != "fp16":
            raise SRException(
                f"--precision {prec1} requires an NHWC-specializable spatial model on NPU."
            )
        if (
            stage2_file is not None
            and stage2_manifest is not None
            and stage2_spec is not None
            and use_fast_rgb
            and can_specialize_nhwc(stage2_file)
        ):
            mid_w, mid_h = info.width * scale1, info.height * scale1
            stage2_fast_plan = plan_nhwc_geometry(mid_w, mid_h, stage2_spec)
            stage2_graph_out_bits = 16 if want_u16_stage2 else 8
            use_qdq2 = prec2 != "fp16" and not (stage2_spec.quantized and prec2 == "w8a8")
            if use_qdq2:
                stage2_derived_graph, stage2_derived_key = build_quantized_nhwc_onnx(
                    stage2_file,
                    stage2_manifest["sha256"],
                    stage2_spec,
                    stage2_fast_plan.tile_height,
                    stage2_fast_plan.tile_width,
                    graph_cache_root,
                    precision=prec2,
                    limited_range=False,
                    out_bit_depth=stage2_graph_out_bits,
                )
            else:
                stage2_derived_graph, stage2_derived_key = build_nhwc_onnx(
                    stage2_file,
                    stage2_manifest["sha256"],
                    stage2_spec,
                    stage2_fast_plan.tile_height,
                    stage2_fast_plan.tile_width,
                    graph_cache_root,
                    io_dtype="uint8",
                    limited_range=False,
                    out_bit_depth=stage2_graph_out_bits,
                )
        elif stage2_file is not None and prec2 != "fp16":
            raise SRException(
                f"--stage2-precision {prec2} requires an NHWC-specializable spatial model on NPU."
            )
    elif prec1 != "fp16" or (stage2_file is not None and prec2 != "fp16"):
        raise SRException(
            f"--precision {prec1} requires the fast NHWC uint8-IO NPU path "
            "(--neural-strength 1.0, spatial model)."
        )

    # Overlap FFmpeg input timeline inspection, hardware codec probes, and version
    # query with NPU/ORT session initialization on the main thread (COM/WinRT safe).
    def _ffmpeg_version() -> str:
        return (
            run_tool([str(ffmpeg), "-version"])
            .stdout.decode("utf-8", errors="replace")
            .splitlines()[0]
        )

    def _build_runtime(
        m_file: Path,
        m_spec,
        m_derived: Path | None,
        m_plan,
        m_key: str | None,
        m_out_bits: int,
        m_precision: str = "fp16",
    ) -> Runtime:
        if m_derived is not None and m_plan is not None:
            in_ch = m_spec.input_channels
            out_ch = m_spec.out_channels
            in_shape = [1, m_plan.tile_height, m_plan.tile_width, in_ch]
            out_shape = [
                1,
                m_plan.tile_height * m_spec.scale,
                m_plan.tile_width * m_spec.scale,
                out_ch,
            ]
            rt = Runtime(
                m_file,
                settings.device,
                settings.verbose,
                settings.cache_dir,
                settings.npu_performance,
                override_graph=m_derived,
                input_shape=in_shape,
                output_shape=out_shape,
                io_dtype="uint8",
                out_dtype="uint16" if m_out_bits != 8 else "uint8",
                layout="nhwc",
                graph_key=m_key,
                precision=m_precision,
            )
            if rt.backend == "npu":
                return rt
            return Runtime(
                m_file,
                "cpu",
                settings.verbose,
                settings.cache_dir,
                settings.npu_performance,
            )
        return Runtime(
            m_file,
            settings.device,
            settings.verbose,
            settings.cache_dir,
            settings.npu_performance,
        )

    def _init_runtime() -> tuple[Runtime, Runtime | None]:
        rt1 = _build_runtime(
            model_file, preview_spec, derived_graph, fast_plan, derived_key, graph_out_bits, prec1
        )
        rt2 = (
            _build_runtime(
                stage2_file,
                stage2_spec,
                stage2_derived_graph,
                stage2_fast_plan,
                stage2_derived_key,
                stage2_graph_out_bits,
                prec2,
            )
            if stage2_file is not None and stage2_spec is not None
            else None
        )
        return rt1, rt2

    def _inspect_input() -> dict:
        if settings.allow_vfr:
            return {
                "method": "VFR input normalized to constant framerate",
                "count": info.frames,
                "seconds": 0.0,
                "full_decode": False,
                "limitation": "Input normalized from VFR to CFR via FFmpeg -fps_mode cfr.",
            }
        return inspect_timeline(source, ffmpeg, info, settings.verify_full)

    # Heavy SOTA models (halo >= 12) can spend >30s in cold QNN HTP graph finalization,
    # which contends with Windows DXCore/MCDM during concurrent D3D11VA/MF probes.
    # For heavy models, run fast packet timeline inspection first so VFR/corrupt inputs
    # fail in ~0.1s instead of after a 30-60s cold QNN compile, and serialize hardware
    # codec probes after NPU init.
    max_halo = max(preview_spec.halo, stage2_spec.halo if stage2_spec is not None else 0)
    defer_codec_probe = max_halo >= 12 and settings.device != "cpu"
    preflight_timeline = defer_codec_probe and not settings.verify_full
    input_validation = _inspect_input() if preflight_timeline else None
    with ThreadPoolExecutor(max_workers=3) as init_pool:
        timeline_future = None if preflight_timeline else init_pool.submit(_inspect_input)
        codec_future = (
            None
            if defer_codec_probe
            else init_pool.submit(
                select_codecs,
                ffmpeg,
                source,
                info,
                settings,
                scale,
                output.suffix.lower(),
                out_size=final_size,
            )
        )
        version_future = init_pool.submit(_ffmpeg_version)
        runtime, stage2_runtime = _init_runtime()
        if timeline_future is not None:
            input_validation = timeline_future.result()
        assert input_validation is not None
        version = version_future.result()
        if codec_future is not None:
            hardware_decode, hardware_encode, codec_evidence = codec_future.result()
        else:
            hardware_decode, hardware_encode, codec_evidence = select_codecs(
                ffmpeg,
                source,
                info,
                settings,
                scale,
                output.suffix.lower(),
                out_size=final_size,
            )

    source_frames = input_validation["count"]
    if runtime.spec.scale not in {1, 2, 4}:
        raise SRException("Video requires a 1x, 2x, or 4x enhancement model.")
    scale1 = runtime.spec.scale
    scale2 = stage2_runtime.spec.scale if stage2_runtime is not None else 1
    scale = scale1 * scale2
    ring_slots = settings.pipeline_depth + 4
    planar = None
    if stage2_runtime is not None:
        if (
            runtime.backend == "npu"
            and stage2_runtime.backend == "npu"
            and runtime.io_dtype == "uint8"
            and stage2_runtime.io_dtype == "uint8"
            and fast_plan is not None
            and stage2_fast_plan is not None
        ):
            from .planar import ChainedRGBVideoEnhancer, FastRGBVideoEnhancer

            mid_info = replace(info, width=info.width * scale1, height=info.height * scale1)
            enh1 = FastRGBVideoEnhancer(
                info,
                runtime,
                fast_plan,
                ring_size=None,
                ensemble=1,
                temporal_stabilize=settings.temporal_stabilize,
                target_bit_depth=8,
                graph_out_bits=8,
            )
            enh2 = FastRGBVideoEnhancer(
                mid_info,
                stage2_runtime,
                stage2_fast_plan,
                ring_size=ring_slots,
                ensemble=settings.ensemble,
                temporal_stabilize=round(settings.temporal_stabilize * 0.6, 3)
                if settings.temporal_stabilize > 0
                else 0.0,
                target_bit_depth=10 if high_bit_out else 8,
                graph_out_bits=stage2_graph_out_bits,
            )
            planar = ChainedRGBVideoEnhancer(enh1, enh2)
    elif frame_format == "nv12":
        from .planar import FastNV12Enhancer, NV12Enhancer

        enh_info = replace(info, color_range="tv") if apply_hdr_tonemap else info
        if runtime.backend == "npu" and runtime.io_dtype == "uint8" and fast_plan is not None:
            planar = FastNV12Enhancer(
                enh_info,
                runtime,
                fast_plan,
                ring_size=ring_slots,
                allow_full_range=True,
                ensemble=settings.ensemble,
                temporal_stabilize=settings.temporal_stabilize,
                target_bit_depth=10 if high_bit_out else 8,
                graph_out_bits=graph_out_bits,
            )
        elif runtime.spec.input_channels in {2, 6}:
            from .temporal import TemporalNV12Enhancer

            planar = TemporalNV12Enhancer(enh_info, runtime, settings.neural_strength)
        else:
            planar = NV12Enhancer(
                enh_info,
                runtime,
                settings.neural_strength,
                allow_full_range=True,
                ensemble=settings.ensemble,
                temporal_stabilize=settings.temporal_stabilize,
            )
    elif frame_format != "rgb24":
        raise SRException("Frame format must be rgb24 or nv12.")
    elif runtime.spec.input_channels not in {1, 3}:
        raise SRException("Temporal models require --frame-format nv12.")
    elif settings.neural_strength != 1:
        raise SRException("Neural blending requires --frame-format nv12.")
    elif (
        runtime.spec.color_space == "rgb"
        and runtime.backend == "npu"
        and runtime.io_dtype == "uint8"
        and fast_plan is not None
    ):
        from .planar import FastRGBVideoEnhancer

        planar = FastRGBVideoEnhancer(
            info,
            runtime,
            fast_plan,
            ring_size=ring_slots,
            ensemble=settings.ensemble,
            temporal_stabilize=settings.temporal_stabilize,
            target_bit_depth=10 if high_bit_out else 8,
            graph_out_bits=graph_out_bits,
        )
    rgb_stabilizer = (
        TemporalStabilizer(
            info.height,
            info.width,
            scale,
            3,
            strength=settings.temporal_stabilize,
            out_bit_depth=8,
            limited_range=False,
        )
        if planar is None and settings.temporal_stabilize > 0.0
        else None
    )
    software_av1 = "libaom-av1"
    if not hardware_encode and settings.codec == "av1":
        software_av1 = software_av1_encoder(ffmpeg)
        codec_evidence["encode"]["encoder"] = software_av1
    warmup_fill = 128 if runtime.io_dtype == "uint8" else 0.5
    warmup_tensor = np.full(runtime.input_shape, warmup_fill, runtime.np_dtype)
    for _ in range(3):
        runtime.run(warmup_tensor)
    if stage2_runtime is not None:
        w2_fill = 128 if stage2_runtime.io_dtype == "uint8" else 0.5
        w2_tensor = np.full(stage2_runtime.input_shape, w2_fill, stage2_runtime.np_dtype)
        for _ in range(3):
            stage2_runtime.run(w2_tensor)
    face_restorer = None
    if settings.face_restore > 0.0:
        from .face_restore import FaceRestorer

        face_restorer = FaceRestorer(
            weight=settings.face_restore,
            device=settings.device,
            cache_dir=settings.cache_dir,
            performance_mode=settings.npu_performance,
            temporal_smooth=0.35,
            verbose=settings.verbose,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}-{uuid.uuid4().hex}.partial{output.suffix}")
    startup_ms = (perf_counter() - initialization) * 1000
    model_display = (
        f"{runtime.spec.identifier} -> {stage2_runtime.spec.identifier}"
        if stage2_runtime is not None
        else runtime.spec.identifier
    )
    if initialized:
        initialized(
            {
                "input": info.public(),
                "source_frames": source_frames,
                "model": model_display,
                "backend": runtime.label,
                "codec_evidence": codec_evidence,
                "codec": settings.codec,
                "output_resolution": list(final_size),
            }
        )
    phases: defaultdict[str, deque[float]] = defaultdict(lambda: deque(maxlen=8192))
    whole_phases: defaultdict[str, LatencyHistogram] = defaultdict(LatencyHistogram)
    completed, decoder, encoder = 0, None, None
    done = threading.Event()
    activity = [perf_counter()]
    timed_out = threading.Event()
    sustained = SustainedStatistics()
    resources: deque[dict] = deque(maxlen=7200)
    previous_completion = [0.0]

    def stop_children() -> None:
        for child in (decoder, encoder):
            if child and child.process.poll() is None:
                child.process.kill()

    def _apply_face_restore(
        data: bytes, timings: dict[str, float]
    ) -> tuple[bytes, dict[str, float]]:
        if face_restorer is None:
            return data, timings
        t_face = perf_counter()
        rgb_hr = np.frombuffer(data, dtype=np.uint8).reshape(raw_out_h, raw_out_w, 3)
        restored_hr = face_restorer.restore_rgb(rgb_hr)
        if restored_hr is not rgb_hr:
            data = restored_hr.tobytes()
        timings["face_restore_ms"] = (perf_counter() - t_face) * 1000
        return data, timings

    def enhance(raw: bytes) -> tuple[bytes, dict[str, float]]:
        if planar:
            data, timings = planar.process(raw)
            return _apply_face_restore(data, timings)
        image = Image.frombytes("RGB", (info.width, info.height), raw)
        if runtime.spec.color_space == "rgb":
            timings: dict[str, float] = {}
            out_img, _ = enhance_image(
                image,
                runtime,
                timings=timings,
                ensemble=1 if stage2_runtime is not None else settings.ensemble,
            )
            if stage2_runtime is not None:
                t2: dict[str, float] = {}
                out_img, _ = enhance_image(
                    out_img, stage2_runtime, timings=t2, ensemble=settings.ensemble
                )
                for k, v in t2.items():
                    timings[k] = timings.get(k, 0.0) + v
            if rgb_stabilizer is not None:
                arr_out = np.array(out_img, dtype=np.uint8, copy=True)
                rgb_stabilizer.apply(
                    np.frombuffer(raw, np.uint8).reshape(info.height, info.width, 3), arr_out
                )
                return _apply_face_restore(arr_out.tobytes(), timings)
            return _apply_face_restore(out_img.tobytes(), timings)
        before = perf_counter()
        prepared = preprocess(image, runtime.spec)
        timings = {"preprocessing_ms": (perf_counter() - before) * 1000}
        y, _ = infer_y(prepared, runtime, timings, ensemble=settings.ensemble)
        before = perf_counter()
        out_img = postprocess(y, prepared)
        if rgb_stabilizer is not None:
            arr_out = np.array(out_img, dtype=np.uint8, copy=True)
            rgb_stabilizer.apply(
                np.frombuffer(raw, np.uint8).reshape(info.height, info.width, 3), arr_out
            )
            data = arr_out.tobytes()
        else:
            data = out_img.tobytes()
        timings["postprocessing_ms"] = (perf_counter() - before) * 1000
        return _apply_face_restore(data, timings)

    def record(count: int, timings: dict[str, float]) -> None:
        nonlocal completed
        timings["frame_total_ms"] = (
            timings["enhancement_ms"]
            + timings["decoder_pipe_wait_ms"]
            + timings["encoder_pipe_wait_ms"]
        )
        for key, value in timings.items():
            phases[key].append(value)
            whole_phases[key].record(value)
        completed = count
        elapsed = perf_counter() - started
        timings["completion_interval_ms"] = (elapsed - previous_completion[0]) * 1000
        phases["completion_interval_ms"].append(timings["completion_interval_ms"])
        whole_phases["completion_interval_ms"].record(timings["completion_interval_ms"])
        previous_completion[0] = elapsed
        sustained.record(elapsed)
        activity[0] = perf_counter()
        if progress:
            progress(completed)

    def watchdog() -> None:
        # Killing a stalled child unblocks an IO wait; never leave a broken pipe hanging forever.
        telemetry = AcceleratorTelemetry()
        python_pid = os.getpid()
        try:
            while not done.wait(1):
                readings = {"python": memory_usage()}
                for label, child in (("decoder", decoder), ("encoder", encoder)):
                    if child:
                        readings[label] = memory_usage(child.process.pid)
                accelerators = telemetry.sample(
                    python_pid=python_pid,
                    decoder_pid=decoder.process.pid if decoder else None,
                    encoder_pid=encoder.process.pid if encoder else None,
                )
                sample_entry: dict = {
                    "elapsed_seconds": perf_counter() - started,
                    "processes": readings,
                }
                if accelerators:
                    sample_entry["accelerators"] = accelerators
                resources.append(sample_entry)
                if progress is not None and hasattr(progress, "update_telemetry"):
                    total_rss = sum(
                        row.get("working_set_bytes", 0)
                        for row in readings.values()
                        if isinstance(row, dict)
                    )
                    progress.update_telemetry(accelerators, total_rss)
                stall_timeout = max(60, 60 * settings.ensemble)
                if perf_counter() - activity[0] > stall_timeout:
                    timed_out.set()
                    stop_children()
                    return
        finally:
            telemetry.close()

    watcher = threading.Thread(target=watchdog, daemon=True)
    started, cpu_started = perf_counter(), process_time()
    try:
        dec_kwargs: dict = {"pixel_format": frame_format}
        if settings.auto_rotate and info.rotation:
            dec_kwargs["rotation"] = info.rotation
        if settings.allow_vfr:
            dec_kwargs["vfr_fps"] = info.fps
        if apply_hdr_tonemap:
            dec_kwargs["hdr_to_sdr"] = True
        elif frame_format == "rgb24":
            dec_kwargs["color_space"] = info.color_space
            dec_kwargs["color_range"] = info.color_range
        decoder = PipeProcess(ffmpeg, decode_args(source, hardware_decode, **dec_kwargs))
        enc_kwargs: dict = {}
        if settings.bit_depth != 8:
            enc_kwargs["bit_depth"] = settings.bit_depth
        if settings.subtitles != "none":
            enc_kwargs["subtitles"] = settings.subtitles
        if settings.keep_metadata:
            enc_kwargs["keep_metadata"] = True
        if settings.preserve_sar:
            enc_kwargs["preserve_sar"] = True
        if apply_hdr_tonemap:
            enc_kwargs["hdr_to_sdr"] = True
        hardware_scenario = codec_evidence["encode"].get("scenario", "camera_record")
        if hardware_encode and hardware_scenario != "camera_record":
            enc_kwargs["scenario"] = hardware_scenario
        if settings.encode_preset != "fast":
            enc_kwargs["encode_preset"] = settings.encode_preset
        if (target_w, target_h) != (raw_out_w, raw_out_h):
            enc_kwargs["target_size"] = (target_w, target_h)
        if pad_box is not None:
            enc_kwargs["pad_size"] = pad_box
        if settings.color_standard != "preserve":
            enc_kwargs["color_standard"] = settings.color_standard
        encode_pixel_format = frame_format
        out_runtime = stage2_runtime if stage2_runtime is not None else runtime
        if high_bit_out and out_runtime.backend == "npu" and out_runtime.out_dtype == "uint16":
            encode_pixel_format = "rgb48le" if frame_format == "rgb24" else "yuv420p10le"
        encoder = PipeProcess(
            ffmpeg,
            encode_args(
                source,
                temporary,
                info,
                scale,
                settings.codec,
                hardware_encode,
                settings.audio,
                effective_bitrate,
                settings.quality,
                encode_pixel_format,
                software_av1,
                **enc_kwargs,
            ),
            input_pipe=True,
        )
        watcher.start()
        assert encoder.process.stdin is not None
        mf_fuser = (
            MultiFrameFuser(
                info.width,
                info.height,
                frame_format,
                strength=settings.multi_frame,
            )
            if settings.multi_frame > 0.0
            else None
        )
        frame_source = frames(decoder, info, frame_format, ring_size=ring_slots)
        if mf_fuser is not None:
            frame_source = multiframe_stream(frame_source, mf_fuser)
        queue_peaks = process_stream(
            frame_source,
            enhance,
            lambda data: write_frame(encoder.process.stdin, data),
            record,
            settings.pipeline_depth,
            stop_children,
        )
        encoder.process.stdin.close()
        decoder.finish()
        encoder.finish()
        processing_seconds = perf_counter() - started
        cpu_seconds = process_time() - cpu_started
        done.set()
        watcher.join(timeout=5)
        if timed_out.is_set():
            raise SRException("Video pipeline stalled for more than 60 seconds.")
        if not completed:
            raise SRException("Input video produced no frames.")
        if fast_plan is not None and runtime.backend == "npu" and runtime.io_dtype == "uint8":
            tile_count = fast_plan.tile_count
            report_tile_core = [fast_plan.core_width, fast_plan.core_height]
            report_tile_halo = fast_plan.halo
        else:
            tile_count = (
                (info.width + runtime.spec.core - 1)
                // runtime.spec.core
                * ((info.height + runtime.spec.height - 1) // runtime.spec.height)
            )
            report_tile_core = [runtime.spec.core, runtime.spec.height]
            report_tile_halo = runtime.spec.halo
        neural_runs = runtime.run_calls - 3  # Successful calls, excluding explicit warmups.
        stage1_ensemble = 1 if stage2_runtime is not None else settings.ensemble
        temporal_state = (
            planar.evidence() if runtime.spec.input_channels in {2, 6} and planar else None
        )
        if temporal_state is not None and temporal_state["frames_processed"] != completed:
            raise SRException("Temporal state/frame accounting mismatch.")
        if neural_runs != completed * tile_count * stage1_ensemble:
            raise SRException("Neural tile-call count does not match every decoded frame.")
        if stage2_runtime is not None:
            if (
                stage2_fast_plan is not None
                and stage2_runtime.backend == "npu"
                and stage2_runtime.io_dtype == "uint8"
            ):
                s2_tiles = stage2_fast_plan.tile_count
            else:
                mid_w, mid_h = info.width * scale1, info.height * scale1
                s2_tiles = (
                    (mid_w + stage2_runtime.spec.core - 1)
                    // stage2_runtime.spec.core
                    * ((mid_h + stage2_runtime.spec.height - 1) // stage2_runtime.spec.height)
                )
            s2_runs = stage2_runtime.run_calls - 3
            if s2_runs != completed * s2_tiles * settings.ensemble:
                raise SRException("Stage 2 neural tile-call count does not match every frame.")
            neural_runs += s2_runs
        stabilizer_evidence = (
            planar.stabilizer_evidence()
            if planar is not None and hasattr(planar, "stabilizer_evidence")
            else (rgb_stabilizer.evidence() if rgb_stabilizer is not None else None)
        )
        if not settings.allow_vfr:
            if completed != source_frames or (info.frames is not None and completed != info.frames):
                raise SRException("Decoded frame count does not match input metadata.")
            if abs(completed / float(info.fps) - info.duration) > max(0.1, 2 / float(info.fps)):
                raise SRException(
                    "Decoded frames do not match input duration; VFR or damaged input."
                )
        if hardware_decode:
            codec_evidence["decode"] = decode_evidence(decoder.evidence_log, True)
        if hardware_encode:
            codec_evidence["encode"] = encode_evidence(encoder.evidence_log) | {
                "initial_probe": codec_evidence["encode"]
            }
        # Count the final encoded frames: passthrough must not skip or duplicate frames.
        validation_started = perf_counter()
        try:
            actual = probe(temporary, ffmpeg, preserve_sar=settings.preserve_sar)
            output_validation = inspect_timeline(temporary, ffmpeg, actual, settings.verify_full)
            encoded_frames = output_validation["count"]
        except SRException as exc:
            raise SRException(
                "Encoded output failed validation; no output published. "
                "Try another codec or explicit software encode. " + str(exc)
            ) from exc
        expected_size = final_size
        fps_ok = actual.fps == info.fps or (
            settings.allow_vfr
            and abs(float(actual.fps) - float(info.fps)) <= max(0.01, float(info.fps) * 1e-4)
        )
        if (
            (actual.frames is not None and actual.frames != completed)
            or encoded_frames != completed
            or not fps_ok
            or (actual.width, actual.height) != expected_size
        ):
            raise SRException(
                "Encoded video failed frame-count, framerate or resolution validation "
                f"(frames={actual.frames}/{encoded_frames} vs {completed}, "
                f"fps={actual.fps} vs {info.fps}, "
                f"size={actual.width}x{actual.height} vs {expected_size[0]}x{expected_size[1]})."
            )
        if settings.bit_depth == 10 and actual.pix_fmt != "yuv420p10le":
            raise SRException(
                f"Expected 10-bit yuv420p10le output, got {actual.pix_fmt}; no output published."
            )
        if abs(actual.duration - completed / float(info.fps)) > max(0.1, 2 / float(info.fps)):
            raise SRException("Encoded video duration does not match processed frames.")
        eff_audio = resolve_audio_mode(settings.audio, output.suffix.lower(), info.audio_codec)
        if eff_audio in {"copy", "all", "aac"} and info.audio and not actual.audio:
            raise SRException("Audio stream did not survive encoding.")
        if (
            eff_audio == "all"
            and info.audio_streams > 1
            and actual.audio_streams != info.audio_streams
        ):
            raise SRException("Not all audio streams survived encoding.")
        if (
            settings.subtitles == "copy"
            and info.subtitle_streams > 0
            and actual.subtitle_streams != info.subtitle_streams
        ):
            raise SRException("Subtitle streams did not survive encoding.")
        audio_validation = None
        if eff_audio in {"copy", "all", "aac"} and info.audio:
            if eff_audio == "aac":
                if actual.audio_codec != "aac":
                    raise SRException("Transcoded AAC audio codec verification failed.")
            elif (
                actual.audio_codec != info.audio_codec
                or actual.audio_channels != info.audio_channels
            ):
                raise SRException("Copied audio codec or channel count changed.")
            expected_offset = max(0, info.audio_start - info.video_start)
            actual_offset = actual.audio_start - actual.video_start
            offset_tol = 0.06 if eff_audio == "aac" else 0.03
            # One AAC priming packet/Matroska millisecond rounding is allowed.
            if abs(actual_offset - expected_offset) > offset_tol:
                raise SRException("Copied audio offset changed; no output published.")
            audio_validation = {
                "mode": eff_audio,
                "expected_offset_seconds": expected_offset,
                "actual_offset_seconds": actual_offset,
                "tolerance_seconds": offset_tol,
                "scope": (
                    "first audio stream codec/channels/start relative to first video frame; "
                    "leading audio trimmed"
                ),
            }
        actual = replace(actual, frames=encoded_frames)
        os.replace(temporary, output)
        validation_seconds = perf_counter() - validation_started
        from .suite import environment

        report_started = perf_counter()
        measured_environment = environment(include_git=settings.include_audit_hashes)
        if settings.include_audit_hashes:
            ffmpeg_hash, input_hash = sha256(ffmpeg), sha256(source)
        else:
            ffmpeg_hash, input_hash = None, None
        report_seconds = perf_counter() - report_started
        inference_seconds = whole_phases["inference_ms"].total / 1000
        total_seconds = perf_counter() - initialization
        return {
            "schema_version": 5,
            "environment": measured_environment,
            "environment_start": environment_start,
            "ffmpeg_version": version,
            "ffmpeg_sha256": ffmpeg_hash,
            "input_sha256": input_hash,
            "model": (
                f"{runtime.manifest['name']} -> {stage2_runtime.manifest['name']}"
                if stage2_runtime is not None
                else runtime.manifest["name"]
            ),
            "stage2_model": stage2_runtime.spec.identifier if stage2_runtime is not None else None,
            "target": settings.target,
            "pillarbox": settings.pillarbox,
            "color_standard": settings.color_standard,
            "precision": prec1,
            "stage2_precision": prec2 if stage2_runtime is not None else None,
            "model_sha256": runtime.manifest["sha256"],
            "model_precision": runtime.spec.precision,
            "runtime_layout": runtime.layout,
            "runtime_io_dtype": runtime.io_dtype,
            "runtime_out_dtype": out_runtime.out_dtype,
            "tile_core": report_tile_core,
            "tile_halo": report_tile_halo,
            "tile_count_per_frame": tile_count,
            "neural_tile_runs": neural_runs,
            "backend": runtime.backend,
            "execution_evidence": runtime.evidence,
            "temporal_state": temporal_state,
            "codec_evidence": codec_evidence,
            "codec": settings.codec,
            "bitrate": effective_bitrate if hardware_encode else None,
            "bitrate_requested": settings.bitrate if hardware_encode else None,
            "encode_preset": settings.encode_preset if not hardware_encode else None,
            "frame_format": settings.frame_format,
            "neural_strength": settings.neural_strength,
            "ensemble": settings.ensemble,
            "multi_frame": settings.multi_frame,
            "multi_frame_fusion": mf_fuser.evidence() if mf_fuser is not None else None,
            "face_restore": settings.face_restore,
            "face_restoration": face_restorer.evidence() if face_restorer is not None else None,
            "temporal_stabilize": settings.temporal_stabilize,
            "temporal_stabilization": stabilizer_evidence,
            "preset": settings.preset,
            "pipeline_depth": settings.pipeline_depth,
            "observed_queue_peaks": queue_peaks,
            "frame_latency_scope": (
                "raw read start through encoder pipe submission; excludes encoder completion"
            ),
            "npu_performance_requested": settings.npu_performance,
            "software_quality_crf": settings.quality if not hardware_encode else None,
            "bit_depth": settings.bit_depth,
            "audio": settings.audio,
            "subtitles": settings.subtitles,
            "keep_metadata": settings.keep_metadata,
            "auto_rotate": settings.auto_rotate,
            "preserve_sar": settings.preserve_sar,
            "allow_vfr": settings.allow_vfr,
            "hdr_to_sdr": settings.hdr_to_sdr,
            "audio_validation": audio_validation,
            "input": info.public(),
            "output": actual.public(),
            "frames_processed": completed,
            "input_timestamps_validated": True,
            "timeline_validation": {"input": input_validation, "output": output_validation},
            "verify_full": settings.verify_full,
            "output_timestamps_validated": True,
            "hardware_rate_control": (
                f"u_vbr / {hardware_scenario}"
                if hardware_encode and hardware_scenario
                else ("u_vbr" if hardware_encode else None)
            ),
            "dropped_frames": 0,
            "startup_ms": startup_ms,
            "neural_startup_ms": runtime.startup_ms,
            "warmup_tensor_runs": 3,
            "processing_seconds": processing_seconds,
            "output_validation_seconds": validation_seconds,
            "report_preparation_seconds": report_seconds,
            "total_seconds": total_seconds,
            "total_seconds_scope": "process_video function; excludes CLI import, printing and JSON",
            "whole_command_fps": completed / total_seconds,
            "whole_command_real_time_factor": total_seconds / (completed / float(info.fps)),
            "end_to_end_fps": completed / processing_seconds,
            "real_time_factor": processing_seconds / (completed / float(info.fps)),
            "process_cpu_seconds": cpu_seconds,
            "process_memory": memory_usage(),
            "resource_samples": list(resources),
            "resources": resource_summary(list(resources)),
            "resource_sample_scope": (
                "1s Windows process CPU/working set; last 7200 samples; no process IDs"
            ),
            "sustained": sustained.report(processing_seconds),
            "phase_statistics": {key: _statistics(values) for key, values in phases.items()},
            "whole_run_phase_statistics": {
                key: values.report() for key, values in whole_phases.items()
            },
            "phase_sample_scope": f"last {min(completed, 8192)} frames; bounded storage",
            "inference_only_theoretical_fps": completed / inference_seconds,
            "timing_scope": (
                "decode process start through encoder flush; excludes initialization, "
                "output validation and hashing"
            ),
            "pipe_timings": "read/write blocking time, not isolated hardware codec execution time",
        }
    except (BrokenPipeError, OSError) as exc:
        if encoder:
            encoder.thread.join(timeout=1)
        tail = encoder.failure_log if encoder else ""
        raise SRException(f"Video pipe failed: {exc}\n{tail}") from exc
    finally:
        done.set()
        if planar is not None:
            planar.close()
        for child in (decoder, encoder):
            if child:
                child.close()
        if watcher.is_alive():
            watcher.join(timeout=2)
        temporary.unlink(missing_ok=True)
