"""High-throughput warm-session batch upscaling for folders of images and videos."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

from .errors import SRException
from .image import create_image_runtime, enhance_image, load_image, save_image
from .model import model_directory, resolve_model
from .resumable import process_video_resumable
from .video import VideoSettings, process_video

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}


def discover_media(
    sources: list[Path], *, media_type: str = "auto", recursive: bool = False
) -> list[tuple[Path, Path | None, str]]:
    """Expand files/directories into sorted (file_path, base_dir_or_none, kind) tuples."""
    if media_type not in {"auto", "image", "video"}:
        raise SRException("Batch media type must be auto, image, or video.")
    items: list[tuple[Path, Path | None, str]] = []
    seen: set[Path] = set()

    def _classify(path: Path) -> str | None:
        ext = path.suffix.lower()
        if ext in IMAGE_EXTENSIONS and media_type in {"auto", "image"}:
            return "image"
        if ext in VIDEO_EXTENSIONS and media_type in {"auto", "video"}:
            return "video"
        return None

    for source in sources:
        if source.is_dir():
            iterator = source.rglob("*") if recursive else source.iterdir()
            for candidate in sorted(iterator):
                if not candidate.is_file():
                    continue
                resolved = candidate.resolve()
                if resolved in seen:
                    continue
                kind = _classify(candidate)
                if kind is not None:
                    seen.add(resolved)
                    items.append((candidate, source, kind))
        elif source.is_file():
            resolved = source.resolve()
            if resolved in seen:
                continue
            kind = _classify(source)
            if kind is None:
                raise SRException(f"Unsupported or filtered media file: '{source}'")
            seen.add(resolved)
            items.append((source, None, kind))
        else:
            raise SRException(f"Input path not found: '{source}'")
    return items


def _destination_for(
    source: Path,
    base_dir: Path | None,
    output_dir: Path,
    kind: str,
    *,
    suffix: str,
    image_ext: str | None,
    video_ext: str | None,
) -> Path:
    rel = source.relative_to(base_dir) if base_dir is not None else Path(source.name)
    if kind == "image":
        ext = image_ext or (
            source.suffix.lower() if source.suffix.lower() in IMAGE_EXTENSIONS else ".png"
        )
    else:
        ext = video_ext or (".mkv" if source.suffix.lower() == ".mkv" else ".mp4")
    return output_dir / rel.with_name(f"{rel.stem}{suffix}{ext}")


def process_batch(
    sources: list[Path],
    output_dir: Path,
    *,
    media_type: str = "auto",
    recursive: bool = False,
    skip_existing: bool = False,
    overwrite: bool = False,
    suffix: str = "",
    image_ext: str | None = None,
    video_ext: str | None = None,
    image_model: str | None = None,
    device: str = "auto",
    cache_dir: Path | None = None,
    denoise_strength: float | None = None,
    ensemble: int = 1,
    precision: str = "fp16",
    face_restore: float = 0.0,
    video_settings: VideoSettings | None = None,
    resume_video: bool = False,
    segment_seconds: int = 60,
    verbose: bool = False,
    max_cached_sessions: int = 4,
    on_item: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Process a batch of images and/or videos while keeping warm NPU sessions alive."""
    if image_ext is not None and image_ext.lower() not in IMAGE_EXTENSIONS:
        raise SRException("Image output extension must be .png, .jpg, .jpeg, or .webp.")
    if video_ext is not None and video_ext.lower() not in {".mp4", ".mkv"}:
        raise SRException("Video output extension must be .mp4 or .mkv.")

    items = discover_media(sources, media_type=media_type, recursive=recursive)
    if not items:
        raise SRException("No supported media files found in the specified inputs.")

    output_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()

    # Resolve image model once if any images are present.
    image_model_path: Path | None = None
    if any(kind == "image" for _, _, kind in items):
        if denoise_strength is not None:
            if image_model == "realesr-general-x4v3":
                from .acquire_models import acquire_blended_general

                image_model_path = acquire_blended_general(model_directory(), denoise_strength)
            elif image_model == "realesrgan-x4plus":
                from .acquire_models import acquire_blended_rrdb

                image_model_path = acquire_blended_rrdb(model_directory(), denoise_strength)
            else:
                raise SRException(
                    "--denoise-strength requires realesr-general-x4v3 or realesrgan-x4plus."
                )
        else:
            image_model_path = resolve_model(image_model or "quicksrnet-small-rgb-x2")

    # Bounded LRU cache of warm (Runtime, TilePlan) keyed by (width, height).
    sessions: OrderedDict[tuple[int, int], tuple[Any, Any]] = OrderedDict()
    face_restorer = None
    if face_restore > 0.0 and any(kind == "image" for _, _, kind in items):
        from .face_restore import FaceRestorer

        face_restorer = FaceRestorer(
            weight=face_restore,
            device=device,
            cache_dir=cache_dir,
            verbose=verbose,
        )
    results: list[dict[str, Any]] = []
    succeeded = 0
    skipped = 0
    failed = 0
    images_done = 0
    videos_done = 0
    session_creations = 0
    session_reuses = 0

    total = len(items)
    for index, (src, base_dir, kind) in enumerate(items, 1):
        dst = _destination_for(
            src,
            base_dir,
            output_dir,
            kind,
            suffix=suffix,
            image_ext=image_ext.lower() if image_ext else None,
            video_ext=video_ext.lower() if video_ext else None,
        )
        if dst.resolve() == src.resolve():
            row = {
                "input": str(src),
                "output": str(dst),
                "kind": kind,
                "status": "failed",
                "error": (
                    "Output would overwrite input; choose a different output directory or --suffix."
                ),
            }
            failed += 1
            results.append(row)
            if on_item:
                on_item(index, total, row)
            continue
        if dst.exists() and skip_existing:
            row = {"input": str(src), "output": str(dst), "kind": kind, "status": "skipped"}
            skipped += 1
            results.append(row)
            if on_item:
                on_item(index, total, row)
            continue
        if dst.exists() and not overwrite:
            row = {
                "input": str(src),
                "output": str(dst),
                "kind": kind,
                "status": "failed",
                "error": "Output already exists (use --skip-existing or --overwrite).",
            }
            failed += 1
            results.append(row)
            if on_item:
                on_item(index, total, row)
            continue

        item_started = perf_counter()
        try:
            if kind == "image":
                assert image_model_path is not None
                img = load_image(src)
                key = img.size
                if key in sessions:
                    sessions.move_to_end(key)
                    runtime, plan = sessions[key]
                    session_reuses += 1
                else:
                    if len(sessions) >= max_cached_sessions:
                        sessions.popitem(last=False)
                    runtime, plan = create_image_runtime(
                        image_model_path,
                        device,
                        key,
                        verbose=verbose,
                        cache_dir=cache_dir,
                        ensemble=ensemble,
                        precision=precision,
                    )
                    sessions[key] = (runtime, plan)
                    session_creations += 1
                timings: dict[str, float] = {}
                enhanced, tiles = enhance_image(
                    img, runtime, fast_plan=plan, timings=timings, ensemble=ensemble
                )
                if face_restorer is not None:
                    import numpy as np
                    from PIL import Image

                    alpha_ch = enhanced.getchannel("A") if "A" in enhanced.getbands() else None
                    rgb_arr = np.asarray(enhanced.convert("RGB"), dtype=np.uint8)
                    enhanced = Image.fromarray(face_restorer.restore_rgb(rgb_arr), mode="RGB")
                    if alpha_ch is not None:
                        enhanced.putalpha(alpha_ch)
                save_image(enhanced, dst)
                elapsed_ms = (perf_counter() - item_started) * 1000
                row = {
                    "input": str(src),
                    "output": str(dst),
                    "kind": "image",
                    "status": "ok",
                    "input_size": list(img.size),
                    "output_size": list(enhanced.size),
                    "tiles": tiles,
                    "backend": runtime.backend,
                    "model": runtime.manifest["name"],
                    "inference_ms": round(timings.get("inference_ms", 0.0), 2),
                    "elapsed_ms": round(elapsed_ms, 2),
                }
                images_done += 1
            else:
                v_settings = replace(
                    video_settings or VideoSettings(),
                    overwrite=overwrite,
                    verbose=verbose,
                )
                if resume_video:
                    rep = process_video_resumable(
                        src, dst, v_settings, segment_seconds=segment_seconds
                    )
                else:
                    rep = process_video(src, dst, v_settings)
                elapsed_ms = (perf_counter() - item_started) * 1000
                row = {
                    "input": str(src),
                    "output": str(dst),
                    "kind": "video",
                    "status": "ok",
                    "frames": rep["frames_processed"],
                    "end_to_end_fps": round(rep["end_to_end_fps"], 2),
                    "backend": rep["backend"],
                    "model": rep["model"],
                    "elapsed_ms": round(elapsed_ms, 2),
                }
                videos_done += 1
            succeeded += 1
        except (SRException, OSError, ValueError) as exc:
            failed += 1
            row = {
                "input": str(src),
                "output": str(dst),
                "kind": kind,
                "status": "failed",
                "error": str(exc),
            }
        results.append(row)
        if on_item:
            on_item(index, total, row)

    sessions.clear()
    total_seconds = perf_counter() - started
    return {
        "total": total,
        "succeeded": succeeded,
        "skipped": skipped,
        "failed": failed,
        "images_processed": images_done,
        "videos_processed": videos_done,
        "warm_sessions_created": session_creations,
        "warm_sessions_reused": session_reuses,
        "total_seconds": round(total_seconds, 3),
        "results": results,
    }
