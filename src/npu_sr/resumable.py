"""Crash-safe, keyframe-aligned resumable video enhancement with atomic checkpointing."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from .errors import SRException
from .ffmpeg import probe, resolve_audio_mode, resolve_target_dimensions, run_tool, tool_path
from .model import manifest_spec, resolve_model, sha256, validate_model
from .video import VideoSettings, process_video
from .video_validation import inspect_timeline


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _settings_signature(settings: VideoSettings, segment_seconds: int) -> str:
    data = asdict(settings)
    for key in ("ffmpeg", "cache_dir"):
        if data[key] is not None:
            data[key] = str(data[key])
    # Exclude non-pixel flags that should not invalidate completed enhanced segments.
    for key in ("overwrite", "verbose", "include_audit_hashes"):
        data.pop(key, None)
    data["segment_seconds"] = segment_seconds
    encoded = json.dumps(data, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _escape_concat_path(path: Path) -> str:
    # FFmpeg concat demuxer single-quote escaping with forward slashes.
    return path.resolve().as_posix().replace("'", r"'\''")


def process_video_resumable(
    source: Path,
    output: Path,
    settings: VideoSettings,
    *,
    segment_seconds: int = 60,
    progress: Callable[[int], None] | None = None,
    initialized: Callable[[dict], None] | None = None,
    on_segment_done: Callable[[int, int, dict], None] | None = None,
) -> dict:
    """Split a long video at exact keyframes, enhance with atomic checkpoints, and concat cleanly.

    If interrupted or killed mid-job, re-running with --resume skips completed segments
    after verifying source SHA256 and settings signature. Audio, subtitles, metadata,
    and chapters are muxed losslessly from the original untouched source at finalization.
    """
    if segment_seconds < 1:
        raise SRException("--segment-seconds must be at least 1.")
    if not source.is_file():
        raise SRException("Input video is missing.")
    if output.resolve() == source.resolve():
        raise SRException("Video output would overwrite its input.")
    if output.exists() and not settings.overwrite:
        raise SRException("Video output already exists. Use --overwrite deliberately.")
    if output.suffix.lower() not in {".mp4", ".mkv"}:
        raise SRException("Video output must be MP4 or MKV.")

    started = perf_counter()
    ffmpeg = tool_path(settings.ffmpeg)
    info = probe(
        source,
        ffmpeg,
        auto_rotate=settings.auto_rotate,
        preserve_sar=settings.preserve_sar,
        allow_vfr=settings.allow_vfr,
        hdr_to_sdr=settings.hdr_to_sdr,
    )
    model_file = resolve_model(settings.model)
    spec = manifest_spec(validate_model(model_file))
    scale = spec.scale
    if settings.stage2_model is not None:
        s2_spec = manifest_spec(validate_model(resolve_model(settings.stage2_model)))
        scale *= s2_spec.scale
    target_w, target_h, pad_box = resolve_target_dimensions(
        settings.target,
        info.width * scale,
        info.height * scale,
        pillarbox=settings.pillarbox,
        sar=info.sample_aspect_ratio if settings.preserve_sar else None,
    )
    final_size = pad_box if pad_box is not None else (target_w, target_h)

    source_hash = sha256(source)
    sig = _settings_signature(settings, segment_seconds)
    ext = output.suffix.lower()
    checkpoint_dir = output.parent / f".{output.stem}.npu-sr-resume"
    manifest_path = checkpoint_dir / "manifest.json"
    src_dir = checkpoint_dir / "src"
    out_dir = checkpoint_dir / "out"

    if manifest_path.is_file():
        try:
            state = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SRException(f"Corrupt resume manifest '{manifest_path}': {exc}") from exc
        if state.get("source_sha256") != source_hash or state.get("settings_signature") != sig:
            raise SRException(
                f"Existing checkpoint '{checkpoint_dir}' belongs to a different source or "
                "settings. Remove it or choose a different output path."
            )
    else:
        src_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        # Split video stream losslessly at IDR keyframes; Matroska accepts MJPEG/AVI/MPEG-1/WebM.
        src_ext = source.suffix.lower()
        split_ext = ".mp4" if src_ext in {".mp4", ".m4v", ".mov"} else ".mkv"
        pattern = src_dir / f"seg_%05d{split_ext}"
        mpeg_ps_flags = (
            ["-fflags", "+genpts+igndts"]
            if src_ext in {".dat", ".mpg", ".mpeg", ".vob", ".ts", ".m2ts"}
            else []
        )
        run_tool(
            [
                str(ffmpeg),
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                *mpeg_ps_flags,
                "-i",
                str(source.resolve()),
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-c:v",
                "copy",
                "-f",
                "segment",
                "-segment_time",
                str(segment_seconds),
                "-reset_timestamps",
                "1",
                str(pattern),
            ],
            timeout=600,
        )
        segment_files = sorted(src_dir.glob(f"seg_*{split_ext}"))
        if not segment_files:
            raise SRException("Resumable segmentation produced no video segments.")
        state = {
            "schema_version": 1,
            "source_sha256": source_hash,
            "settings_signature": sig,
            "segments": [
                {
                    "index": idx,
                    "src_path": str(seg_path),
                    "out_path": str(out_dir / f"seg_{idx:05d}{ext}"),
                    "done": False,
                    "frames": 0,
                    "end_to_end_fps": 0.0,
                }
                for idx, seg_path in enumerate(segment_files)
            ],
        }
        _atomic_write_json(manifest_path, state)

    segments = state["segments"]
    total_segments = len(segments)
    reused = 0
    processed_now = 0
    last_report: dict | None = None
    seg_settings = replace(
        settings,
        audio="none",
        subtitles="none",
        keep_metadata=False,
        overwrite=True,
        include_audit_hashes=False,
    )

    for seg in segments:
        seg_out = Path(seg["out_path"])
        if seg.get("done") and seg_out.is_file() and seg_out.stat().st_size > 0:
            reused += 1
            continue
        seg_src = Path(seg["src_path"])
        seg_report = process_video(seg_src, seg_out, seg_settings, progress, initialized)
        seg["done"] = True
        seg["frames"] = seg_report["frames_processed"]
        seg["end_to_end_fps"] = seg_report["end_to_end_fps"]
        seg["backend"] = seg_report["backend"]
        seg["model"] = seg_report["model"]
        seg["codec_evidence"] = seg_report["codec_evidence"]
        seg["execution_evidence"] = seg_report["execution_evidence"]
        _atomic_write_json(manifest_path, state)
        processed_now += 1
        last_report = seg_report
        if on_segment_done is not None:
            on_segment_done(seg["index"] + 1, total_segments, seg_report)

    total_frames = sum(int(s["frames"]) for s in segments)
    if not settings.allow_vfr and info.frames is not None and total_frames != info.frames:
        raise SRException(
            f"Resumable segment frames ({total_frames}) disagree with source ({info.frames})."
        )

    concat_list = checkpoint_dir / "concat.txt"
    concat_lines = [f"file '{_escape_concat_path(Path(s['out_path']))}'" for s in segments]
    concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}-{uuid.uuid4().hex}.partial{ext}")
    try:
        mux_cmd = [
            str(ffmpeg),
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list.resolve()),
        ]
        eff_audio = resolve_audio_mode(settings.audio, ext, info.audio_codec)
        has_audio = eff_audio in {"copy", "all", "aac"} and info.audio
        copy_subs = settings.subtitles == "copy" and info.subtitle_streams > 0
        needs_src = has_audio or copy_subs or settings.keep_metadata
        if needs_src:
            if has_audio:
                mux_cmd += ["-itsoffset", f"{info.format_start - info.video_start:.9f}"]
            mux_cmd += ["-i", str(source.resolve()), "-map", "0:v:0", "-c:v", "copy"]
            if has_audio:
                if eff_audio == "aac":
                    mux_cmd += ["-map", "1:a:0", "-c:a", "aac", "-ar", "44100", "-b:a", "192k"]
                else:
                    mux_cmd += ["-map", "1:a?" if eff_audio == "all" else "1:a:0", "-c:a", "copy"]
            else:
                mux_cmd += ["-an"]
            if copy_subs:
                mux_cmd += ["-map", "1:s?", "-c:s", "copy"]
        else:
            mux_cmd += ["-map", "0:v:0", "-c:v", "copy", "-an"]
        mux_cmd += (
            ["-map_metadata", "1", "-map_chapters", "1"]
            if settings.keep_metadata
            else ["-map_metadata", "-1", "-map_chapters", "-1"]
        )
        if ext == ".mp4":
            mux_cmd += ["-movflags", "+faststart"]
        mux_cmd.append(str(temporary.resolve()))
        run_tool(mux_cmd, timeout=600)

        val_start = perf_counter()
        actual = probe(temporary, ffmpeg, preserve_sar=settings.preserve_sar)
        out_validation = inspect_timeline(temporary, ffmpeg, actual, settings.verify_full)
        val_seconds = perf_counter() - val_start
        expected_size = final_size
        fps_ok = actual.fps == info.fps or (
            settings.allow_vfr
            and abs(float(actual.fps) - float(info.fps)) <= max(0.01, float(info.fps) * 1e-4)
        )
        if (
            out_validation["count"] != total_frames
            or (actual.width, actual.height) != expected_size
            or not fps_ok
        ):
            raise SRException(
                "Assembled resumable video failed frame/resolution/fps validation "
                f"(frames={out_validation['count']} vs {total_frames}, "
                f"fps={actual.fps} vs {info.fps}, "
                f"size={actual.width}x{actual.height} vs {expected_size[0]}x{expected_size[1]})."
            )
        if has_audio and not actual.audio:
            raise SRException("Audio stream did not survive resumable assembly.")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)

    shutil.rmtree(checkpoint_dir, ignore_errors=True)
    total_seconds = perf_counter() - started
    ref = last_report or segments[-1]
    return {
        "schema_version": 5,
        "resumable": True,
        "segment_seconds": segment_seconds,
        "segments_total": total_segments,
        "segments_reused": reused,
        "segments_processed": processed_now,
        "model": ref.get("model", settings.model),
        "backend": ref.get("backend", settings.device),
        "codec": settings.codec,
        "codec_evidence": ref.get("codec_evidence", {}),
        "execution_evidence": ref.get("execution_evidence", {}),
        "input": info.public(),
        "output": replace(actual, frames=out_validation["count"]).public(),
        "frames_processed": total_frames,
        "dropped_frames": 0,
        "verify_full": settings.verify_full,
        "startup_ms": ref.get("startup_ms", 0.0) if isinstance(ref, dict) else 0.0,
        "output_validation_seconds": val_seconds,
        "total_seconds": total_seconds,
        "end_to_end_fps": total_frames / total_seconds if total_seconds > 0 else 0.0,
        "whole_command_fps": total_frames / total_seconds if total_seconds > 0 else 0.0,
        "real_time_factor": total_seconds / (total_frames / float(info.fps)),
    }
