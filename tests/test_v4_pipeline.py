"""Tests for v4.0 in-memory chained stages, --target/--pillarbox, --audio auto/aac, and BT.709."""

from __future__ import annotations

from pathlib import Path

import pytest

from npu_sr.errors import SRException
from npu_sr.ffmpeg import (
    resolve_audio_mode,
    resolve_target_dimensions,
    run_tool,
    tool_path,
)
from npu_sr.model import resolve_model
from npu_sr.resumable import process_video_resumable
from npu_sr.video import PRESETS, VideoSettings, process_video


def test_resolve_target_dimensions_preserves_aspect_ratio_and_even_sizes():
    assert resolve_target_dimensions(None, 1280, 960) == (1280, 960, None)
    assert resolve_target_dimensions("1080p", 1280, 960) == (1440, 1080, None)
    assert resolve_target_dimensions("1080p", 1280, 960, pillarbox=True) == (
        1440,
        1080,
        (1920, 1080),
    )
    assert resolve_target_dimensions("4k", 1280, 720) == (3840, 2160, None)
    assert resolve_target_dimensions("4k", 1280, 720, pillarbox=True) == (3840, 2160, None)
    assert resolve_target_dimensions("720p", 640, 480) == (960, 720, None)
    assert resolve_target_dimensions("1920x1080", 1280, 960, pillarbox=True) == (
        1440,
        1080,
        (1920, 1080),
    )
    with pytest.raises(SRException, match="--pillarbox requires --target"):
        resolve_target_dimensions(None, 1280, 960, pillarbox=True)
    with pytest.raises(SRException, match="Invalid --target"):
        resolve_target_dimensions("banana", 1280, 960)
    with pytest.raises(SRException, match="even"):
        resolve_target_dimensions("1001x1000", 1280, 960)


def test_resolve_audio_mode_auto_transcodes_mp4_incompatible_codecs():
    assert resolve_audio_mode("auto", ".mp4", "pcm_mulaw") == "aac"
    assert resolve_audio_mode("auto", ".mp4", "pcm_s16le") == "aac"
    assert resolve_audio_mode("auto", ".mp4", "aac") == "copy"
    assert resolve_audio_mode("auto", ".mkv", "pcm_mulaw") == "copy"
    assert resolve_audio_mode("aac", ".mkv", "aac") == "aac"
    assert resolve_audio_mode("copy", ".mp4", "pcm_mulaw") == "copy"
    assert resolve_audio_mode("none", ".mp4", "aac") == "none"
    with pytest.raises(SRException, match="Unsupported audio mode"):
        resolve_audio_mode("mp3", ".mp4", "aac")


def test_restore_cinema_preset_uses_chained_stage2():
    assert "restore-cinema" in PRESETS
    cfg = PRESETS["restore-cinema"]
    assert cfg["model"] == "realesrgan-x2plus"
    assert cfg["stage2_model"] == "span-ch52-x2"


def test_avi_mjpeg_mulaw_to_1080p_bt709_aac_mp4_and_resumable(tmp_path: Path):
    """Single-command AVI (MJPEG+mulaw) -> target BT.709 MP4 + AAC + pillarbox + resume."""
    try:
        ff = tool_path()
    except SRException:
        pytest.skip("FFmpeg unavailable")
    model_path = resolve_model("quicksrnet-small-rgb-x2")
    if not model_path.is_file():
        pytest.skip("quicksrnet-small-rgb-x2 not downloaded")

    src = tmp_path / "cam2009.avi"
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30000/1001:duration=0.4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=11025:duration=0.5",
            "-c:v",
            "mjpeg",
            "-c:a",
            "pcm_mulaw",
            str(src),
        ]
    )

    # 1. Chained 2x -> 2x (64x48 -> 256x192) -> target 320x180 pillarboxed + BT.709 + AAC
    out_mp4 = tmp_path / "restored_180p.mp4"
    rep = process_video(
        src,
        out_mp4,
        VideoSettings(
            model="quicksrnet-small-rgb-x2",
            stage2_model="quicksrnet-small-rgb-x2",
            device="cpu",
            decode="software",
            encode="software",
            codec="h264",
            frame_format="rgb24",
            audio="auto",
            target="320x180",
            pillarbox=True,
            color_standard="bt709",
            ffmpeg=ff,
            include_audit_hashes=False,
        ),
    )
    assert out_mp4.is_file()
    assert rep["stage2_model"] == "quicksrnet-small-rgb-x2"
    assert rep["output"]["resolution"] == [320, 180]
    assert rep["output"]["audio_codec"] == "aac"
    assert rep["output"]["color_space"] == "bt709"
    assert rep["output"]["color_range"] == "tv"

    # 2. Resumable mode on AVI source with target + audio=auto
    out_res = tmp_path / "resumable.mp4"
    rep_res = process_video_resumable(
        src,
        out_res,
        VideoSettings(
            model="quicksrnet-small-rgb-x2",
            device="cpu",
            decode="software",
            encode="software",
            codec="h264",
            frame_format="rgb24",
            audio="auto",
            target="240x180",
            color_standard="bt709",
            ffmpeg=ff,
            include_audit_hashes=False,
        ),
        segment_seconds=1,
    )
    assert out_res.is_file()
    assert rep_res["output"]["resolution"] == [240, 180]
    assert rep_res["output"]["audio_codec"] == "aac"


def test_vcd_mpeg1_fps_sar_and_mp2_audio() -> None:
    from fractions import Fraction

    from npu_sr.ffmpeg import _choose_cfr_fps

    # PAL VCD MPEG-1 reports field rate 50/1 as nominal while coded avg is 25/1: must keep 25/1!
    assert _choose_cfr_fps(Fraction(25, 1), Fraction(50, 1)) == Fraction(25, 1)
    # Phone VFR 59.75 avg with 60000/1001 nominal stays 60000/1001.
    assert _choose_cfr_fps(Fraction(1709500, 28609), Fraction(60000, 1001)) == Fraction(60000, 1001)
    # VCD MP2 audio auto-transcodes to AAC in MP4 containers.
    assert resolve_audio_mode("auto", ".mp4", "mp2") == "aac"
    # PAL VCD 352x288 (4x -> 1408x1152) with SAR 178:163 scales to 1442x1080 square pixels.
    assert resolve_target_dimensions("1080p", 1408, 1152, sar="178:163") == (1442, 1080, None)
