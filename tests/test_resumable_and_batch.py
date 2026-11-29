"""Milestone 5 tests: crash-safe resumable video kill/resume and warm-session batch processing."""

from pathlib import Path

import pytest
from PIL import Image

from npu_sr.batch import process_batch
from npu_sr.cli import main
from npu_sr.errors import SRException
from npu_sr.ffmpeg import probe, run_tool, tool_path
from npu_sr.model import model_path
from npu_sr.resumable import process_video_resumable
from npu_sr.video import VideoSettings


def _make_segmented_video(ff: Path, dst: Path) -> None:
    """Create a 3-second 24 FPS video with keyframes every 24 frames (3 exact segments) + audio."""
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=24:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3",
            "-c:v",
            "libx264",
            "-g",
            "24",
            "-keyint_min",
            "24",
            "-sc_threshold",
            "0",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(dst),
        ]
    )


def test_resumable_video_kill_and_resume_preserves_frames_and_audio(tmp_path: Path):
    try:
        ff = tool_path()
    except SRException:
        pytest.skip("FFmpeg unavailable")
    if not model_path(identifier="espcn-x2-256").is_file():
        pytest.skip("Acquire espcn-x2-256 for resumable video test")

    src = tmp_path / "long.mp4"
    out = tmp_path / "enhanced.mp4"
    _make_segmented_video(ff, src)
    settings = VideoSettings(
        model="espcn-x2-256",
        device="cpu",
        decode="software",
        encode="software",
        codec="h264",
        audio="copy",
        ffmpeg=ff,
    )

    # Simulate an abrupt kill right after segment 1 completes.
    def crash_after_first(done_idx: int, total: int, _report: dict) -> None:
        assert total >= 2
        if done_idx == 1:
            raise KeyboardInterrupt("simulated power loss")

    with pytest.raises(KeyboardInterrupt, match="simulated power loss"):
        process_video_resumable(
            src, out, settings, segment_seconds=1, on_segment_done=crash_after_first
        )

    ckpt_dir = tmp_path / ".enhanced.npu-sr-resume"
    assert not out.exists()
    assert (ckpt_dir / "manifest.json").is_file()

    # Mismatched settings must refuse to mix segments!
    with pytest.raises(SRException, match="different source or settings"):
        process_video_resumable(
            src,
            out,
            VideoSettings(
                model="espcn-x2-256",
                device="cpu",
                decode="software",
                encode="software",
                codec="hevc",
                ffmpeg=ff,
            ),
            segment_seconds=1,
        )

    # Resume with original settings: must reuse segment 1 and complete seamlessly.
    report = process_video_resumable(src, out, settings, segment_seconds=1)
    assert report["resumable"] is True
    assert report["segments_total"] == 3
    assert report["segments_reused"] == 1
    assert report["segments_processed"] == 2
    assert report["frames_processed"] == 72
    assert out.is_file()
    assert not ckpt_dir.exists()

    actual = probe(out, ff, count_frames=True)
    assert (actual.width, actual.height) == (128, 96)
    assert actual.frames == 72
    assert actual.audio and actual.audio_codec == "aac"


def test_batch_warm_session_reuse_recursion_fault_isolation_and_skip(tiny_model, tmp_path: Path):
    src_dir = tmp_path / "photos"
    sub = src_dir / "album"
    sub.mkdir(parents=True)
    for i in range(4):
        Image.new("RGB", (32, 24), (i * 50, 100, 150)).save(src_dir / f"a_{i}.png")
    for i in range(2):
        Image.new("RGB", (40, 30), (200, i * 60, 80)).save(sub / f"b_{i}.jpg")
    # One corrupt image to prove fault isolation.
    (src_dir / "corrupt.png").write_bytes(b"not a valid png")

    out_dir = tmp_path / "upscaled"
    report = process_batch(
        [src_dir],
        out_dir,
        media_type="image",
        recursive=True,
        image_model=str(tiny_model),
        device="cpu",
        suffix="_2x",
        image_ext=".png",
    )
    assert report["total"] == 7
    assert report["succeeded"] == 6
    assert report["failed"] == 1
    assert report["warm_sessions_created"] == 2
    assert report["warm_sessions_reused"] == 4
    assert Image.open(out_dir / "a_0_2x.png").size == (64, 48)
    assert Image.open(out_dir / "album" / "b_1_2x.png").size == (80, 60)

    # Re-run with --skip-existing via CLI (remove corrupt file first so exit code is 0).
    (src_dir / "corrupt.png").unlink()
    rc = main(
        [
            "batch",
            str(src_dir),
            "-o",
            str(out_dir),
            "--type",
            "image",
            "--recursive",
            "--skip-existing",
            "--suffix",
            "_2x",
            "--image-ext",
            ".png",
            "--model",
            str(tiny_model),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
