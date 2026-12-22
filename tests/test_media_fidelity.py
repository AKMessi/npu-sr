"""M4 integration tests: color fidelity, 10-bit, multi-audio/subs/chapters, rotation/SAR/HDR."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from npu_sr.errors import SRException
from npu_sr.ffmpeg import PipeProcess, decode_args, probe, read_frame, run_tool, tool_path
from npu_sr.model import model_path
from npu_sr.video import VideoSettings, process_video


def _require_ffmpeg_and_model():
    try:
        ff = tool_path()
    except SRException:
        pytest.skip("FFmpeg unavailable")
    if not model_path(identifier="espcn-x2-256").is_file():
        pytest.skip("Acquire espcn-x2-256 for media fidelity tests")
    return ff


def _base_cpu(ff: Path, **overrides) -> VideoSettings:
    return replace(
        VideoSettings(device="cpu", decode="software", encode="software", ffmpeg=ff),
        **overrides,
    )


def test_bt709_and_full_range_color_preservation_and_zero_luma_shift(tmp_path: Path):
    ff = _require_ffmpeg_and_model()
    for crange, cspace in [("tv", "bt709"), ("pc", "bt709")]:
        src = tmp_path / f"color_{crange}.mp4"
        out = tmp_path / f"color_{crange}_out.mp4"
        run_tool(
            [
                str(ff),
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x48:rate=24:duration=0.25",
                "-vf",
                f"scale=in_color_matrix=bt709:out_color_matrix={cspace}:out_range={crange},"
                f"setparams=color_primaries=bt709:color_trc=bt709:colorspace={cspace}:range={crange}",
                "-c:v",
                "libx264",
                "-crf",
                "12",
                "-pix_fmt",
                "yuv420p",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                cspace,
                "-color_range",
                crange,
                "-movflags",
                "+write_colr",
                str(src),
            ]
        )
        rep = process_video(src, out, _base_cpu(ff, frame_format="nv12"))
        actual = probe(out, ff)
        assert actual.color_range == crange
        assert actual.color_space == cspace
        assert actual.color_primaries == "bt709"
        assert actual.color_transfer == "bt709"
        assert rep["frames_processed"] == 6

        # Verify no gross luminance crush/shift between source and enhanced output.
        def _mean_y(p: Path, w: int, h: int) -> float:
            dec = PipeProcess(ff, decode_args(p, False, frames=1, pixel_format="nv12"))
            try:
                raw = read_frame(dec.process.stdout, w * h * 3 // 2)
                dec.finish()
            finally:
                dec.close()
            assert raw is not None
            return float(np.frombuffer(raw, np.uint8, w * h).mean())

        assert abs(_mean_y(out, 128, 96) - _mean_y(src, 64, 48)) < 3.0

        # RGB24 path must also preserve BT.709 color tags with zero matrix/range shift.
        rgb_out = tmp_path / f"color_{crange}_rgb_out.mp4"
        rgb_rep = process_video(src, rgb_out, _base_cpu(ff, frame_format="rgb24"))
        rgb_actual = probe(rgb_out, ff)
        assert rgb_actual.color_range == crange
        assert rgb_actual.color_space == cspace
        assert rgb_actual.color_primaries == "bt709"
        assert rgb_actual.color_transfer == "bt709"
        assert rgb_rep["frames_processed"] == 6
        assert abs(_mean_y(rgb_out, 128, 96) - _mean_y(src, 64, 48)) < 2.0


def test_ten_bit_hevc_output_and_strict_hardware_rejection(tmp_path: Path):
    ff = _require_ffmpeg_and_model()
    src = tmp_path / "src10.mp4"
    out = tmp_path / "out10.mp4"
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=24:duration=0.25",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )
    with pytest.raises(SRException, match="10-bit output requires --codec hevc or av1"):
        process_video(src, out, _base_cpu(ff, codec="h264", bit_depth=10))
    with pytest.raises(SRException, match="10-bit output requires --encode software"):
        process_video(src, out, _base_cpu(ff, codec="hevc", encode="hardware", bit_depth=10))
    rep = process_video(src, out, _base_cpu(ff, codec="hevc", bit_depth=10))
    assert rep["bit_depth"] == 10
    assert rep["output"]["pix_fmt"] == "yuv420p10le"


def test_multi_audio_subtitles_chapters_and_metadata_preservation(tmp_path: Path):
    ff = _require_ffmpeg_and_model()
    ffprobe = ff.with_name("ffprobe.exe" if ff.suffix == ".exe" else "ffprobe")
    meta_file = tmp_path / "meta.txt"
    meta_file.write_text(
        ";FFMETADATA1\ntitle=NPU-SR Test Film\n\n[CHAPTER]\nTIMEBASE=1/1000\n"
        "START=0\nEND=500\ntitle=Opening\n",
        encoding="utf-8",
    )
    srt_file = tmp_path / "subs.srt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:00,400\nHello NPU-SR\n", encoding="utf-8")
    src = tmp_path / "rich.mkv"
    out = tmp_path / "rich_out.mkv"
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=24:duration=0.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=0.5",
            "-i",
            str(srt_file),
            "-i",
            str(meta_file),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:a:0",
            "-map",
            "3:s:0",
            "-map_metadata",
            "4",
            "-map_chapters",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-c:s",
            "srt",
            str(src),
        ]
    )
    rep = process_video(
        src,
        out,
        _base_cpu(ff, audio="all", subtitles="copy", keep_metadata=True),
    )
    assert rep["output"]["audio_streams"] == 2
    assert rep["output"]["subtitle_streams"] == 1
    assert rep["output"]["has_chapters"] is True
    raw_probe = json.loads(
        run_tool(
            [str(ffprobe), "-v", "error", "-show_format", "-show_chapters", "-of", "json", str(out)]
        ).stdout
    )
    assert raw_probe["format"]["tags"].get("title") == "NPU-SR Test Film"
    assert len(raw_probe["chapters"]) == 1


def test_auto_rotate_preserve_sar_and_hdr_to_sdr_opt_in_paths(tmp_path: Path):
    ff = _require_ffmpeg_and_model()

    # 1. Rotated video (90 deg display matrix)
    rot_base = tmp_path / "rot_base.mp4"
    rot_src = tmp_path / "rotated.mp4"
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=24:duration=0.25",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(rot_base),
        ]
    )
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-display_rotation",
            "90",
            "-i",
            str(rot_base),
            "-c",
            "copy",
            str(rot_src),
        ]
    )
    with pytest.raises(SRException, match="Rotated video.*--auto-rotate"):
        process_video(rot_src, tmp_path / "rot_fail.mp4", _base_cpu(ff))
    rot_rep = process_video(rot_src, tmp_path / "rot_ok.mp4", _base_cpu(ff, auto_rotate=True))
    # 64x48 rotated 90 deg becomes 48x64 -> upscaled 2x = 96x128 upright!
    assert rot_rep["output"]["resolution"] == [96, 128]
    assert rot_rep["output"]["rotation"] == 0

    # 2. Anamorphic SAR video (4:3)
    sar_src = tmp_path / "anamorphic.mp4"
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=24:duration=0.25",
            "-vf",
            "setsar=4/3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sar_src),
        ]
    )
    with pytest.raises(SRException, match="Anamorphic.*--preserve-sar"):
        process_video(sar_src, tmp_path / "sar_fail.mp4", _base_cpu(ff))
    sar_rep = process_video(sar_src, tmp_path / "sar_ok.mp4", _base_cpu(ff, preserve_sar=True))
    assert sar_rep["output"]["sample_aspect_ratio"] == "4:3"

    # 3. HDR10 PQ video -> SDR BT.709 tone-mapping
    hdr_src = tmp_path / "hdr10.mp4"
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=24:duration=0.25",
            "-vf",
            "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv",
            "-c:v",
            "libx265",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p10le",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
            "-color_range",
            "tv",
            "-movflags",
            "+write_colr",
            str(hdr_src),
        ]
    )
    with pytest.raises(SRException, match="HDR video.*--hdr-to-sdr"):
        process_video(hdr_src, tmp_path / "hdr_fail.mp4", _base_cpu(ff))
    hdr_rep = process_video(
        hdr_src, tmp_path / "hdr_ok.mp4", _base_cpu(ff, frame_format="nv12", hdr_to_sdr=True)
    )
    assert hdr_rep["input"]["is_hdr"] is True
    assert hdr_rep["output"]["color_primaries"] == "bt709"
    assert hdr_rep["output"]["color_transfer"] == "bt709"
    assert hdr_rep["output"]["color_space"] == "bt709"


@pytest.mark.video_hw
def test_hardware_av1_preserves_full_bt709_color_tags(tmp_path: Path):
    from npu_sr.video import settings_for_preset

    ff = tool_path()
    src = tmp_path / "bt709_hw.mp4"
    out = tmp_path / "bt709_hw_out.mp4"
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=30:duration=0.2",
            "-vf",
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+write_colr",
            str(src),
        ]
    )
    rep = process_video(src, out, settings_for_preset("realtime", {"ffmpeg": ff}))
    assert rep["output"]["color_primaries"] == "bt709"
    assert rep["output"]["color_transfer"] == "bt709"
    assert rep["output"]["color_space"] == "bt709"
    assert rep["output"]["color_range"] == "tv"
    assert rep["execution_evidence"]["executed_kernel_counts"] == {"QNNExecutionProvider": 1}


def test_allow_vfr_normalizes_irregular_mov_to_clean_cfr(tmp_path: Path):
    ff = _require_ffmpeg_and_model()
    src = tmp_path / "vfr_iphone_like.mov"
    out = tmp_path / "vfr_out.mp4"
    # Create a real VFR .mov with slight variable PTS jitter (simulating phone camera VFR).
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=0.4",
            "-vf",
            "setpts='PTS+if(eq(mod(N,3),1),0.004/TB,0)'",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )
    rep = process_video(src, out, _base_cpu(ff, allow_vfr=True))
    assert out.is_file()
    assert rep["frames_processed"] >= 10
    assert rep["output"]["resolution"] == [128, 96]
    assert rep["output"]["is_vfr"] is False


@pytest.mark.video_hw
def test_hardware_4k60_hevc_probe_succeeds_without_software_fallback():
    from fractions import Fraction

    from npu_sr.ffmpeg import VideoInfo, hardware_encode_probe

    ff = tool_path()
    info = VideoInfo(1920, 1080, Fraction(60000, 1001), 1.0, 60, False, "hevc")
    ev = hardware_encode_probe(ff, info, 2, "hevc", "30M", ".mp4")
    assert "HEVC" in ev["transform"]
    assert ev["encoded_probe"]["resolution"] == [3840, 2160]
    assert ev["encoded_probe"]["frame_rate"] == "60000/1001"


@pytest.mark.video_hw
@pytest.mark.parametrize(
    "model,frame_format",
    [("quicksrnet-small-y-x2", "nv12"), ("quicksrnet-medium-rgb-x2", "rgb24")],
)
def test_npu_true_ten_bit_u16_output_end_to_end(tmp_path: Path, model: str, frame_format: str):
    ff = tool_path()
    src = tmp_path / "src10_npu.mp4"
    out = tmp_path / f"out10_{frame_format}.mp4"
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=30:duration=0.2",
            "-vf",
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+write_colr",
            str(src),
        ]
    )
    rep = process_video(
        src,
        out,
        VideoSettings(
            model=model,
            device="npu",
            decode="hardware",
            encode="software",
            codec="hevc",
            bit_depth=10,
            frame_format=frame_format,
            npu_performance="burst",
            pipeline_depth=2,
            ffmpeg=ff,
            include_audit_hashes=False,
        ),
    )
    assert rep["runtime_out_dtype"] == "uint16"
    assert rep["output"]["pix_fmt"] == "yuv420p10le"
    assert rep["output"]["color_space"] == "bt709"
    assert rep["execution_evidence"]["executed_kernel_counts"] == {"QNNExecutionProvider": 1}


def test_mkv_output_with_longer_copied_audio_passes_duration_validation(tmp_path: Path):
    """Matroska container duration reflects the longest stream (audio); video stream duration
    must come from the video stream's DURATION tag so longer camera audio does not reject a
    valid MKV output."""
    ff = _require_ffmpeg_and_model()
    src = tmp_path / "longer_audio.avi"
    out = tmp_path / "restored.mkv"
    run_tool(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30000/1001:duration=0.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=11025:duration=1.0",
            "-c:v",
            "mjpeg",
            "-c:a",
            "pcm_mulaw",
            str(src),
        ]
    )
    rep = process_video(src, out, _base_cpu(ff, codec="hevc", bit_depth=10, audio="copy"))
    assert out.is_file()
    assert rep["output"]["audio"] is True
    assert rep["output"]["audio_codec"] == "pcm_mulaw"
    assert abs(rep["output"]["duration_seconds"] - rep["frames_processed"] / (30000 / 1001)) < 0.05
