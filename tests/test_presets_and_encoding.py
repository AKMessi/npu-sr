"""Unit tests for quality-ceiling presets, auto bitrate scaling, and software encode presets."""

from fractions import Fraction

import pytest

from npu_sr.cli import VIDEO_PRESETS, parser
from npu_sr.errors import SRException
from npu_sr.ffmpeg import codec_args, resolve_bitrate
from npu_sr.model import MODELS
from npu_sr.video import PRESETS, settings_for_preset


def test_cli_presets_match_video_presets_and_all_models_exist():
    assert set(VIDEO_PRESETS) == set(PRESETS)
    assert len(VIDEO_PRESETS) == len(PRESETS) == 26
    for name, cfg in PRESETS.items():
        model = cfg["model"]
        assert model in MODELS, f"Preset {name} references unknown model {model}"
        settings = settings_for_preset(name, {})
        assert settings.model == model
        assert settings.preset == name
        if MODELS[model].color_space == "rgb":
            assert settings.frame_format == "rgb24"


def test_ceiling_presets_configure_expected_models_ensemble_and_auto_bitrate():
    ceiling = settings_for_preset("ceiling", {})
    assert ceiling.model == "realplksr-ln-x2"
    assert ceiling.ensemble == 2
    assert ceiling.bitrate == "auto"
    assert ceiling.codec == "av1"

    ceiling_4x = settings_for_preset("4x-ceiling", {})
    assert ceiling_4x.model == "realplksr-ln-x4"
    assert ceiling_4x.ensemble == 4
    assert ceiling_4x.bitrate == "auto"

    # Explicit overrides win over ceiling preset defaults.
    overridden = settings_for_preset(
        "ceiling", {"bitrate": "16M", "ensemble": 4, "encode_preset": "slow"}
    )
    assert overridden.bitrate == "16M"
    assert overridden.ensemble == 4
    assert overridden.encode_preset == "slow"

    # Existing presets retain default 8M bitrate for backward compatibility.
    for legacy in ("quality", "balanced", "realtime", "turbo", "rgb-quality", "4x"):
        assert settings_for_preset(legacy, {}).bitrate == "8M"


def test_resolve_bitrate_scales_with_resolution_fps_and_codec():
    # Explicit rates pass through unchanged.
    assert resolve_bitrate("8M", 1920, 1080, 30, "av1") == "8M"
    assert resolve_bitrate("2500k", 1280, 720, 30, "h264") == "2500k"

    # Auto bitrate scales smoothly from 720p -> 1080p -> 1440p -> 4K and 30 -> 60 FPS.
    assert resolve_bitrate("auto", 1280, 720, 30, "av1") == "4M"
    assert resolve_bitrate("auto", 1920, 1080, 30, "av1") == "10M"
    assert resolve_bitrate("auto", 1920, 1080, Fraction(60000, 1001), "av1") == "17M"
    assert resolve_bitrate("auto", 2560, 1440, 30, "av1") == "18M"
    assert resolve_bitrate("auto", 3840, 2160, 30, "av1") == "40M"
    assert resolve_bitrate("auto", 3840, 2160, 60, "av1") == "67M"
    assert resolve_bitrate("auto", 3840, 2160, 30, "hevc") == "50M"
    assert resolve_bitrate("auto", 3840, 2160, 30, "h264") == "70M"

    with pytest.raises(SRException, match="Bitrate"):
        resolve_bitrate("invalid", 1920, 1080, 30, "av1")
    with pytest.raises(SRException, match="codec"):
        resolve_bitrate("auto", 1920, 1080, 30, "vp9")


def test_software_encode_presets_for_all_codecs():
    assert "-preset" in codec_args("hevc", False, "8M", 18, encode_preset="fast")
    assert "veryfast" in codec_args("hevc", False, "8M", 18, encode_preset="fast")
    assert "medium" in codec_args("hevc", False, "8M", 18, encode_preset="medium")
    assert "slow" in codec_args("hevc", False, "8M", 18, encode_preset="slow")

    svt_fast = codec_args("av1", False, "8M", 20, "libsvtav1", encode_preset="fast")
    svt_med = codec_args("av1", False, "8M", 20, "libsvtav1", encode_preset="medium")
    svt_slow = codec_args("av1", False, "8M", 20, "libsvtav1", encode_preset="slow")
    assert svt_fast[svt_fast.index("-preset") + 1] == "10"
    assert svt_med[svt_med.index("-preset") + 1] == "6"
    assert svt_slow[svt_slow.index("-preset") + 1] == "4"

    aom_slow = codec_args("av1", False, "8M", 20, "libaom-av1", encode_preset="slow")
    assert aom_slow[aom_slow.index("-cpu-used") + 1] == "4"

    with pytest.raises(SRException, match="Encode preset"):
        codec_args("hevc", False, "8M", 20, encode_preset="placebo")


def test_cli_parses_ceiling_presets_auto_bitrate_and_encode_preset():
    p = parser()
    args = p.parse_args(
        [
            "video",
            "in.mp4",
            "-o",
            "out.mp4",
            "--preset",
            "4x-ceiling",
            "--bitrate",
            "auto",
            "--encode-preset",
            "slow",
        ]
    )
    assert args.preset == "4x-ceiling"
    assert args.bitrate == "auto"
    assert args.encode_preset == "slow"

    # Without --bitrate, parser leaves it None so presets can apply 'auto'.
    default_args = p.parse_args(["video", "in.mp4", "-o", "out.mp4", "--preset", "ultra"])
    assert default_args.bitrate is None
