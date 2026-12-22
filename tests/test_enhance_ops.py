"""Unit and live-NPU tests for geometric self-ensemble (TTA) and temporal stabilization."""

import numpy as np
import pytest
from PIL import Image

from npu_sr.cli import parser
from npu_sr.enhance_ops import (
    NHWCEnsembleRunner,
    TemporalStabilizer,
    flip_nchw,
    flip_nhwc,
    run_nchw_ensemble,
    validate_ensemble,
    validate_temporal_stabilize,
)
from npu_sr.errors import SRException
from npu_sr.fast_graph import TilePlan
from npu_sr.image import _run_nhwc_u8_tiles, create_image_runtime, enhance_image
from npu_sr.model import model_path, model_spec
from npu_sr.video import VideoSettings, process_video


def test_validation_and_flip_involution():
    for valid in (1, 2, 4):
        assert validate_ensemble(valid) == valid
    for bad in (0, 3, 5, 8, -1):
        with pytest.raises(SRException, match="1, 2, or 4"):
            validate_ensemble(bad)

    assert validate_temporal_stabilize(0.0) == 0.0
    assert validate_temporal_stabilize(0.25) == 0.25
    assert validate_temporal_stabilize(0.5) == 0.5
    for bad in (-0.01, 0.51, float("nan"), float("inf")):
        with pytest.raises(SRException, match="0.0 and 0.5"):
            validate_temporal_stabilize(bad)

    rng = np.random.default_rng(7)
    nhwc = rng.integers(0, 256, (1, 10, 14, 3), dtype=np.uint8)
    nchw = rng.random((1, 3, 10, 14), dtype=np.float32)
    for mode in range(4):
        np.testing.assert_array_equal(flip_nhwc(flip_nhwc(nhwc, mode), mode), nhwc)
        np.testing.assert_array_equal(flip_nchw(flip_nchw(nchw, mode), mode), nchw)


class _DummyNHWCRuntime:
    """Deterministic scale-2x NHWC runtime with optional directional asymmetry."""

    def __init__(
        self,
        in_shape: list[int],
        *,
        out_dtype: str = "uint8",
        graph_bits: int = 8,
        limited_range: bool = False,
        asym_bias: int = 0,
    ):
        self.input_shape = in_shape
        self.output_shape = [in_shape[0], in_shape[1] * 2, in_shape[2] * 2, in_shape[3]]
        self.io_dtype = "uint8"
        self.out_dtype = out_dtype
        self.out_np_dtype = np.uint16 if out_dtype == "uint16" else np.uint8
        self.layout = "nhwc"
        self.spec = model_spec("quicksrnet-small-rgb-x2")
        self.graph_bits = graph_bits
        self.limited_range = limited_range
        self.asym_bias = asym_bias
        self.calls = 0

    def run_into(self, src: np.ndarray, dst: np.ndarray) -> None:
        self.calls += 1
        up = src.repeat(2, axis=1).repeat(2, axis=2).astype(np.int32)
        if self.asym_bias:
            # Asymmetric bias (+bias left, -bias right) cancels under H-flip!
            mid = up.shape[2] // 2
            up[:, :, :mid, :] += self.asym_bias
            up[:, :, mid:, :] -= self.asym_bias
        up = np.clip(up, 0, 255)
        if self.out_dtype == "uint8":
            dst[:] = up.astype(np.uint8)
        elif self.graph_bits == 16:
            dst[:] = (up * 257).astype(np.uint16)
        elif self.limited_range:
            dst[:] = (up * 4).astype(np.uint16)
        else:
            dst[:] = np.rint(up * (1023.0 / 255.0)).astype(np.uint16)


def test_nhwc_ensemble_cancels_asymmetry_and_exact_16bit_rounding():
    rng = np.random.default_rng(123)
    src = rng.integers(20, 235, (1, 16, 20, 3), dtype=np.uint8)
    expected = src.repeat(2, axis=1).repeat(2, axis=2)

    # 16-bit internal NPU accumulation -> exact 8-bit output, cancelling ±6 directional bias!
    rt16 = _DummyNHWCRuntime(list(src.shape), out_dtype="uint16", graph_bits=16, asym_bias=6)
    runner = NHWCEnsembleRunner(
        rt16, ensemble=4, target_dtype=np.uint8, graph_out_bits=16, limited_range=False
    )
    out = np.empty((1, 32, 40, 3), dtype=np.uint8)
    runner.run(src, out)
    assert rt16.calls == 4
    np.testing.assert_array_equal(out, expected)

    # 10-bit limited-range Y accumulation -> exact 8-bit output
    y_src = rng.integers(20, 230, (1, 16, 20, 1), dtype=np.uint8)
    rt10 = _DummyNHWCRuntime(
        list(y_src.shape), out_dtype="uint16", graph_bits=10, limited_range=True, asym_bias=4
    )
    runner10 = NHWCEnsembleRunner(
        rt10, ensemble=2, target_dtype=np.uint8, graph_out_bits=10, limited_range=True
    )
    y_out = np.empty((1, 32, 40, 1), dtype=np.uint8)
    runner10.run(y_src, y_out)
    assert rt10.calls == 2
    np.testing.assert_array_equal(y_out, y_src.repeat(2, axis=1).repeat(2, axis=2))

    # 10-bit uint16 -> uint16 target
    rt16_out = _DummyNHWCRuntime(list(src.shape), out_dtype="uint16", graph_bits=16, asym_bias=5)
    runner_u16 = NHWCEnsembleRunner(
        rt16_out, ensemble=2, target_dtype=np.uint16, graph_out_bits=16, limited_range=False
    )
    out_u16 = np.empty((1, 32, 40, 3), dtype=np.uint16)
    runner_u16.run(src, out_u16)
    np.testing.assert_array_equal(out_u16, expected.astype(np.uint16) * 257)


def test_padded_full_frame_ensemble_has_exact_spatial_alignment():
    """Verify full-frame padding (e.g. 13x15 -> 16x16) stays pixel-aligned under 4x flips."""
    rng = np.random.default_rng(9)
    src = rng.integers(0, 256, (13, 15, 3), dtype=np.uint8)
    plan = TilePlan(
        full_frame=True,
        tile_height=16,
        tile_width=16,
        core_height=13,
        core_width=15,
        halo=0,
        tile_count=1,
    )
    rt = _DummyNHWCRuntime([1, 16, 16, 3], out_dtype="uint16", graph_bits=16, asym_bias=0)
    timings: dict[str, float] = {}
    out = _run_nhwc_u8_tiles(src, rt, plan, timings, ensemble=4)
    assert rt.calls == 4
    expected = src.repeat(2, axis=0).repeat(2, axis=1)
    np.testing.assert_array_equal(out, expected)


def test_nchw_ensemble_cancels_asymmetric_bias():
    class _DummyNCHW:
        def __init__(self):
            self.calls = 0

        def run(self, x: np.ndarray) -> np.ndarray:
            self.calls += 1
            up = x.repeat(2, axis=2).repeat(2, axis=3).copy()
            mid = up.shape[3] // 2
            up[:, :, :, :mid] += 0.05
            up[:, :, :, mid:] -= 0.05
            return up

    x = np.random.default_rng(5).uniform(0.2, 0.8, (1, 3, 8, 12)).astype(np.float32)
    rt = _DummyNCHW()
    out = run_nchw_ensemble(rt, x, ensemble=4)
    assert rt.calls == 4
    np.testing.assert_allclose(out, x.repeat(2, axis=2).repeat(2, axis=3), atol=1e-6)


def test_temporal_stabilizer_damps_shimmer_zero_ghosting_and_scene_cuts():
    stab = TemporalStabilizer(16, 20, scale=2, channels=3, strength=0.4, out_bit_depth=8)
    lr0 = np.full((16, 20, 3), 120, dtype=np.uint8)
    hr0 = np.full((32, 40, 3), 120, dtype=np.uint8)
    stab.apply(lr0, hr0)
    assert stab.frames_processed == 1
    assert stab.scene_cuts_reset == 0

    # Frame 1: static LR, HR flickers +6 on static background, PLUS a fast moving patch in center!
    lr1 = lr0.copy()
    lr1[6:10, 8:12, :] = 200  # Motion delta = 80 >> tau=10
    hr1 = np.full((32, 40, 3), 126, dtype=np.uint8)
    hr1[12:20, 16:24, :] = 200
    stab.apply(lr1, hr1)

    # Static corner (far from moving patch) should be damped toward 120: 126 + 0.4*(120-126) ≈ 124
    assert hr1[0, 0, 0] <= 124
    # Moving patch and its 1px LR-dilated border (2px HR) must have ZERO ghosting!
    np.testing.assert_array_equal(hr1[12:20, 16:24, :], 200)
    np.testing.assert_array_equal(hr1[10:12, 16:24, :], 126)

    # Frame 2: hard scene cut (entire frame jumps by 60 > 12.0) -> immediate reset, untouched!
    lr2 = np.full((16, 20, 3), 60, dtype=np.uint8)
    hr2 = np.full((32, 40, 3), 60, dtype=np.uint8)
    stab.apply(lr2, hr2)
    assert stab.scene_cuts_reset == 1
    np.testing.assert_array_equal(hr2, 60)

    ev = stab.evidence()
    assert ev["frames_processed"] == 3
    assert ev["scene_cuts_reset"] == 1


def test_temporal_stabilizer_10bit_and_16bit_ranges():
    # 10-bit limited-range Y [64..940]
    stab10 = TemporalStabilizer(
        8, 8, scale=2, channels=1, strength=0.35, out_bit_depth=10, limited_range=True
    )
    lr = np.full((8, 8), 100, dtype=np.uint8)
    hr0 = np.full((16, 16), 400, dtype=np.uint16)
    hr1 = np.full((16, 16), 412, dtype=np.uint16)
    stab10.apply(lr, hr0)
    stab10.apply(lr, hr1)
    assert 400 < int(hr1[0, 0]) < 412

    # 16-bit full-range RGB [0..65535]
    stab16 = TemporalStabilizer(
        8, 8, scale=2, channels=3, strength=0.35, out_bit_depth=16, limited_range=False
    )
    lr_rgb = np.full((8, 8, 3), 128, dtype=np.uint8)
    hr_rgb0 = np.full((16, 16, 3), 32000, dtype=np.uint16)
    hr_rgb1 = np.full((16, 16, 3), 33000, dtype=np.uint16)
    stab16.apply(lr_rgb, hr_rgb0)
    stab16.apply(lr_rgb, hr_rgb1)
    assert 32000 < int(hr_rgb1[0, 0, 0]) < 33000


def test_cli_ensemble_and_temporal_stabilize_flags():
    p = parser()
    up = p.parse_args(["upscale", "in.png", "--ensemble", "4"])
    assert up.ensemble == 4

    vid = p.parse_args(
        ["video", "in.mp4", "-o", "out.mp4", "--ensemble", "2", "--temporal-stabilize", "0.25"]
    )
    assert vid.ensemble == 2
    assert vid.temporal_stabilize == pytest.approx(0.25)

    bat = p.parse_args(
        ["batch", "in_dir", "-o", "out_dir", "--ensemble", "4", "--temporal-stabilize", "0.2"]
    )
    assert bat.ensemble == 4
    assert bat.temporal_stabilize == pytest.approx(0.2)


@pytest.mark.npu
def test_npu_image_self_ensemble_uses_u16_accumulation_and_strict_qnn(tmp_path):
    mp = model_path(identifier="quicksrnet-large-rgb-x2")
    rng = np.random.default_rng(42)
    img = Image.fromarray(rng.integers(32, 224, (128, 160, 3), dtype=np.uint8))
    rt, plan = create_image_runtime(mp, "npu", img.size, cache_dir=tmp_path, ensemble=4)
    assert plan is not None and plan.full_frame
    assert rt.backend == "npu"
    assert rt.out_dtype == "uint16"
    assert rt.evidence["executed_kernel_counts"] == {"QNNExecutionProvider": 1}

    before_calls = rt.run_calls
    out, tiles = enhance_image(img, rt, fast_plan=plan, ensemble=4)
    assert out.size == (320, 256)
    assert tiles == 1
    assert rt.run_calls - before_calls == 4


@pytest.mark.video_hw
def test_npu_video_ensemble_and_temporal_stabilize_end_to_end(tmp_path):
    from npu_sr.ffmpeg import run_tool, tool_path

    ffmpeg = tool_path()
    src = tmp_path / "src.mp4"
    out = tmp_path / "out.mp4"
    run_tool(
        [
            str(ffmpeg),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30:duration=0.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )
    settings = VideoSettings(
        model="quicksrnet-large-rgb-x2",
        device="npu",
        frame_format="rgb24",
        codec="av1",
        npu_performance="burst",
        pipeline_depth=2,
        cache_dir=tmp_path / "ctx",
        ensemble=2,
        temporal_stabilize=0.25,
    )
    report = process_video(src, out, settings)
    assert out.is_file()
    assert report["backend"] == "npu"
    assert report["execution_evidence"]["executed_kernel_counts"] == {"QNNExecutionProvider": 1}
    assert report["ensemble"] == 2
    assert report["temporal_stabilize"] == pytest.approx(0.25)
    assert (
        report["neural_tile_runs"]
        == report["frames_processed"] * report["tile_count_per_frame"] * 2
    )
    assert report["temporal_stabilization"]["frames_processed"] == report["frames_processed"]
