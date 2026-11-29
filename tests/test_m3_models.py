"""Unit tests for M3: RGB 2x/4x QuickSRNet, AIMET QAT INT8, Real-ESRGAN v3, fast image/RGB."""

import io
import json
import pickle
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import onnx
import pytest
from PIL import Image

from npu_sr.fast_graph import build_nhwc_onnx, can_specialize_nhwc, plan_nhwc_geometry
from npu_sr.ffmpeg import VideoInfo
from npu_sr.image import enhance_image
from npu_sr.model import MODELS, ModelSpec, sha256
from npu_sr.planar import FastRGBVideoEnhancer
from npu_sr.quicksr import (
    crd_to_dcr,
    expected_shapes,
    export_quicksr_rgb,
    export_quicksr_rgb_qat_int8,
    read_quicksr_encodings,
)
from npu_sr.realesrgan import blend_srvgg_weights, expected_srvgg_shapes, export_srvgg, read_srvgg
from npu_sr.runtime import Runtime
from npu_sr.utils import load_ort


def _dummy_quicksr_weights(size: str, scale: int, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        k: rng.uniform(-0.2, 0.2, shape).astype(np.float32)
        for k, shape in expected_shapes(size, scale).items()
    }


def _dummy_srvgg_weights(num_conv: int, scale: int = 4, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        k: rng.uniform(-0.05, 0.05, shape).astype(np.float32)
        for k, shape in expected_srvgg_shapes(num_conv, scale).items()
    }


def test_crd_to_dcr_matches_pixelshuffle_for_2x_and_4x():
    rng = np.random.default_rng(3)
    for scale in (2, 4):
        x = rng.random((1, 3 * scale * scale, 5, 7), dtype=np.float32)
        # Reference CRD: (1, 3, s, s, H, W) -> (1, 3, H, s, W, s) -> (1, 3, H*s, W*s)
        crd = (
            x.reshape(1, 3, scale, scale, 5, 7)
            .transpose(0, 1, 4, 2, 5, 3)
            .reshape(1, 3, 5 * scale, 7 * scale)
        )
        # DCR after permuting channel dim of x: (1, s, s, 3, H, W) -> (1, 3, H, s, W, s)
        x_dcr = crd_to_dcr(x[0], 3, scale)[None]
        dcr = (
            x_dcr.reshape(1, scale, scale, 3, 5, 7)
            .transpose(0, 3, 4, 1, 5, 2)
            .reshape(1, 3, 5 * scale, 7 * scale)
        )
        np.testing.assert_array_equal(dcr, crd)


@pytest.mark.parametrize(
    "identifier,size,scale",
    [
        ("quicksrnet-small-rgb-x2", "small", 2),
        ("quicksrnet-large-rgb-x2", "large", 2),
        ("quicksrnet-medium-rgb-x4", "medium", 4),
        ("quicksrnet-large-rgb-x4", "large", 4),
    ],
)
def test_quicksr_rgb_export_and_nhwc_u8_specialization(tmp_path: Path, identifier, size, scale):
    spec = ModelSpec(
        identifier,
        MODELS[identifier].architecture,
        scale=scale,
        core=8,
        halo=2,
        license="BSD-3-Clause",
        color_space="rgb",
        input_channels=3,
        output_channels=3,
    )
    weights = _dummy_quicksr_weights(size, scale)
    out_onnx = tmp_path / f"{identifier}.onnx"
    export_quicksr_rgb(weights, spec, out_onnx)
    assert can_specialize_nhwc(out_onnx)

    derived, key = build_nhwc_onnx(
        out_onnx,
        sha256(out_onnx),
        spec,
        10,
        12,
        tmp_path / "cache",
        io_dtype="uint8",
        limited_range=False,
    )
    assert derived.is_file() and len(key) == 64
    ort = load_ort()
    sess = ort.InferenceSession(str(derived), providers=["CPUExecutionProvider"])
    inp = np.full((1, 10, 12, 3), 120, dtype=np.uint8)
    out = sess.run(None, {"input": inp})[0]
    assert out.dtype == np.uint8
    assert out.shape == (1, 10 * scale, 12 * scale, 3)


def test_quicksr_qat_int8_export_and_nhwc_strips_redundant_entry_qdq(tmp_path: Path):
    spec = ModelSpec(
        "quicksrnet-small-rgb-x2-int8",
        "QuickSRNet-small-rgb-x2-int8",
        scale=2,
        core=8,
        halo=2,
        license="BSD-3-Clause",
        color_space="rgb",
        precision="int8 (AIMET QAT W8A8)",
        input_channels=3,
        output_channels=3,
        quantized=True,
    )
    weights = _dummy_quicksr_weights("small", 2)
    raw_enc = {
        k: [{"scale": 0.01, "offset": -128, "bitwidth": 8} for _ in range(shape[0])]
        for k, shape in expected_shapes("small", 2).items()
        if k.endswith(".weight")
    }
    parsed = read_quicksr_encodings(json.dumps(raw_enc).encode("utf-8"), "small", 2)
    out_onnx = tmp_path / "qsr_i8.onnx"
    export_quicksr_rgb_qat_int8(weights, parsed, spec, out_onnx)
    assert can_specialize_nhwc(out_onnx)

    derived, _ = build_nhwc_onnx(
        out_onnx,
        sha256(out_onnx),
        spec,
        8,
        10,
        tmp_path / "cache",
        io_dtype="uint8",
        limited_range=False,
    )
    model = onnx.load(derived)
    # First two nodes must be DequantizeLinear -> Transpose directly into Conv (no extra Q->DQ).
    assert [n.op_type for n in model.graph.node[:2]] == ["DequantizeLinear", "Transpose"]
    assert model.graph.node[2].op_type == "DequantizeLinear"  # weight DQ

    ort = load_ort()
    sess = ort.InferenceSession(str(derived), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": np.full((1, 8, 10, 3), 100, np.uint8)})[0]
    assert out.dtype == np.uint8 and out.shape == (1, 16, 20, 3)


def test_srvgg_reader_rejects_disallowed_globals_and_dni_blends_linearly(tmp_path: Path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(Path("malicious")))
    with pytest.raises(ValueError, match="Disallowed"):
        read_srvgg(buf.getvalue(), num_conv=16, scale=4)

    w0 = _dummy_srvgg_weights(16, 4, seed=1)
    w1 = _dummy_srvgg_weights(16, 4, seed=2)
    mid = blend_srvgg_weights(w0, w1, 0.25)
    for k in w0:
        np.testing.assert_allclose(mid[k], 0.75 * w0[k] + 0.25 * w1[k], atol=1e-6)

    spec = ModelSpec(
        "realesr-animevideov3-x4",
        "SRVGGNetCompact-anime-x4",
        scale=4,
        core=8,
        halo=2,
        license="BSD-3-Clause",
        color_space="rgb",
        input_channels=3,
        output_channels=3,
    )
    out_onnx = tmp_path / "anime.onnx"
    export_srvgg(w0, spec, out_onnx, num_conv=16)
    assert can_specialize_nhwc(out_onnx)
    derived, _ = build_nhwc_onnx(
        out_onnx,
        sha256(out_onnx),
        spec,
        6,
        8,
        tmp_path / "cache",
        io_dtype="uint8",
        limited_range=False,
    )
    ort = load_ort()
    sess = ort.InferenceSession(str(derived), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": np.full((1, 6, 8, 3), 128, np.uint8)})[0]
    assert out.dtype == np.uint8 and out.shape == (1, 24, 32, 3)


def test_plan_nhwc_geometry_4x_heavy_vs_lightweight():
    light_4x = MODELS["quicksrnet-medium-rgb-x4"]
    heavy_4x = MODELS["realesr-animevideov3-x4"]
    assert plan_nhwc_geometry(960, 540, light_4x).full_frame
    assert plan_nhwc_geometry(480, 270, heavy_4x).full_frame
    tiled = plan_nhwc_geometry(960, 540, heavy_4x)
    assert not tiled.full_frame and tiled.halo == 16 and tiled.tile_count > 1


def test_fast_rgb_image_and_video_enhancers_full_and_tiled(tmp_path: Path, monkeypatch):
    spec = ModelSpec(
        "test-srvgg-x4",
        "SRVGGNetCompact-anime-x4",
        scale=4,
        core=8,
        halo=2,
        license="BSD-3-Clause",
        color_space="rgb",
        input_channels=3,
        output_channels=3,
    )
    monkeypatch.setitem(MODELS, spec.identifier, spec)
    out_onnx = tmp_path / "srvgg.onnx"
    export_srvgg(_dummy_srvgg_weights(16, 4), spec, out_onnx, num_conv=16)
    manifest = spec.info() | {"name": spec.identifier, "sha256": sha256(out_onnx)}
    out_onnx.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")

    # Test NHWC uint8 RGB image path (full-frame) with RGBA alpha preservation.
    plan = plan_nhwc_geometry(12, 10, spec)
    derived, key = build_nhwc_onnx(
        out_onnx,
        manifest["sha256"],
        spec,
        plan.tile_height,
        plan.tile_width,
        tmp_path / "cache",
        io_dtype="uint8",
        limited_range=False,
    )
    rt = Runtime(
        out_onnx,
        "cpu",
        override_graph=derived,
        input_shape=[1, plan.tile_height, plan.tile_width, 3],
        output_shape=[1, plan.tile_height * 4, plan.tile_width * 4, 3],
        io_dtype="uint8",
        layout="nhwc",
        graph_key=key,
    )
    src = Image.fromarray(
        np.random.default_rng(9).integers(0, 256, (10, 12, 4), dtype=np.uint8), mode="RGBA"
    )
    timings: dict[str, float] = {}
    enhanced, tiles = enhance_image(src, rt, fast_plan=plan, timings=timings)
    assert enhanced.size == (48, 40) and "A" in enhanced.getbands() and tiles == 1
    assert timings["inference_ms"] > 0

    # Test FastRGBVideoEnhancer on the same NHWC uint8 runtime.
    info = VideoInfo(12, 10, Fraction(30), 1.0, 30, False, "h264")
    enh = FastRGBVideoEnhancer(info, rt, plan)
    raw_in = np.asarray(src.convert("RGB"), dtype=np.uint8).tobytes()
    raw_out, v_timings = enh.process(raw_in)
    assert len(raw_out) == 48 * 40 * 3
    assert v_timings["inference_ms"] > 0
    enh.close()
