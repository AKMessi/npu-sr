"""Tests for pure-NumPy QNN HTP W8A16/W8A8 mixed-precision quantization (quantize.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from npu_sr.cli import parser
from npu_sr.errors import SRException
from npu_sr.model import ModelSpec, sha256
from npu_sr.quantize import (
    build_quantized_nhwc_onnx,
    check_quantize_compatibility,
    synthetic_calibration_batch,
    validate_precision,
)
from npu_sr.utils import load_ort


def _make_tiny_sr_onnx(path: Path, *, channels: int = 3, scale: int = 2) -> ModelSpec:
    """Create a tiny 2x residual SR ONNX model (Conv -> Relu -> Conv -> DepthToSpace + Resize)."""
    rng = np.random.default_rng(123)
    w1 = rng.normal(0.0, 0.08, (8, channels, 3, 3)).astype(np.float32)
    b1 = np.zeros(8, dtype=np.float32)
    w2 = rng.normal(0.0, 0.04, (channels * scale * scale, 8, 3, 3)).astype(np.float32)
    b2 = np.zeros(channels * scale * scale, dtype=np.float32)

    inits = [
        numpy_helper.from_array(w1, "w1"),
        numpy_helper.from_array(b1, "b1"),
        numpy_helper.from_array(w2, "w2"),
        numpy_helper.from_array(b2, "b2"),
        numpy_helper.from_array(np.array([], np.float32), "roi"),
        numpy_helper.from_array(np.array([1.0, 1.0, float(scale), float(scale)], np.float32), "sc"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "w1", "b1"], ["c1"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], pads=[1, 1, 1, 1]),
        helper.make_node("DepthToSpace", ["c2"], ["up"], blocksize=scale, mode="DCR"),
        helper.make_node("Resize", ["input", "roi", "sc"], ["base"], mode="nearest"),
        helper.make_node("Add", ["up", "base"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_sr",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, channels, 32, 32])],
        [
            helper.make_tensor_value_info(
                "output", TensorProto.FLOAT, [1, channels, 32 * scale, 32 * scale]
            )
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return ModelSpec(
        identifier="tiny-sr-x2",
        architecture="TinySR",
        task="upscale",
        scale=scale,
        core=32,
        halo=0,
        license="MIT",
        color_space="rgb" if channels == 3 else "luminance",
        input_channels=channels,
        output_channels=channels,
    )


def test_validate_precision_and_synthetic_cal_determinism() -> None:
    assert validate_precision("fp16") == "fp16"
    assert validate_precision("w8a16") == "w8a16"
    assert validate_precision("w8a8") == "w8a8"
    with pytest.raises(SRException):
        validate_precision("int4")

    b1 = synthetic_calibration_batch(channels=3, size=64)
    b2 = synthetic_calibration_batch(channels=3, size=64)
    assert len(b1) == 6
    for a, b in zip(b1, b2, strict=True):
        assert a.shape == (1, 3, 64, 64)
        assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0
        np.testing.assert_array_equal(a, b)


def test_build_w8a16_and_w8a8_nhwc_graphs_and_accuracy(tmp_path: Path) -> None:
    ort = load_ort()
    src = tmp_path / "tiny.onnx"
    spec = _make_tiny_sr_onnx(src, channels=3, scale=2)
    digest = sha256(src)
    cache = tmp_path / "cache"

    # Reference FP32 output on a 48x64 RGB image.
    rng = np.random.default_rng(9)
    img_u8 = rng.integers(10, 245, size=(1, 48, 64, 3), dtype=np.uint8)
    base_m = onnx.load(src)
    base_m.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 48
    base_m.graph.input[0].type.tensor_type.shape.dim[3].dim_value = 64
    base_m.graph.output[0].type.tensor_type.shape.dim[2].dim_value = 96
    base_m.graph.output[0].type.tensor_type.shape.dim[3].dim_value = 128
    fp_path = tmp_path / "tiny_48x64.onnx"
    onnx.save(base_m, fp_path)
    fp_sess = ort.InferenceSession(str(fp_path), providers=["CPUExecutionProvider"])
    x_nchw = (img_u8.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)
    y_fp = np.clip(np.rint(fp_sess.run(None, {"input": x_nchw})[0] * 255.0), 0, 255).transpose(
        0, 2, 3, 1
    )

    for prec, min_psnr in (("w8a16", 46.0), ("w8a8", 38.0)):
        q_path, q_key = build_quantized_nhwc_onnx(
            src, digest, spec, 48, 64, cache, precision=prec, limited_range=False, out_bit_depth=8
        )
        assert q_path.is_file()
        # Second call hits derived cache without rebuilding.
        q_path2, q_key2 = build_quantized_nhwc_onnx(
            src, digest, spec, 48, 64, cache, precision=prec, limited_range=False, out_bit_depth=8
        )
        assert q_path2 == q_path and q_key2 == q_key

        sess = ort.InferenceSession(str(q_path), providers=["CPUExecutionProvider"])
        assert sess.get_inputs()[0].shape == [1, 48, 64, 3]
        assert sess.get_inputs()[0].type == "tensor(uint8)"
        assert sess.get_outputs()[0].shape == [1, 96, 128, 3]
        assert sess.get_outputs()[0].type == "tensor(uint8)"
        y_q = sess.run(None, {"input": img_u8})[0].astype(np.float32)
        mse = float(np.mean((y_q - y_fp) ** 2))
        psnr = 99.0 if mse == 0.0 else 10.0 * np.log10((255.0 * 255.0) / mse)
        assert psnr >= min_psnr, f"{prec} PSNR too low: {psnr:.2f} dB"

    # W8A16 also supports 16-bit uint16 output cleanly.
    q16_path, _ = build_quantized_nhwc_onnx(
        src, digest, spec, 48, 64, cache, precision="w8a16", limited_range=False, out_bit_depth=16
    )
    sess16 = ort.InferenceSession(str(q16_path), providers=["CPUExecutionProvider"])
    assert sess16.get_outputs()[0].type == "tensor(uint16)"

    # W8A8 rejects 10-bit/16-bit output cleanly.
    with pytest.raises(SRException, match="10-bit/16-bit"):
        build_quantized_nhwc_onnx(
            src, digest, spec, 48, 64, cache, precision="w8a8", out_bit_depth=10
        )


def test_quantize_compatibility_guards(tmp_path: Path) -> None:
    # 1. Reject Erf (e.g. SAFMN)
    erf_path = tmp_path / "erf.onnx"
    g = helper.make_graph(
        [helper.make_node("Erf", ["input"], ["output"])],
        "erf_m",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 16, 16])],
    )
    onnx.save(
        helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), erf_path
    )
    spec = ModelSpec(
        identifier="erf-test",
        architecture="Test",
        task="upscale",
        scale=1,
        core=16,
        halo=0,
        license="MIT",
        color_space="rgb",
        input_channels=3,
        output_channels=3,
    )
    with pytest.raises(SRException, match="Erf"):
        check_quantize_compatibility(erf_path, spec, "w8a16")

    # 2. Reject deep 160-conv graph (RRDBNet accumulator drift protection)
    deep_path = tmp_path / "deep.onnx"
    w = numpy_helper.from_array(np.zeros((3, 3, 1, 1), np.float32), "w")
    nodes = []
    prev = "input"
    for i in range(155):
        nxt = "output" if i == 154 else f"c{i}"
        nodes.append(helper.make_node("Conv", [prev, "w"], [nxt]))
        prev = nxt
    g_deep = helper.make_graph(
        nodes,
        "deep_m",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 16, 16])],
        [w],
    )
    onnx.save(
        helper.make_model(g_deep, opset_imports=[helper.make_opsetid("", 13)], ir_version=8),
        deep_path,
    )
    with pytest.raises(SRException, match="brightness"):
        check_quantize_compatibility(deep_path, spec, "w8a16")


def test_cli_precision_flags() -> None:
    p = parser()
    a_up = p.parse_args(["upscale", "in.png", "-o", "out.png", "--precision", "w8a16"])
    assert a_up.precision == "w8a16"
    a_vid = p.parse_args(
        [
            "video",
            "in.mp4",
            "-o",
            "out.mp4",
            "--preset",
            "restore-cinema",
            "--precision",
            "fp16",
            "--stage2-precision",
            "w8a8",
        ]
    )
    assert a_vid.precision == "fp16" and a_vid.stage2_precision == "w8a8"
