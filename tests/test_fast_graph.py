"""Unit tests for NHWC uint8-I/O graph specialization and FastNV12Enhancer."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import onnx

from npu_sr.fast_graph import build_nhwc_onnx, can_specialize_nhwc, plan_nhwc_geometry
from npu_sr.ffmpeg import VideoInfo
from npu_sr.model import MODELS, ModelSpec, sha256
from npu_sr.planar import FastNV12Enhancer
from npu_sr.runtime import Runtime


def test_plan_nhwc_geometry_full_frame_and_tiled():
    small = MODELS["quicksrnet-small-y-x2"]
    plan_540 = plan_nhwc_geometry(960, 540, small)
    assert plan_540.full_frame and plan_540.tile_count == 1 and plan_540.halo == 0
    assert (plan_540.tile_height, plan_540.tile_width) == (540, 960)

    plan_1080 = plan_nhwc_geometry(1920, 1080, small)
    assert plan_1080.full_frame and plan_1080.tile_count == 1

    plan_4k = plan_nhwc_geometry(3840, 2160, small)
    assert not plan_4k.full_frame and plan_4k.tile_count > 1 and plan_4k.halo == small.halo

    heavy = MODELS["dncnn-25"]
    plan_heavy_1080 = plan_nhwc_geometry(1920, 1080, heavy)
    assert not plan_heavy_1080.full_frame and plan_heavy_1080.halo == heavy.halo


def test_build_nhwc_onnx_u8_io_matches_float_cpu(tiny_model: Path, tmp_path: Path):
    assert can_specialize_nhwc(tiny_model)
    spec = ModelSpec("espcn-x2", "ESPCN", core=128)
    derived, key = build_nhwc_onnx(
        tiny_model,
        sha256(tiny_model),
        spec,
        12,
        20,
        tmp_path,
        io_dtype="uint8",
        limited_range=True,
    )
    assert derived.is_file() and len(key) == 64
    model = onnx.load(derived)
    assert [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim] == [1, 12, 20, 1]
    assert [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim] == [1, 24, 40, 1]

    # Run derived uint8 graph on CPU ORT and verify exact limited-range clamping & 2x nearest match.
    rt = Runtime(
        tiny_model,
        "cpu",
        override_graph=derived,
        input_shape=[1, 12, 20, 1],
        output_shape=[1, 24, 40, 1],
        io_dtype="uint8",
        layout="nhwc",
    )
    info = VideoInfo(20, 12, Fraction(30), 1, 30, False, "h264", "tv")
    plan = plan_nhwc_geometry(20, 12, spec)
    enhancer = FastNV12Enhancer(info, rt, plan)
    try:
        y = np.arange(240, dtype=np.uint8).reshape(12, 20)
        uv = np.full((6, 10, 2), [67, 177], np.uint8)
        raw = bytearray(y.tobytes() + uv.tobytes())
        out, timings = enhancer.process(raw)
        assert rt.run_calls == 1
        arr = np.frombuffer(out, np.uint8)
        expected_y = np.clip(y, 16, 235).repeat(2, 0).repeat(2, 1)
        np.testing.assert_allclose(arr[:960].reshape(24, 40), expected_y, atol=1)
        np.testing.assert_array_equal(arr[960:].reshape(12, 20, 2), np.full((12, 20, 2), [67, 177]))
        assert timings["inference_ms"] >= 0 and timings["postprocessing_ms"] >= 0
    finally:
        enhancer.close()


def test_fast_nv12_tiled_path(tiny_model: Path, tmp_path: Path):
    spec = ModelSpec("espcn-x2", "ESPCN", core=128, halo=2)
    derived, _ = build_nhwc_onnx(
        tiny_model, sha256(tiny_model), spec, 10, 14, tmp_path, io_dtype="uint8", limited_range=True
    )
    rt = Runtime(
        tiny_model,
        "cpu",
        override_graph=derived,
        input_shape=[1, 10, 14, 1],
        output_shape=[1, 20, 28, 1],
        io_dtype="uint8",
        layout="nhwc",
    )
    from npu_sr.fast_graph import TilePlan

    plan = TilePlan(
        full_frame=False,
        tile_height=10,
        tile_width=14,
        core_height=6,
        core_width=10,
        halo=2,
        tile_count=4,
    )
    info = VideoInfo(20, 12, Fraction(30), 1, 30, False, "h264", "tv")
    enhancer = FastNV12Enhancer(info, rt, plan)
    try:
        y = np.arange(16, 16 + 240, dtype=np.uint8)
        y = np.clip(y, 16, 235).reshape(12, 20)
        raw = bytearray(y.tobytes() + bytes([128] * 120))
        out, _ = enhancer.process(raw)
        assert rt.run_calls == 4
        expected_y = y.repeat(2, 0).repeat(2, 1)
        np.testing.assert_allclose(
            np.frombuffer(out, np.uint8)[:960].reshape(24, 40), expected_y, atol=1
        )
    finally:
        enhancer.close()


def test_build_nhwc_onnx_u8_to_u16_ten_bit_yuv_and_rgb48(tiny_model: Path, tmp_path: Path):
    spec = ModelSpec("espcn-x2", "ESPCN", core=128)
    derived, key = build_nhwc_onnx(
        tiny_model,
        sha256(tiny_model),
        spec,
        12,
        20,
        tmp_path,
        io_dtype="uint8",
        limited_range=True,
        out_bit_depth=10,
    )
    assert derived.is_file() and len(key) == 64
    model = onnx.load(derived)
    assert model.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.UINT8
    assert model.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.UINT16

    rt = Runtime(
        tiny_model,
        "cpu",
        override_graph=derived,
        input_shape=[1, 12, 20, 1],
        output_shape=[1, 24, 40, 1],
        io_dtype="uint8",
        out_dtype="uint16",
        layout="nhwc",
    )
    info = VideoInfo(20, 12, Fraction(30), 1, 30, False, "h264", "tv")
    plan = plan_nhwc_geometry(20, 12, spec)
    enhancer = FastNV12Enhancer(info, rt, plan)
    try:
        y = np.clip(np.arange(16, 16 + 240, dtype=np.uint8), 16, 235).reshape(12, 20)
        uv = np.full((6, 10, 2), [128, 160], np.uint8)
        raw = bytearray(y.tobytes() + uv.tobytes())
        out, _ = enhancer.process(raw)
        # yuv420p10le: Y (24*40*2) + U (12*20*2) + V (12*20*2)
        assert len(out) == (24 * 40 + 12 * 20 * 2) * 2
        y10 = np.frombuffer(out, np.uint16, 24 * 40).reshape(24, 40)
        u10 = np.frombuffer(out, np.uint16, 12 * 20, offset=24 * 40 * 2).reshape(12, 20)
        v10 = np.frombuffer(out, np.uint16, 12 * 20, offset=(24 * 40 + 12 * 20) * 2).reshape(12, 20)
        expected_y10 = (y.astype(np.uint16) * 4).repeat(2, 0).repeat(2, 1)
        np.testing.assert_allclose(y10, expected_y10, atol=2)
        np.testing.assert_array_equal(u10, np.full((12, 20), 512, np.uint16))
        np.testing.assert_array_equal(v10, np.full((12, 20), 640, np.uint16))
    finally:
        enhancer.close()
