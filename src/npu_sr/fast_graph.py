"""Resolution-adaptive NHWC & native uint8-I/O ONNX graph specialization for QNN HTP."""

from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .model import ModelSpec

_UNSAFE_RESIZE_OPS = {"Reshape", "Slice", "ConstantOfShape", "Expand"}
_LIGHTWEIGHT_2X_MAX_PIXELS = 1920 * 1080  # Full-frame up to 1080p->4K on Hexagon HTP
_HEAVY_2X_MAX_PIXELS = 960 * 540  # Full-frame up to 540p->1080p for deep 64-ch models
_LIGHTWEIGHT_4X_MAX_PIXELS = 960 * 540  # Full-frame up to 540p->4K for 32-ch 4x models
_HEAVY_4X_MAX_PIXELS = 640 * 360  # Full-frame up to 360p->1440p for deep 64-ch 4x models


@dataclass(frozen=True)
class TilePlan:
    """Spatial tiling contract for NHWC execution (full-frame when tile_count == 1)."""

    full_frame: bool
    tile_height: int
    tile_width: int
    core_height: int
    core_width: int
    halo: int
    tile_count: int


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def plan_nhwc_geometry(width: int, height: int, spec: ModelSpec) -> TilePlan:
    """Choose full-frame NHWC when VTCM-efficient, else clean large NHWC tiles."""
    if width <= 0 or height <= 0:
        raise ValueError("Dimensions must be positive")
    heavy = spec.halo >= 12
    mult = max(1, spec.tile_multiple)
    if spec.scale >= 4:
        max_pixels = _HEAVY_4X_MAX_PIXELS if heavy else _LIGHTWEIGHT_4X_MAX_PIXELS
        target_w = 320 if heavy else 480
        target_h = target_w
    else:
        max_pixels = _HEAVY_2X_MAX_PIXELS if heavy else _LIGHTWEIGHT_2X_MAX_PIXELS
        target_w = 512 if heavy else 640
        target_h = target_w
    if spec.max_full_frame_pixels is not None:
        max_pixels = min(max_pixels, spec.max_full_frame_pixels)
        # Keep 16:9 inputs like 960x540 cleanly split into 2x2 VTCM-friendly tiles (~480x270 core).
        target_w = min(target_w, 480)
        target_h = min(target_h, 288)
    if width * height <= max_pixels:
        tile_h = _round_up(height, mult)
        tile_w = _round_up(width, mult)
        return TilePlan(
            full_frame=True,
            tile_height=tile_h,
            tile_width=tile_w,
            core_height=height,
            core_width=width,
            halo=0,
            tile_count=1,
        )
    # Choose tile cores that divide cleanly or stay near target to minimize padding.
    cols = max(1, (width + target_w - 1) // target_w)
    rows = max(1, (height + target_h - 1) // target_h)
    core_w = ((width + cols - 1) // cols + 1) & ~1
    core_h = ((height + rows - 1) // rows + 1) & ~1
    halo = spec.halo
    tile_w = _round_up(core_w + 2 * halo, mult)
    tile_h = _round_up(core_h + 2 * halo, mult)
    core_w = tile_w - 2 * halo
    core_h = tile_h - 2 * halo
    tile_count = ((width + core_w - 1) // core_w) * ((height + core_h - 1) // core_h)
    return TilePlan(
        full_frame=False,
        tile_height=tile_h,
        tile_width=tile_w,
        core_height=core_h,
        core_width=core_w,
        halo=halo,
        tile_count=tile_count,
    )


def can_specialize_nhwc(source_onnx: Path) -> bool:
    """Verify a static NCHW float32 ONNX graph contains only spatially agnostic ops."""
    model = onnx.load(source_onnx, load_external_data=False)
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        return False
    in_info = model.graph.input[0]
    out_info = model.graph.output[0]
    if (
        in_info.type.tensor_type.elem_type != TensorProto.FLOAT
        or out_info.type.tensor_type.elem_type != TensorProto.FLOAT
    ):
        return False
    if len(in_info.type.tensor_type.shape.dim) != 4:
        return False
    return not any(node.op_type in _UNSAFE_RESIZE_OPS for node in model.graph.node)


def derived_graph_key(
    source_sha256: str,
    tile_height: int,
    tile_width: int,
    *,
    io_dtype: str,
    limited_range: bool,
    channels: int,
    scale: int,
    quantized: bool = False,
    out_bit_depth: int = 8,
) -> str:
    payload = (
        f"nhwc-v2:{source_sha256}:{tile_height}x{tile_width}x{channels}"
        f":scale={scale}:io={io_dtype}:limited={int(limited_range)}:q={int(quantized)}"
    )
    if out_bit_depth != 8:
        payload += f":outbits={out_bit_depth}"
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def build_nhwc_onnx(
    source_onnx: Path,
    source_sha256: str,
    spec: ModelSpec,
    tile_height: int,
    tile_width: int,
    cache_dir: Path,
    *,
    io_dtype: str = "uint8",
    limited_range: bool = True,
    out_bit_depth: int = 8,
) -> tuple[Path, str]:
    """Derive and atomically cache an NHWC (optionally native uint8/uint16-I/O) ONNX graph.

    Preserves exact model weights and adds boundary DequantizeLinear/Clip/Transpose/
    QuantizeLinear nodes so QNN HTP executes in native NHWC without CPU float copies.
    Supports FP16 (with 8-bit uint8 or 10/16-bit uint16 output) and AIMET QAT W8A8 INT8 graphs.
    """
    if io_dtype not in {"uint8", "float32"}:
        raise ValueError(f"Unsupported io_dtype: {io_dtype}")
    if out_bit_depth not in {8, 10, 16}:
        raise ValueError(f"Unsupported out_bit_depth: {out_bit_depth}")
    if out_bit_depth != 8 and (io_dtype != "uint8" or spec.quantized):
        raise ValueError("High-bit-depth output (10/16-bit) requires float models with uint8 input")
    channels = spec.input_channels
    out_channels = spec.out_channels
    key = derived_graph_key(
        source_sha256,
        tile_height,
        tile_width,
        io_dtype=io_dtype,
        limited_range=limited_range,
        channels=channels,
        scale=spec.scale,
        quantized=spec.quantized,
        out_bit_depth=out_bit_depth,
    )
    target_dir = cache_dir / "derived"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{key}.onnx"
    if target.is_file():
        return target, key

    base = onnx.load(source_onnx)
    orig_in = base.graph.input[0].name
    orig_out = base.graph.output[0].name
    inner_in = "__npusr_inner_in_nchw"
    inner_out = "__npusr_inner_out_nchw"

    # For QAT INT8 graphs with full-range uint8 input, strip redundant entry Q->DQ so the
    # boundary DequantizeLinear(1/255, 0) feeds directly into Transpose -> Conv QDQ.
    skip_nodes = 0
    replaced_in_name = orig_in
    if (
        spec.quantized
        and io_dtype == "uint8"
        and not limited_range
        and len(base.graph.node) >= 2
        and base.graph.node[0].op_type == "QuantizeLinear"
        and base.graph.node[1].op_type == "DequantizeLinear"
        and base.graph.node[0].input[0] == orig_in
        and base.graph.node[1].input[0] == base.graph.node[0].output[0]
    ):
        skip_nodes = 2
        replaced_in_name = base.graph.node[1].output[0]

    # Rewrite references to original graph input/output names inside the core graph.
    core_nodes = []
    for node in base.graph.node[skip_nodes:]:
        cloned = onnx.NodeProto()
        cloned.CopyFrom(node)
        for i, name in enumerate(cloned.input):
            if name == replaced_in_name:
                cloned.input[i] = inner_in
        for i, name in enumerate(cloned.output):
            if name == orig_out:
                cloned.output[i] = inner_out
        core_nodes.append(cloned)

    initializers = list(base.graph.initializer)
    pre_nodes = []
    post_nodes = []

    if io_dtype == "uint8":
        scale_val = np.float32(1.0 / 219.0) if limited_range else np.float32(1.0 / 255.0)
        zp_val = np.uint8(16) if limited_range else np.uint8(0)
        initializers.extend(
            [
                numpy_helper.from_array(np.array(scale_val, np.float32), "__npusr_io_scale"),
                numpy_helper.from_array(np.array(zp_val, np.uint8), "__npusr_io_zp"),
                numpy_helper.from_array(np.array(0.0, np.float32), "__npusr_clip_min"),
                numpy_helper.from_array(np.array(1.0, np.float32), "__npusr_clip_max"),
            ]
        )
        pre_nodes.append(
            helper.make_node(
                "DequantizeLinear",
                [orig_in, "__npusr_io_scale", "__npusr_io_zp"],
                ["__npusr_in_dq"],
            )
        )
        if limited_range:
            # Clamp out-of-range broadcast luma (<16 or >235) identically to CPU NV12 path.
            pre_nodes.append(
                helper.make_node(
                    "Clip",
                    ["__npusr_in_dq", "__npusr_clip_min", "__npusr_clip_max"],
                    ["__npusr_in_clamped"],
                )
            )
            trans_in = "__npusr_in_clamped"
        else:
            trans_in = "__npusr_in_dq"
        pre_nodes.append(helper.make_node("Transpose", [trans_in], [inner_in], perm=[0, 3, 1, 2]))
        if spec.quantized and not limited_range:
            # QAT output is already dequantized from uint8 [0, 1]; skip extra float Clip.
            post_nodes.append(
                helper.make_node("Transpose", [inner_out], ["__npusr_out_nhwc"], perm=[0, 2, 3, 1])
            )
        else:
            post_nodes.append(
                helper.make_node(
                    "Clip",
                    [inner_out, "__npusr_clip_min", "__npusr_clip_max"],
                    ["__npusr_out_clamped"],
                )
            )
            post_nodes.append(
                helper.make_node(
                    "Transpose",
                    ["__npusr_out_clamped"],
                    ["__npusr_out_nhwc"],
                    perm=[0, 2, 3, 1],
                )
            )
        if out_bit_depth == 8:
            post_nodes.append(
                helper.make_node(
                    "QuantizeLinear",
                    ["__npusr_out_nhwc", "__npusr_io_scale", "__npusr_io_zp"],
                    [orig_out],
                )
            )
            out_tensor_proto = TensorProto.UINT8
        else:
            if out_bit_depth == 10:
                out_scale_val = (
                    np.float32(1.0 / (219.0 * 4.0)) if limited_range else np.float32(1.0 / 1023.0)
                )
                out_zp_val = np.uint16(64) if limited_range else np.uint16(0)
            else:
                out_scale_val = np.float32(1.0 / 65535.0)
                out_zp_val = np.uint16(0)
            initializers.extend(
                [
                    numpy_helper.from_array(np.array(out_scale_val, np.float32), "__npusr_out_s16"),
                    numpy_helper.from_array(np.array(out_zp_val, np.uint16), "__npusr_out_zp16"),
                ]
            )
            post_nodes.append(
                helper.make_node(
                    "QuantizeLinear",
                    ["__npusr_out_nhwc", "__npusr_out_s16", "__npusr_out_zp16"],
                    [orig_out],
                )
            )
            out_tensor_proto = TensorProto.UINT16
        in_tensor_proto = TensorProto.UINT8
    else:
        pre_nodes.append(helper.make_node("Transpose", [orig_in], [inner_in], perm=[0, 3, 1, 2]))
        post_nodes.append(helper.make_node("Transpose", [inner_out], [orig_out], perm=[0, 2, 3, 1]))
        in_tensor_proto = TensorProto.FLOAT
        out_tensor_proto = TensorProto.FLOAT

    in_shape = [1, tile_height, tile_width, channels]
    out_shape = [1, tile_height * spec.scale, tile_width * spec.scale, out_channels]
    graph = helper.make_graph(
        [*pre_nodes, *core_nodes, *post_nodes],
        f"{spec.identifier}_nhwc_{tile_height}x{tile_width}",
        [helper.make_tensor_value_info(orig_in, in_tensor_proto, in_shape)],
        [helper.make_tensor_value_info(orig_out, out_tensor_proto, out_shape)],
        initializers,
    )
    min_opset = 21 if out_bit_depth != 8 else 13
    min_ir = 10 if out_bit_depth != 8 else 8
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", max(min_opset, spec.opset))],
        producer_name="npu-sr",
    )
    model.ir_version = max(min_ir, base.ir_version)
    onnx.checker.check_model(model)
    tmp = target.with_name(f".{key}.{uuid.uuid4().hex}.tmp.onnx")
    try:
        onnx.save(model, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target, key
