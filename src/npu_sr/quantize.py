"""Pure-NumPy QNN HTP mixed-precision quantization (W8A16 and W8A8) with NHWC uint8 I/O.

Zero PyTorch / zero SymPy / zero external calibration image dependencies:
- Synthesizes a deterministic 6-image 128x128 natural-spectrum calibration batch
  (1/f photographic power spectrum, multi-exposure contrast, soft edges, color blocks).
- Runs resolution-invariant 128x128 CPU activation calibration (~0.4-1.0 s once, cached).
- Emits a QDQ ONNX graph with per-channel symmetric INT8 Conv weights, INT32 QDQ
  biases (bias_scale = act_scale * weight_scale, zp = 0), and UINT16 (W8A16) or
  UINT8 (W8A8) activations wrapped in native NHWC uint8 -> uint8/uint16 I/O.
- Compiles 100% strictly onto Qualcomm Hexagon HTP (enable_htp_fp16_precision="0").
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import uuid
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .errors import SRException
from .fast_graph import _UNSAFE_RESIZE_OPS
from .model import ModelSpec
from .utils import load_ort

PRECISIONS = ("fp16", "w8a16", "w8a8")
_QNN_UNSUPPORTED_QDQ_OPS = {"Erf", "Softplus"}
_MAX_SAFE_QNN_CONV_DEPTH = 150  # 23-block RRDBNet (345 Convs) exhibits QNN HTP accumulator DC drift
_QUANTIZED_CONST_OPS = {"Mul", "Add", "Sub", "PRelu", "LayerNormalization", "Div"}


def validate_precision(precision: str) -> str:
    """Validate NPU execution precision mode (fp16, w8a16, or w8a8)."""
    if precision not in PRECISIONS:
        raise SRException(
            f"Unsupported precision '{precision}'. Choose from: {', '.join(PRECISIONS)}."
        )
    return precision


def check_quantize_compatibility(source_onnx: Path, spec: ModelSpec, precision: str) -> None:
    """Fail closed with an actionable explanation if a model cannot safely run quantized on QNN."""
    validate_precision(precision)
    if precision == "fp16":
        return
    if spec.quantized:
        if precision == "w8a8":
            return
        raise SRException(
            f"Model '{spec.identifier}' is already AIMET INT8 QAT quantized; "
            "use --precision fp16 (default) or --precision w8a8."
        )
    if spec.input_channels not in {1, 3}:
        raise SRException(
            f"--precision {precision} requires a spatial 1-channel or 3-channel model "
            f"(got {spec.input_channels} channels for '{spec.identifier}')."
        )
    model = onnx.load(source_onnx, load_external_data=False)
    ops = {n.op_type for n in model.graph.node}
    bad_resize = ops & _UNSAFE_RESIZE_OPS
    if bad_resize:
        raise SRException(
            f"--precision {precision} is unsupported on '{spec.identifier}' "
            f"(contains non-resizable ops: {sorted(bad_resize)}). Use --precision fp16."
        )
    bad_qnn = ops & _QNN_UNSUPPORTED_QDQ_OPS
    if bad_qnn:
        raise SRException(
            f"--precision {precision} is unsupported on '{spec.identifier}' because Qualcomm QNN "
            f"HTP does not support quantized {sorted(bad_qnn)} kernels. Use --precision fp16."
        )
    conv_count = sum(1 for n in model.graph.node if n.op_type == "Conv")
    if conv_count > _MAX_SAFE_QNN_CONV_DEPTH:
        raise SRException(
            f"--precision {precision} is disabled on very deep {conv_count}-conv architecture "
            f"'{spec.identifier}' because QNN HTP fixed-point accumulation introduces a brightness "
            "shift across deep dense residual chains. Use --precision fp16 (or apply "
            "--stage2-precision on a chained SPAN stage)."
        )


def synthetic_calibration_batch(channels: int = 3, size: int = 128) -> list[np.ndarray]:
    """Deterministic 6-image natural-spectrum calibration batch (zero external files)."""
    rng = np.random.default_rng(20260401)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size - 1)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.rfftfreq(size)[None, :]
    freq = np.sqrt(fx * fx + fy * fy)
    inv_f = 1.0 / np.maximum(freq, 1.0 / size) ** 1.35

    imgs: list[np.ndarray] = []
    # Four correlated 1/f natural-spectrum textures spanning low-light, mid, bright & full range.
    for lo_e, hi_e in ((0.05, 0.45), (0.15, 0.85), (0.35, 0.96), (0.02, 0.98)):
        base_phase = rng.uniform(0.0, 2.0 * np.pi, size=inv_f.shape)
        img = np.zeros((channels, size, size), dtype=np.float32)
        for c in range(channels):
            phase = base_phase + rng.normal(0.0, 0.25, size=inv_f.shape)
            spectrum = inv_f * (np.cos(phase) + 1j * np.sin(phase))
            spatial = np.fft.irfft2(spectrum, s=(size, size)).astype(np.float32)
            denom = max(float(spatial.max() - spatial.min()), 1e-6)
            norm = (spatial - float(spatial.min())) / denom
            img[c] = lo_e + (hi_e - lo_e) * norm
        imgs.append(img[None])

    # Fifth image: natural palette color blocks with lens-like anti-aliased edges.
    img5 = np.zeros((channels, size, size), dtype=np.float32)
    palette = (
        (0.76, 0.56, 0.44),
        (0.24, 0.48, 0.26),
        (0.18, 0.36, 0.66),
        (0.86, 0.76, 0.30),
        (0.10, 0.11, 0.13),
        (0.92, 0.90, 0.86),
    )
    cell = max(1, size // 4)
    for r in range(4):
        for col in range(4):
            rgb = palette[(r * 3 + col) % len(palette)]
            for c in range(channels):
                img5[c, r * cell : (r + 1) * cell, col * cell : (col + 1) * cell] = rgb[c % 3]
    p = np.pad(img5, ((0, 0), (1, 1), (1, 1)), mode="edge")
    img5 = (p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] + 2.0 * img5) / 6.0
    imgs.append(np.clip(img5, 0.0, 1.0)[None])

    # Sixth image: smooth multi-channel gradients + sinusoidal mid-frequency waves.
    img6 = np.zeros((channels, size, size), dtype=np.float32)
    for c in range(channels):
        base = xx if c == 0 else (yy if c == 1 else (1.0 - xx))
        img6[c] = 0.5 * base + 0.35 * np.sin(np.pi * (xx * 2.5 + yy * 1.5 + 0.4 * c)) ** 2
    imgs.append(np.clip(img6, 0.0, 1.0)[None])
    return imgs


def calibrate_activation_ranges(
    source_onnx: Path,
    spec: ModelSpec,
    *,
    percentile: float = 100.0,
    cal_size: int = 128,
) -> tuple[dict[str, float], dict[str, float]]:
    """Run fast resolution-invariant 128x128 CPU calibration to collect tensor min/max ranges."""
    ort = load_ort()
    mult = max(1, spec.tile_multiple)
    aligned_size = ((cal_size + mult - 1) // mult) * mult

    model = onnx.load(source_onnx)
    in_name = model.graph.input[0].name
    out_name = model.graph.output[0].name
    model.graph.input[0].type.tensor_type.shape.dim[2].dim_value = aligned_size
    model.graph.input[0].type.tensor_type.shape.dim[3].dim_value = aligned_size
    model.graph.output[0].type.tensor_type.shape.dim[2].dim_value = aligned_size * spec.scale
    model.graph.output[0].type.tensor_type.shape.dim[3].dim_value = aligned_size * spec.scale

    seen = {out_name}
    for node in model.graph.node:
        for out in node.output:
            if out and out not in seen:
                seen.add(out)
                model.graph.output.append(
                    helper.make_tensor_value_info(out, TensorProto.FLOAT, None)
                )

    tmp_fd, tmp_name = tempfile.mkstemp(prefix="npu-sr-cal-", suffix=".onnx")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        onnx.save(model, tmp_path)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        sess = ort.InferenceSession(
            str(tmp_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        out_names = [o.name for o in sess.get_outputs()]
        mins: dict[str, float] = {in_name: 0.0}
        maxs: dict[str, float] = {in_name: 1.0}
        for sample in synthetic_calibration_batch(channels=spec.input_channels, size=aligned_size):
            outputs = sess.run(out_names, {in_name: sample})
            for name, arr in zip(out_names, outputs, strict=True):
                if arr.size == 0:
                    continue
                if percentile < 100.0:
                    lo = float(np.percentile(arr, 100.0 - percentile))
                    hi = float(np.percentile(arr, percentile))
                else:
                    lo = float(arr.min())
                    hi = float(arr.max())
                mins[name] = min(mins.get(name, lo), lo)
                maxs[name] = max(maxs.get(name, hi), hi)
    finally:
        tmp_path.unlink(missing_ok=True)
    return mins, maxs


def quantized_graph_key(
    source_sha256: str,
    tile_height: int,
    tile_width: int,
    *,
    precision: str,
    channels: int,
    scale: int,
    limited_range: bool,
    out_bit_depth: int = 8,
) -> str:
    payload = (
        f"qdq-nhwc-v1:{source_sha256}:{tile_height}x{tile_width}x{channels}"
        f":scale={scale}:prec={precision}:limited={int(limited_range)}:outbits={out_bit_depth}"
    )
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def build_quantized_nhwc_onnx(
    source_onnx: Path,
    source_sha256: str,
    spec: ModelSpec,
    tile_height: int,
    tile_width: int,
    cache_dir: Path,
    *,
    precision: str = "w8a16",
    limited_range: bool = False,
    out_bit_depth: int = 8,
) -> tuple[Path, str]:
    """Build and atomically cache a QDQ W8A16 or W8A8 NHWC uint8-I/O ONNX graph for QNN HTP."""
    check_quantize_compatibility(source_onnx, spec, precision)
    if precision == "fp16":
        raise ValueError("Use fast_graph.build_nhwc_onnx for fp16 graphs.")
    if out_bit_depth not in {8, 10, 16}:
        raise ValueError(f"Unsupported out_bit_depth: {out_bit_depth}")
    if precision == "w8a8" and out_bit_depth != 8:
        raise SRException(
            "10-bit/16-bit output requires --precision fp16 or --precision w8a16 "
            "(w8a8 activates in 8-bit integer precision)."
        )

    key = quantized_graph_key(
        source_sha256,
        tile_height,
        tile_width,
        precision=precision,
        channels=spec.input_channels,
        scale=spec.scale,
        limited_range=limited_range,
        out_bit_depth=out_bit_depth,
    )
    target_dir = cache_dir / "derived"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{key}.onnx"
    if target.is_file():
        return target, key

    is_u16 = precision == "w8a16"
    qmax = 65535.0 if is_u16 else 255.0
    np_act = np.uint16 if is_u16 else np.uint8
    pct = 100.0 if is_u16 else 99.95

    mins, maxs = calibrate_activation_ranges(source_onnx, spec, percentile=pct, cal_size=128)
    model = onnx.load(source_onnx)
    orig_in = model.graph.input[0].name
    orig_out = model.graph.output[0].name
    init_map = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}

    new_inits: dict[str, onnx.TensorProto] = {}
    new_nodes: list[onnx.NodeProto] = []
    tensor_scale: dict[str, np.float32] = {}
    dq_map: dict[str, str] = {}

    def add_act_qdq(
        tname: str, tag: str, lo: float | None = None, hi: float | None = None
    ) -> tuple[str, np.float32]:
        lo_v = mins.get(tname, 0.0) if lo is None else lo
        hi_v = maxs.get(tname, 1.0) if hi is None else hi
        if lo is None and hi is None:
            span = max(hi_v - lo_v, 1e-4)
            headroom_hi = 0.08 if is_u16 else 0.02
            headroom_lo = 0.05 if is_u16 else 0.01
            lo_v = lo_v - headroom_lo * span if lo_v < 0.0 else 0.0
            hi_v = hi_v + headroom_hi * span
        lo_v = min(0.0, lo_v)
        hi_v = max(lo_v + 1e-5, hi_v)
        sc = np.float32((hi_v - lo_v) / qmax)
        zp = np_act(int(round(-lo_v / float(sc))))
        sc_n, zp_n, q_n, dq_n = f"{tag}_sc", f"{tag}_zp", f"{tag}_q", f"{tag}_dq"
        new_inits[sc_n] = numpy_helper.from_array(np.array(sc, np.float32), sc_n)
        new_inits[zp_n] = numpy_helper.from_array(np.array(zp, np_act), zp_n)
        new_nodes.append(helper.make_node("QuantizeLinear", [tname, sc_n, zp_n], [q_n]))
        new_nodes.append(helper.make_node("DequantizeLinear", [q_n, sc_n, zp_n], [dq_n]))
        return dq_n, sc

    # Native NHWC uint8 input -> DequantizeLinear -> [Clip if limited] -> Transpose -> Q->DQ [0,1].
    in_sc_val = np.float32(1.0 / 219.0) if limited_range else np.float32(1.0 / 255.0)
    in_zp_val = np.uint8(16) if limited_range else np.uint8(0)
    new_inits["__npusr_io_sc"] = numpy_helper.from_array(
        np.array(in_sc_val, np.float32), "__npusr_io_sc"
    )
    new_inits["__npusr_io_zp"] = numpy_helper.from_array(
        np.array(in_zp_val, np.uint8), "__npusr_io_zp"
    )
    new_nodes.append(
        helper.make_node(
            "DequantizeLinear", [orig_in, "__npusr_io_sc", "__npusr_io_zp"], ["__npusr_in_dq"]
        )
    )
    if limited_range:
        new_inits["__npusr_cmin"] = numpy_helper.from_array(
            np.array(0.0, np.float32), "__npusr_cmin"
        )
        new_inits["__npusr_cmax"] = numpy_helper.from_array(
            np.array(1.0, np.float32), "__npusr_cmax"
        )
        new_nodes.append(
            helper.make_node(
                "Clip",
                ["__npusr_in_dq", "__npusr_cmin", "__npusr_cmax"],
                ["__npusr_in_clamped"],
            )
        )
        trans_in = "__npusr_in_clamped"
    else:
        trans_in = "__npusr_in_dq"

    new_nodes.append(
        helper.make_node("Transpose", [trans_in], ["__npusr_in_nchw"], perm=[0, 3, 1, 2])
    )
    dq_map[orig_in], tensor_scale[orig_in] = add_act_qdq("__npusr_in_nchw", "in", 0.0, 1.0)

    def _emit_final(pre_out: str) -> None:
        dq_out, _ = add_act_qdq(pre_out, "out_core", 0.0, 1.0)
        new_nodes.append(
            helper.make_node("Transpose", [dq_out], ["__npusr_out_nhwc"], perm=[0, 2, 3, 1])
        )
        if out_bit_depth == 8:
            new_nodes.append(
                helper.make_node(
                    "QuantizeLinear",
                    ["__npusr_out_nhwc", "__npusr_io_sc", "__npusr_io_zp"],
                    [orig_out],
                )
            )
        else:
            if out_bit_depth == 10:
                out_sc = (
                    np.float32(1.0 / (219.0 * 4.0)) if limited_range else np.float32(1.0 / 1023.0)
                )
                out_zp = np.uint16(64) if limited_range else np.uint16(0)
            else:
                out_sc = np.float32(1.0 / 65535.0)
                out_zp = np.uint16(0)
            new_inits["__npusr_out_s16"] = numpy_helper.from_array(
                np.array(out_sc, np.float32), "__npusr_out_s16"
            )
            new_inits["__npusr_out_zp16"] = numpy_helper.from_array(
                np.array(out_zp, np.uint16), "__npusr_out_zp16"
            )
            new_nodes.append(
                helper.make_node(
                    "QuantizeLinear",
                    ["__npusr_out_nhwc", "__npusr_out_s16", "__npusr_out_zp16"],
                    [orig_out],
                )
            )

    for idx, node in enumerate(model.graph.node):
        cloned = onnx.NodeProto()
        cloned.CopyFrom(node)
        if node.op_type == "Conv":
            orig_x = node.input[0]
            x_in = dq_map.get(orig_x, orig_x)
            act_sc = tensor_scale[orig_x]
            w_arr = init_map[node.input[1]].astype(np.float32)
            w_max = np.maximum(np.max(np.abs(w_arr), axis=(1, 2, 3)), 1e-7)
            w_sc = (w_max / 127.0).astype(np.float32)
            w_q = np.clip(np.round(w_arr / w_sc[:, None, None, None]), -127, 127).astype(np.int8)
            w_zp = np.zeros(w_arr.shape[0], dtype=np.int8)
            wq_n, wsc_n, wzp_n, wdq_n = (
                f"c{idx}_wq",
                f"c{idx}_wsc",
                f"c{idx}_wzp",
                f"c{idx}_wdq",
            )
            new_inits[wq_n] = numpy_helper.from_array(w_q, wq_n)
            new_inits[wsc_n] = numpy_helper.from_array(w_sc, wsc_n)
            new_inits[wzp_n] = numpy_helper.from_array(w_zp, wzp_n)
            new_nodes.append(
                helper.make_node("DequantizeLinear", [wq_n, wsc_n, wzp_n], [wdq_n], axis=0)
            )
            cloned.input[0] = x_in
            cloned.input[1] = wdq_n
            if len(node.input) > 2 and node.input[2]:
                b_arr = init_map[node.input[2]].astype(np.float32)
                b_sc = np.maximum((float(act_sc) * w_sc).astype(np.float32), 1e-12)
                b_q = np.clip(np.round(b_arr / b_sc), -(2**31 - 1), 2**31 - 1).astype(np.int32)
                b_zp = np.zeros(b_arr.shape[0], dtype=np.int32)
                bq_n, bsc_n, bzp_n, bdq_n = (
                    f"c{idx}_bq",
                    f"c{idx}_bsc",
                    f"c{idx}_bzp",
                    f"c{idx}_bdq",
                )
                new_inits[bq_n] = numpy_helper.from_array(b_q, bq_n)
                new_inits[bsc_n] = numpy_helper.from_array(b_sc, bsc_n)
                new_inits[bzp_n] = numpy_helper.from_array(b_zp, bzp_n)
                new_nodes.append(
                    helper.make_node("DequantizeLinear", [bq_n, bsc_n, bzp_n], [bdq_n], axis=0)
                )
                cloned.input[2] = bdq_n
            out_name = node.output[0]
            if out_name == orig_out:
                pre_out = f"__pre_final_{idx}"
                cloned.output[0] = pre_out
                new_nodes.append(cloned)
                _emit_final(pre_out)
            else:
                new_nodes.append(cloned)
                dq_map[out_name], tensor_scale[out_name] = add_act_qdq(out_name, f"n{idx}")
        else:
            for i, inp in enumerate(cloned.input):
                if inp in dq_map:
                    cloned.input[i] = dq_map[inp]
                elif inp in init_map:
                    arr = init_map[inp]
                    if node.op_type in _QUANTIZED_CONST_OPS and arr.dtype == np.float32:
                        c_lo = min(0.0, float(arr.min()))
                        c_hi = max(c_lo + 1e-5, float(arr.max()))
                        c_sc = np.float32((c_hi - c_lo) / qmax)
                        c_zp = np_act(int(round(-c_lo / float(c_sc))))
                        c_q = np.clip(np.round(arr / float(c_sc) + float(c_zp)), 0.0, qmax).astype(
                            np_act
                        )
                        cq_n, csc_n, czp_n, cdq_n = (
                            f"k{idx}_{i}_q",
                            f"k{idx}_{i}_sc",
                            f"k{idx}_{i}_zp",
                            f"k{idx}_{i}_dq",
                        )
                        new_inits[cq_n] = numpy_helper.from_array(c_q, cq_n)
                        new_inits[csc_n] = numpy_helper.from_array(
                            np.array(c_sc, np.float32), csc_n
                        )
                        new_inits[czp_n] = numpy_helper.from_array(np.array(c_zp, np_act), czp_n)
                        new_nodes.append(
                            helper.make_node("DequantizeLinear", [cq_n, csc_n, czp_n], [cdq_n])
                        )
                        cloned.input[i] = cdq_n
                    else:
                        new_inits[inp] = numpy_helper.from_array(arr, inp)
            if len(node.output) == 1 and node.output[0] == orig_out:
                pre_out = f"__pre_final_{idx}"
                cloned.output[0] = pre_out
                new_nodes.append(cloned)
                _emit_final(pre_out)
            else:
                new_nodes.append(cloned)
                for oi, out_name in enumerate(node.output):
                    if out_name:
                        dq_map[out_name], tensor_scale[out_name] = add_act_qdq(
                            out_name, f"n{idx}_{oi}"
                        )

    in_shape = [1, tile_height, tile_width, spec.input_channels]
    out_shape = [1, tile_height * spec.scale, tile_width * spec.scale, spec.out_channels]
    out_proto = TensorProto.UINT8 if out_bit_depth == 8 else TensorProto.UINT16
    q_graph = helper.make_graph(
        new_nodes,
        f"{spec.identifier}_nhwc_{precision}_{tile_height}x{tile_width}",
        [helper.make_tensor_value_info(orig_in, TensorProto.UINT8, in_shape)],
        [helper.make_tensor_value_info(orig_out, out_proto, out_shape)],
        list(new_inits.values()),
    )
    q_model = helper.make_model(
        q_graph,
        opset_imports=[helper.make_opsetid("", max(21, spec.opset))],
        producer_name="npu-sr",
    )
    q_model.ir_version = max(10, model.ir_version)
    onnx.checker.check_model(q_model)

    tmp = target.with_name(f".{key}.{uuid.uuid4().hex}.tmp.onnx")
    try:
        onnx.save(q_model, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target, key
