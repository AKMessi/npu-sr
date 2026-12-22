"""Pure-NumPy allowlisted readers and static ONNX exporters for SOTA NPU SR architectures.

Supports:
- SPAN (Swift Parameter-free Attention Network, CVPRW 2024 NTIRE ESR 1st Place)
- EDSR-Base (Enhanced Deep Residual Networks, CVPRW 2017)
- SAFMN / SAFMN-L (Spatially-Adaptive Feature Modulation Network, ICCV 2023)
- RealPLKSR-LayerNorm (Partial Large Kernel CNNs, CVPR 2024)

All readers verify structure, tensor shapes, and finiteness with zero PyTorch dependency.
"""

from __future__ import annotations

import io
import json
import pickle
import struct
import zipfile
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .model import ModelSpec
from .quicksr import crd_to_dcr


class _FloatStorage:
    """Inert marker for torch.FloatStorage during allowlisted checkpoint reading."""


class _HalfStorage:
    """Inert marker for torch.HalfStorage during allowlisted checkpoint reading."""


@dataclass(frozen=True)
class _Storage:
    dtype: type
    key: str
    size: int


@dataclass(frozen=True)
class _Tensor:
    storage: _Storage
    offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


def _make_tensor(
    storage: _Storage, offset: int, shape: tuple[int, ...], stride: tuple[int, ...], *_rest
) -> _Tensor:
    if (
        not isinstance(storage, _Storage)
        or not isinstance(offset, int)
        or offset < 0
        or not isinstance(shape, tuple)
        or not all(isinstance(d, int) and d > 0 for d in shape)
        or not isinstance(stride, tuple)
        or len(stride) != len(shape)
    ):
        raise ValueError("Invalid tensor metadata in checkpoint")
    return _Tensor(storage, offset, shape, stride)


def _make_parameter(tensor: _Tensor, *_rest) -> _Tensor:
    if not isinstance(tensor, _Tensor):
        raise ValueError("Invalid parameter wrapper in checkpoint")
    return tensor


class _TorchCheckpointUnpickler(pickle.Unpickler):
    def __init__(self, stream: io.BytesIO, *, max_storage_elems: int) -> None:
        super().__init__(stream)
        self._max_storage_elems = max_storage_elems

    def find_class(self, module: str, name: str):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("collections", "defaultdict"): defaultdict,
            ("__builtin__", "dict"): dict,
            ("builtins", "dict"): dict,
            ("torch", "FloatStorage"): _FloatStorage,
            ("torch", "HalfStorage"): _HalfStorage,
            ("torch._utils", "_rebuild_tensor_v2"): _make_tensor,
            ("torch._utils", "_rebuild_parameter"): _make_parameter,
        }
        if (module, name) not in allowed:
            raise ValueError(f"Disallowed checkpoint global: {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, value):
        if not isinstance(value, tuple) or len(value) != 5:
            raise ValueError("Unsupported checkpoint storage record")
        kind, dtype, key, _location, size = value
        if (
            kind != "storage"
            or dtype not in (_FloatStorage, _HalfStorage)
            or not isinstance(key, str)
            or not key.isdecimal()
            or not isinstance(size, int)
            or not 0 < size <= self._max_storage_elems
        ):
            raise ValueError("Unsupported checkpoint tensor storage")
        return _Storage(dtype, key, size)


_SAFETENSORS_DTYPES = {"F32": "<f4", "F16": "<f2", "I32": "<i4", "I64": "<i8"}


def read_safetensors(data: bytes, *, max_bytes: int = 80_000_000) -> dict[str, np.ndarray]:
    """Read a hash-verified safetensors buffer safely into float32 NumPy arrays."""
    if len(data) < 8 or len(data) > max_bytes:
        raise ValueError("Safetensors buffer size out of bounds")
    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len == 0 or header_len > 2_000_000 or 8 + header_len > len(data):
        raise ValueError("Invalid safetensors header length")
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object")
    base = 8 + header_len
    payload_len = len(data) - base
    result: dict[str, np.ndarray] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid safetensors entry for {key}")
        dtype_tag = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if (
            dtype_tag not in _SAFETENSORS_DTYPES
            or not isinstance(shape, list)
            or not all(isinstance(d, int) and d >= 0 for d in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) for o in offsets)
        ):
            raise ValueError(f"Unsupported safetensors metadata for {key}")
        start, end = offsets
        if start < 0 or end < start or end > payload_len:
            raise ValueError(f"Safetensors byte offsets out of bounds for {key}")
        np_dt = np.dtype(_SAFETENSORS_DTYPES[dtype_tag])
        expected_bytes = int(np.prod(shape)) * np_dt.itemsize if shape else np_dt.itemsize
        if end - start != expected_bytes:
            raise ValueError(f"Safetensors byte length mismatch for {key}")
        arr = np.frombuffer(data[base + start : base + end], dtype=np_dt).reshape(shape)
        out = arr.astype(np.float32, copy=True)
        if not np.isfinite(out).all():
            raise ValueError(f"Non-finite weights in safetensors entry {key}")
        result[key] = out
    return result


def read_torch_checkpoint(
    data: bytes,
    *,
    prefer_keys: tuple[str, ...] = ("params_ema", "params", "state_dict"),
    max_bytes: int = 75_000_000,
    max_uncompressed: int = 160_000_000,
    max_storage_elems: int = 20_000_000,
) -> dict[str, np.ndarray]:
    """Read a hash-verified PyTorch ZIP checkpoint safely with allowlisted globals only."""
    if len(data) > max_bytes:
        raise ValueError("Checkpoint exceeds size limit")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(info.file_size for info in archive.infolist()) > max_uncompressed:
            raise ValueError("Decompressed checkpoint exceeds size limit")
        pkl_name = next((n for n in archive.namelist() if n.endswith("data.pkl")), None)
        if pkl_name is None:
            raise ValueError("Checkpoint missing data.pkl")
        prefix = pkl_name.rsplit("/", 1)[0]
        obj = _TorchCheckpointUnpickler(
            io.BytesIO(archive.read(pkl_name)), max_storage_elems=max_storage_elems
        ).load()
        if not isinstance(obj, dict):
            raise ValueError("Checkpoint root must be a dictionary")
        state = obj
        for key in prefer_keys:
            if key in obj and isinstance(obj[key], dict):
                state = obj[key]
                break
        storage_cache: dict[str, bytes] = {}
        result: dict[str, np.ndarray] = {}
        for name, tensor in state.items():
            if not isinstance(tensor, _Tensor):
                continue
            expected_stride = tuple(
                int(np.prod(tensor.shape[i + 1 :])) for i in range(len(tensor.shape))
            )
            if tensor.stride != expected_stride:
                raise ValueError(f"Non-contiguous tensor stride in checkpoint for {name}")
            skey = tensor.storage.key
            if skey not in storage_cache:
                storage_cache[skey] = archive.read(f"{prefix}/data/{skey}")
            dt = "<f2" if tensor.storage.dtype is _HalfStorage else "<f4"
            raw = np.frombuffer(storage_cache[skey], dtype=dt)
            elems = int(np.prod(tensor.shape))
            if tensor.offset + elems > raw.size:
                raise ValueError(f"Tensor slice exceeds storage bounds for {name}")
            arr = raw[tensor.offset : tensor.offset + elems].reshape(tensor.shape)
            out = arr.astype(np.float32, copy=True)
            if not np.isfinite(out).all():
                raise ValueError(f"Non-finite weights in checkpoint for {name}")
            result[name] = out
        if not result:
            raise ValueError("Checkpoint contained no valid tensors")
        return result


# ---------------------------------------------------------------------------
# 1. SPAN (Swift Parameter-free Attention Network, CVPRW 2024 NTIRE 1st Place)
# ---------------------------------------------------------------------------
def collapse_conv3xc(weights: dict[str, np.ndarray], prefix: str) -> tuple[np.ndarray, np.ndarray]:
    """Reparameterize SPAN's 3-layer Conv3XC + 1x1 skip into an exact single 3x3 Conv."""
    w1 = weights[f"{prefix}.conv.0.weight"].astype(np.float64)[:, :, 0, 0]
    b1 = weights[f"{prefix}.conv.0.bias"].astype(np.float64)
    w2 = weights[f"{prefix}.conv.1.weight"].astype(np.float64)
    b2 = weights[f"{prefix}.conv.1.bias"].astype(np.float64)
    w3 = weights[f"{prefix}.conv.2.weight"].astype(np.float64)[:, :, 0, 0]
    b3 = weights[f"{prefix}.conv.2.bias"].astype(np.float64)
    sk_w = weights[f"{prefix}.sk.weight"].astype(np.float64)[:, :, 0, 0]
    sk_b = weights[f"{prefix}.sk.bias"].astype(np.float64)
    w = np.einsum("op,pmkh,mi->oikh", w3, w2, w1)
    b = np.einsum("op,pmkh,m->o", w3, w2, b1) + np.einsum("op,p->o", w3, b2) + b3 + sk_b
    w[:, :, 1, 1] += sk_w
    return w.astype(np.float32), b.astype(np.float32)


def export_span(weights: dict[str, np.ndarray], spec: ModelSpec, path: Path) -> None:
    """Export SPAN with exact float64 Conv3XC fusion and DCR DepthToSpace."""
    required = {
        "conv_1.sk.weight",
        "conv_2.sk.weight",
        "conv_cat.weight",
        "conv_cat.bias",
        "upsampler.0.weight",
        "upsampler.0.bias",
    }
    if not required.issubset(weights):
        raise ValueError("SPAN checkpoint missing required keys")
    if weights["upsampler.0.weight"].shape[0] != 3 * spec.scale * spec.scale:
        raise ValueError("SPAN upsampler channel count does not match scale")

    norm = "no_norm" not in weights
    inits = [
        numpy_helper.from_array(np.array(0.0, np.float32), "minimum"),
        numpy_helper.from_array(np.array(1.0, np.float32), "maximum"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
    ]
    nodes = []
    if norm:
        inits.append(
            numpy_helper.from_array(
                np.array([0.4488, 0.4371, 0.4040], np.float32).reshape(1, 3, 1, 1), "rgb_mean"
            )
        )
        inits.append(numpy_helper.from_array(np.array(255.0, np.float32), "img_range"))
        nodes.append(helper.make_node("Sub", ["input", "rgb_mean"], ["x_centered"]))
        nodes.append(helper.make_node("Mul", ["x_centered", "img_range"], ["x_norm"]))
        previous = "x_norm"
    else:
        previous = "input"

    def _add_conv3xc(inp: str, prefix: str, out_name: str) -> None:
        wt, bt = collapse_conv3xc(weights, prefix)
        inits.append(numpy_helper.from_array(wt, f"{prefix}.weight"))
        inits.append(numpy_helper.from_array(bt, f"{prefix}.bias"))
        nodes.append(
            helper.make_node(
                "Conv", [inp, f"{prefix}.weight", f"{prefix}.bias"], [out_name], pads=[1, 1, 1, 1]
            )
        )

    def _add_silu(inp: str, out_name: str) -> None:
        nodes.append(helper.make_node("Sigmoid", [inp], [f"{out_name}_sig"]))
        nodes.append(helper.make_node("Mul", [inp, f"{out_name}_sig"], [out_name]))

    _add_conv3xc(previous, "conv_1", "out_feat")
    cur = "out_feat"
    out_b1 = ""
    out_b5_2 = ""
    for bi in range(1, 7):
        p = f"block_{bi}"
        _add_conv3xc(cur, f"{p}.c1_r", f"{p}_o1")
        _add_silu(f"{p}_o1", f"{p}_a1")
        _add_conv3xc(f"{p}_a1", f"{p}.c2_r", f"{p}_o2")
        _add_silu(f"{p}_o2", f"{p}_a2")
        _add_conv3xc(f"{p}_a2", f"{p}.c3_r", f"{p}_o3")
        nodes.append(helper.make_node("Sigmoid", [f"{p}_o3"], [f"{p}_sig"]))
        nodes.append(helper.make_node("Sub", [f"{p}_sig", "half"], [f"{p}_att"]))
        nodes.append(helper.make_node("Add", [f"{p}_o3", cur], [f"{p}_sum"]))
        nodes.append(helper.make_node("Mul", [f"{p}_sum", f"{p}_att"], [f"{p}_out"]))
        if bi == 1:
            out_b1 = f"{p}_out"
        if bi == 6:
            # Upstream PyTorch SPAB uses SiLU(inplace=True), mutating out1 -> SiLU(out1).
            out_b5_2 = f"{p}_a1"
        cur = f"{p}_out"

    _add_conv3xc(cur, "conv_2", "out_b6")
    nodes.append(
        helper.make_node("Concat", ["out_feat", "out_b6", out_b1, out_b5_2], ["cat_f"], axis=1)
    )
    inits.append(numpy_helper.from_array(weights["conv_cat.weight"], "conv_cat.weight"))
    inits.append(numpy_helper.from_array(weights["conv_cat.bias"], "conv_cat.bias"))
    nodes.append(
        helper.make_node("Conv", ["cat_f", "conv_cat.weight", "conv_cat.bias"], ["cat_out"])
    )

    uw = crd_to_dcr(weights["upsampler.0.weight"], 3, spec.scale)
    ub = crd_to_dcr(weights["upsampler.0.bias"], 3, spec.scale)
    inits.append(numpy_helper.from_array(uw, "upsampler.weight"))
    inits.append(numpy_helper.from_array(ub, "upsampler.bias"))
    nodes.append(
        helper.make_node(
            "Conv", ["cat_out", "upsampler.weight", "upsampler.bias"], ["up_c"], pads=[1, 1, 1, 1]
        )
    )
    nodes.append(
        helper.make_node("DepthToSpace", ["up_c"], ["up_out"], blocksize=spec.scale, mode="DCR")
    )
    nodes.append(helper.make_node("Clip", ["up_out", "minimum", "maximum"], ["output"]))
    graph = helper.make_graph(
        nodes,
        spec.identifier,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, spec.input_shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, spec.output_shape)],
        inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", spec.opset)], producer_name="npu-sr"
    )
    model.ir_version = 8
    helper.set_model_props(
        model,
        {
            "license": spec.license,
            "version": spec.version,
            "adaptation": "SPAN Conv3XC float64 reparameterization + DCR DepthToSpace",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


# ---------------------------------------------------------------------------
# 2. EDSR-Base (super-image EdsrModel, [0, 1] RGB input/output, Apache-2.0)
# ---------------------------------------------------------------------------
def export_edsr(weights: dict[str, np.ndarray], spec: ModelSpec, path: Path) -> None:
    """Export EDSR-Base (16 residual blocks, 64 channels, ReLU, DCR DepthToSpace)."""
    w = {k.removeprefix("module."): v for k, v in weights.items()}
    if "head.0.weight" not in w or "tail.1.weight" not in w:
        raise ValueError("EDSR checkpoint missing required head/tail weights")
    if spec.scale not in {2, 4}:
        raise ValueError("EDSR exporter supports 2x and 4x scales only")
    n_blocks = sum(1 for k in w if k.startswith("body.") and k.endswith(".body.0.weight"))
    if n_blocks <= 0:
        raise ValueError("EDSR checkpoint contains no residual body blocks")
    n_feats = w["head.0.weight"].shape[0]
    inits = [
        numpy_helper.from_array(np.array(0.0, np.float32), "minimum"),
        numpy_helper.from_array(np.array(1.0, np.float32), "maximum"),
    ]
    nodes = []

    def _add_conv(
        inp: str, wk: str, bk: str, out_name: str, perm_dcr_ch: int | None = None
    ) -> None:
        wt = w[wk].copy()
        bt = w[bk].copy()
        if perm_dcr_ch is not None:
            wt = crd_to_dcr(wt, perm_dcr_ch, 2)
            bt = crd_to_dcr(bt, perm_dcr_ch, 2)
        inits.append(numpy_helper.from_array(wt.astype(np.float32), wk))
        inits.append(numpy_helper.from_array(bt.astype(np.float32), bk))
        nodes.append(helper.make_node("Conv", [inp, wk, bk], [out_name], pads=[1, 1, 1, 1]))

    _add_conv("input", "head.0.weight", "head.0.bias", "head")
    prev = "head"
    for i in range(n_blocks):
        _add_conv(prev, f"body.{i}.body.0.weight", f"body.{i}.body.0.bias", f"b{i}_c0")
        nodes.append(helper.make_node("Relu", [f"b{i}_c0"], [f"b{i}_r0"]))
        _add_conv(f"b{i}_r0", f"body.{i}.body.2.weight", f"body.{i}.body.2.bias", f"b{i}_c2")
        nodes.append(helper.make_node("Add", [f"b{i}_c2", prev], [f"b{i}_out"]))
        prev = f"b{i}_out"
    _add_conv(prev, f"body.{n_blocks}.weight", f"body.{n_blocks}.bias", "body_tail")
    nodes.append(helper.make_node("Add", ["body_tail", "head"], ["res_sum"]))
    prev = "res_sum"
    _add_conv(prev, "tail.0.0.weight", "tail.0.0.bias", "up0_c", perm_dcr_ch=n_feats)
    nodes.append(helper.make_node("DepthToSpace", ["up0_c"], ["up0"], blocksize=2, mode="DCR"))
    prev = "up0"
    if spec.scale == 4:
        _add_conv(prev, "tail.0.2.weight", "tail.0.2.bias", "up1_c", perm_dcr_ch=n_feats)
        nodes.append(helper.make_node("DepthToSpace", ["up1_c"], ["up1"], blocksize=2, mode="DCR"))
        prev = "up1"
    _add_conv(prev, "tail.1.weight", "tail.1.bias", "tail_out")
    nodes.append(helper.make_node("Clip", ["tail_out", "minimum", "maximum"], ["output"]))
    graph = helper.make_graph(
        nodes,
        spec.identifier,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, spec.input_shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, spec.output_shape)],
        inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", spec.opset)], producer_name="npu-sr"
    )
    model.ir_version = 8
    helper.set_model_props(
        model,
        {
            "license": spec.license,
            "version": spec.version,
            "adaptation": "super-image EDSR-Base native [0,1] RGB export with DCR DepthToSpace",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


# ---------------------------------------------------------------------------
# 3. SAFMN / SAFMN-L (ICCV 2023, opset-17 LayerNorm + multi-scale MaxPool)
# ---------------------------------------------------------------------------
def export_safmn(weights: dict[str, np.ndarray], spec: ModelSpec, path: Path) -> None:
    """Export SAFMN / SAFMN-L (requires spatial dims divisible by 8)."""
    if "to_feat.weight" not in weights or "to_img.0.weight" not in weights:
        raise ValueError("SAFMN checkpoint missing required to_feat/to_img weights")
    dim = weights["to_feat.weight"].shape[0]
    if dim % 4 != 0:
        raise ValueError("SAFMN channel dimension must be divisible by 4")
    chunk = dim // 4
    n_blocks = sum(1 for k in weights if k.endswith(".norm1.weight"))
    if n_blocks <= 0:
        raise ValueError("SAFMN checkpoint contains no attention blocks")
    inits = [
        numpy_helper.from_array(np.array(0.0, np.float32), "minimum"),
        numpy_helper.from_array(np.array(1.0, np.float32), "maximum"),
        numpy_helper.from_array(np.array([chunk] * 4, np.int64), "split4"),
        numpy_helper.from_array(np.array([], np.float32), "roi"),
        numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], np.float32), "sc2"),
        numpy_helper.from_array(np.array([1.0, 1.0, 4.0, 4.0], np.float32), "sc4"),
        numpy_helper.from_array(np.array([1.0, 1.0, 8.0, 8.0], np.float32), "sc8"),
        numpy_helper.from_array(np.array(0.70710677, np.float32), "inv_sqrt2"),
        numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
    ]
    nodes = []

    def _add_conv(
        inp: str, wk: str, bk: str, out_name: str, pads: list[int] | None = None, group: int = 1
    ) -> None:
        inits.append(numpy_helper.from_array(weights[wk], wk))
        inits.append(numpy_helper.from_array(weights[bk], bk))
        kw: dict = {}
        if pads:
            kw["pads"] = pads
        if group > 1:
            kw["group"] = group
        nodes.append(helper.make_node("Conv", [inp, wk, bk], [out_name], **kw))

    def _add_ln(inp: str, wk: str, bk: str, out_name: str) -> None:
        inits.append(numpy_helper.from_array(weights[wk], wk))
        inits.append(numpy_helper.from_array(weights[bk], bk))
        nodes.append(helper.make_node("Transpose", [inp], [f"{out_name}_t1"], perm=[0, 2, 3, 1]))
        nodes.append(
            helper.make_node(
                "LayerNormalization",
                [f"{out_name}_t1", wk, bk],
                [f"{out_name}_ln"],
                axis=-1,
                epsilon=1e-6,
            )
        )
        nodes.append(
            helper.make_node("Transpose", [f"{out_name}_ln"], [out_name], perm=[0, 3, 1, 2])
        )

    def _add_gelu(inp: str, out_name: str) -> None:
        nodes.append(helper.make_node("Mul", [inp, "inv_sqrt2"], [f"{out_name}_a"]))
        nodes.append(helper.make_node("Erf", [f"{out_name}_a"], [f"{out_name}_e"]))
        nodes.append(helper.make_node("Add", [f"{out_name}_e", "one"], [f"{out_name}_p"]))
        nodes.append(helper.make_node("Mul", [inp, f"{out_name}_p"], [f"{out_name}_m"]))
        nodes.append(helper.make_node("Mul", [f"{out_name}_m", "half"], [out_name]))

    _add_conv("input", "to_feat.weight", "to_feat.bias", "f0", pads=[1, 1, 1, 1])
    cur = "f0"
    for i in range(n_blocks):
        p = f"feats.{i}"
        _add_ln(cur, f"{p}.norm1.weight", f"{p}.norm1.bias", f"b{i}_n1")
        ch_outs = [f"b{i}_c0", f"b{i}_c1", f"b{i}_c2", f"b{i}_c3"]
        nodes.append(helper.make_node("Split", [f"b{i}_n1", "split4"], ch_outs, axis=1))
        mfr_outs = []
        for lv, ch_in in enumerate(ch_outs):
            if lv == 0:
                _add_conv(
                    ch_in,
                    f"{p}.safm.mfr.0.weight",
                    f"{p}.safm.mfr.0.bias",
                    f"b{i}_m0",
                    pads=[1, 1, 1, 1],
                    group=chunk,
                )
                mfr_outs.append(f"b{i}_m0")
            else:
                k = 2**lv
                nodes.append(
                    helper.make_node(
                        "MaxPool", [ch_in], [f"b{i}_p{lv}"], kernel_shape=[k, k], strides=[k, k]
                    )
                )
                _add_conv(
                    f"b{i}_p{lv}",
                    f"{p}.safm.mfr.{lv}.weight",
                    f"{p}.safm.mfr.{lv}.bias",
                    f"b{i}_m{lv}",
                    pads=[1, 1, 1, 1],
                    group=chunk,
                )
                nodes.append(
                    helper.make_node(
                        "Resize", [f"b{i}_m{lv}", "roi", f"sc{k}"], [f"b{i}_u{lv}"], mode="nearest"
                    )
                )
                mfr_outs.append(f"b{i}_u{lv}")
        nodes.append(helper.make_node("Concat", mfr_outs, [f"b{i}_cat"], axis=1))
        _add_conv(f"b{i}_cat", f"{p}.safm.aggr.weight", f"{p}.safm.aggr.bias", f"b{i}_aggr")
        _add_gelu(f"b{i}_aggr", f"b{i}_g1")
        nodes.append(helper.make_node("Mul", [f"b{i}_g1", f"b{i}_n1"], [f"b{i}_safm"]))
        nodes.append(helper.make_node("Add", [f"b{i}_safm", cur], [f"b{i}_x1"]))

        _add_ln(f"b{i}_x1", f"{p}.norm2.weight", f"{p}.norm2.bias", f"b{i}_n2")
        _add_conv(
            f"b{i}_n2",
            f"{p}.ccm.ccm.0.weight",
            f"{p}.ccm.ccm.0.bias",
            f"b{i}_cc0",
            pads=[1, 1, 1, 1],
        )
        _add_gelu(f"b{i}_cc0", f"b{i}_g2")
        _add_conv(f"b{i}_g2", f"{p}.ccm.ccm.2.weight", f"{p}.ccm.ccm.2.bias", f"b{i}_cc2")
        nodes.append(helper.make_node("Add", [f"b{i}_cc2", f"b{i}_x1"], [f"b{i}_out"]))
        cur = f"b{i}_out"

    nodes.append(helper.make_node("Add", [cur, "f0"], ["body_sum"]))
    uw = crd_to_dcr(weights["to_img.0.weight"], 3, spec.scale)
    ub = crd_to_dcr(weights["to_img.0.bias"], 3, spec.scale)
    inits.append(numpy_helper.from_array(uw, "to_img.weight"))
    inits.append(numpy_helper.from_array(ub, "to_img.bias"))
    nodes.append(
        helper.make_node(
            "Conv", ["body_sum", "to_img.weight", "to_img.bias"], ["up_c"], pads=[1, 1, 1, 1]
        )
    )
    nodes.append(
        helper.make_node("DepthToSpace", ["up_c"], ["up_out"], blocksize=spec.scale, mode="DCR")
    )
    nodes.append(helper.make_node("Clip", ["up_out", "minimum", "maximum"], ["output"]))
    graph = helper.make_graph(
        nodes,
        spec.identifier,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, spec.input_shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, spec.output_shape)],
        inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", max(17, spec.opset))], producer_name="npu-sr"
    )
    model.ir_version = 8
    helper.set_model_props(
        model,
        {
            "license": spec.license,
            "version": spec.version,
            "adaptation": "SAFMN opset-17 LayerNorm + multi-scale MaxPool + DCR DepthToSpace",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


# ---------------------------------------------------------------------------
# 4. RealPLKSR-LayerNorm (CVPR 2024 Partial 17x17 Large Kernel, MIT)
# ---------------------------------------------------------------------------
def export_realplksr_ln(weights: dict[str, np.ndarray], spec: ModelSpec, path: Path) -> None:
    """Export RealPLKSR with LayerNorm (FP16-safe on QNN HTP), 17x17 PLK, Mish, and DCR shuffle."""
    if "feats.0.weight" not in weights:
        raise ValueError("RealPLKSR checkpoint missing feats.0.weight")
    dim = weights["feats.0.weight"].shape[0]
    n_blocks = sum(1 for k in weights if k.endswith(".lk.conv.weight"))
    if n_blocks <= 0 or "feats.1.lk.conv.weight" not in weights:
        raise ValueError("RealPLKSR checkpoint missing partial large-kernel blocks")
    pdim = weights["feats.1.lk.conv.weight"].shape[0]
    ks = weights["feats.1.lk.conv.weight"].shape[2]
    lk_pad = ks // 2
    last_idx = max(int(k.split(".")[1]) for k in weights if k.startswith("feats."))
    if weights[f"feats.{last_idx}.weight"].shape[0] != 3 * spec.scale * spec.scale:
        raise ValueError("RealPLKSR output conv channels do not match scale")

    inits = [
        numpy_helper.from_array(np.array(0.0, np.float32), "minimum"),
        numpy_helper.from_array(np.array(1.0, np.float32), "maximum"),
        numpy_helper.from_array(np.array([pdim, dim - pdim], np.int64), "plk_split"),
        numpy_helper.from_array(np.array([], np.float32), "roi"),
        numpy_helper.from_array(
            np.array([1.0, 1.0, float(spec.scale), float(spec.scale)], np.float32), "sc_near"
        ),
    ]
    nodes = []

    def _add_conv(inp: str, wk: str, bk: str, out_name: str, pad: int = 0) -> None:
        inits.append(numpy_helper.from_array(weights[wk], wk))
        inits.append(numpy_helper.from_array(weights[bk], bk))
        kw = {"pads": [pad, pad, pad, pad]} if pad > 0 else {}
        nodes.append(helper.make_node("Conv", [inp, wk, bk], [out_name], **kw))

    def _add_ln(inp: str, wk: str, bk: str, out_name: str) -> None:
        inits.append(numpy_helper.from_array(weights[wk], wk))
        inits.append(numpy_helper.from_array(weights[bk], bk))
        nodes.append(helper.make_node("Transpose", [inp], [f"{out_name}_t1"], perm=[0, 2, 3, 1]))
        nodes.append(
            helper.make_node(
                "LayerNormalization",
                [f"{out_name}_t1", wk, bk],
                [f"{out_name}_ln"],
                axis=-1,
                epsilon=1e-6,
            )
        )
        nodes.append(
            helper.make_node("Transpose", [f"{out_name}_ln"], [out_name], perm=[0, 3, 1, 2])
        )

    def _add_mish(inp: str, out_name: str) -> None:
        nodes.append(helper.make_node("Softplus", [inp], [f"{out_name}_sp"]))
        nodes.append(helper.make_node("Tanh", [f"{out_name}_sp"], [f"{out_name}_th"]))
        nodes.append(helper.make_node("Mul", [inp, f"{out_name}_th"], [out_name]))

    _add_conv("input", "feats.0.weight", "feats.0.bias", "f0", pad=1)
    cur = "f0"
    for i in range(1, n_blocks + 1):
        p = f"feats.{i}"
        _add_ln(cur, f"{p}.layer_norm.weight", f"{p}.layer_norm.bias", f"b{i}_ln")
        _add_conv(
            f"b{i}_ln",
            f"{p}.channel_mixer.0.weight",
            f"{p}.channel_mixer.0.bias",
            f"b{i}_cm0",
            pad=1,
        )
        _add_mish(f"b{i}_cm0", f"b{i}_mish")
        _add_conv(
            f"b{i}_mish",
            f"{p}.channel_mixer.2.weight",
            f"{p}.channel_mixer.2.bias",
            f"b{i}_cm2",
            pad=1,
        )
        nodes.append(
            helper.make_node("Split", [f"b{i}_cm2", "plk_split"], [f"b{i}_p1", f"b{i}_p2"], axis=1)
        )
        _add_conv(f"b{i}_p1", f"{p}.lk.conv.weight", f"{p}.lk.conv.bias", f"b{i}_lk", pad=lk_pad)
        nodes.append(helper.make_node("Concat", [f"b{i}_lk", f"b{i}_p2"], [f"b{i}_cat"], axis=1))
        _add_conv(f"b{i}_cat", f"{p}.attn.f.0.weight", f"{p}.attn.f.0.bias", f"b{i}_ea_c", pad=1)
        nodes.append(helper.make_node("Sigmoid", [f"b{i}_ea_c"], [f"b{i}_ea_s"]))
        nodes.append(helper.make_node("Mul", [f"b{i}_cat", f"b{i}_ea_s"], [f"b{i}_ea"]))
        _add_conv(f"b{i}_ea", f"{p}.refine.weight", f"{p}.refine.bias", f"b{i}_ref", pad=0)
        nodes.append(helper.make_node("Add", [f"b{i}_ref", cur], [f"b{i}_out"]))
        cur = f"b{i}_out"

    lw = crd_to_dcr(weights[f"feats.{last_idx}.weight"], 3, spec.scale)
    lb = crd_to_dcr(weights[f"feats.{last_idx}.bias"], 3, spec.scale)
    inits.append(numpy_helper.from_array(lw, "last.weight"))
    inits.append(numpy_helper.from_array(lb, "last.bias"))
    nodes.append(
        helper.make_node("Conv", [cur, "last.weight", "last.bias"], ["last_c"], pads=[1, 1, 1, 1])
    )
    nodes.append(
        helper.make_node("DepthToSpace", ["last_c"], ["up_res"], blocksize=spec.scale, mode="DCR")
    )
    nodes.append(helper.make_node("Resize", ["input", "roi", "sc_near"], ["base"], mode="nearest"))
    nodes.append(helper.make_node("Add", ["up_res", "base"], ["out_raw"]))
    nodes.append(helper.make_node("Clip", ["out_raw", "minimum", "maximum"], ["output"]))
    graph = helper.make_graph(
        nodes,
        spec.identifier,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, spec.input_shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, spec.output_shape)],
        inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", max(17, spec.opset))], producer_name="npu-sr"
    )
    model.ir_version = 8
    helper.set_model_props(
        model,
        {
            "license": spec.license,
            "version": spec.version,
            "adaptation": "RealPLKSR-LayerNorm 17x17 PLK + opset-17 LayerNorm + DCR DepthToSpace",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


def export_realplksr_gn(
    weights: dict[str, np.ndarray], spec: ModelSpec, path: Path, *, num_groups: int = 4
) -> None:
    """Export neosr RealPLKSR with QNN-native spatially agnostic GroupNorm decomposition.

    Decomposes GroupNorm(G, C) via Split(G) + per-group ReduceMean/Sub/Mul/Sqrt/Div + Concat
    with zero Reshape ops so fast_graph NHWC specialization works at any resolution. Supports
    1x restoration (DeNoise/DeH264) as well as 2x/4x super-resolution.
    """
    if "feats.0.weight" not in weights:
        raise ValueError("RealPLKSR-GN checkpoint missing feats.0.weight")
    dim = weights["feats.0.weight"].shape[0]
    if dim % num_groups != 0:
        raise ValueError(f"RealPLKSR-GN channels ({dim}) not divisible by {num_groups} groups")
    n_blocks = sum(1 for k in weights if k.endswith(".lk.conv.weight"))
    if n_blocks <= 0 or "feats.1.lk.conv.weight" not in weights:
        raise ValueError("RealPLKSR-GN checkpoint missing partial large-kernel blocks")
    pdim = weights["feats.1.lk.conv.weight"].shape[0]
    ks = weights["feats.1.lk.conv.weight"].shape[2]
    lk_pad = ks // 2
    last_idx = max(int(k.split(".")[1]) for k in weights if k.startswith("feats."))
    if weights[f"feats.{last_idx}.weight"].shape[0] != 3 * spec.scale * spec.scale:
        raise ValueError("RealPLKSR-GN output conv channels do not match scale")

    g_ch = dim // num_groups
    inits = [
        numpy_helper.from_array(np.array(0.0, np.float32), "minimum"),
        numpy_helper.from_array(np.array(1.0, np.float32), "maximum"),
        numpy_helper.from_array(np.array([pdim, dim - pdim], np.int64), "plk_split"),
        numpy_helper.from_array(np.array([g_ch] * num_groups, np.int64), "gn_split"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "gn_axes"),
        numpy_helper.from_array(np.array(1e-5, np.float32), "gn_eps"),
    ]
    if spec.scale > 1:
        inits.extend(
            [
                numpy_helper.from_array(np.array([], np.float32), "roi"),
                numpy_helper.from_array(
                    np.array([1.0, 1.0, float(spec.scale), float(spec.scale)], np.float32),
                    "sc_near",
                ),
            ]
        )
    nodes = []

    def _add_conv(inp: str, wk: str, bk: str, out_name: str, pad: int = 0) -> None:
        inits.append(numpy_helper.from_array(weights[wk].astype(np.float32), wk))
        inits.append(numpy_helper.from_array(weights[bk].astype(np.float32), bk))
        kw = {"pads": [pad, pad, pad, pad]} if pad > 0 else {}
        nodes.append(helper.make_node("Conv", [inp, wk, bk], [out_name], **kw))

    def _add_gn(inp: str, wk: str, bk: str, out_name: str) -> None:
        inits.append(
            numpy_helper.from_array(weights[wk].astype(np.float32).reshape(1, dim, 1, 1), wk)
        )
        inits.append(
            numpy_helper.from_array(weights[bk].astype(np.float32).reshape(1, dim, 1, 1), bk)
        )
        gs = [f"{out_name}_g{g}" for g in range(num_groups)]
        nodes.append(helper.make_node("Split", [inp, "gn_split"], gs, axis=1))
        normed = []
        for gn in gs:
            nodes.append(helper.make_node("ReduceMean", [gn, "gn_axes"], [f"{gn}_m"], keepdims=1))
            nodes.append(helper.make_node("Sub", [gn, f"{gn}_m"], [f"{gn}_d"]))
            nodes.append(helper.make_node("Mul", [f"{gn}_d", f"{gn}_d"], [f"{gn}_sq"]))
            nodes.append(
                helper.make_node("ReduceMean", [f"{gn}_sq", "gn_axes"], [f"{gn}_v"], keepdims=1)
            )
            nodes.append(helper.make_node("Add", [f"{gn}_v", "gn_eps"], [f"{gn}_ve"]))
            nodes.append(helper.make_node("Sqrt", [f"{gn}_ve"], [f"{gn}_st"]))
            nodes.append(helper.make_node("Div", [f"{gn}_d", f"{gn}_st"], [f"{gn}_n"]))
            normed.append(f"{gn}_n")
        nodes.append(helper.make_node("Concat", normed, [f"{out_name}_cat"], axis=1))
        nodes.append(helper.make_node("Mul", [f"{out_name}_cat", wk], [f"{out_name}_mul"]))
        nodes.append(helper.make_node("Add", [f"{out_name}_mul", bk], [out_name]))

    def _add_mish(inp: str, out_name: str) -> None:
        nodes.append(helper.make_node("Softplus", [inp], [f"{out_name}_sp"]))
        nodes.append(helper.make_node("Tanh", [f"{out_name}_sp"], [f"{out_name}_th"]))
        nodes.append(helper.make_node("Mul", [inp, f"{out_name}_th"], [out_name]))

    _add_conv("input", "feats.0.weight", "feats.0.bias", "f0", pad=1)
    cur = "f0"
    for i in range(1, n_blocks + 1):
        p = f"feats.{i}"
        _add_conv(
            cur,
            f"{p}.channel_mixer.0.weight",
            f"{p}.channel_mixer.0.bias",
            f"b{i}_cm0",
            pad=1,
        )
        _add_mish(f"b{i}_cm0", f"b{i}_mish")
        _add_conv(
            f"b{i}_mish",
            f"{p}.channel_mixer.2.weight",
            f"{p}.channel_mixer.2.bias",
            f"b{i}_cm2",
            pad=1,
        )
        nodes.append(
            helper.make_node("Split", [f"b{i}_cm2", "plk_split"], [f"b{i}_p1", f"b{i}_p2"], axis=1)
        )
        _add_conv(f"b{i}_p1", f"{p}.lk.conv.weight", f"{p}.lk.conv.bias", f"b{i}_lk", pad=lk_pad)
        nodes.append(helper.make_node("Concat", [f"b{i}_lk", f"b{i}_p2"], [f"b{i}_cat"], axis=1))
        _add_conv(f"b{i}_cat", f"{p}.attn.f.0.weight", f"{p}.attn.f.0.bias", f"b{i}_ea_c", pad=1)
        nodes.append(helper.make_node("Sigmoid", [f"b{i}_ea_c"], [f"b{i}_ea_s"]))
        nodes.append(helper.make_node("Mul", [f"b{i}_cat", f"b{i}_ea_s"], [f"b{i}_ea"]))
        _add_conv(f"b{i}_ea", f"{p}.refine.weight", f"{p}.refine.bias", f"b{i}_ref", pad=0)
        _add_gn(f"b{i}_ref", f"{p}.norm.weight", f"{p}.norm.bias", f"b{i}_gn")
        nodes.append(helper.make_node("Add", [f"b{i}_gn", cur], [f"b{i}_out"]))
        cur = f"b{i}_out"

    if spec.scale > 1:
        lw = crd_to_dcr(weights[f"feats.{last_idx}.weight"], 3, spec.scale)
        lb = crd_to_dcr(weights[f"feats.{last_idx}.bias"], 3, spec.scale)
        inits.append(numpy_helper.from_array(lw.astype(np.float32), "last.weight"))
        inits.append(numpy_helper.from_array(lb.astype(np.float32), "last.bias"))
        nodes.append(
            helper.make_node(
                "Conv", [cur, "last.weight", "last.bias"], ["last_c"], pads=[1, 1, 1, 1]
            )
        )
        nodes.append(
            helper.make_node(
                "DepthToSpace", ["last_c"], ["up_res"], blocksize=spec.scale, mode="DCR"
            )
        )
        nodes.append(
            helper.make_node("Resize", ["input", "roi", "sc_near"], ["base"], mode="nearest")
        )
        nodes.append(helper.make_node("Add", ["up_res", "base"], ["out_raw"]))
    else:
        _add_conv(cur, f"feats.{last_idx}.weight", f"feats.{last_idx}.bias", "last_c", pad=1)
        nodes.append(helper.make_node("Add", ["last_c", "input"], ["out_raw"]))
    nodes.append(helper.make_node("Clip", ["out_raw", "minimum", "maximum"], ["output"]))
    graph = helper.make_graph(
        nodes,
        spec.identifier,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, spec.input_shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, spec.output_shape)],
        inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", max(18, spec.opset))], producer_name="npu-sr"
    )
    model.ir_version = 9
    helper.set_model_props(
        model,
        {
            "license": spec.license,
            "version": spec.version,
            "adaptation": "RealPLKSR-GN 17x17 PLK + QNN-native GroupNorm decomposition",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
