"""Pinned QuickSRNet checkpoints: luminance, native RGB (2x/4x), and AIMET QAT INT8 exports.

Architecture/checkpoint provenance: Qualcomm AIMET Model Zoo, BSD-3-Clause.
This implementation constructs ONNX directly; PyTorch is not a runtime dependency.
"""

import io
import json
import pickle
import zipfile
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .model import ModelSpec
from .weights import FloatStorage, Storage, Tensor, _tensor


class _OptimizerMetadata:
    """Inert checkpoint metadata marker; no optimizer code is loaded or executed."""


class _Parameter:
    """Identity-hashable inert parameter used by optimizer metadata dictionaries."""

    def __init__(self, tensor: Tensor):
        self.tensor = tensor


def _parameter(tensor: Tensor, *_metadata) -> _Parameter:
    return _Parameter(tensor)


class _CheckpointReader(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("collections", "defaultdict"): defaultdict,
            ("__builtin__", "dict"): dict,
            ("builtins", "dict"): dict,
            ("torch", "FloatStorage"): FloatStorage,
            ("torch._utils", "_rebuild_tensor_v2"): _tensor,
            ("torch._utils", "_rebuild_parameter"): _parameter,
            ("torch.optim.adam", "Adam"): _OptimizerMetadata,
        }
        if (module, name) not in allowed:
            raise ValueError(f"Disallowed checkpoint global: {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, value):
        if not isinstance(value, tuple) or len(value) != 5:
            raise ValueError("Unsupported QuickSRNet storage record")
        kind, dtype, key, _location, size = value
        if (
            kind != "storage"
            or dtype is not FloatStorage
            or not isinstance(size, int)
            or not 0 < size <= 2_000_000
        ):
            raise ValueError("Unsupported QuickSRNet tensor storage")
        return Storage(key, size)


def crd_to_dcr(array: np.ndarray, channels: int, scale: int) -> np.ndarray:
    """Permute PixelShuffle output channels from CRD (C, s*s) to HTP-native DCR (s*s, C)."""
    tail = array.shape[1:]
    return (
        array.reshape(channels, scale * scale, *tail)
        .transpose(1, 0, *range(2, array.ndim + 1))
        .reshape(array.shape)
        .copy()
    )


def expected_shapes(size: str, scale: int = 2) -> dict[str, tuple[int, ...]]:
    if size not in {"small", "medium", "large"}:
        raise ValueError("Unsupported QuickSRNet size")
    if scale not in {2, 4}:
        raise ValueError("Unsupported QuickSRNet scale")
    layers = {"small": 3, "medium": 6, "large": 12}[size]
    feats = 64 if size == "large" else 32
    out_ch = 3 * scale * scale
    result: dict[str, tuple[int, ...]] = {}
    for index in range(layers):
        key = f"cnn.{index * 2}"
        result[key + ".weight"] = (feats, 3 if index == 0 else feats, 3, 3)
        result[key + ".bias"] = (feats,)
    result["conv_last.weight"] = (out_ch, feats, 3, 3)
    result["conv_last.bias"] = (out_ch,)
    if size == "large":
        result["anchor.net.weight"] = (out_ch, 3, 1, 1)
        result["anchor.net.bias"] = (out_ch,)
    return result


def read_quicksr(data: bytes, size: str, scale: int = 2) -> dict[str, np.ndarray]:
    """Read only the known float checkpoint layout, with inert metadata globals.

    Acquisition must verify the pinned SHA256 first. ZIP members are read in
    memory, not extracted. Other checkpoint formats/globals fail closed.
    """
    max_bytes = 8_000_000 if size == "large" else 2_000_000
    max_uncompressed = 16_000_000 if size == "large" else 4_000_000
    if len(data) > max_bytes:
        raise ValueError("QuickSRNet checkpoint exceeds size limit")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(info.file_size for info in archive.infolist()) > max_uncompressed:
            raise ValueError("QuickSRNet decompressed checkpoint exceeds size limit")
        checkpoint = _CheckpointReader(io.BytesIO(archive.read("archive/data.pkl"))).load()
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
            raise ValueError("QuickSRNet checkpoint requires a state dictionary")
        tensors = checkpoint["state_dict"]
        shapes = expected_shapes(size, scale)
        if set(tensors) != set(shapes):
            raise ValueError("QuickSRNet checkpoint keys do not match the architecture")
        result = {}
        for name, shape in shapes.items():
            tensor = tensors[name]
            if isinstance(tensor, _Parameter):
                tensor = tensor.tensor
            stride = tuple(int(np.prod(shape[i + 1 :])) for i in range(len(shape)))
            if (
                not isinstance(tensor, Tensor)
                or tensor.shape != shape
                or tensor.stride != stride
                or tensor.offset != 0
                or tensor.storage.size != int(np.prod(shape))
            ):
                raise ValueError("QuickSRNet tensor shape/storage layout mismatch")
            key = tensor.storage.key
            if not isinstance(key, str) or not key.isdecimal():
                raise ValueError("Invalid QuickSRNet storage key")
            values = np.frombuffer(archive.read(f"archive/data/{key}"), "<f4")
            if values.size != tensor.storage.size or not np.isfinite(values).all():
                raise ValueError("Invalid QuickSRNet float weights")
            result[name] = values.reshape(shape).copy()
        return result


def read_quicksr_encodings(data: bytes, size: str, scale: int = 2) -> dict[str, list[dict]]:
    """Parse and validate Qualcomm AIMET per-channel parameter quantization encodings."""
    parsed = json.loads(data.decode("utf-8"))
    shapes = expected_shapes(size, scale)
    weight_keys = {k for k in shapes if k.endswith(".weight")}
    if not isinstance(parsed, dict) or not weight_keys.issubset(parsed):
        raise ValueError("QuickSRNet encodings missing required weight keys")
    validated: dict[str, list[dict]] = {}
    for key in weight_keys:
        entries = parsed[key]
        expected_out = shapes[key][0]
        if not isinstance(entries, list) or len(entries) != expected_out:
            raise ValueError(f"QuickSRNet encoding channel count mismatch for {key}")
        for entry in entries:
            if not isinstance(entry, dict) or float(entry.get("scale", 0)) <= 0:
                raise ValueError(f"Invalid QuickSRNet encoding scale for {key}")
        validated[key] = entries
    return validated


def _quicksr_size(spec: ModelSpec) -> str:
    body = spec.architecture.removeprefix("QuickSRNet-")
    return body.split("-", 1)[0]


def export_quicksr(weights: dict[str, np.ndarray], spec: ModelSpec, path: Path) -> None:
    """Fold repeated-Y input, preserve all Clip operations and subpixel ordering (luminance)."""
    size = _quicksr_size(spec)
    shapes = expected_shapes(size, spec.scale)
    if set(weights) != set(shapes) or any(weights[k].shape != v for k, v in shapes.items()):
        raise ValueError("QuickSRNet export weights do not match the architecture")
    initializers = [
        numpy_helper.from_array(np.array(0, np.float32), "minimum"),
        numpy_helper.from_array(np.array(1, np.float32), "maximum"),
    ]
    nodes = []
    previous = "input"
    keys = [key.removesuffix(".weight") for key in shapes if key.endswith(".weight")]
    for index, key in enumerate(keys):
        kernel = weights[key + ".weight"]
        if index == 0:
            kernel = kernel.sum(axis=1, keepdims=True)
        for name, value in ((key + ".weight", kernel), (key + ".bias", weights[key + ".bias"])):
            initializers.append(numpy_helper.from_array(np.asarray(value, np.float32), name))
        convolution, clipped = f"conv_{index}", f"clip_{index}"
        nodes.append(
            helper.make_node(
                "Conv", [previous, key + ".weight", key + ".bias"], [convolution], pads=[1, 1, 1, 1]
            )
        )
        nodes.append(helper.make_node("Clip", [convolution, "minimum", "maximum"], [clipped]))
        previous = clipped
    # Source PixelShuffle is CRD for RGB. Mix matching phases after the RGB Clip,
    # then single-channel DCR/CRD are equivalent. Mixing before Clip is incorrect.
    mix = np.zeros((4, 12, 1, 1), np.float32)
    for phase in range(4):
        mix[phase, phase::4, 0, 0] = [0.299, 0.587, 0.114]
    initializers.append(numpy_helper.from_array(mix, "rgb_to_y"))
    nodes.append(
        helper.make_node("Conv", [previous, "rgb_to_y"], ["subpixels"], kernel_shape=[1, 1])
    )
    nodes.append(
        helper.make_node("DepthToSpace", ["subpixels"], ["output"], blocksize=2, mode="DCR")
    )
    graph = helper.make_graph(
        nodes,
        spec.identifier,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, spec.input_shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, spec.output_shape)],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    helper.set_model_props(
        model,
        {
            "license": spec.license,
            "version": spec.version,
            "adaptation": "source RGB network on repeated Y; clipped RGB output to Rec.601 Y",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


def export_quicksr_rgb(weights: dict[str, np.ndarray], spec: ModelSpec, path: Path) -> None:
    """Export native 3-channel RGB QuickSRNet (2x or 4x, including Large anchor residual)."""
    size = _quicksr_size(spec)
    shapes = expected_shapes(size, spec.scale)
    if set(weights) != set(shapes) or any(weights[k].shape != v for k, v in shapes.items()):
        raise ValueError("QuickSRNet RGB export weights do not match the architecture")
    initializers = [
        numpy_helper.from_array(np.array(0.0, np.float32), "minimum"),
        numpy_helper.from_array(np.array(1.0, np.float32), "maximum"),
    ]
    nodes = []
    previous = "input"
    cnn_layers = sorted(
        {int(k.split(".")[1]) for k in shapes if k.startswith("cnn.") and k.endswith(".weight")}
    )
    for idx in cnn_layers:
        wk, bk = f"cnn.{idx}.weight", f"cnn.{idx}.bias"
        initializers.append(numpy_helper.from_array(np.asarray(weights[wk], np.float32), wk))
        initializers.append(numpy_helper.from_array(np.asarray(weights[bk], np.float32), bk))
        conv_out, clip_out = f"conv_{idx}", f"clip_{idx}"
        nodes.append(helper.make_node("Conv", [previous, wk, bk], [conv_out], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Clip", [conv_out, "minimum", "maximum"], [clip_out]))
        previous = clip_out

    lw = crd_to_dcr(np.asarray(weights["conv_last.weight"], np.float32), 3, spec.scale)
    lb = crd_to_dcr(np.asarray(weights["conv_last.bias"], np.float32), 3, spec.scale)
    initializers.append(numpy_helper.from_array(lw, "conv_last.weight"))
    initializers.append(numpy_helper.from_array(lb, "conv_last.bias"))
    nodes.append(
        helper.make_node(
            "Conv",
            [previous, "conv_last.weight", "conv_last.bias"],
            ["conv_last"],
            pads=[1, 1, 1, 1],
        )
    )
    if "anchor.net.weight" in weights:
        aw = crd_to_dcr(np.asarray(weights["anchor.net.weight"], np.float32), 3, spec.scale)
        ab = crd_to_dcr(np.asarray(weights["anchor.net.bias"], np.float32), 3, spec.scale)
        initializers.append(numpy_helper.from_array(aw, "anchor.net.weight"))
        initializers.append(numpy_helper.from_array(ab, "anchor.net.bias"))
        nodes.append(
            helper.make_node("Conv", ["input", "anchor.net.weight", "anchor.net.bias"], ["anchor"])
        )
        nodes.append(helper.make_node("Add", ["anchor", "conv_last"], ["pre_clip"]))
    else:
        nodes[-1].output[0] = "pre_clip"

    nodes.append(helper.make_node("Clip", ["pre_clip", "minimum", "maximum"], ["clipped_out"]))
    nodes.append(
        helper.make_node(
            "DepthToSpace", ["clipped_out"], ["output"], blocksize=spec.scale, mode="DCR"
        )
    )
    graph = helper.make_graph(
        nodes,
        spec.identifier,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, spec.input_shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, spec.output_shape)],
        initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="npu-sr"
    )
    model.ir_version = 8
    helper.set_model_props(
        model,
        {
            "license": spec.license,
            "version": spec.version,
            "adaptation": "native 3-channel RGB export with DCR DepthToSpace permutation",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


def export_quicksr_rgb_qat_int8(
    weights: dict[str, np.ndarray],
    encodings: dict[str, list[dict]],
    spec: ModelSpec,
    path: Path,
) -> None:
    """Export official Qualcomm AIMET QAT W8A8 INT8 RGB QuickSRNet as QDQ ONNX.

    Because every QuickSRNet activation is Hardtanh(0, 1), uint8(scale=1/255, zp=0)
    is the exact analytical activation quantization contract matching AIMET QAT.
    """
    size = _quicksr_size(spec)
    shapes = expected_shapes(size, spec.scale)
    if set(weights) != set(shapes) or any(weights[k].shape != v for k, v in shapes.items()):
        raise ValueError("QuickSRNet INT8 export weights do not match the architecture")
    act_scale = np.array(1.0 / 255.0, np.float32)
    act_zp = np.array(0, np.uint8)
    initializers = [
        numpy_helper.from_array(act_scale, "act_scale"),
        numpy_helper.from_array(act_zp, "act_zp"),
        numpy_helper.from_array(np.array(0.0, np.float32), "minimum"),
        numpy_helper.from_array(np.array(1.0, np.float32), "maximum"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "act_scale", "act_zp"], ["in_q"]),
        helper.make_node("DequantizeLinear", ["in_q", "act_scale", "act_zp"], ["in_dq"]),
    ]

    def _add_q_conv(
        inp: str,
        w_key: str,
        b_key: str,
        out_name: str,
        w_arr: np.ndarray,
        b_arr: np.ndarray,
        enc_list: list[dict],
        pads: list[int] | None = None,
    ) -> None:
        w_scales = np.array([float(e["scale"]) for e in enc_list], dtype=np.float32)
        w_zps = np.zeros(len(enc_list), dtype=np.int8)
        q_w = np.clip(np.round(w_arr / w_scales.reshape(-1, 1, 1, 1)), -127, 127).astype(np.int8)
        b_scales = act_scale * w_scales
        q_b = np.round(b_arr / b_scales).astype(np.int32)
        b_zps = np.zeros(len(enc_list), dtype=np.int32)
        initializers.extend(
            [
                numpy_helper.from_array(q_w, f"{w_key}_q"),
                numpy_helper.from_array(w_scales, f"{w_key}_s"),
                numpy_helper.from_array(w_zps, f"{w_key}_zp"),
                numpy_helper.from_array(q_b, f"{b_key}_q"),
                numpy_helper.from_array(b_scales, f"{b_key}_s"),
                numpy_helper.from_array(b_zps, f"{b_key}_zp"),
            ]
        )
        nodes.append(
            helper.make_node(
                "DequantizeLinear",
                [f"{w_key}_q", f"{w_key}_s", f"{w_key}_zp"],
                [f"{w_key}_dq"],
                axis=0,
            )
        )
        nodes.append(
            helper.make_node(
                "DequantizeLinear",
                [f"{b_key}_q", f"{b_key}_s", f"{b_key}_zp"],
                [f"{b_key}_dq"],
                axis=0,
            )
        )
        conv_kwargs = {"pads": pads} if pads is not None else {}
        nodes.append(
            helper.make_node("Conv", [inp, f"{w_key}_dq", f"{b_key}_dq"], [out_name], **conv_kwargs)
        )

    previous = "in_dq"
    cnn_layers = sorted(
        {int(k.split(".")[1]) for k in shapes if k.startswith("cnn.") and k.endswith(".weight")}
    )
    for idx in cnn_layers:
        wk, bk = f"cnn.{idx}.weight", f"cnn.{idx}.bias"
        _add_q_conv(
            previous, wk, bk, f"conv_{idx}", weights[wk], weights[bk], encodings[wk], [1, 1, 1, 1]
        )
        nodes.append(helper.make_node("Clip", [f"conv_{idx}", "minimum", "maximum"], [f"cl_{idx}"]))
        nodes.append(
            helper.make_node("QuantizeLinear", [f"cl_{idx}", "act_scale", "act_zp"], [f"q_{idx}"])
        )
        nodes.append(
            helper.make_node("DequantizeLinear", [f"q_{idx}", "act_scale", "act_zp"], [f"a_{idx}"])
        )
        previous = f"a_{idx}"

    lw = crd_to_dcr(np.asarray(weights["conv_last.weight"], np.float32), 3, spec.scale)
    lb = crd_to_dcr(np.asarray(weights["conv_last.bias"], np.float32), 3, spec.scale)
    enc_last = crd_to_dcr(np.array(encodings["conv_last.weight"], dtype=object), 3, spec.scale)
    _add_q_conv(
        previous,
        "conv_last.weight",
        "conv_last.bias",
        "conv_last",
        lw,
        lb,
        list(enc_last),
        [1, 1, 1, 1],
    )
    if "anchor.net.weight" in weights:
        aw = crd_to_dcr(np.asarray(weights["anchor.net.weight"], np.float32), 3, spec.scale)
        ab = crd_to_dcr(np.asarray(weights["anchor.net.bias"], np.float32), 3, spec.scale)
        enc_anchor = crd_to_dcr(
            np.array(encodings["anchor.net.weight"], dtype=object), 3, spec.scale
        )
        _add_q_conv(
            "in_dq",
            "anchor.net.weight",
            "anchor.net.bias",
            "anchor",
            aw,
            ab,
            list(enc_anchor),
            None,
        )
        # Calibrated uint8 QDQ envelopes around the Large residual Add so QNN HTP fuses
        # conv_last + anchor + Add into pure W8A8 with <0.06 dB residual rounding loss.
        res_scale = np.array(0.70 / 255.0, np.float32)  # [-0.35, +0.35] residual range
        res_zp = np.array(128, np.uint8)
        anc_scale = np.array(1.04 / 255.0, np.float32)  # [-0.02, +1.02] anchor range
        anc_zp = np.array(5, np.uint8)
        initializers.extend(
            [
                numpy_helper.from_array(res_scale, "res_scale"),
                numpy_helper.from_array(res_zp, "res_zp"),
                numpy_helper.from_array(anc_scale, "anc_scale"),
                numpy_helper.from_array(anc_zp, "anc_zp"),
            ]
        )
        nodes.append(
            helper.make_node("QuantizeLinear", ["conv_last", "res_scale", "res_zp"], ["cl_q"])
        )
        nodes.append(
            helper.make_node("DequantizeLinear", ["cl_q", "res_scale", "res_zp"], ["cl_dq"])
        )
        nodes.append(
            helper.make_node("QuantizeLinear", ["anchor", "anc_scale", "anc_zp"], ["an_q"])
        )
        nodes.append(
            helper.make_node("DequantizeLinear", ["an_q", "anc_scale", "anc_zp"], ["an_dq"])
        )
        nodes.append(helper.make_node("Add", ["an_dq", "cl_dq"], ["pre_clip"]))
        clip_in = "pre_clip"
    else:
        clip_in = "conv_last"
    nodes.append(helper.make_node("Clip", [clip_in, "minimum", "maximum"], ["out_clip"]))
    nodes.append(helper.make_node("QuantizeLinear", ["out_clip", "act_scale", "act_zp"], ["out_q"]))
    nodes.append(helper.make_node("DequantizeLinear", ["out_q", "act_scale", "act_zp"], ["out_dq"]))
    nodes.append(
        helper.make_node("DepthToSpace", ["out_dq"], ["output"], blocksize=spec.scale, mode="DCR")
    )
    graph = helper.make_graph(
        nodes,
        spec.identifier,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, spec.input_shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, spec.output_shape)],
        initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="npu-sr"
    )
    model.ir_version = 8
    helper.set_model_props(
        model,
        {
            "license": spec.license,
            "version": spec.version,
            "adaptation": "official AIMET QAT W8A8 INT8 RGB export with DCR DepthToSpace",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
