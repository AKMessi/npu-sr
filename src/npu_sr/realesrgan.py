"""Pinned Real-ESRGAN Compact v3 (SRVGGNetCompact) checkpoint reader & ONNX exporter.

Architecture/checkpoint provenance: xinntao/Real-ESRGAN v0.2.5.0, BSD-3-Clause.
Constructs static ONNX graphs directly via NumPy; PyTorch is not a runtime dependency.
"""

import io
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .model import ModelSpec
from .quicksr import crd_to_dcr
from .weights import FloatStorage, Storage, Tensor, _tensor


class _SRVGGReader(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): FloatStorage,
            ("torch._utils", "_rebuild_tensor_v2"): _tensor,
        }
        if (module, name) not in allowed:
            raise ValueError(f"Disallowed Real-ESRGAN checkpoint global: {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, value):
        if not isinstance(value, tuple) or len(value) != 5:
            raise ValueError("Unsupported Real-ESRGAN storage record")
        kind, dtype, key, _location, size = value
        if (
            kind != "storage"
            or dtype is not FloatStorage
            or not isinstance(size, int)
            or not 0 < size <= 2_000_000
        ):
            raise ValueError("Unsupported Real-ESRGAN tensor storage")
        return Storage(key, size)


def expected_srvgg_shapes(num_conv: int, scale: int = 4, num_feat: int = 64) -> dict[str, tuple]:
    """Exact SRVGGNetCompact parameter shapes: conv0+prelu + num_conv*(conv+prelu) + conv_last."""
    if num_conv not in {16, 32} or scale not in {2, 4}:
        raise ValueError("Unsupported SRVGGNetCompact configuration")
    shapes: dict[str, tuple[int, ...]] = {}
    for pair in range(num_conv + 1):
        ci, pi = pair * 2, pair * 2 + 1
        in_ch = 3 if pair == 0 else num_feat
        shapes[f"body.{ci}.weight"] = (num_feat, in_ch, 3, 3)
        shapes[f"body.{ci}.bias"] = (num_feat,)
        shapes[f"body.{pi}.weight"] = (num_feat,)
    last = (num_conv + 1) * 2
    out_ch = 3 * scale * scale
    shapes[f"body.{last}.weight"] = (out_ch, num_feat, 3, 3)
    shapes[f"body.{last}.bias"] = (out_ch,)
    return shapes


def read_srvgg(data: bytes, num_conv: int, scale: int = 4) -> dict[str, np.ndarray]:
    """Read a hash-verified Real-ESRGAN Compact v3 ZIP checkpoint safely without PyTorch."""
    if len(data) > 8_000_000:
        raise ValueError("Real-ESRGAN checkpoint exceeds size limit")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(info.file_size for info in archive.infolist()) > 16_000_000:
            raise ValueError("Real-ESRGAN decompressed checkpoint exceeds size limit")
        pkl_name = next((n for n in archive.namelist() if n.endswith("data.pkl")), None)
        if pkl_name is None:
            raise ValueError("Real-ESRGAN checkpoint missing data.pkl")
        prefix = pkl_name.rsplit("/", 1)[0]
        obj = _SRVGGReader(io.BytesIO(archive.read(pkl_name))).load()
        if not isinstance(obj, dict) or not isinstance(obj.get("params"), dict):
            raise ValueError("Real-ESRGAN checkpoint requires a params dictionary")
        tensors = obj["params"]
        shapes = expected_srvgg_shapes(num_conv, scale)
        if set(tensors) != set(shapes):
            raise ValueError("Real-ESRGAN checkpoint keys do not match SRVGGNetCompact")
        result = {}
        for name, shape in shapes.items():
            tensor = tensors[name]
            stride = tuple(int(np.prod(shape[i + 1 :])) for i in range(len(shape)))
            if (
                not isinstance(tensor, Tensor)
                or tensor.shape != shape
                or tensor.stride != stride
                or tensor.offset != 0
                or tensor.storage.size != int(np.prod(shape))
            ):
                raise ValueError(f"Real-ESRGAN tensor shape/storage mismatch for {name}")
            key = tensor.storage.key
            if not isinstance(key, str) or not key.isdecimal():
                raise ValueError("Invalid Real-ESRGAN storage key")
            values = np.frombuffer(archive.read(f"{prefix}/data/{key}"), "<f4")
            if values.size != tensor.storage.size or not np.isfinite(values).all():
                raise ValueError(f"Invalid Real-ESRGAN float weights for {name}")
            result[name] = values.reshape(shape).copy()
        return result


def blend_srvgg_weights(
    base: dict[str, np.ndarray], wdn: dict[str, np.ndarray], denoise_strength: float
) -> dict[str, np.ndarray]:
    """Deep Network Interpolation (DNI) between general and WDN checkpoints.

    denoise_strength=0.0 returns pure general restoration; 1.0 returns full WDN denoise.
    """
    if not 0.0 <= denoise_strength <= 1.0:
        raise ValueError("denoise_strength must be between 0.0 and 1.0")
    if set(base) != set(wdn):
        raise ValueError("DNI weight dictionaries must have matching keys")
    alpha = float(denoise_strength)
    return {key: ((1.0 - alpha) * base[key] + alpha * wdn[key]).astype(np.float32) for key in base}


def export_srvgg(
    weights: dict[str, np.ndarray],
    spec: ModelSpec,
    path: Path,
    *,
    num_conv: int,
    adaptation: str = "native 3-channel RGB SRVGGNetCompact export with DCR DepthToSpace",
) -> None:
    """Export SRVGGNetCompact (Conv+PReLU body + DCR PixelShuffle + nearest skip + Clip)."""
    shapes = expected_srvgg_shapes(num_conv, spec.scale)
    if set(weights) != set(shapes) or any(weights[k].shape != v for k, v in shapes.items()):
        raise ValueError("Real-ESRGAN export weights do not match SRVGGNetCompact")
    initializers = [
        numpy_helper.from_array(np.array(0.0, np.float32), "minimum"),
        numpy_helper.from_array(np.array(1.0, np.float32), "maximum"),
        numpy_helper.from_array(np.array([], np.float32), "resize_roi"),
        numpy_helper.from_array(
            np.array([1.0, 1.0, float(spec.scale), float(spec.scale)], np.float32),
            "resize_scales",
        ),
    ]
    nodes = []
    previous = "input"
    for pair in range(num_conv + 1):
        ci, pi = pair * 2, pair * 2 + 1
        wk, bk, pk = f"body.{ci}.weight", f"body.{ci}.bias", f"body.{pi}.weight"
        initializers.append(numpy_helper.from_array(np.asarray(weights[wk], np.float32), wk))
        initializers.append(numpy_helper.from_array(np.asarray(weights[bk], np.float32), bk))
        initializers.append(
            numpy_helper.from_array(np.asarray(weights[pk], np.float32).reshape(-1, 1, 1), pk)
        )
        nodes.append(
            helper.make_node("Conv", [previous, wk, bk], [f"conv_{ci}"], pads=[1, 1, 1, 1])
        )
        nodes.append(helper.make_node("PRelu", [f"conv_{ci}", pk], [f"prelu_{pi}"]))
        previous = f"prelu_{pi}"

    last = (num_conv + 1) * 2
    lw = crd_to_dcr(np.asarray(weights[f"body.{last}.weight"], np.float32), 3, spec.scale)
    lb = crd_to_dcr(np.asarray(weights[f"body.{last}.bias"], np.float32), 3, spec.scale)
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
    nodes.append(
        helper.make_node(
            "DepthToSpace", ["conv_last"], ["upsampled"], blocksize=spec.scale, mode="DCR"
        )
    )
    nodes.append(
        helper.make_node(
            "Resize", ["input", "resize_roi", "resize_scales"], ["base"], mode="nearest"
        )
    )
    nodes.append(helper.make_node("Add", ["upsampled", "base"], ["residual_sum"]))
    nodes.append(helper.make_node("Clip", ["residual_sum", "minimum", "maximum"], ["output"]))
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
            "adaptation": adaptation,
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
