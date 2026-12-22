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


def expected_rrdb_shapes(
    num_block: int, scale: int = 4, num_feat: int = 64, num_grow_ch: int = 32
) -> dict[str, tuple[int, ...]]:
    """Exact RRDBNet parameter shapes for RealESRGAN x2plus, x4plus, x4plus_anime_6B, RealESRNet."""
    if num_block not in {6, 23} or scale not in {2, 4}:
        raise ValueError("Unsupported RRDBNet configuration")
    in_ch = 12 if scale == 2 else 3
    shapes: dict[str, tuple[int, ...]] = {
        "conv_first.weight": (num_feat, in_ch, 3, 3),
        "conv_first.bias": (num_feat,),
        "conv_body.weight": (num_feat, num_feat, 3, 3),
        "conv_body.bias": (num_feat,),
        "conv_up1.weight": (num_feat, num_feat, 3, 3),
        "conv_up1.bias": (num_feat,),
        "conv_up2.weight": (num_feat, num_feat, 3, 3),
        "conv_up2.bias": (num_feat,),
        "conv_hr.weight": (num_feat, num_feat, 3, 3),
        "conv_hr.bias": (num_feat,),
        "conv_last.weight": (3, num_feat, 3, 3),
        "conv_last.bias": (3,),
    }
    for bi in range(num_block):
        for rdb in range(1, 4):
            p = f"body.{bi}.rdb{rdb}"
            for ci in range(1, 5):
                cin = num_feat + (ci - 1) * num_grow_ch
                shapes[f"{p}.conv{ci}.weight"] = (num_grow_ch, cin, 3, 3)
                shapes[f"{p}.conv{ci}.bias"] = (num_grow_ch,)
            shapes[f"{p}.conv5.weight"] = (num_feat, num_feat + 4 * num_grow_ch, 3, 3)
            shapes[f"{p}.conv5.bias"] = (num_feat,)
    return shapes


def remap_old_esrgan_keys(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map legacy ESRGAN safetensors keys (model.0 / model.1.sub.N.RDBk) to RRDBNet keys."""
    if "conv_first.weight" in weights:
        return weights
    import re

    mapped: dict[str, np.ndarray] = {}
    simple = {
        "model.0": "conv_first",
        "model.1.sub.23": "conv_body",
        "model.3": "conv_up1",
        "model.6": "conv_up2",
        "model.8": "conv_hr",
        "model.10": "conv_last",
    }
    for key, val in weights.items():
        match = re.fullmatch(r"model\.1\.sub\.(\d+)\.RDB(\d+)\.conv(\d+)\.0\.(weight|bias)", key)
        if match:
            bi, rdb, ci, kind = match.groups()
            mapped[f"body.{bi}.rdb{rdb}.conv{ci}.{kind}"] = val
            continue
        matched = False
        for prefix, dst in simple.items():
            if key.startswith(prefix + "."):
                mapped[dst + key[len(prefix) :]] = val
                matched = True
                break
        if not matched:
            raise ValueError(f"Unexpected legacy ESRGAN weight key: {key}")
    return mapped


def read_rrdb_safetensors(data: bytes, num_block: int, scale: int = 4) -> dict[str, np.ndarray]:
    """Read a hash-verified safetensors RRDBNet checkpoint (modern or legacy ESRGAN layout)."""
    from .sota_models import read_safetensors

    tensors = remap_old_esrgan_keys(read_safetensors(data))
    shapes = expected_rrdb_shapes(num_block, scale)
    if set(tensors) != set(shapes) or any(tensors[k].shape != v for k, v in shapes.items()):
        raise ValueError("Safetensors checkpoint keys/shapes do not match RRDBNet")
    return tensors


def read_rrdb(data: bytes, num_block: int, scale: int = 4) -> dict[str, np.ndarray]:
    """Read a hash-verified Real-ESRGAN RRDBNet checkpoint safely without PyTorch."""
    from .sota_models import read_torch_checkpoint

    tensors = read_torch_checkpoint(
        data,
        prefer_keys=("params_ema", "params"),
        max_bytes=75_000_000,
        max_uncompressed=160_000_000,
        max_storage_elems=20_000_000,
    )
    shapes = expected_rrdb_shapes(num_block, scale)
    if set(tensors) != set(shapes) or any(tensors[k].shape != v for k, v in shapes.items()):
        raise ValueError("Real-ESRGAN checkpoint keys/shapes do not match RRDBNet")
    return tensors


def export_rrdb(
    weights: dict[str, np.ndarray],
    spec: ModelSpec,
    path: Path,
    *,
    num_block: int,
    adaptation: str = "native 3-channel RGB RRDBNet export with QNN-native PRelu(0.2)",
) -> None:
    """Export RRDBNet (6-block anime or 23-block x2plus/x4plus/ESRNet) for QNN HTP."""
    shapes = expected_rrdb_shapes(num_block, spec.scale)
    if set(weights) != set(shapes) or any(weights[k].shape != v for k, v in shapes.items()):
        raise ValueError("Real-ESRGAN RRDBNet export weights do not match architecture")
    inits = [
        numpy_helper.from_array(np.array(0.0, np.float32), "minimum"),
        numpy_helper.from_array(np.array(1.0, np.float32), "maximum"),
        numpy_helper.from_array(np.array(0.2, np.float32), "res_scale"),
        numpy_helper.from_array(np.full((32, 1, 1), 0.2, np.float32), "slope32"),
        numpy_helper.from_array(np.full((64, 1, 1), 0.2, np.float32), "slope64"),
        numpy_helper.from_array(np.array([], np.float32), "roi"),
        numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], np.float32), "sc2"),
    ]
    nodes = []
    if spec.scale == 2:
        # ONNX SpaceToDepth(2) produces DCR channel order (s*s, C); PyTorch pixel_unshuffle(2)
        # produces CRD (C, s*s). Permute conv_first input channels CRD -> DCR identically.
        nodes.append(helper.make_node("SpaceToDepth", ["input"], ["unshuffled"], blocksize=2))
        cf_w = (
            weights["conv_first.weight"]
            .reshape(64, 3, 4, 3, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(64, 12, 3, 3)
            .copy()
        )
        first_in = "unshuffled"
    else:
        cf_w = weights["conv_first.weight"]
        first_in = "input"
    inits.append(numpy_helper.from_array(cf_w.astype(np.float32), "conv_first.weight"))
    inits.append(
        numpy_helper.from_array(weights["conv_first.bias"].astype(np.float32), "conv_first.bias")
    )
    nodes.append(
        helper.make_node(
            "Conv", [first_in, "conv_first.weight", "conv_first.bias"], ["feat0"], pads=[1, 1, 1, 1]
        )
    )

    def _add_conv(inp: str, wk: str, bk: str, out_name: str, scale_w: float = 1.0) -> None:
        wt = weights[wk] * scale_w if scale_w != 1.0 else weights[wk]
        bt = weights[bk] * scale_w if scale_w != 1.0 else weights[bk]
        inits.append(numpy_helper.from_array(wt.astype(np.float32), wk))
        inits.append(numpy_helper.from_array(bt.astype(np.float32), bk))
        nodes.append(helper.make_node("Conv", [inp, wk, bk], [out_name], pads=[1, 1, 1, 1]))

    cur = "feat0"
    for bi in range(num_block):
        r_cur = cur
        for rdb in range(1, 4):
            p = f"body.{bi}.rdb{rdb}"
            tag = f"b{bi}_r{rdb}"
            _add_conv(r_cur, f"{p}.conv1.weight", f"{p}.conv1.bias", f"{tag}_c1")
            nodes.append(helper.make_node("PRelu", [f"{tag}_c1", "slope32"], [f"{tag}_a1"]))
            nodes.append(helper.make_node("Concat", [r_cur, f"{tag}_a1"], [f"{tag}_k2"], axis=1))
            _add_conv(f"{tag}_k2", f"{p}.conv2.weight", f"{p}.conv2.bias", f"{tag}_c2")
            nodes.append(helper.make_node("PRelu", [f"{tag}_c2", "slope32"], [f"{tag}_a2"]))
            nodes.append(
                helper.make_node("Concat", [r_cur, f"{tag}_a1", f"{tag}_a2"], [f"{tag}_k3"], axis=1)
            )
            _add_conv(f"{tag}_k3", f"{p}.conv3.weight", f"{p}.conv3.bias", f"{tag}_c3")
            nodes.append(helper.make_node("PRelu", [f"{tag}_c3", "slope32"], [f"{tag}_a3"]))
            nodes.append(
                helper.make_node(
                    "Concat", [r_cur, f"{tag}_a1", f"{tag}_a2", f"{tag}_a3"], [f"{tag}_k4"], axis=1
                )
            )
            _add_conv(f"{tag}_k4", f"{p}.conv4.weight", f"{p}.conv4.bias", f"{tag}_c4")
            nodes.append(helper.make_node("PRelu", [f"{tag}_c4", "slope32"], [f"{tag}_a4"]))
            nodes.append(
                helper.make_node(
                    "Concat",
                    [r_cur, f"{tag}_a1", f"{tag}_a2", f"{tag}_a3", f"{tag}_a4"],
                    [f"{tag}_k5"],
                    axis=1,
                )
            )
            _add_conv(f"{tag}_k5", f"{p}.conv5.weight", f"{p}.conv5.bias", f"{tag}_c5", scale_w=0.2)
            nodes.append(helper.make_node("Add", [f"{tag}_c5", r_cur], [f"{tag}_out"]))
            r_cur = f"{tag}_out"
        nodes.append(helper.make_node("Mul", [r_cur, "res_scale"], [f"b{bi}_scaled"]))
        nodes.append(helper.make_node("Add", [f"b{bi}_scaled", cur], [f"b{bi}_out"]))
        cur = f"b{bi}_out"

    _add_conv(cur, "conv_body.weight", "conv_body.bias", "body_c")
    nodes.append(helper.make_node("Add", ["feat0", "body_c"], ["body_sum"]))
    nodes.append(helper.make_node("Resize", ["body_sum", "roi", "sc2"], ["up1_r"], mode="nearest"))
    _add_conv("up1_r", "conv_up1.weight", "conv_up1.bias", "up1_c")
    nodes.append(helper.make_node("PRelu", ["up1_c", "slope64"], ["up1_a"]))
    nodes.append(helper.make_node("Resize", ["up1_a", "roi", "sc2"], ["up2_r"], mode="nearest"))
    _add_conv("up2_r", "conv_up2.weight", "conv_up2.bias", "up2_c")
    nodes.append(helper.make_node("PRelu", ["up2_c", "slope64"], ["up2_a"]))
    _add_conv("up2_a", "conv_hr.weight", "conv_hr.bias", "hr_c")
    nodes.append(helper.make_node("PRelu", ["hr_c", "slope64"], ["hr_a"]))
    _add_conv("hr_a", "conv_last.weight", "conv_last.bias", "last_c")
    nodes.append(helper.make_node("Clip", ["last_c", "minimum", "maximum"], ["output"]))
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
            "adaptation": adaptation,
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
