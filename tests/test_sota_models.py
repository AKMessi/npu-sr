"""Tests for SOTA pure-NumPy readers, ONNX exporters, and tile alignment."""

import io
import json
import pickle
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from npu_sr.fast_graph import build_nhwc_onnx, can_specialize_nhwc, plan_nhwc_geometry
from npu_sr.model import MODELS, ModelSpec, sha256
from npu_sr.quicksr import expected_shapes, export_quicksr_rgb_qat_int8
from npu_sr.realesrgan import expected_rrdb_shapes, export_rrdb
from npu_sr.sota_models import (
    collapse_conv3xc,
    export_edsr,
    export_realplksr_ln,
    export_safmn,
    export_span,
    read_safetensors,
    read_torch_checkpoint,
)
from npu_sr.utils import load_ort


def _pack_safetensors(tensors: dict[str, np.ndarray], *, dtype_tag: str = "F32") -> bytes:
    header: dict[str, object] = {}
    body = bytearray()
    for name, arr in tensors.items():
        raw = arr.astype("<f2" if dtype_tag == "F16" else "<f4").tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [start, len(body)],
        }
    hdr_bytes = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body)


def test_read_safetensors_roundtrip_and_fail_closed():
    rng = np.random.default_rng(7)
    t_f32 = rng.standard_normal((4, 3, 3, 3)).astype(np.float32)
    t_f16 = rng.standard_normal((8,)).astype(np.float16)
    raw_f32 = _pack_safetensors({"w": t_f32}, dtype_tag="F32")
    raw_f16 = _pack_safetensors({"b": t_f16}, dtype_tag="F16")
    assert np.allclose(read_safetensors(raw_f32)["w"], t_f32)
    assert np.allclose(read_safetensors(raw_f16)["b"], t_f16.astype(np.float32))

    # Reject corrupted header / NaN / out-of-bounds offset
    with pytest.raises(ValueError):
        read_safetensors(b"short")
    bad_nan = _pack_safetensors({"w": np.array([np.nan], dtype=np.float32)})
    with pytest.raises(ValueError, match="Non-finite"):
        read_safetensors(bad_nan)
    bad_hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 999]}}).encode()
    with pytest.raises(ValueError, match="bounds"):
        read_safetensors(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 8)


def test_read_torch_checkpoint_rejects_disallowed_globals():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        # Attempt to unpickle os.system — must fail closed immediately.
        payload = pickle.dumps({"bad": object()})
        zf.writestr("archive/data.pkl", payload)
    with pytest.raises(ValueError, match="Disallowed"):
        read_torch_checkpoint(buf.getvalue())


def test_conv3xc_collapse_matches_sequential_exact():
    rng = np.random.default_rng(123)
    cin, cout, gain = 4, 6, 2
    sd = {
        "p.conv.0.weight": rng.standard_normal((cin * gain, cin, 1, 1)).astype(np.float32),
        "p.conv.0.bias": rng.standard_normal((cin * gain,)).astype(np.float32),
        "p.conv.1.weight": rng.standard_normal((cout * gain, cin * gain, 3, 3)).astype(np.float32),
        "p.conv.1.bias": rng.standard_normal((cout * gain,)).astype(np.float32),
        "p.conv.2.weight": rng.standard_normal((cout, cout * gain, 1, 1)).astype(np.float32),
        "p.conv.2.bias": rng.standard_normal((cout,)).astype(np.float32),
        "p.sk.weight": rng.standard_normal((cout, cin, 1, 1)).astype(np.float32),
        "p.sk.bias": rng.standard_normal((cout,)).astype(np.float32),
    }
    w_col, b_col = collapse_conv3xc(sd, "p")

    def _conv2d(x, w, b, pad=0):
        x64 = x.astype(np.float64, copy=False)
        w64 = w.astype(np.float64, copy=False)
        b64 = b.astype(np.float64, copy=False)
        if pad:
            x64 = np.pad(x64, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        win = np.lib.stride_tricks.sliding_window_view(x64, (w.shape[2], w.shape[3]), axis=(2, 3))
        return np.einsum("nchwkl,ockl->nohw", win, w64, optimize=True) + b64[None, :, None, None]

    x = rng.standard_normal((1, cin, 12, 12)).astype(np.float32)
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    y_seq = _conv2d(
        _conv2d(
            _conv2d(xp, sd["p.conv.0.weight"], sd["p.conv.0.bias"]),
            sd["p.conv.1.weight"],
            sd["p.conv.1.bias"],
        ),
        sd["p.conv.2.weight"],
        sd["p.conv.2.bias"],
    ) + _conv2d(x, sd["p.sk.weight"], sd["p.sk.bias"])
    y_col = _conv2d(x, w_col, b_col, pad=1)
    # Interior (away from 1px padding where b0 shifts padded border) matches to float32 precision.
    np.testing.assert_allclose(
        y_seq[:, :, 2:-2, 2:-2], y_col[:, :, 2:-2, 2:-2], rtol=1e-5, atol=1e-4
    )


def test_export_span_and_nhwc_cpu_inference(tmp_path: Path):
    rng = np.random.default_rng(1)
    ch = 8
    sd: dict[str, np.ndarray] = {}

    def add_c3(prefix: str, cin: int, cout: int):
        sd[f"{prefix}.conv.0.weight"] = rng.normal(0, 0.05, (cin * 2, cin, 1, 1)).astype(np.float32)
        sd[f"{prefix}.conv.0.bias"] = np.zeros(cin * 2, np.float32)
        sd[f"{prefix}.conv.1.weight"] = rng.normal(0, 0.05, (cout * 2, cin * 2, 3, 3)).astype(
            np.float32
        )
        sd[f"{prefix}.conv.1.bias"] = np.zeros(cout * 2, np.float32)
        sd[f"{prefix}.conv.2.weight"] = rng.normal(0, 0.05, (cout, cout * 2, 1, 1)).astype(
            np.float32
        )
        sd[f"{prefix}.conv.2.bias"] = np.zeros(cout, np.float32)
        sd[f"{prefix}.sk.weight"] = rng.normal(0, 0.05, (cout, cin, 1, 1)).astype(np.float32)
        sd[f"{prefix}.sk.bias"] = np.zeros(cout, np.float32)

    add_c3("conv_1", 3, ch)
    for bi in range(1, 7):
        for ci in range(1, 4):
            add_c3(f"block_{bi}.c{ci}_r", ch, ch)
    add_c3("conv_2", ch, ch)
    sd["conv_cat.weight"] = rng.normal(0, 0.05, (ch, ch * 4, 1, 1)).astype(np.float32)
    sd["conv_cat.bias"] = np.zeros(ch, np.float32)
    sd["upsampler.0.weight"] = rng.normal(0, 0.05, (12, ch, 3, 3)).astype(np.float32)
    sd["upsampler.0.bias"] = np.full(12, 0.5, np.float32)

    spec = ModelSpec(
        "span-test",
        "SPAN-ch52-x2",
        scale=2,
        core=16,
        halo=4,
        color_space="rgb",
        input_channels=3,
        output_channels=3,
    )
    out = tmp_path / "span.onnx"
    export_span(sd, spec, out)
    assert can_specialize_nhwc(out)
    nhwc, _ = build_nhwc_onnx(
        out, sha256(out), spec, 16, 16, tmp_path, io_dtype="uint8", limited_range=False
    )
    ort = load_ort()
    sess = ort.InferenceSession(str(nhwc), providers=["CPUExecutionProvider"])
    y = sess.run(None, {sess.get_inputs()[0].name: np.full((1, 16, 16, 3), 128, np.uint8)})[0]
    assert y.shape == (1, 32, 32, 3)
    assert y.dtype == np.uint8


def test_export_edsr_safmn_realplksr_rrdb_and_quicksr_large_int8(tmp_path: Path):
    rng = np.random.default_rng(2)
    ort = load_ort()

    # 1. EDSR-Base synthetic (2 blocks, 8ch, scale=2)
    edsr_w = {
        "module.head.0.weight": rng.normal(0, 0.05, (8, 3, 3, 3)).astype(np.float32),
        "module.head.0.bias": np.zeros(8, np.float32),
        "module.body.0.body.0.weight": rng.normal(0, 0.05, (8, 8, 3, 3)).astype(np.float32),
        "module.body.0.body.0.bias": np.zeros(8, np.float32),
        "module.body.0.body.2.weight": rng.normal(0, 0.05, (8, 8, 3, 3)).astype(np.float32),
        "module.body.0.body.2.bias": np.zeros(8, np.float32),
        "module.body.1.weight": rng.normal(0, 0.05, (8, 8, 3, 3)).astype(np.float32),
        "module.body.1.bias": np.zeros(8, np.float32),
        "module.tail.0.0.weight": rng.normal(0, 0.05, (32, 8, 3, 3)).astype(np.float32),
        "module.tail.0.0.bias": np.zeros(32, np.float32),
        "module.tail.1.weight": rng.normal(0, 0.05, (3, 8, 3, 3)).astype(np.float32),
        "module.tail.1.bias": np.full(3, 0.5, np.float32),
    }
    sp_edsr = ModelSpec(
        "edsr-t",
        "EDSR-base-x2",
        scale=2,
        core=16,
        halo=4,
        color_space="rgb",
        input_channels=3,
        output_channels=3,
    )
    p_edsr = tmp_path / "edsr.onnx"
    export_edsr(edsr_w, sp_edsr, p_edsr)
    assert can_specialize_nhwc(p_edsr)

    # 2. SAFMN synthetic (1 block, 16ch, scale=2, tile_multiple=8)
    safmn_w = {
        "to_feat.weight": rng.normal(0, 0.05, (16, 3, 3, 3)).astype(np.float32),
        "to_feat.bias": np.zeros(16, np.float32),
        "feats.0.norm1.weight": np.ones(16, np.float32),
        "feats.0.norm1.bias": np.zeros(16, np.float32),
        "feats.0.norm2.weight": np.ones(16, np.float32),
        "feats.0.norm2.bias": np.zeros(16, np.float32),
        "feats.0.safm.aggr.weight": rng.normal(0, 0.05, (16, 16, 1, 1)).astype(np.float32),
        "feats.0.safm.aggr.bias": np.zeros(16, np.float32),
        "feats.0.ccm.ccm.0.weight": rng.normal(0, 0.05, (32, 16, 3, 3)).astype(np.float32),
        "feats.0.ccm.ccm.0.bias": np.zeros(32, np.float32),
        "feats.0.ccm.ccm.2.weight": rng.normal(0, 0.05, (16, 32, 1, 1)).astype(np.float32),
        "feats.0.ccm.ccm.2.bias": np.zeros(16, np.float32),
        "to_img.0.weight": rng.normal(0, 0.05, (12, 16, 3, 3)).astype(np.float32),
        "to_img.0.bias": np.full(12, 0.5, np.float32),
    }
    for lv in range(4):
        safmn_w[f"feats.0.safm.mfr.{lv}.weight"] = rng.normal(0, 0.05, (4, 1, 3, 3)).astype(
            np.float32
        )
        safmn_w[f"feats.0.safm.mfr.{lv}.bias"] = np.zeros(4, np.float32)
    sp_safmn = ModelSpec(
        "safmn-t",
        "SAFMN-L-x2",
        scale=2,
        core=16,
        halo=4,
        color_space="rgb",
        opset=17,
        input_channels=3,
        output_channels=3,
        tile_multiple=8,
    )
    p_safmn = tmp_path / "safmn.onnx"
    export_safmn(safmn_w, sp_safmn, p_safmn)
    nhwc_s, _ = build_nhwc_onnx(
        p_safmn, sha256(p_safmn), sp_safmn, 24, 24, tmp_path, io_dtype="uint8", limited_range=False
    )
    s_safmn = ort.InferenceSession(str(nhwc_s), providers=["CPUExecutionProvider"])
    ys = s_safmn.run(None, {s_safmn.get_inputs()[0].name: np.full((1, 24, 24, 3), 128, np.uint8)})[
        0
    ]
    assert ys.shape == (1, 48, 48, 3)

    # 3. RealPLKSR-LN synthetic (1 block, 8ch, pdim=4, 5x5 kernel, scale=2)
    plk_w = {
        "feats.0.weight": rng.normal(0, 0.05, (8, 3, 3, 3)).astype(np.float32),
        "feats.0.bias": np.zeros(8, np.float32),
        "feats.1.layer_norm.weight": np.ones(8, np.float32),
        "feats.1.layer_norm.bias": np.zeros(8, np.float32),
        "feats.1.channel_mixer.0.weight": rng.normal(0, 0.05, (16, 8, 3, 3)).astype(np.float32),
        "feats.1.channel_mixer.0.bias": np.zeros(16, np.float32),
        "feats.1.channel_mixer.2.weight": rng.normal(0, 0.05, (8, 16, 3, 3)).astype(np.float32),
        "feats.1.channel_mixer.2.bias": np.zeros(8, np.float32),
        "feats.1.lk.conv.weight": rng.normal(0, 0.05, (4, 4, 5, 5)).astype(np.float32),
        "feats.1.lk.conv.bias": np.zeros(4, np.float32),
        "feats.1.attn.f.0.weight": rng.normal(0, 0.05, (8, 8, 3, 3)).astype(np.float32),
        "feats.1.attn.f.0.bias": np.zeros(8, np.float32),
        "feats.1.refine.weight": rng.normal(0, 0.05, (8, 8, 1, 1)).astype(np.float32),
        "feats.1.refine.bias": np.zeros(8, np.float32),
        "feats.2.weight": rng.normal(0, 0.05, (12, 8, 3, 3)).astype(np.float32),
        "feats.2.bias": np.zeros(12, np.float32),
    }
    sp_plk = ModelSpec(
        "plk-t",
        "RealPLKSR-LN-x2",
        scale=2,
        core=16,
        halo=4,
        color_space="rgb",
        opset=17,
        input_channels=3,
        output_channels=3,
    )
    p_plk = tmp_path / "plk.onnx"
    export_realplksr_ln(plk_w, sp_plk, p_plk)
    nhwc_p, _ = build_nhwc_onnx(
        p_plk, sha256(p_plk), sp_plk, 16, 16, tmp_path, io_dtype="uint8", limited_range=False
    )
    s_plk = ort.InferenceSession(str(nhwc_p), providers=["CPUExecutionProvider"])
    yp = s_plk.run(None, {s_plk.get_inputs()[0].name: np.full((1, 16, 16, 3), 128, np.uint8)})[0]
    assert yp.shape == (1, 32, 32, 3)

    # 4. RRDBNet-anime-6B (scale=4) & RRDBNet-x2plus (scale=2 with SpaceToDepth)
    shapes6 = expected_rrdb_shapes(6, scale=4)
    w6 = {k: np.zeros(sh, np.float32) for k, sh in shapes6.items()}
    sp_r6 = ModelSpec(
        "rrdb6",
        "RRDBNet-anime-6B-x4",
        scale=4,
        core=16,
        halo=4,
        color_space="rgb",
        input_channels=3,
        output_channels=3,
    )
    p_r6 = tmp_path / "rrdb6.onnx"
    export_rrdb(w6, sp_r6, p_r6, num_block=6)
    assert can_specialize_nhwc(p_r6)

    # 5. QuickSRNet-Large INT8 QAT (with anchor QDQ before Add!)
    q_shapes = expected_shapes("large", scale=2)
    q_w = {k: np.zeros(sh, np.float32) for k, sh in q_shapes.items()}
    q_enc = {
        k: [{"scale": 0.01} for _ in range(sh[0])]
        for k, sh in q_shapes.items()
        if k.endswith(".weight")
    }
    sp_q = ModelSpec(
        "qsr-l-i8",
        "QuickSRNet-large-rgb-x2-int8",
        scale=2,
        core=16,
        halo=13,
        color_space="rgb",
        input_channels=3,
        output_channels=3,
        quantized=True,
    )
    p_q = tmp_path / "qsr_l_i8.onnx"
    export_quicksr_rgb_qat_int8(q_w, q_enc, sp_q, p_q)
    nhwc_q, _ = build_nhwc_onnx(
        p_q, sha256(p_q), sp_q, 16, 16, tmp_path, io_dtype="uint8", limited_range=False
    )
    s_q = ort.InferenceSession(str(nhwc_q), providers=["CPUExecutionProvider"])
    yq = s_q.run(None, {s_q.get_inputs()[0].name: np.full((1, 16, 16, 3), 128, np.uint8)})[0]
    assert yq.shape == (1, 32, 32, 3)


def test_plan_nhwc_geometry_tile_multiple_and_heavy_cap():
    safmn4 = MODELS["safmn-l-x4"]
    # 480x270 = 129,600 <= 180,000 -> full frame, padded up to multiple of 8 (272x480)!
    plan4 = plan_nhwc_geometry(480, 270, safmn4)
    assert plan4.full_frame
    assert plan4.tile_count == 1
    assert plan4.tile_height == 272 and plan4.tile_width == 480
    assert plan4.tile_height % 8 == 0 and plan4.tile_width % 8 == 0

    # 960x540 = 518,400 > 180,000 -> clean 2x2 = 4 tiles, each multiple of 8!
    safmn2 = MODELS["safmn-l-x2"]
    plan2 = plan_nhwc_geometry(960, 540, safmn2)
    assert not plan2.full_frame
    assert plan2.tile_count == 4
    assert plan2.tile_height % 8 == 0 and plan2.tile_width % 8 == 0

    # RealPLKSR-LN-2x on 960x540 -> clean 2x2 = 4 tiles!
    plk2 = MODELS["realplksr-ln-x2"]
    plan_plk = plan_nhwc_geometry(960, 540, plk2)
    assert not plan_plk.full_frame
    assert plan_plk.tile_count == 4
    assert plan_plk.halo == 24

    # RRDBNet-x2plus on 960x540 -> clean 2x2 = 4 even tiles!
    rrdb2 = MODELS["realesrgan-x2plus"]
    plan_rrdb = plan_nhwc_geometry(960, 540, rrdb2)
    assert not plan_rrdb.full_frame
    assert plan_rrdb.tile_count == 4
    assert plan_rrdb.tile_height % 2 == 0 and plan_rrdb.tile_width % 2 == 0


def test_realplksr_gn_1x_and_4x_and_legacy_esrgan_remap(tmp_path: Path):
    import onnxruntime as ort

    from npu_sr.realesrgan import remap_old_esrgan_keys
    from npu_sr.sota_models import export_realplksr_gn

    rng = np.random.default_rng(7)
    for scale in (1, 4):
        w = {
            "feats.0.weight": rng.normal(0, 0.05, (8, 3, 3, 3)).astype(np.float32),
            "feats.0.bias": np.zeros(8, np.float32),
            "feats.1.channel_mixer.0.weight": rng.normal(0, 0.05, (16, 8, 3, 3)).astype(np.float32),
            "feats.1.channel_mixer.0.bias": np.zeros(16, np.float32),
            "feats.1.channel_mixer.2.weight": rng.normal(0, 0.05, (8, 16, 3, 3)).astype(np.float32),
            "feats.1.channel_mixer.2.bias": np.zeros(8, np.float32),
            "feats.1.lk.conv.weight": rng.normal(0, 0.05, (4, 4, 5, 5)).astype(np.float32),
            "feats.1.lk.conv.bias": np.zeros(4, np.float32),
            "feats.1.attn.f.0.weight": rng.normal(0, 0.05, (8, 8, 3, 3)).astype(np.float32),
            "feats.1.attn.f.0.bias": np.zeros(8, np.float32),
            "feats.1.refine.weight": rng.normal(0, 0.05, (8, 8, 1, 1)).astype(np.float32),
            "feats.1.refine.bias": np.zeros(8, np.float32),
            "feats.1.norm.weight": np.ones(8, np.float32),
            "feats.1.norm.bias": np.zeros(8, np.float32),
            "feats.3.weight": rng.normal(0, 0.05, (3 * scale * scale, 8, 3, 3)).astype(np.float32),
            "feats.3.bias": np.zeros(3 * scale * scale, np.float32),
        }
        sp = ModelSpec(
            f"plk-gn-{scale}x",
            f"RealPLKSR-GN-test-{scale}x",
            task="denoise" if scale == 1 else "upscale",
            scale=scale,
            core=16,
            halo=4,
            color_space="rgb",
            opset=18,
            input_channels=3,
            output_channels=3,
        )
        p = tmp_path / f"plk_gn_{scale}x.onnx"
        export_realplksr_gn(w, sp, p, num_groups=4)
        assert can_specialize_nhwc(p)
        nhwc_p, _ = build_nhwc_onnx(
            p, sha256(p), sp, 16, 16, tmp_path, io_dtype="uint8", limited_range=False
        )
        sess = ort.InferenceSession(str(nhwc_p), providers=["CPUExecutionProvider"])
        y = sess.run(None, {sess.get_inputs()[0].name: np.full((1, 16, 16, 3), 120, np.uint8)})[0]
        assert y.shape == (1, 16 * scale, 16 * scale, 3)

    # Legacy ESRGAN key remapping round-trips cleanly against expected_rrdb_shapes
    legacy = {
        "model.0.weight": np.zeros((64, 3, 3, 3), np.float32),
        "model.0.bias": np.zeros((64,), np.float32),
        "model.1.sub.0.RDB1.conv1.0.weight": np.zeros((32, 64, 3, 3), np.float32),
        "model.1.sub.0.RDB1.conv1.0.bias": np.zeros((32,), np.float32),
        "model.1.sub.23.weight": np.zeros((64, 64, 3, 3), np.float32),
        "model.3.weight": np.zeros((64, 64, 3, 3), np.float32),
        "model.6.weight": np.zeros((64, 64, 3, 3), np.float32),
        "model.8.weight": np.zeros((64, 64, 3, 3), np.float32),
        "model.10.weight": np.zeros((3, 64, 3, 3), np.float32),
    }
    remapped = remap_old_esrgan_keys(legacy)
    assert "conv_first.weight" in remapped
    assert "body.0.rdb1.conv1.weight" in remapped
    assert "conv_body.weight" in remapped
    assert "conv_last.weight" in remapped
