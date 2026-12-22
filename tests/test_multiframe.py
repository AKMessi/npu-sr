"""Tests for motion-compensated 3-frame burst VSR pre-fusion (multiframe.py)."""

from __future__ import annotations

import numpy as np
import pytest

from npu_sr.errors import SRException
from npu_sr.multiframe import (
    MultiFrameFuser,
    estimate_block_flow,
    multiframe_stream,
    validate_multi_frame,
    warp_frame_subpixel,
)
from npu_sr.stream import Frame


def _psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return 99.0 if mse == 0.0 else float(10.0 * np.log10((255.0 * 255.0) / mse))


def _textured_scene(h: int, w: int) -> np.ndarray:
    """Rich multi-frequency natural-like RGB image for motion & denoising tests."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 128.0 + 60.0 * np.sin(xx * 0.11 + yy * 0.07) + 35.0 * np.cos(xx * 0.23 - yy * 0.19)
    g = 120.0 + 55.0 * np.cos(xx * 0.09 - yy * 0.13) + 40.0 * np.sin(xx * 0.17 + yy * 0.21)
    b = 115.0 + 50.0 * np.sin(xx * 0.15 - yy * 0.08) + 30.0 * np.cos(xx * 0.29 + yy * 0.11)
    return np.clip(np.stack([r, g, b], axis=2), 0.0, 255.0).astype(np.uint8)


def test_validate_multi_frame_bounds() -> None:
    assert validate_multi_frame(0.0) == 0.0
    assert validate_multi_frame(0.5) == 0.5
    assert validate_multi_frame(1.0) == 1.0
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(SRException):
            validate_multi_frame(bad)


def test_static_noisy_burst_boosts_psnr() -> None:
    rng = np.random.default_rng(7)
    clean = _textured_scene(96, 128)
    noisy = [
        np.clip(clean.astype(np.float32) + rng.normal(0, 10.0, clean.shape), 0, 255).astype(
            np.uint8
        )
        for _ in range(3)
    ]
    fuser = MultiFrameFuser(128, 96, "rgb24", strength=1.0, tau=30.0)
    fused = fuser.fuse_rgb(noisy[0], noisy[1], noisy[2])

    psnr_single = _psnr_u8(noisy[1], clean)
    psnr_fused = _psnr_u8(fused, clean)
    assert psnr_fused - psnr_single >= 2.5
    ev = fuser.evidence()
    assert ev["enabled"] is True
    assert ev["neighbors_fused"] == 2
    assert ev["scene_cuts_skipped"] == 0


def test_moving_pan_subpixel_flow_and_psnr_gain() -> None:
    """Panning noisy scene by (+3.5, -2.5) px/frame aligns accurately and gains >2 dB."""
    h, w = 112, 144
    big = _textured_scene(h + 24, w + 24)
    # Extract 3 shifted frames: t-1 at (-3.5, +2.5), t at (0, 0), t+1 at (+3.5, -2.5)
    base_y, base_x = 12, 12
    cur_clean = big[base_y : base_y + h, base_x : base_x + w]

    def _shifted(dy: float, dx: float) -> np.ndarray:
        vy = np.full((h + 24, w + 24), dy, dtype=np.float32)
        vx = np.full((h + 24, w + 24), dx, dtype=np.float32)
        warped = warp_frame_subpixel(big, vy, vx, bicubic=True)
        return np.clip(np.rint(warped[base_y : base_y + h, base_x : base_x + w]), 0, 255).astype(
            np.uint8
        )

    prev_clean = _shifted(2.5, -3.5)
    next_clean = _shifted(-2.5, 3.5)

    # Verify flow recovery accuracy on interior blocks.
    cur_y = cur_clean.mean(axis=2).astype(np.float32)
    next_y = next_clean.mean(axis=2).astype(np.float32)
    vy, vx = estimate_block_flow(cur_y, next_y, block_size=16, max_disp=12)
    # In next_clean, content moved by (-2.5, +3.5), so ref(y,x) matches next(y+2.5, x-3.5)
    assert abs(float(np.median(vy[16:-16, 16:-16])) - 2.5) < 0.45
    assert abs(float(np.median(vx[16:-16, 16:-16])) - (-3.5)) < 0.45

    rng = np.random.default_rng(19)
    prev_noisy = np.clip(prev_clean + rng.normal(0, 10.0, prev_clean.shape), 0, 255).astype(
        np.uint8
    )
    cur_noisy = np.clip(cur_clean + rng.normal(0, 10.0, cur_clean.shape), 0, 255).astype(np.uint8)
    next_noisy = np.clip(next_clean + rng.normal(0, 10.0, next_clean.shape), 0, 255).astype(
        np.uint8
    )

    fuser = MultiFrameFuser(w, h, "rgb24", strength=0.8, tau=28.0)
    fused = fuser.fuse_rgb(prev_noisy, cur_noisy, next_noisy)
    # Evaluate on interior away from newly uncovered 4px frame borders.
    psnr_single = _psnr_u8(cur_noisy[8:-8, 8:-8], cur_clean[8:-8, 8:-8])
    psnr_fused = _psnr_u8(fused[8:-8, 8:-8], cur_clean[8:-8, 8:-8])
    assert psnr_fused - psnr_single >= 2.0


def test_scene_cut_zero_ghosting() -> None:
    h, w = 64, 80
    prev = np.full((h, w, 3), 240, dtype=np.uint8)
    cur = _textured_scene(h, w)
    nxt = np.full((h, w, 3), 10, dtype=np.uint8)

    fuser = MultiFrameFuser(w, h, "rgb24", strength=0.8)
    fused = fuser.fuse_rgb(prev, cur, nxt)
    np.testing.assert_array_equal(fused, cur)
    assert fuser.scene_cuts_skipped == 2
    assert fuser.neighbors_fused == 0


def test_occluded_fast_object_zero_ghosting() -> None:
    h, w = 96, 128
    bg = np.full((h, w, 3), 40, dtype=np.uint8)
    prev = bg.copy()
    cur = bg.copy()
    nxt = bg.copy()
    # Fast white box jumps 40 px (beyond max_disp=12), simulating an occlusion.
    prev[32:48, 8:24] = 250
    cur[32:48, 48:64] = 250
    nxt[32:48, 88:104] = 250

    fuser = MultiFrameFuser(w, h, "rgb24", strength=0.8, tau=14.0)
    fused = fuser.fuse_rgb(prev, cur, nxt)
    # The white box in cur must stay crisp white without fading, and ghost locations must stay dark.
    assert int(fused[36:44, 52:60].min()) == 250
    assert int(fused[36:44, 12:20].max()) == 40
    assert int(fused[36:44, 92:100].max()) == 40


def test_nv12_multiframe_fuser_and_stream_contract() -> None:
    h, w = 64, 80
    rng = np.random.default_rng(3)
    base_y = _textured_scene(h, w)[:, :, 0]
    base_uv = np.full((h // 2, w // 2, 2), 128, dtype=np.uint8)

    def _make_nv12(noise_sigma: float) -> bytes:
        ny = np.clip(base_y + rng.normal(0, noise_sigma, base_y.shape), 16, 235).astype(np.uint8)
        nuv = np.clip(base_uv + rng.normal(0, noise_sigma * 0.5, base_uv.shape), 16, 240).astype(
            np.uint8
        )
        return ny.tobytes() + nuv.tobytes()

    # Simulate an upstream reusable ring buffer of size 1 to ensure multiframe_stream copies safely.
    raw_frames = [_make_nv12(8.0) for _ in range(5)]
    reusable = bytearray(len(raw_frames[0]))

    def _source():
        for i, payload in enumerate(raw_frames):
            reusable[:] = payload
            yield Frame(i, reusable, 0.5, float(i))

    fuser = MultiFrameFuser(w, h, "nv12", strength=0.8, tau=24.0)
    out = list(multiframe_stream(_source(), fuser))
    assert [f.index for f in out] == [0, 1, 2, 3, 4]
    assert all(len(f.data) == len(raw_frames[0]) for f in out)

    # Middle frame luma PSNR must improve significantly over noisy input.
    mid_in_y = np.frombuffer(raw_frames[2], np.uint8)[: h * w].reshape(h, w)
    mid_out_y = np.frombuffer(out[2].data, np.uint8)[: h * w].reshape(h, w)
    assert _psnr_u8(mid_out_y, base_y) - _psnr_u8(mid_in_y, base_y) >= 2.0

    # Edge cases: 0 and 1 frames
    fuser0 = MultiFrameFuser(w, h, "nv12", strength=0.5)
    assert list(multiframe_stream(iter([]), fuser0)) == []
    one = list(multiframe_stream(iter([Frame(0, raw_frames[0], 0.1, 0.0)]), fuser0))
    assert len(one) == 1 and one[0].data == raw_frames[0]


def test_cli_multi_frame_flag() -> None:
    from npu_sr.cli import parser

    a = parser().parse_args(["video", "in.mp4", "-o", "out.mp4", "--multi-frame", "0.6"])
    assert a.multi_frame == pytest.approx(0.6)
