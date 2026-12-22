"""Motion-compensated 3-frame burst VSR pre-fusion (pure NumPy, zero ghosting).

Aligns neighboring frames [t-1, t+1] onto frame [t] using coarse-to-fine block
matching with parabolic sub-pixel refinement, zero-motion locking in flat
regions, anti-ringing sub-pixel warping, and occlusion-masked Tukey-biweight
fusion. Runs cleanly on CPU ahead of ANY single-frame NPU SR model (RGB or NV12)
to boost input SNR on noisy, compressed, and moving footage without ghosting.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
from PIL import Image

from .errors import SRException
from .stream import Frame


def _box_3x3_f32(arr: np.ndarray) -> np.ndarray:
    """Fast separable 3x3 box mean on a 2D (H, W) or 3D (H, W, C) float32 array."""
    if arr.ndim == 3:
        p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
        h = (p[:, :-2, :] + p[:, 1:-1, :] + p[:, 2:, :]) * np.float32(1.0 / 3.0)
        return (h[:-2, :, :] + h[1:-1, :, :] + h[2:, :, :]) * np.float32(1.0 / 3.0)
    p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    h = (p[:, :-2] + p[:, 1:-1] + p[:, 2:]) * np.float32(1.0 / 3.0)
    return (h[:-2, :] + h[1:-1, :] + h[2:, :]) * np.float32(1.0 / 3.0)


def validate_multi_frame(strength: float) -> float:
    """Validate multi-frame motion-compensated fusion strength (0.0=off to 1.0)."""
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise SRException("Multi-frame fusion strength must be between 0.0 and 1.0.")
    return float(strength)


def _rgb_to_luma(rgb_u8: np.ndarray) -> np.ndarray:
    """Fast BT.601 float32 luma [0..255] from HxWx3 uint8 RGB."""
    return (
        rgb_u8[:, :, 0].astype(np.float32) * np.float32(0.299)
        + rgb_u8[:, :, 1].astype(np.float32) * np.float32(0.587)
        + rgb_u8[:, :, 2].astype(np.float32) * np.float32(0.114)
    )


def _median_3x3_f32(grid: np.ndarray) -> np.ndarray:
    """Vectorized 3x3 spatial median filter on a small 2D float32 block-flow grid."""
    if grid.shape[0] < 3 or grid.shape[1] < 3:
        return grid
    padded = np.pad(grid, 1, mode="edge")
    stack = np.stack(
        [
            padded[:-2, :-2],
            padded[:-2, 1:-1],
            padded[:-2, 2:],
            padded[1:-1, :-2],
            padded[1:-1, 1:-1],
            padded[1:-1, 2:],
            padded[2:, :-2],
            padded[2:, 1:-1],
            padded[2:, 2:],
        ],
        axis=0,
    )
    return np.median(stack, axis=0).astype(np.float32)


def _block_sad_shifts(
    ref_blocks: np.ndarray,
    nbr_padded: np.ndarray,
    pad: int,
    bh: int,
    bw: int,
    bsize: int,
    shifts: list[tuple[int, int]],
) -> np.ndarray:
    """Compute per-block SAD for a list of (dy, dx) shifts -> shape (len(shifts), bh, bw)."""
    h_crop = bh * bsize
    w_crop = bw * bsize
    sads = np.empty((len(shifts), bh, bw), dtype=np.float32)
    for idx, (dy, dx) in enumerate(shifts):
        y0 = pad + dy
        x0 = pad + dx
        patch = nbr_padded[y0 : y0 + h_crop, x0 : x0 + w_crop]
        diff = np.abs(ref_blocks - patch.reshape(bh, bsize, bw, bsize))
        sads[idx] = diff.sum(axis=(1, 3))
    return sads


def estimate_block_flow(
    ref_y: np.ndarray,
    nbr_y: np.ndarray,
    *,
    block_size: int = 16,
    max_disp: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate dense sub-pixel flow (vy, vx) mapping ref coordinates into nbr coordinates.

    Uses 2-level coarse-to-fine block matching (2x downsampled coarse pass + fine
    3x3 neighborhood refinement + exact 1D parabolic sub-pixel fit + zero-motion
    lock in flat/noisy blocks + 3x3 spatial median outlier rejection).
    """
    h, w = ref_y.shape
    if h < block_size or w < block_size:
        zeros = np.zeros((h, w), dtype=np.float32)
        return zeros, zeros

    b = block_size
    bh = h // b
    bw = w // b
    hc, wc = bh * b, bw * b

    # Level 1: 2x downsampled coarse luma (block size b//2).
    bc = max(4, b // 2)
    ref_c = ref_y[:hc, :wc].reshape(hc // 2, 2, wc // 2, 2).mean(axis=(1, 3))
    nbr_c = nbr_y[:hc, :wc].reshape(hc // 2, 2, wc // 2, 2).mean(axis=(1, 3))
    r_c = max(2, max_disp // 2)
    pad_c = r_c + 2
    nbr_c_pad = np.pad(nbr_c, pad_c, mode="edge")
    ref_c_blk = ref_c.reshape(bh, bc, bw, bc)

    # Coarse step-2 grid search covering [-r_c, +r_c].
    step2 = list(range(-r_c, r_c + 1, 2))
    coarse_shifts = [(dy, dx) for dy in step2 for dx in step2]
    coarse_sads = _block_sad_shifts(ref_c_blk, nbr_c_pad, pad_c, bh, bw, bc, coarse_shifts)
    best_idx = np.argmin(coarse_sads, axis=0)
    shift_arr = np.asarray(coarse_shifts, dtype=np.int32)
    cdy = shift_arr[best_idx, 0]
    cdx = shift_arr[best_idx, 1]

    # Refine coarse shift by +-1 at coarse resolution using per-block offsets.
    by_grid, bx_grid = np.mgrid[0:bh, 0:bw]
    oy_c = np.arange(bc, dtype=np.int32)[None, :, None, None]
    ox_c = np.arange(bc, dtype=np.int32)[None, None, None, :]
    base_yc = pad_c + (by_grid * bc)[:, None, :, None] + oy_c
    base_xc = pad_c + (bx_grid * bc)[:, None, :, None] + ox_c

    best_c_sad = np.full((bh, bw), np.inf, dtype=np.float32)
    best_cdy = cdy.copy()
    best_cdx = cdx.copy()
    for ddy in (-1, 0, 1):
        for ddx in (-1, 0, 1):
            ty = np.clip(cdy + ddy, -r_c, r_c)
            tx = np.clip(cdx + ddx, -r_c, r_c)
            patch = nbr_c_pad[base_yc + ty[:, None, :, None], base_xc + tx[:, None, :, None]]
            sad = np.abs(ref_c_blk - patch).sum(axis=(1, 3))
            better = sad < best_c_sad
            best_c_sad = np.where(better, sad, best_c_sad)
            best_cdy = np.where(better, ty, best_cdy)
            best_cdx = np.where(better, tx, best_cdx)

    # Level 2: Full-res 3x3 fine search around 2 * (best_cdy, best_cdx) + parabolic sub-pixel fit.
    fdy0 = best_cdy * 2
    fdx0 = best_cdx * 2
    pad_f = max_disp + 4
    nbr_f_pad = np.pad(nbr_y[:hc, :wc], pad_f, mode="edge")
    ref_f_blk = ref_y[:hc, :wc].reshape(bh, b, bw, b)
    oy_f = np.arange(b, dtype=np.int32)[None, :, None, None]
    ox_f = np.arange(b, dtype=np.int32)[None, None, None, :]
    base_yf = pad_f + (by_grid * b)[:, None, :, None] + oy_f
    base_xf = pad_f + (bx_grid * b)[:, None, :, None] + ox_f

    # Compute zero-motion SAD to prevent noise-chasing vectors in flat areas.
    zero_patch = nbr_f_pad[base_yf, base_xf]
    zero_sad = np.abs(ref_f_blk - zero_patch).sum(axis=(1, 3))

    fine_grid = np.empty((3, 3, bh, bw), dtype=np.float32)
    for iy, ddy in enumerate((-1, 0, 1)):
        for ix, ddx in enumerate((-1, 0, 1)):
            ty = np.clip(fdy0 + ddy, -max_disp, max_disp)
            tx = np.clip(fdx0 + ddx, -max_disp, max_disp)
            patch = nbr_f_pad[base_yf + ty[:, None, :, None], base_xf + tx[:, None, :, None]]
            fine_grid[iy, ix] = np.abs(ref_f_blk - patch).sum(axis=(1, 3))

    flat_idx = np.argmin(fine_grid.reshape(9, bh, bw), axis=0)
    best_iy = flat_idx // 3
    best_ix = flat_idx % 3
    best_f_sad = fine_grid[best_iy, best_ix, by_grid, bx_grid]
    fdy = np.clip(fdy0 + (best_iy - 1), -max_disp, max_disp).astype(np.float32)
    fdx = np.clip(fdx0 + (best_ix - 1), -max_disp, max_disp).astype(np.float32)

    # Exact 1D parabolic sub-pixel refinement when the optimum is interior (index == 1).
    cy_center = fine_grid[1, best_ix, by_grid, bx_grid]
    cy_minus = fine_grid[0, best_ix, by_grid, bx_grid]
    cy_plus = fine_grid[2, best_ix, by_grid, bx_grid]
    denom_y = cy_minus - 2.0 * cy_center + cy_plus
    sub_y = np.where(
        (best_iy == 1) & (denom_y > 1e-3),
        np.clip(0.5 * (cy_minus - cy_plus) / np.maximum(denom_y, 1e-3), -0.5, 0.5),
        0.0,
    )

    cx_center = fine_grid[best_iy, 1, by_grid, bx_grid]
    cx_minus = fine_grid[best_iy, 0, by_grid, bx_grid]
    cx_plus = fine_grid[best_iy, 2, by_grid, bx_grid]
    denom_x = cx_minus - 2.0 * cx_center + cx_plus
    sub_x = np.where(
        (best_ix == 1) & (denom_x > 1e-3),
        np.clip(0.5 * (cx_minus - cx_plus) / np.maximum(denom_x, 1e-3), -0.5, 0.5),
        0.0,
    )

    vy_blk = fdy + sub_y.astype(np.float32)
    vx_blk = fdx + sub_x.astype(np.float32)

    # Lock flat/ambiguous blocks to exact zero motion unless motion improves SAD meaningfully.
    meaningful = best_f_sad < (zero_sad * np.float32(0.92) - np.float32(b * b * 0.35))
    vy_blk = np.where(meaningful, vy_blk, np.float32(0.0))
    vx_blk = np.where(meaningful, vx_blk, np.float32(0.0))

    # Reject isolated outlier block vectors before upsampling to dense pixel flow.
    vy_blk = _median_3x3_f32(vy_blk)
    vx_blk = _median_3x3_f32(vx_blk)

    if float(np.max(np.abs(vy_blk))) < 1e-3 and float(np.max(np.abs(vx_blk))) < 1e-3:
        zeros = np.zeros((h, w), dtype=np.float32)
        return zeros, zeros

    vy = np.asarray(
        Image.fromarray(vy_blk, mode="F").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    vx = np.asarray(
        Image.fromarray(vx_blk, mode="F").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    return vy, vx


def _catmull_rom_weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t + t2 - 0.5 * t3
    w1 = 1.0 - 2.5 * t2 + 1.5 * t3
    w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3
    w3 = -0.5 * t2 + 0.5 * t3
    return w0, w1, w2, w3


def warp_frame_subpixel(
    frame: np.ndarray,
    vy: np.ndarray,
    vx: np.ndarray,
    *,
    bicubic: bool = True,
) -> np.ndarray:
    """Warp a 2D (H, W) or 3D (H, W, C) uint8/float32 frame using flow (vy, vx).

    Uses anti-ringing clamped Catmull-Rom bicubic sampling by default to preserve
    sharp edges under sub-pixel motion without bilinear blur or overshoot halos.
    """
    h, w = frame.shape[:2]
    src = frame.astype(np.float32, copy=False)
    if float(np.max(np.abs(vy))) < 1e-3 and float(np.max(np.abs(vx))) < 1e-3:
        return src.astype(np.float32, copy=True)

    yy = np.arange(h, dtype=np.float32)[:, None] + vy
    xx = np.arange(w, dtype=np.float32)[None, :] + vx
    np.clip(yy, 0.0, float(h - 1), out=yy)
    np.clip(xx, 0.0, float(w - 1), out=xx)

    y0 = np.floor(yy).astype(np.int32)
    x0 = np.floor(xx).astype(np.int32)
    fy = yy - y0
    fx = xx - x0

    if not bicubic:
        y1 = np.minimum(y0 + 1, h - 1)
        x1 = np.minimum(x0 + 1, w - 1)
        if src.ndim == 3:
            fy = fy[:, :, None]
            fx = fx[:, :, None]
        top = src[y0, x0] * (1.0 - fx) + src[y0, x1] * fx
        bot = src[y1, x0] * (1.0 - fx) + src[y1, x1] * fx
        return (top * (1.0 - fy) + bot * fy).astype(np.float32)

    wy = _catmull_rom_weights(fy)
    wx = _catmull_rom_weights(fx)
    if src.ndim == 3:
        wy = tuple(w_i[:, :, None] for w_i in wy)
        wx = tuple(w_i[:, :, None] for w_i in wx)
    ys = (
        np.clip(y0 - 1, 0, h - 1),
        y0,
        np.clip(y0 + 1, 0, h - 1),
        np.clip(y0 + 2, 0, h - 1),
    )
    xs = (
        np.clip(x0 - 1, 0, w - 1),
        x0,
        np.clip(x0 + 1, 0, w - 1),
        np.clip(x0 + 2, 0, w - 1),
    )

    acc = np.zeros_like(src, dtype=np.float32)
    for j in range(4):
        row = (
            src[ys[j], xs[0]] * wx[0]
            + src[ys[j], xs[1]] * wx[1]
            + src[ys[j], xs[2]] * wx[2]
            + src[ys[j], xs[3]] * wx[3]
        )
        acc += row * wy[j]

    # Clamp to the 2x2 enclosing neighborhood to guarantee zero Catmull-Rom ringing halos.
    p00 = src[ys[1], xs[1]]
    p01 = src[ys[1], xs[2]]
    p10 = src[ys[2], xs[1]]
    p11 = src[ys[2], xs[2]]
    lo = np.minimum(np.minimum(p00, p01), np.minimum(p10, p11))
    hi = np.maximum(np.maximum(p00, p01), np.maximum(p10, p11))
    np.clip(acc, lo, hi, out=acc)
    return acc


class MultiFrameFuser:
    """Zero-ghosting 3-frame motion-compensated burst pre-fuser for RGB24 and NV12."""

    def __init__(
        self,
        width: int,
        height: int,
        frame_format: str = "rgb24",
        *,
        strength: float = 0.5,
        tau: float = 18.0,
        block_size: int = 16,
        max_disp: int = 12,
        scene_cut_threshold: float = 30.0,
        bicubic: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        if frame_format not in {"rgb24", "nv12"}:
            raise SRException(f"Unsupported frame format for multi-frame fusion: {frame_format}")
        self.frame_format = frame_format
        self.strength = validate_multi_frame(strength)
        self.tau = float(tau)
        self.inv_tau2 = np.float32(1.0 / (self.tau * self.tau))
        self.block_size = block_size
        self.max_disp = max_disp
        self.scene_cut_threshold = float(scene_cut_threshold)
        self.bicubic = bicubic

        self.frames_processed = 0
        self.neighbors_fused = 0
        self.scene_cuts_skipped = 0
        self._motion_sum = 0.0
        self._motion_samples = 0

    def _occlusion_weight_from_delta(self, delta: np.ndarray) -> np.ndarray:
        """Noise-immune patch-coherent occlusion gate with exact-zero Tukey biweight.

        Signed 3x3 patch averaging cancels zero-mean random noise by 3x while
        preserving coherent moving edges/occlusions at full strength; combining
        with 0.35x per-pixel abs diff prevents 1-pixel thin moving lines from
        ghosting.
        """
        coherent = np.abs(_box_3x3_f32(delta))
        pixel = np.abs(delta) * np.float32(0.35)
        if delta.ndim == 3:
            err = np.maximum(np.max(coherent, axis=2), np.max(pixel, axis=2))
        else:
            err = np.maximum(coherent, pixel)
        w = err * err
        w *= self.inv_tau2
        np.minimum(w, 1.0, out=w)
        np.subtract(1.0, w, out=w)
        np.multiply(w, w, out=w)
        w *= np.float32(self.strength)
        return w

    def fuse_rgb(
        self,
        prev_rgb: np.ndarray | None,
        cur_rgb: np.ndarray,
        next_rgb: np.ndarray | None,
    ) -> np.ndarray:
        """Fuse [prev, cur, next] HxWx3 uint8 RGB frames into one cleaner HxWx3 uint8 frame."""
        self.frames_processed += 1
        if self.strength <= 0.0 or (prev_rgb is None and next_rgb is None):
            return cur_rgb

        cur_f = cur_rgb.astype(np.float32)
        cur_y = _rgb_to_luma(cur_rgb)
        acc = cur_f.copy()
        w_sum = np.ones((self.height, self.width), dtype=np.float32)

        for nbr in (prev_rgb, next_rgb):
            if nbr is None:
                continue
            nbr_y = _rgb_to_luma(nbr)
            if float(np.mean(np.abs(nbr_y - cur_y))) > self.scene_cut_threshold:
                self.scene_cuts_skipped += 1
                continue
            vy, vx = estimate_block_flow(
                cur_y, nbr_y, block_size=self.block_size, max_disp=self.max_disp
            )
            self._motion_sum += float(np.mean(np.hypot(vx, vy)))
            self._motion_samples += 1
            warped = warp_frame_subpixel(nbr, vy, vx, bicubic=self.bicubic)
            delta = warped - cur_f
            if float(np.mean(np.abs(_box_3x3_f32(delta)))) > 22.0:
                self.scene_cuts_skipped += 1
                continue
            w = self._occlusion_weight_from_delta(delta)
            acc += warped * w[:, :, None]
            w_sum += w
            self.neighbors_fused += 1

        acc /= w_sum[:, :, None]
        np.clip(acc, 0.0, 255.0, out=acc)
        np.rint(acc, out=acc)
        return acc.astype(np.uint8)

    def fuse_nv12(
        self,
        prev_bytes: bytes | None,
        cur_bytes: bytes,
        next_bytes: bytes | None,
    ) -> bytes:
        """Fuse [prev, cur, next] NV12 frames (full-res luma + half-res chroma motion warp)."""
        self.frames_processed += 1
        if self.strength <= 0.0 or (prev_bytes is None and next_bytes is None):
            return cur_bytes

        h, w = self.height, self.width
        y_len = h * w
        cur_buf = np.frombuffer(cur_bytes, dtype=np.uint8)
        cur_y_u8 = cur_buf[:y_len].reshape(h, w)
        cur_uv_u8 = cur_buf[y_len:].reshape(h // 2, w // 2, 2)

        cur_y = cur_y_u8.astype(np.float32)
        cur_uv = cur_uv_u8.astype(np.float32)
        acc_y = cur_y.copy()
        w_sum_y = np.ones((h, w), dtype=np.float32)
        acc_uv = cur_uv.copy()
        w_sum_uv = np.ones((h // 2, w // 2), dtype=np.float32)

        for nbr_bytes in (prev_bytes, next_bytes):
            if nbr_bytes is None:
                continue
            nbr_buf = np.frombuffer(nbr_bytes, dtype=np.uint8)
            nbr_y_u8 = nbr_buf[:y_len].reshape(h, w)
            nbr_uv_u8 = nbr_buf[y_len:].reshape(h // 2, w // 2, 2)
            nbr_y = nbr_y_u8.astype(np.float32)
            if float(np.mean(np.abs(nbr_y - cur_y))) > self.scene_cut_threshold:
                self.scene_cuts_skipped += 1
                continue
            vy, vx = estimate_block_flow(
                cur_y, nbr_y, block_size=self.block_size, max_disp=self.max_disp
            )
            self._motion_sum += float(np.mean(np.hypot(vx, vy)))
            self._motion_samples += 1
            warped_y = warp_frame_subpixel(nbr_y_u8, vy, vx, bicubic=self.bicubic)
            delta_y = warped_y - cur_y
            if float(np.mean(np.abs(_box_3x3_f32(delta_y)))) > 22.0:
                self.scene_cuts_skipped += 1
                continue
            wy = self._occlusion_weight_from_delta(delta_y)
            acc_y += warped_y * wy
            w_sum_y += wy

            # Half-res chroma motion compensation using downsampled 0.5x flow.
            vy_uv = vy.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)) * np.float32(0.5)
            vx_uv = vx.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)) * np.float32(0.5)
            warped_uv = warp_frame_subpixel(nbr_uv_u8, vy_uv, vx_uv, bicubic=False)
            w_uv = wy.reshape(h // 2, 2, w // 2, 2).min(axis=(1, 3))
            acc_uv += warped_uv * w_uv[:, :, None]
            w_sum_uv += w_uv
            self.neighbors_fused += 1

        acc_y /= w_sum_y
        np.clip(acc_y, 0.0, 255.0, out=acc_y)
        np.rint(acc_y, out=acc_y)
        acc_uv /= w_sum_uv[:, :, None]
        np.clip(acc_uv, 0.0, 255.0, out=acc_uv)
        np.rint(acc_uv, out=acc_uv)

        out = np.empty(len(cur_bytes), dtype=np.uint8)
        out[:y_len] = acc_y.astype(np.uint8).ravel()
        out[y_len:] = acc_uv.astype(np.uint8).ravel()
        return out.tobytes()

    def fuse_bytes(
        self,
        prev_bytes: bytes | None,
        cur_bytes: bytes,
        next_bytes: bytes | None,
    ) -> bytes:
        if self.frame_format == "nv12":
            return self.fuse_nv12(prev_bytes, cur_bytes, next_bytes)
        shape = (self.height, self.width, 3)
        prev_arr = np.frombuffer(prev_bytes, dtype=np.uint8).reshape(shape) if prev_bytes else None
        cur_arr = np.frombuffer(cur_bytes, dtype=np.uint8).reshape(shape)
        next_arr = np.frombuffer(next_bytes, dtype=np.uint8).reshape(shape) if next_bytes else None
        fused = self.fuse_rgb(prev_arr, cur_arr, next_arr)
        return fused.tobytes() if fused is not cur_arr else cur_bytes

    def evidence(self) -> dict[str, Any]:
        mean_motion = (
            round(self._motion_sum / self._motion_samples, 3) if self._motion_samples > 0 else 0.0
        )
        return {
            "enabled": self.strength > 0.0,
            "strength": self.strength,
            "frames_processed": self.frames_processed,
            "neighbors_fused": self.neighbors_fused,
            "scene_cuts_skipped": self.scene_cuts_skipped,
            "mean_motion_px": mean_motion,
        }


def multiframe_stream(
    source: Iterator[Frame],
    fuser: MultiFrameFuser,
) -> Iterator[Frame]:
    """Wrap a sequential Frame iterator with a 3-frame [t-1, t, t+1] motion-compensated window.

    Preserves exact frame count, indices, and timestamps. Copies incoming frame
    bytes so upstream ring buffers never alias across the 3-frame sliding window.
    """
    if fuser.strength <= 0.0:
        yield from source
        return

    prev_data: bytes | None = None
    cur_frame: Frame | None = None
    cur_data: bytes | None = None

    for nxt_frame in source:
        nxt_data = bytes(nxt_frame.data)
        if cur_frame is not None and cur_data is not None:
            fused = fuser.fuse_bytes(prev_data, cur_data, nxt_data)
            yield Frame(cur_frame.index, fused, cur_frame.read_ms, cur_frame.read_started)
            prev_data = cur_data
        cur_frame = nxt_frame
        cur_data = nxt_data

    if cur_frame is not None and cur_data is not None:
        fused = fuser.fuse_bytes(prev_data, cur_data, None)
        yield Frame(cur_frame.index, fused, cur_frame.read_ms, cur_frame.read_started)
