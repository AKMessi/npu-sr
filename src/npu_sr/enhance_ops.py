"""Geometric self-ensemble (TTA) and motion-gated temporal stabilization for NPU SR."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from .errors import SRException

if TYPE_CHECKING:
    from .runtime import Runtime

ENSEMBLE_CHOICES = (1, 2, 4)


def validate_ensemble(ensemble: int) -> int:
    """Validate geometric self-ensemble pass count (1=off, 2=H-flip, 4=H+V flips)."""
    if ensemble not in ENSEMBLE_CHOICES:
        raise SRException("Self-ensemble passes must be 1, 2, or 4.")
    return ensemble


def validate_temporal_stabilize(strength: float) -> float:
    """Validate motion-gated temporal stabilization strength (0.0=off to 0.5)."""
    if not math.isfinite(strength) or not 0.0 <= strength <= 0.5:
        raise SRException("Temporal stabilization strength must be between 0.0 and 0.5.")
    return float(strength)


def flip_nhwc(arr: np.ndarray, mode: int) -> np.ndarray:
    """Apply involutive geometric flip (0=id, 1=H, 2=V, 3=HV) on [N, H, W, C] arrays."""
    if mode == 0:
        return arr
    if mode == 1:
        return arr[:, :, ::-1, :]
    if mode == 2:
        return arr[:, ::-1, :, :]
    if mode == 3:
        return arr[:, ::-1, ::-1, :]
    raise SRException(f"Unsupported flip mode: {mode}")


def flip_nchw(arr: np.ndarray, mode: int) -> np.ndarray:
    """Apply involutive geometric flip (0=id, 1=H, 2=V, 3=HV) on [N, C, H, W] arrays."""
    if mode == 0:
        return arr
    if mode == 1:
        return arr[:, :, :, ::-1]
    if mode == 2:
        return arr[:, :, ::-1, :]
    if mode == 3:
        return arr[:, :, ::-1, ::-1]
    raise SRException(f"Unsupported flip mode: {mode}")


class NHWCEnsembleRunner:
    """Preallocated flip-average TTA executor for NHWC uint8->uint8/uint16 NPU runtimes.

    Reuses fixed contiguous scratch buffers so every flip pass hits Runtime's
    cached ORT IoBinding without recompilation or per-frame heap churn. When
    the NPU runtime outputs 10/16-bit uint16 while the caller targets 8-bit
    uint8, passes accumulate in full integer precision before final rounding.
    """

    def __init__(
        self,
        runtime: Runtime,
        *,
        ensemble: int = 1,
        target_dtype: np.dtype | type = np.uint8,
        graph_out_bits: int = 8,
        limited_range: bool = False,
    ) -> None:
        self.runtime = runtime
        self.ensemble = validate_ensemble(ensemble)
        self.target_dtype = np.dtype(target_dtype)
        self.graph_out_bits = graph_out_bits
        self.limited_range = limited_range
        self._direct = self.ensemble == 1 and self.target_dtype == np.dtype(runtime.out_np_dtype)
        if not self._direct:
            self._flip_in = (
                np.empty(runtime.input_shape, dtype=np.uint8) if self.ensemble > 1 else None
            )
            self._flip_out = np.empty(runtime.output_shape, dtype=runtime.out_np_dtype)
            self._acc = np.empty(runtime.output_shape, dtype=np.uint32)
        else:
            self._flip_in = None
            self._flip_out = None
            self._acc = None

    def run(self, src_u8: np.ndarray, dst: np.ndarray) -> None:
        """Run 1, 2, or 4 geometric passes on one tile/frame and write into dst."""
        if self._direct:
            self.runtime.run_into(src_u8, dst)
            return
        assert self._flip_out is not None and self._acc is not None
        self.runtime.run_into(src_u8, self._flip_out)
        if self.ensemble == 1:
            np.copyto(self._acc, self._flip_out, casting="unsafe")
        else:
            assert self._flip_in is not None
            np.copyto(self._acc, self._flip_out, casting="unsafe")
            for mode in range(1, self.ensemble):
                np.copyto(self._flip_in, flip_nhwc(src_u8, mode))
                self.runtime.run_into(self._flip_in, self._flip_out)
                self._acc += flip_nhwc(self._flip_out, mode)
        self._finalize_into(dst)

    def _finalize_into(self, dst: np.ndarray) -> None:
        assert self._acc is not None
        acc = self._acc
        passes = self.ensemble
        if self.target_dtype == np.dtype(self.runtime.out_np_dtype):
            if passes > 1:
                acc += passes // 2
                acc //= passes
            dst[:] = acc
            return
        # Down-quantizing uint16 high-precision NPU accumulation to uint8 target.
        if self.graph_out_bits == 16:
            # 65535 == 255 * 257 exactly: zero-bias integer division.
            divisor = passes * 257
            acc += divisor // 2
            acc //= divisor
            dst[:] = acc
        elif self.graph_out_bits == 10 and self.limited_range:
            # 10-bit limited range [64..940] == 4 * [16..235].
            divisor = 4 * passes
            acc += divisor // 2
            acc //= divisor
            dst[:] = acc
        else:
            # 10-bit full range [0..1023] -> [0..255].
            acc *= 255
            divisor = 1023 * passes
            acc += divisor // 2
            acc //= divisor
            dst[:] = acc


def run_nchw_ensemble(runtime: Any, tensor: np.ndarray, ensemble: int = 1) -> np.ndarray:
    """Run 1, 2, or 4 geometric flip-average passes on a float32 NCHW runtime."""
    passes = validate_ensemble(ensemble)
    if passes == 1:
        return runtime.run(tensor)
    acc = runtime.run(tensor).astype(np.float32, copy=True)
    for mode in range(1, passes):
        flipped = np.ascontiguousarray(flip_nchw(tensor, mode))
        out = runtime.run(flipped)
        acc += flip_nchw(out, mode)
    acc *= 1.0 / passes
    return acc


def _dilate_3x3_u8(
    mask: np.ndarray, padded: np.ndarray, horiz: np.ndarray, out: np.ndarray
) -> None:
    """Fast separable 3x3 morphological max-dilation on a 2D uint8 array."""
    h, w = mask.shape
    padded[1 : h + 1, 1 : w + 1] = mask
    padded[1 : h + 1, 0] = mask[:, 0]
    padded[1 : h + 1, w + 1] = mask[:, w - 1]
    padded[0, :] = padded[1, :]
    padded[h + 1, :] = padded[h, :]
    np.maximum(padded[:, :-2], padded[:, 1:-1], out=horiz)
    np.maximum(horiz, padded[:, 2:], out=horiz)
    np.maximum(horiz[:-2, :], horiz[1:-1, :], out=out)
    np.maximum(out, horiz[2:, :], out=out)


class TemporalStabilizer:
    """Zero-ghosting Tukey-biweight motion-gated temporal anti-flicker filter.

    Uses 3x3 max-dilated LR motion gating, a hard scene-cut reset, and an HR
    residual guard whose biweight hits exact zero at the motion threshold so
    moving edges and cuts receive zero temporal blending while static regions
    and fine textures stay temporally locked.
    """

    def __init__(
        self,
        lr_height: int,
        lr_width: int,
        scale: int,
        channels: int,
        *,
        strength: float,
        out_bit_depth: int = 8,
        limited_range: bool = False,
        tau: float = 10.0,
        scene_cut_threshold: float = 12.0,
    ) -> None:
        self.strength = validate_temporal_stabilize(strength)
        self.lr_height = lr_height
        self.lr_width = lr_width
        self.scale = scale
        self.channels = channels
        self.out_bit_depth = out_bit_depth
        self.limited_range = limited_range
        self.tau = float(tau)
        self.scene_cut_threshold = float(scene_cut_threshold)
        self.inv_tau2 = np.float32(1.0 / (self.tau * self.tau))
        # Scale HR threshold into the native HR numeric space.
        if out_bit_depth == 8:
            self._hr_scale = 1.0
            self._clip_min = 16.0 if limited_range else 0.0
            self._clip_max = 235.0 if limited_range else 255.0
        elif out_bit_depth == 10:
            self._hr_scale = 4.0 if limited_range else (1023.0 / 255.0)
            self._clip_min = 64.0 if limited_range else 0.0
            self._clip_max = 940.0 if limited_range else 1023.0
        else:
            self._hr_scale = 257.0
            self._clip_min = 0.0
            self._clip_max = 65535.0
        hr_tau = 2.5 * self.tau * self._hr_scale
        self.inv_hr_tau2 = np.float32(1.0 / (hr_tau * hr_tau))

        lr_shape = (lr_height, lr_width, channels) if channels > 1 else (lr_height, lr_width)
        hr_shape = (
            (lr_height * scale, lr_width * scale, channels)
            if channels > 1
            else (lr_height * scale, lr_width * scale)
        )
        self._prev_lr = np.empty(lr_shape, dtype=np.int16)
        self._cur_lr = np.empty(lr_shape, dtype=np.int16)
        self._diff_i16 = np.empty(lr_shape, dtype=np.int16)
        self._prev_hr = np.empty(hr_shape, dtype=np.float32)
        self._cur_hr = np.empty(hr_shape, dtype=np.float32)
        self._lr_diff = np.empty((lr_height, lr_width), dtype=np.uint8)
        self._pad = np.empty((lr_height + 2, lr_width + 2), dtype=np.uint8)
        self._horiz = np.empty((lr_height + 2, lr_width), dtype=np.uint8)
        self._dilated = np.empty((lr_height, lr_width), dtype=np.uint8)
        self._w_lr = np.empty((lr_height, lr_width), dtype=np.float32)
        self._initialized = False
        self.frames_processed = 0
        self.scene_cuts_reset = 0

    def reset(self) -> None:
        self._initialized = False

    def apply(self, lr_frame_u8: np.ndarray, hr_frame: np.ndarray) -> None:
        """Apply motion-gated temporal stabilization to hr_frame in place."""
        self.frames_processed += 1
        if self.strength <= 0.0:
            return
        np.copyto(self._cur_lr, lr_frame_u8, casting="unsafe")
        if not self._initialized:
            np.copyto(self._prev_lr, self._cur_lr)
            np.copyto(self._prev_hr, hr_frame, casting="unsafe")
            self._initialized = True
            return

        # Compute max-channel absolute difference at LR resolution.
        np.subtract(self._cur_lr, self._prev_lr, out=self._diff_i16)
        np.abs(self._diff_i16, out=self._diff_i16)
        if self.channels > 1:
            np.copyto(self._lr_diff, np.max(self._diff_i16, axis=2), casting="unsafe")
        else:
            np.copyto(self._lr_diff, self._diff_i16, casting="unsafe")

        if float(self._lr_diff.mean()) > self.scene_cut_threshold:
            np.copyto(self._prev_lr, self._cur_lr)
            np.copyto(self._prev_hr, hr_frame, casting="unsafe")
            self.scene_cuts_reset += 1
            return

        _dilate_3x3_u8(self._lr_diff, self._pad, self._horiz, self._dilated)
        self._w_lr[:] = self._dilated
        np.multiply(self._w_lr, self._w_lr, out=self._w_lr)
        self._w_lr *= self.inv_tau2
        np.minimum(self._w_lr, 1.0, out=self._w_lr)
        np.subtract(1.0, self._w_lr, out=self._w_lr)
        np.multiply(self._w_lr, self._w_lr, out=self._w_lr)
        self._w_lr *= self.strength

        if float(self._w_lr.max()) == 0.0:
            np.copyto(self._prev_lr, self._cur_lr)
            np.copyto(self._prev_hr, hr_frame, casting="unsafe")
            return

        np.copyto(self._cur_hr, hr_frame, casting="unsafe")
        # Compute HR residual guard and Tukey biweight.
        hr_delta = self._prev_hr - self._cur_hr
        if self.channels > 1:
            hr_diff = np.max(np.abs(hr_delta), axis=2)
        else:
            hr_diff = np.abs(hr_delta)
        np.multiply(hr_diff, hr_diff, out=hr_diff)
        hr_diff *= self.inv_hr_tau2
        np.minimum(hr_diff, 1.0, out=hr_diff)
        np.subtract(1.0, hr_diff, out=hr_diff)
        np.multiply(hr_diff, hr_diff, out=hr_diff)

        w_hr = np.repeat(np.repeat(self._w_lr, self.scale, axis=0), self.scale, axis=1)
        w_hr *= hr_diff
        if self.channels > 1:
            hr_delta *= w_hr[:, :, None]
        else:
            hr_delta *= w_hr
        np.add(self._cur_hr, hr_delta, out=self._prev_hr)
        np.copyto(self._prev_lr, self._cur_lr)

        np.clip(self._prev_hr, self._clip_min, self._clip_max, out=self._cur_hr)
        np.rint(self._cur_hr, out=self._cur_hr)
        hr_frame[:] = self._cur_hr.astype(hr_frame.dtype, copy=False)

    def evidence(self) -> dict[str, Any]:
        return {
            "strength": self.strength,
            "tau": self.tau,
            "scene_cut_threshold": self.scene_cut_threshold,
            "frames_processed": self.frames_processed,
            "scene_cuts_reset": self.scene_cuts_reset,
        }
