"""Reusable limited-range NV12 buffers: enhance native Y and resize native chroma."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from PIL import Image

from .enhance_ops import (
    NHWCEnsembleRunner,
    TemporalStabilizer,
    validate_ensemble,
    validate_temporal_stabilize,
)
from .errors import SRException
from .fast_graph import TilePlan
from .ffmpeg import VideoInfo
from .image import LuminanceInput, infer_y, stitch_tile_feathered
from .runtime import Runtime


class Cubic2x:
    """Separable Catmull–Rom 2x interpolation with reusable float buffers.

    Four source neighbors per phase, replicated edges; no intermediate uint8
    rounding. It is a declared bicubic implementation, not identical to every
    library's edge and integer-rounding rules.
    """

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.vertical = np.empty((height * 2, width + 4), np.float32)
        self.output = np.empty((height * 2, width * 2), np.float32)
        self.row_scratch = np.empty((height, width + 4), np.float32)
        self.column_scratch = np.empty((height * 2, width), np.float32)

    def resize(self, padded: np.ndarray) -> np.ndarray:
        weights = (-3 / 128, 29 / 128, 111 / 128, -9 / 128)
        for phase in range(2):
            coefficients = weights if phase == 0 else weights[::-1]
            target = self.vertical[phase::2]
            for index, coefficient in enumerate(coefficients):
                start = index + phase
                np.multiply(padded[start : start + self.height], coefficient, out=self.row_scratch)
                if index == 0:
                    target[:] = self.row_scratch
                else:
                    np.add(target, self.row_scratch, out=target)
        for phase in range(2):
            coefficients = weights if phase == 0 else weights[::-1]
            target = self.output[:, phase::2]
            for index, coefficient in enumerate(coefficients):
                start = index + phase
                np.multiply(
                    self.vertical[:, start : start + self.width],
                    coefficient,
                    out=self.column_scratch,
                )
                if index == 0:
                    target[:] = self.column_scratch
                else:
                    np.add(target, self.column_scratch, out=target)
        return self.output


class NV12Enhancer:
    """One video's buffers. Returned bytes own their data, including in a queue.

    The network receives native video luminance, normalized from 16–235 to 0–1.
    Unlike the RGB path, this does not recompute Rec.601 Y from RGB. Quality must
    be measured for this delivered path. Unknown YUV range is assumed limited;
    explicitly full-range sources require the RGB path.
    """

    def __init__(
        self,
        info: VideoInfo,
        runtime: Runtime,
        strength: float = 1.0,
        *,
        allow_full_range: bool = False,
        ensemble: int = 1,
        temporal_stabilize: float = 0.0,
    ):
        if not 0 < strength <= 1:
            raise SRException("Neural strength must be greater than zero and at most one.")
        if info.color_range not in {"unknown", "tv"} and not (
            allow_full_range and info.color_range == "pc"
        ):
            raise SRException(
                "NV12 enhancement requires limited-range SDR; use --frame-format rgb24."
            )
        self.info, self.runtime = info, runtime
        self.full_range = info.color_range == "pc"
        self.strength = strength
        self.ensemble = validate_ensemble(ensemble)
        stab = validate_temporal_stabilize(temporal_stabilize)
        self._stabilizer = (
            TemporalStabilizer(
                info.height,
                info.width,
                runtime.spec.scale,
                1,
                strength=stab,
                out_bit_depth=8,
                limited_range=not self.full_range,
            )
            if stab > 0.0
            else None
        )
        self.cubic = Cubic2x(info.width, info.height) if strength < 1 else None
        spec = runtime.spec
        height = info.height + (-info.height % spec.height) + 2 * spec.halo
        width = info.width + (-info.width % spec.core) + 2 * spec.halo
        self.input = LuminanceInput(
            (info.width, info.height),
            np.empty((height, width), np.float32),
            spec,
            np.empty(spec.input_shape, np.float32),
        )
        self.y = np.empty((info.height * 2, info.width * 2), np.float32)
        self.output = np.empty(info.width * info.height * 6, np.uint8)

    def prepare_history(self) -> None:
        """Spatial inference needs no previous frame; temporal subclasses initialize it."""

    def process(self, raw: bytes) -> tuple[bytes, dict[str, float]]:
        info, spec = self.info, self.runtime.spec
        if len(raw) != info.bytes_for("nv12"):
            raise SRException("Invalid NV12 frame byte count.")
        started = perf_counter()
        pixels = np.frombuffer(raw, np.uint8)
        count = info.width * info.height
        source_y = pixels[:count].reshape(info.height, info.width)
        uv = pixels[count:].reshape(info.height // 2, info.width // 2, 2)
        padded, halo = self.input.padded_y, spec.halo
        core = padded[halo : halo + info.height, halo : halo + info.width]
        if self.full_range:
            np.multiply(source_y, 1 / 255, out=core, dtype=np.float32)
        else:
            np.subtract(source_y, 16, out=core, dtype=np.float32)
            core *= 1 / 219
            np.clip(core, 0, 1, out=core)
        rows = padded[halo : halo + info.height]
        rows[:, :halo] = core[:, :1]
        rows[:, halo + info.width :] = core[:, -1:]
        padded[:halo] = padded[halo]
        padded[halo + info.height :] = padded[halo + info.height - 1]
        self.prepare_history()
        timings = {"preprocessing_ms": (perf_counter() - started) * 1000}
        infer_y(self.input, self.runtime, timings, self.y, ensemble=self.ensemble)
        started = perf_counter()
        if not np.isfinite(self.y).all():
            raise SRException("Invalid planar luminance output.")
        if self.cubic is not None:
            # A fixed, declared blend reduces ringing; inference still runs on every tile.
            if halo >= 2:
                context = padded[
                    halo - 2 : halo + info.height + 2, halo - 2 : halo + info.width + 2
                ]
            else:
                context = np.pad(core, 2, mode="edge")
            baseline = self.cubic.resize(context)
            self.y *= self.strength
            baseline *= 1 - self.strength
            self.y += baseline
        timings["fusion_and_finite_check_ms"] = (perf_counter() - started) * 1000
        phase = perf_counter()
        if self.full_range:
            self.y *= 255
            np.clip(self.y, 0, 255, out=self.y)
        else:
            self.y *= 219
            self.y += 16
            np.clip(self.y, 16, 235, out=self.y)
        np.rint(self.y, out=self.y)
        self.output[: count * 4] = self.y.ravel()
        if self._stabilizer is not None:
            self._stabilizer.apply(
                source_y, self.output[: count * 4].reshape(info.height * 2, info.width * 2)
            )
        timings["luminance_quantization_ms"] = (perf_counter() - phase) * 1000
        phase = perf_counter()
        target_uv = self.output[count * 4 :].reshape(info.height, info.width, 2)
        for channel in range(2):
            plane = Image.fromarray(uv[:, :, channel]).resize(
                (info.width, info.height), Image.Resampling.LANCZOS
            )
            target_uv[:, :, channel] = np.asarray(plane)
        timings["chroma_scaling_ms"] = (perf_counter() - phase) * 1000
        phase = perf_counter()
        result = self.output.tobytes()
        timings["output_copy_ms"] = (perf_counter() - phase) * 1000
        timings["postprocessing_ms"] = (perf_counter() - started) * 1000
        return result, timings

    def stabilizer_evidence(self) -> dict | None:
        return self._stabilizer.evidence() if self._stabilizer is not None else None

    def close(self) -> None:
        """Release any background worker resources (no-op for single-thread enhancer)."""


def _resize_chroma_plane(plane: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize one 8-bit chroma plane on a CPU worker thread using 3-lobe Lanczos."""
    resized = Image.fromarray(np.ascontiguousarray(plane)).resize(
        (width, height), Image.Resampling.LANCZOS
    )
    return np.asarray(resized, dtype=np.uint8)


def _resize_chroma_plane_10bit(
    plane: np.ndarray, width: int, height: int, limited_range: bool
) -> np.ndarray:
    """Resize one 8-bit chroma plane directly in float32 Lanczos to 10-bit uint16."""
    plane_f32 = np.ascontiguousarray(plane, dtype=np.float32)
    resized = np.array(
        Image.fromarray(plane_f32, mode="F").resize((width, height), Image.Resampling.LANCZOS),
        dtype=np.float32,
        copy=True,
    )
    if limited_range:
        resized *= 4.0
        np.clip(resized, 64.0, 960.0, out=resized)
    else:
        resized *= 1023.0 / 255.0
        np.clip(resized, 0.0, 1023.0, out=resized)
    np.rint(resized, out=resized)
    return resized.astype(np.uint16)


class FastNV12Enhancer:
    """Zero-copy NHWC uint8-I/O NV12 enhancer overlapping Hexagon NPU Y-SR with CPU UV bicubic.

    - Eliminates CPU luminance float normalization, tiling/stitching (for full-frame),
      redundant isfinite scans, float->uint8 quantization, and output tobytes() copies.
    - Runs 2-thread Oryon CPU BICUBIC U/V upscaling concurrently while the Hexagon NPU
      executes native uint8->uint8 NHWC inference via pre-bound ORT IoBinding.
    - Supports both single-call full-frame execution and adaptive large-tile NHWC execution
      for very high resolution inputs (e.g. 4K->8K) or heavy models.
    """

    def __init__(
        self,
        info: VideoInfo,
        runtime: Runtime,
        plan: TilePlan,
        *,
        ring_size: int | None = None,
        allow_full_range: bool = False,
        ensemble: int = 1,
        temporal_stabilize: float = 0.0,
        target_bit_depth: int | None = None,
        graph_out_bits: int | None = None,
    ) -> None:
        if info.color_range not in {"unknown", "tv"} and not (
            allow_full_range and info.color_range == "pc"
        ):
            raise SRException(
                "NV12 enhancement requires limited-range SDR; use --frame-format rgb24."
            )
        if runtime.io_dtype != "uint8" or runtime.layout != "nhwc":
            raise SRException("FastNV12Enhancer requires an NHWC uint8-I/O runtime.")
        if runtime.out_dtype not in {"uint8", "uint16"}:
            raise SRException("FastNV12Enhancer supports uint8 (NV12) or uint16 (yuv420p10le) out.")
        self.info = info
        self.runtime = runtime
        self.plan = plan
        self.scale = runtime.spec.scale
        resolved_target = (
            (10 if runtime.out_dtype == "uint16" else 8)
            if target_bit_depth is None
            else target_bit_depth
        )
        resolved_graph_bits = (
            (10 if runtime.out_dtype == "uint16" else 8)
            if graph_out_bits is None
            else graph_out_bits
        )
        self.ten_bit_out = resolved_target == 10
        self.limited_range = info.color_range != "pc"
        self.out_np_dtype = np.uint16 if self.ten_bit_out else np.uint8
        self.ensemble = validate_ensemble(ensemble)
        self._runner = NHWCEnsembleRunner(
            runtime,
            ensemble=self.ensemble,
            target_dtype=self.out_np_dtype,
            graph_out_bits=resolved_graph_bits,
            limited_range=self.limited_range,
        )
        stab = validate_temporal_stabilize(temporal_stabilize)
        self._stabilizer = (
            TemporalStabilizer(
                info.height,
                info.width,
                self.scale,
                1,
                strength=stab,
                out_bit_depth=10 if self.ten_bit_out else 8,
                limited_range=self.limited_range,
            )
            if stab > 0.0
            else None
        )
        elem_bytes = 2 if self.ten_bit_out else 1
        self.in_y_bytes = info.width * info.height
        self.out_width = info.width * self.scale
        self.out_height = info.height * self.scale
        self.out_y_bytes = self.out_width * self.out_height * elem_bytes
        self.out_uv_width = self.out_width // 2
        self.out_uv_height = self.out_height // 2
        self.out_plane_uv_bytes = self.out_uv_width * self.out_uv_height * elem_bytes
        self.out_uv_bytes = self.out_plane_uv_bytes * 2
        self.expected_in_bytes = info.bytes_for("nv12")
        self._uv_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="npu-sr-uv")
        out_total = self.out_y_bytes + self.out_uv_bytes
        self._ring = [bytearray(out_total) for _ in range(ring_size)] if ring_size else None
        self._ring_idx = 0

        self._pad_full = plan.full_frame and (
            plan.tile_height != info.height or plan.tile_width != info.width
        )
        # Pre-allocate scratch buffers when tiling or full-frame alignment padding is needed.
        if not plan.full_frame:
            pad_h = info.height + (-info.height % plan.core_height) + 2 * plan.halo
            pad_w = info.width + (-info.width % plan.core_width) + 2 * plan.halo
            self._padded_y = np.empty((pad_h, pad_w), dtype=np.uint8)
            self._tile_in = np.empty((1, plan.tile_height, plan.tile_width, 1), dtype=np.uint8)
            self._tile_out = np.empty(
                (1, plan.tile_height * self.scale, plan.tile_width * self.scale, 1),
                dtype=self.out_np_dtype,
            )
        elif self._pad_full:
            self._padded_y = None
            self._tile_in = np.empty((1, plan.tile_height, plan.tile_width, 1), dtype=np.uint8)
            self._tile_out = np.empty(
                (1, plan.tile_height * self.scale, plan.tile_width * self.scale, 1),
                dtype=self.out_np_dtype,
            )
        else:
            self._padded_y = None
            self._tile_in = None
            self._tile_out = None

    def process(self, raw: bytes | bytearray) -> tuple[bytearray, dict[str, float]]:
        info = self.info
        if len(raw) != self.expected_in_bytes:
            raise SRException("Invalid NV12 frame byte count.")

        started = perf_counter()
        pixels = np.frombuffer(raw, np.uint8)
        uv_in = pixels[self.in_y_bytes :].reshape(info.height // 2, info.width // 2, 2)
        if self._ring is not None:
            out_buf = self._ring[self._ring_idx]
            self._ring_idx = (self._ring_idx + 1) % len(self._ring)
        else:
            out_buf = bytearray(self.out_y_bytes + self.out_uv_bytes)

        # Launch U and V Lanczos upscaling concurrently on two Oryon cores BEFORE invoking NPU.
        if self.ten_bit_out:
            fut_u = self._uv_pool.submit(
                _resize_chroma_plane_10bit,
                uv_in[:, :, 0],
                self.out_uv_width,
                self.out_uv_height,
                self.limited_range,
            )
            fut_v = self._uv_pool.submit(
                _resize_chroma_plane_10bit,
                uv_in[:, :, 1],
                self.out_uv_width,
                self.out_uv_height,
                self.limited_range,
            )
        else:
            fut_u = self._uv_pool.submit(
                _resize_chroma_plane, uv_in[:, :, 0], self.out_uv_width, self.out_uv_height
            )
            fut_v = self._uv_pool.submit(
                _resize_chroma_plane, uv_in[:, :, 1], self.out_uv_width, self.out_uv_height
            )

        y_out = np.frombuffer(out_buf, self.out_np_dtype, self.out_width * self.out_height).reshape(
            1, self.out_height, self.out_width, 1
        )
        pre_ms = (perf_counter() - started) * 1000

        if self.plan.full_frame:
            if self._pad_full:
                assert self._tile_in is not None and self._tile_out is not None
                src_y = np.frombuffer(raw, np.uint8, self.in_y_bytes).reshape(
                    info.height, info.width
                )
                buf = self._tile_in[0, :, :, 0]
                buf[: info.height, : info.width] = src_y
                if self.plan.tile_width > info.width:
                    buf[: info.height, info.width :] = src_y[:, -1:]
                if self.plan.tile_height > info.height:
                    buf[info.height :, :] = buf[info.height - 1 : info.height, :]
                t_inf = perf_counter()
                self._runner.run(self._tile_in, self._tile_out)
                inf_ms = (perf_counter() - t_inf) * 1000
                y_out[0] = self._tile_out[0, : self.out_height, : self.out_width]
            else:
                y_in = np.frombuffer(raw, np.uint8, self.in_y_bytes).reshape(
                    1, info.height, info.width, 1
                )
                t_inf = perf_counter()
                self._runner.run(y_in, y_out)
                inf_ms = (perf_counter() - t_inf) * 1000
            extract_ms, stitch_ms = 0.0, 0.0
        else:
            assert self._padded_y is not None
            assert self._tile_in is not None
            assert self._tile_out is not None
            source_y = pixels[: self.in_y_bytes].reshape(info.height, info.width)
            halo = self.plan.halo
            padded = self._padded_y
            core = padded[halo : halo + info.height, halo : halo + info.width]
            core[:] = source_y
            rows = padded[halo : halo + info.height]
            rows[:, :halo] = core[:, :1]
            rows[:, halo + info.width :] = core[:, -1:]
            padded[:halo] = padded[halo]
            padded[halo + info.height :] = padded[halo + info.height - 1]
            pre_ms = (perf_counter() - started) * 1000

            extract_s = 0.0
            inf_s = 0.0
            stitch_s = 0.0
            scale = self.scale
            th, tw = self.plan.tile_height, self.plan.tile_width
            ch, cw = self.plan.core_height, self.plan.core_width
            border = halo * scale
            feather = min(4 * scale, border)
            y_out_hwc = y_out[0]
            for top in range(0, info.height, ch):
                for left in range(0, info.width, cw):
                    t0 = perf_counter()
                    self._tile_in[0, :, :, 0] = padded[top : top + th, left : left + tw]
                    extract_s += perf_counter() - t0
                    t0 = perf_counter()
                    self._runner.run(self._tile_in, self._tile_out)
                    inf_s += perf_counter() - t0
                    t0 = perf_counter()
                    kept_h = min(ch, info.height - top) * scale
                    kept_w = min(cw, info.width - left) * scale
                    stitch_tile_feathered(
                        y_out_hwc,
                        self._tile_out[0],
                        top * scale,
                        left * scale,
                        kept_h,
                        kept_w,
                        border,
                        feather,
                    )
                    stitch_s += perf_counter() - t0
            extract_ms = extract_s * 1000
            inf_ms = inf_s * 1000
            stitch_ms = stitch_s * 1000

        t_post = perf_counter()
        if self._stabilizer is not None:
            src_y_2d = pixels[: self.in_y_bytes].reshape(info.height, info.width)
            self._stabilizer.apply(src_y_2d, y_out[0, :, :, 0])
        u_hr = fut_u.result()
        v_hr = fut_v.result()
        if self.ten_bit_out:
            uv_elems = self.out_uv_width * self.out_uv_height
            u_out = np.frombuffer(out_buf, np.uint16, uv_elems, offset=self.out_y_bytes).reshape(
                self.out_uv_height, self.out_uv_width
            )
            v_out = np.frombuffer(
                out_buf,
                np.uint16,
                uv_elems,
                offset=self.out_y_bytes + self.out_plane_uv_bytes,
            ).reshape(self.out_uv_height, self.out_uv_width)
            u_out[:] = u_hr
            v_out[:] = v_hr
        else:
            uv_out = np.frombuffer(
                out_buf, np.uint8, self.out_uv_bytes, offset=self.out_y_bytes
            ).reshape(self.out_uv_height, self.out_uv_width, 2)
            uv_out[:, :, 0] = u_hr
            uv_out[:, :, 1] = v_hr
        chroma_wait_ms = (perf_counter() - t_post) * 1000

        timings = {
            "preprocessing_ms": pre_ms,
            "tile_extraction_ms": extract_ms,
            "inference_ms": inf_ms,
            "stitching_ms": stitch_ms,
            "fusion_and_finite_check_ms": 0.0,
            "luminance_quantization_ms": 0.0,
            "chroma_scaling_ms": chroma_wait_ms,
            "output_copy_ms": 0.0,
            "postprocessing_ms": chroma_wait_ms,
        }
        return out_buf, timings

    def stabilizer_evidence(self) -> dict | None:
        return self._stabilizer.evidence() if self._stabilizer is not None else None

    def close(self) -> None:
        self._uv_pool.shutdown(wait=True)


class FastRGBVideoEnhancer:
    """Zero-copy NHWC uint8-I/O RGB24 video enhancer for native RGB 2x/4x models on Hexagon NPU.

    - Consumes raw RGB24 bytes directly as [1, H, W, 3] uint8 (no CPU float32 normalization,
      no RGB<->YCbCr conversion, no output tobytes() copy).
    - Supports both single-call full-frame execution and edge-padded large-tile NHWC execution
      for 4x restoration models (e.g. Real-ESRGAN Compact v3) or 4K inputs.
    """

    def __init__(
        self,
        info: VideoInfo,
        runtime: Runtime,
        plan: TilePlan,
        *,
        ring_size: int | None = None,
        ensemble: int = 1,
        temporal_stabilize: float = 0.0,
        target_bit_depth: int | None = None,
        graph_out_bits: int | None = None,
    ) -> None:
        if runtime.io_dtype != "uint8" or runtime.layout != "nhwc":
            raise SRException("FastRGBVideoEnhancer requires an NHWC uint8-I/O runtime.")
        if runtime.out_dtype not in {"uint8", "uint16"}:
            raise SRException(
                "FastRGBVideoEnhancer supports uint8 (rgb24) or uint16 (rgb48le) out."
            )
        if runtime.spec.color_space != "rgb":
            raise SRException("FastRGBVideoEnhancer requires a native RGB model.")
        self.info = info
        self.runtime = runtime
        self.plan = plan
        self.scale = runtime.spec.scale
        resolved_target = (
            (10 if runtime.out_dtype == "uint16" else 8)
            if target_bit_depth is None
            else target_bit_depth
        )
        resolved_graph_bits = (
            (16 if runtime.out_dtype == "uint16" else 8)
            if graph_out_bits is None
            else graph_out_bits
        )
        self.ten_bit_out = resolved_target == 10
        self.out_np_dtype = np.uint16 if self.ten_bit_out else np.uint8
        self.ensemble = validate_ensemble(ensemble)
        self._runner = NHWCEnsembleRunner(
            runtime,
            ensemble=self.ensemble,
            target_dtype=self.out_np_dtype,
            graph_out_bits=resolved_graph_bits,
            limited_range=False,
        )
        stab = validate_temporal_stabilize(temporal_stabilize)
        self._stabilizer = (
            TemporalStabilizer(
                info.height,
                info.width,
                self.scale,
                3,
                strength=stab,
                out_bit_depth=16 if self.ten_bit_out else 8,
                limited_range=False,
            )
            if stab > 0.0
            else None
        )
        self.out_width = info.width * self.scale
        self.out_height = info.height * self.scale
        self.expected_in_bytes = info.bytes_for("rgb24")
        self.out_bytes = self.out_width * self.out_height * 3 * np.dtype(self.out_np_dtype).itemsize
        self._ring = [bytearray(self.out_bytes) for _ in range(ring_size)] if ring_size else None
        self._ring_idx = 0

        self._pad_full = plan.full_frame and (
            plan.tile_height != info.height or plan.tile_width != info.width
        )
        if not plan.full_frame:
            pad_h = info.height + (-info.height % plan.core_height) + 2 * plan.halo
            pad_w = info.width + (-info.width % plan.core_width) + 2 * plan.halo
            self._padded = np.empty((pad_h, pad_w, 3), dtype=np.uint8)
            self._tile_in = np.empty((1, plan.tile_height, plan.tile_width, 3), dtype=np.uint8)
            self._tile_out = np.empty(
                (1, plan.tile_height * self.scale, plan.tile_width * self.scale, 3),
                dtype=self.out_np_dtype,
            )
        elif self._pad_full:
            self._padded = None
            self._tile_in = np.empty((1, plan.tile_height, plan.tile_width, 3), dtype=np.uint8)
            self._tile_out = np.empty(
                (1, plan.tile_height * self.scale, plan.tile_width * self.scale, 3),
                dtype=self.out_np_dtype,
            )
        else:
            self._padded = None
            self._tile_in = None
            self._tile_out = None

    def process(self, raw: bytes | bytearray) -> tuple[bytearray, dict[str, float]]:
        info = self.info
        if len(raw) != self.expected_in_bytes:
            raise SRException("Invalid RGB24 frame byte count.")

        started = perf_counter()
        if self._ring is not None:
            out_buf = self._ring[self._ring_idx]
            self._ring_idx = (self._ring_idx + 1) % len(self._ring)
        else:
            out_buf = bytearray(self.out_bytes)
        rgb_out = np.frombuffer(out_buf, self.out_np_dtype).reshape(
            1, self.out_height, self.out_width, 3
        )

        if self.plan.full_frame:
            if self._pad_full:
                assert self._tile_in is not None and self._tile_out is not None
                src_rgb = np.frombuffer(raw, np.uint8).reshape(info.height, info.width, 3)
                buf = self._tile_in[0]
                buf[: info.height, : info.width] = src_rgb
                if self.plan.tile_width > info.width:
                    buf[: info.height, info.width :] = src_rgb[:, -1:, :]
                if self.plan.tile_height > info.height:
                    buf[info.height :, :] = buf[info.height - 1 : info.height, :, :]
                pre_ms = (perf_counter() - started) * 1000
                t_inf = perf_counter()
                self._runner.run(self._tile_in, self._tile_out)
                inf_ms = (perf_counter() - t_inf) * 1000
                rgb_out[0] = self._tile_out[0, : self.out_height, : self.out_width]
            else:
                rgb_in = np.frombuffer(raw, np.uint8).reshape(1, info.height, info.width, 3)
                pre_ms = (perf_counter() - started) * 1000
                t_inf = perf_counter()
                self._runner.run(rgb_in, rgb_out)
                inf_ms = (perf_counter() - t_inf) * 1000
            extract_ms, stitch_ms = 0.0, 0.0
        else:
            assert self._padded is not None
            assert self._tile_in is not None
            assert self._tile_out is not None
            source_rgb = np.frombuffer(raw, np.uint8).reshape(info.height, info.width, 3)
            halo = self.plan.halo
            padded = self._padded
            core = padded[halo : halo + info.height, halo : halo + info.width]
            core[:] = source_rgb
            rows = padded[halo : halo + info.height]
            rows[:, :halo] = core[:, :1]
            rows[:, halo + info.width :] = core[:, -1:]
            padded[:halo] = padded[halo]
            padded[halo + info.height :] = padded[halo + info.height - 1]
            pre_ms = (perf_counter() - started) * 1000

            extract_s, inf_s, stitch_s = 0.0, 0.0, 0.0
            scale = self.scale
            th, tw = self.plan.tile_height, self.plan.tile_width
            ch, cw = self.plan.core_height, self.plan.core_width
            border = halo * scale
            feather = min(4 * scale, border)
            out_hwc = rgb_out[0]
            for top in range(0, info.height, ch):
                for left in range(0, info.width, cw):
                    t0 = perf_counter()
                    self._tile_in[0] = padded[top : top + th, left : left + tw]
                    extract_s += perf_counter() - t0
                    t0 = perf_counter()
                    self._runner.run(self._tile_in, self._tile_out)
                    inf_s += perf_counter() - t0
                    t0 = perf_counter()
                    kept_h = min(ch, info.height - top) * scale
                    kept_w = min(cw, info.width - left) * scale
                    stitch_tile_feathered(
                        out_hwc,
                        self._tile_out[0],
                        top * scale,
                        left * scale,
                        kept_h,
                        kept_w,
                        border,
                        feather,
                    )
                    stitch_s += perf_counter() - t0
            extract_ms = extract_s * 1000
            inf_ms = inf_s * 1000
            stitch_ms = stitch_s * 1000

        post_ms = 0.0
        if self._stabilizer is not None:
            t_post = perf_counter()
            src_rgb_3d = np.frombuffer(raw, np.uint8).reshape(info.height, info.width, 3)
            self._stabilizer.apply(src_rgb_3d, rgb_out[0])
            post_ms = (perf_counter() - t_post) * 1000

        timings = {
            "preprocessing_ms": pre_ms,
            "tile_extraction_ms": extract_ms,
            "inference_ms": inf_ms,
            "stitching_ms": stitch_ms,
            "postprocessing_ms": post_ms,
        }
        return out_buf, timings

    def stabilizer_evidence(self) -> dict | None:
        return self._stabilizer.evidence() if self._stabilizer is not None else None

    def close(self) -> None:
        """No background threads to release."""


class ChainedRGBVideoEnhancer:
    """In-memory two-stage NPU RGB video enhancer (e.g. realesrgan-x2plus -> span-ch52-x2).

    Passes Stage 1's uint8 RGB24 output directly into Stage 2 in RAM with zero
    intermediate disk encode/decode and zero generation loss. Supports 1x->2x,
    1x->4x, 2x->2x (4x), and 2x->4x (8x) cascades with full 10/16-bit Stage 2
    output and per-stage temporal stabilization.
    """

    def __init__(
        self,
        stage1: FastRGBVideoEnhancer,
        stage2: FastRGBVideoEnhancer,
    ) -> None:
        self.stage1 = stage1
        self.stage2 = stage2
        self.scale = stage1.scale * stage2.scale
        self.out_width = stage2.out_width
        self.out_height = stage2.out_height
        self.ten_bit_out = stage2.ten_bit_out

    def process(self, raw: bytes | bytearray) -> tuple[bytearray, dict[str, float]]:
        mid_buf, t1 = self.stage1.process(raw)
        out_buf, t2 = self.stage2.process(mid_buf)
        timings = {
            "preprocessing_ms": t1["preprocessing_ms"] + t2["preprocessing_ms"],
            "tile_extraction_ms": t1["tile_extraction_ms"] + t2["tile_extraction_ms"],
            "inference_ms": t1["inference_ms"] + t2["inference_ms"],
            "stage1_inference_ms": t1["inference_ms"],
            "stage2_inference_ms": t2["inference_ms"],
            "stitching_ms": t1["stitching_ms"] + t2["stitching_ms"],
            "postprocessing_ms": t1["postprocessing_ms"] + t2["postprocessing_ms"],
        }
        return out_buf, timings

    def stabilizer_evidence(self) -> dict | None:
        e1 = self.stage1.stabilizer_evidence()
        e2 = self.stage2.stabilizer_evidence()
        if e1 is None and e2 is None:
            return None
        return {"stage1": e1, "stage2": e2}

    def close(self) -> None:
        self.stage1.close()
        self.stage2.close()
