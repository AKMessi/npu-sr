"""Deterministic luminance & native RGB SR, fast NHWC uint8-IO, and tile stitching."""

import os
import tempfile
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .enhance_ops import NHWCEnsembleRunner, run_nchw_ensemble, validate_ensemble
from .errors import SRException
from .fast_graph import TilePlan
from .model import MODELS, ModelSpec, manifest_spec, validate_model

if TYPE_CHECKING:
    from .runtime import Runtime

MAX_PIXELS = 16_000_000
FORMATS = {"PNG", "JPEG", "WEBP"}


@dataclass
class LuminanceInput:
    size: tuple[int, int]
    padded_y: np.ndarray
    spec: ModelSpec = MODELS["espcn-x2"]
    buffer: np.ndarray | None = None
    previous_y: np.ndarray | None = None
    previous_features: np.ndarray | None = None

    @property
    def tile_count(self) -> int:
        width, height = self.size
        core = self.spec.core
        return ((width + core - 1) // core) * ((height + self.spec.height - 1) // self.spec.height)

    def tiles(self) -> Iterator[tuple[int, int, np.ndarray]]:
        width, height = self.size
        core = self.spec.core
        tile_h, tile_w = self.spec.input_shape[2:]
        # One contiguous input buffer per image, reused for each synchronous ORT call.
        buffer = (
            self.buffer if self.buffer is not None else np.empty(self.spec.input_shape, np.float32)
        )
        if self.spec.input_channels in {2, 6}:
            if self.previous_y is None or self.previous_y.shape != self.padded_y.shape:
                raise SRException("Temporal tiling requires a matching previous-frame plane.")
            if self.spec.input_channels == 6 and (
                self.previous_features is None
                or self.previous_features.shape != (4, *self.padded_y.shape)
            ):
                raise SRException(
                    "Recurrent tiling requires four matching previous subpixel planes."
                )
        elif self.spec.input_channels != 1:
            raise SRException("Unsupported image tile channel count.")
        for top in range(0, height, self.spec.height):
            for left in range(0, width, core):
                current = self.padded_y[top : top + tile_h, left : left + tile_w]
                if self.previous_y is not None and self.spec.input_channels in {2, 6}:
                    buffer[0, 0] = self.previous_y[top : top + tile_h, left : left + tile_w]
                    buffer[0, 1] = current
                    if self.spec.input_channels == 6:
                        buffer[0, 2:] = self.previous_features[
                            :, top : top + tile_h, left : left + tile_w
                        ]
                else:
                    buffer[0, 0] = current
                yield left, top, buffer


@dataclass
class PreparedImage:
    rgb: Image.Image
    alpha: Image.Image | None
    padded_y: np.ndarray
    cb: np.ndarray
    cr: np.ndarray
    spec: ModelSpec = MODELS["espcn-x2"]

    @property
    def size(self) -> tuple[int, int]:
        return self.rgb.size

    @property
    def tile_count(self) -> int:
        return LuminanceInput(self.size, self.padded_y, self.spec).tile_count

    def tiles(self) -> Iterator[tuple[int, int, np.ndarray]]:
        return LuminanceInput(self.size, self.padded_y, self.spec).tiles()


def load_image(path: Path) -> Image.Image:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                if image.format not in FORMATS:
                    raise SRException("Unsupported input format. Use PNG, JPEG, or WebP.")
                if image.width * image.height > MAX_PIXELS:
                    raise SRException(f"Image exceeds the limit of {MAX_PIXELS:,} pixels.")
                if getattr(image, "n_frames", 1) > 1:
                    raise SRException("Animated images are unsupported. Supply one still image.")
                oriented = ImageOps.exif_transpose(image)
                has_alpha = "A" in oriented.getbands() or "transparency" in oriented.info
                return oriented.convert("RGBA" if has_alpha else "RGB")
    except SRException:
        raise
    except (
        OSError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise SRException(f"Cannot load image '{path}': {exc}") from exc


def preprocess(image: Image.Image, spec: ModelSpec = MODELS["espcn-x2"]) -> PreparedImage:
    if spec.input_channels != 1:
        raise SRException("Temporal models require the NV12 video pipeline, not a still image.")
    rgb = image.convert("RGB")
    pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    red, green, blue = pixels.transpose(2, 0, 1)
    y = red * 0.299 + green * 0.587 + blue * 0.114
    cb, cr = (blue - y) * 0.564 + 0.5, (red - y) * 0.713 + 0.5
    height, width = y.shape
    # Repeat edge pixels only at the image boundary, not at internal tile boundaries.
    bottom = spec.halo + (-height % spec.height)
    right = spec.halo + (-width % spec.core)
    padded = np.pad(y, ((spec.halo, bottom), (spec.halo, right)), mode="edge")
    alpha = image.getchannel("A") if "A" in image.getbands() else None
    return PreparedImage(rgb, alpha, padded, cb, cr, spec)


def resize_plane(plane: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(
        Image.fromarray(plane.astype(np.float32)).resize(size, Image.Resampling.BICUBIC),
        dtype=np.float32,
    )


def postprocess(y: np.ndarray, image: PreparedImage) -> Image.Image:
    width, height = image.size
    size = (width * image.spec.scale, height * image.spec.scale)
    if y.shape != (size[1], size[0]) or not np.isfinite(y).all():
        raise SRException("Invalid luminance output shape or values.")
    cb = (resize_plane(image.cb, size) if image.spec.scale != 1 else image.cb) - 0.5
    cr = (resize_plane(image.cr, size) if image.spec.scale != 1 else image.cr) - 0.5
    red = y + cr / 0.713
    blue = y + cb / 0.564
    green = (y - 0.299 * red - 0.114 * blue) / 0.587
    # Quantize each plane in place; avoid several full-size float RGB temporaries.
    pixels = np.empty((size[1], size[0], 3), dtype=np.uint8)
    for index, plane in enumerate((red, green, blue)):
        np.clip(plane, 0, 1, out=plane)
        plane *= 255
        np.rint(plane, out=plane)
        pixels[:, :, index] = plane
    result = Image.fromarray(pixels)
    if image.alpha is not None:
        result.putalpha(image.alpha.resize(size, Image.Resampling.BICUBIC))
    return result


def infer_y(
    image: PreparedImage | LuminanceInput,
    runtime: "Runtime",
    timings: dict[str, float] | None = None,
    output: np.ndarray | None = None,
    *,
    ensemble: int = 1,
) -> tuple[np.ndarray, float]:
    validate_ensemble(ensemble)
    width, height = image.size
    core, scale = image.spec.core, image.spec.scale
    if hasattr(runtime, "spec") and runtime.spec != image.spec:
        raise SRException("Image tile contract does not match the selected model.")
    if output is None:
        output = np.empty((height * scale, width * scale), dtype=np.float32)
    elif output.shape != (height * scale, width * scale) or output.dtype != np.float32:
        raise SRException("Invalid reusable luminance output buffer.")
    inference_seconds = 0.0
    extraction_seconds, stitching_seconds = 0.0, 0.0
    iterator = iter(image.tiles())
    while True:
        started = perf_counter()
        try:
            left, top, tensor = next(iterator)
        except StopIteration:
            break
        extraction_seconds += perf_counter() - started
        started = perf_counter()
        tile = run_nchw_ensemble(runtime, tensor, ensemble)[0, 0]
        inference_seconds += perf_counter() - started
        started = perf_counter()
        kept_w = min(core, width - left) * scale
        kept_h = min(image.spec.height, height - top) * scale
        border = image.spec.halo * scale
        output[top * scale : top * scale + kept_h, left * scale : left * scale + kept_w] = tile[
            border : border + kept_h, border : border + kept_w
        ]
        stitching_seconds += perf_counter() - started
    if timings is not None:
        timings.update(
            tile_extraction_ms=extraction_seconds * 1000,
            inference_ms=inference_seconds * 1000,
            stitching_ms=stitching_seconds * 1000,
        )
    return output, inference_seconds * 1000


def save_image(image: Image.Image, path: Path) -> None:
    """Publish a complete encoded image atomically; preserve prior output on failure."""
    extension = path.suffix.lower()
    if extension not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise SRException("Unsupported output extension. Use .png, .jpg, .jpeg, or .webp.")
    if extension in {".jpg", ".jpeg"} and "A" in image.getbands():
        # JPEG has no alpha: flatten onto white rather than discard hidden transparency.
        background = Image.new("RGB", image.size, "white")
        background.paste(image, mask=image.getchannel("A"))
        image = background
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=".npu-sr-", suffix=extension, dir=path.parent)
        os.close(descriptor)
        temporary = Path(name)
        image.save(temporary, **({"quality": 95} if extension != ".png" else {}))
        os.replace(temporary, path)
    except (OSError, ValueError) as exc:
        raise SRException(f"Cannot save output '{path}': {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def create_image_runtime(
    model_file: Path,
    device: str,
    image_size: tuple[int, int],
    *,
    verbose: bool = False,
    cache_dir: Path | None = None,
    performance_mode: str = "burst",
    ensemble: int = 1,
    precision: str = "fp16",
) -> tuple["Runtime", TilePlan | None]:
    """Build an NHWC uint8-I/O Runtime for NPU image inference, falling back cleanly if needed."""
    from .fast_graph import build_nhwc_onnx, can_specialize_nhwc, plan_nhwc_geometry
    from .quantize import build_quantized_nhwc_onnx, validate_precision
    from .runtime import Runtime

    validate_ensemble(ensemble)
    validate_precision(precision)
    if precision != "fp16" and device not in {"npu", "auto"}:
        raise SRException(
            f"--precision {precision} targets Qualcomm Hexagon NPU (--device npu or auto)."
        )
    manifest = validate_model(model_file)
    spec = manifest_spec(manifest)
    if spec.input_channels not in {1, 3}:
        raise SRException("Temporal models require the NV12 video pipeline, not a still image.")

    effective_cache = cache_dir
    if effective_cache is None and device != "cpu":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
        effective_cache = root / "npu-sr" / "contexts"

    width, height = image_size
    if device in {"npu", "auto"} and can_specialize_nhwc(model_file):
        plan = plan_nhwc_geometry(width, height, spec)
        graph_cache_root = effective_cache or (
            Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "npu-sr" / "contexts"
        )
        use_qdq = precision != "fp16" and not (spec.quantized and precision == "w8a8")
        out_bits = (
            (16 if spec.color_space == "rgb" else 10)
            if (ensemble > 1 and not spec.quantized and precision != "w8a8")
            else 8
        )
        if use_qdq:
            derived_graph, derived_key = build_quantized_nhwc_onnx(
                model_file,
                manifest["sha256"],
                spec,
                plan.tile_height,
                plan.tile_width,
                graph_cache_root,
                precision=precision,
                limited_range=False,
                out_bit_depth=out_bits,
            )
        else:
            derived_graph, derived_key = build_nhwc_onnx(
                model_file,
                manifest["sha256"],
                spec,
                plan.tile_height,
                plan.tile_width,
                graph_cache_root,
                io_dtype="uint8",
                limited_range=False,
                out_bit_depth=out_bits,
            )
        in_shape = [1, plan.tile_height, plan.tile_width, spec.input_channels]
        out_shape = [
            1,
            plan.tile_height * spec.scale,
            plan.tile_width * spec.scale,
            spec.out_channels,
        ]
        runtime = Runtime(
            model_file,
            device,
            verbose,
            effective_cache,
            performance_mode,
            override_graph=derived_graph,
            input_shape=in_shape,
            output_shape=out_shape,
            io_dtype="uint8",
            out_dtype="uint16" if out_bits != 8 else "uint8",
            layout="nhwc",
            graph_key=derived_key,
            precision=precision,
        )
        if runtime.backend == "npu":
            return runtime, plan
        # Auto fell back to CPU: rebuild standard CPU runtime on original float32 graph.
        return Runtime(model_file, "cpu", verbose, effective_cache), None

    if precision != "fp16":
        raise SRException(
            f"--precision {precision} requires an NHWC-specializable spatial model on NPU."
        )
    return Runtime(model_file, device, verbose, effective_cache, performance_mode), None


def stitch_tile_feathered(
    out_hwc: np.ndarray,
    tile_hwc: np.ndarray,
    y0: int,
    x0: int,
    kept_h: int,
    kept_w: int,
    border: int,
    feather: int,
) -> None:
    """Copy a tile's valid core and apply C1 raised-cosine feathering across left/top seams."""
    out_hwc[y0 : y0 + kept_h, x0 : x0 + kept_w] = tile_hwc[
        border : border + kept_h, border : border + kept_w
    ]
    if feather <= 0:
        return
    if x0 > 0:
        fw = min(feather, x0, border)
        t_x = np.arange(1, fw + 1, dtype=np.float32) / (fw + 1)
        wx = (0.5 - 0.5 * np.cos(np.pi * t_x)).reshape(1, fw, 1)
        left_prev = out_hwc[y0 : y0 + kept_h, x0 - fw : x0].astype(np.float32)
        left_curr = tile_hwc[border : border + kept_h, border - fw : border].astype(np.float32)
        out_hwc[y0 : y0 + kept_h, x0 - fw : x0] = np.rint(
            left_prev * (1.0 - wx) + left_curr * wx
        ).astype(out_hwc.dtype)
    if y0 > 0:
        fh = min(feather, y0, border)
        t_y = np.arange(1, fh + 1, dtype=np.float32) / (fh + 1)
        wy = (0.5 - 0.5 * np.cos(np.pi * t_y)).reshape(fh, 1, 1)
        top_prev = out_hwc[y0 - fh : y0, x0 : x0 + kept_w].astype(np.float32)
        top_curr = tile_hwc[border - fh : border, border : border + kept_w].astype(np.float32)
        out_hwc[y0 - fh : y0, x0 : x0 + kept_w] = np.rint(
            top_prev * (1.0 - wy) + top_curr * wy
        ).astype(out_hwc.dtype)


def _run_nhwc_u8_tiles(
    src_hwc: np.ndarray,
    runtime: "Runtime",
    plan: TilePlan,
    timings: dict[str, float],
    *,
    ensemble: int = 1,
) -> np.ndarray:
    """Execute full-frame or edge-padded NHWC uint8 inference directly into an output array."""
    height, width, channels = src_hwc.shape
    scale = runtime.spec.scale
    out_channels = runtime.spec.out_channels
    out_hwc = np.empty((height * scale, width * scale, out_channels), dtype=np.uint8)
    graph_out_bits = (
        (16 if runtime.spec.color_space == "rgb" else 10) if runtime.out_dtype == "uint16" else 8
    )
    runner = NHWCEnsembleRunner(
        runtime,
        ensemble=ensemble,
        target_dtype=np.uint8,
        graph_out_bits=graph_out_bits,
        limited_range=False,
    )
    if plan.full_frame:
        if plan.tile_height != height or plan.tile_width != width:
            padded_in = np.pad(
                src_hwc,
                ((0, plan.tile_height - height), (0, plan.tile_width - width), (0, 0)),
                mode="edge",
            )
            in_view = np.ascontiguousarray(padded_in)[None]
            pad_out = np.empty(
                (1, plan.tile_height * scale, plan.tile_width * scale, out_channels),
                dtype=np.uint8,
            )
            t0 = perf_counter()
            runner.run(in_view, pad_out)
            timings["tile_extraction_ms"] = 0.0
            timings["inference_ms"] = (perf_counter() - t0) * 1000
            timings["stitching_ms"] = 0.0
            out_hwc[:] = pad_out[0, : height * scale, : width * scale]
            return out_hwc
        in_view = np.ascontiguousarray(src_hwc).reshape(1, height, width, channels)
        out_view = out_hwc.reshape(1, height * scale, width * scale, out_channels)
        t0 = perf_counter()
        runner.run(in_view, out_view)
        timings["tile_extraction_ms"] = 0.0
        timings["inference_ms"] = (perf_counter() - t0) * 1000
        timings["stitching_ms"] = 0.0
        return out_hwc

    halo = plan.halo
    bottom = halo + (-height % plan.core_height)
    right = halo + (-width % plan.core_width)
    padded = np.pad(src_hwc, ((halo, bottom), (halo, right), (0, 0)), mode="edge")
    tile_in = np.empty((1, plan.tile_height, plan.tile_width, channels), dtype=np.uint8)
    tile_out = np.empty(
        (1, plan.tile_height * scale, plan.tile_width * scale, out_channels), dtype=np.uint8
    )
    border = halo * scale
    feather = min(4 * scale, border)
    ext_s, inf_s, stitch_s = 0.0, 0.0, 0.0
    for top in range(0, height, plan.core_height):
        for left in range(0, width, plan.core_width):
            t0 = perf_counter()
            tile_in[0] = padded[top : top + plan.tile_height, left : left + plan.tile_width]
            ext_s += perf_counter() - t0
            t0 = perf_counter()
            runner.run(tile_in, tile_out)
            inf_s += perf_counter() - t0
            t0 = perf_counter()
            kept_h = min(plan.core_height, height - top) * scale
            kept_w = min(plan.core_width, width - left) * scale
            stitch_tile_feathered(
                out_hwc,
                tile_out[0],
                top * scale,
                left * scale,
                kept_h,
                kept_w,
                border,
                feather,
            )
            stitch_s += perf_counter() - t0
    timings["tile_extraction_ms"] = ext_s * 1000
    timings["inference_ms"] = inf_s * 1000
    timings["stitching_ms"] = stitch_s * 1000
    return out_hwc


def _enhance_rgb_float(
    rgb: Image.Image, runtime: "Runtime", timings: dict[str, float], *, ensemble: int = 1
) -> Image.Image:
    """NCHW float32 tiled RGB inference for CPU/GPU backends."""
    spec = runtime.spec
    width, height = rgb.size
    scale = spec.scale
    t0 = perf_counter()
    arr = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
    bottom = spec.halo + (-height % spec.height)
    right = spec.halo + (-width % spec.core)
    padded = np.pad(arr, ((0, 0), (spec.halo, bottom), (spec.halo, right)), mode="edge")
    tile_h, tile_w = spec.input_shape[2:]
    tile_buf = np.empty(spec.input_shape, dtype=np.float32)
    output = np.empty((3, height * scale, width * scale), dtype=np.float32)
    timings["preprocessing_ms"] = (perf_counter() - t0) * 1000

    ext_s, inf_s, stitch_s = 0.0, 0.0, 0.0
    border = spec.halo * scale
    for top in range(0, height, spec.height):
        for left in range(0, width, spec.core):
            t1 = perf_counter()
            tile_buf[0] = padded[:, top : top + tile_h, left : left + tile_w]
            ext_s += perf_counter() - t1
            t1 = perf_counter()
            tile = run_nchw_ensemble(runtime, tile_buf, ensemble)[0]
            inf_s += perf_counter() - t1
            t1 = perf_counter()
            kept_h = min(spec.height, height - top) * scale
            kept_w = min(spec.core, width - left) * scale
            output[:, top * scale : top * scale + kept_h, left * scale : left * scale + kept_w] = (
                tile[:, border : border + kept_h, border : border + kept_w]
            )
            stitch_s += perf_counter() - t1
    timings["tile_extraction_ms"] = ext_s * 1000
    timings["inference_ms"] = inf_s * 1000
    timings["stitching_ms"] = stitch_s * 1000

    t0 = perf_counter()
    if not np.isfinite(output).all():
        raise SRException("Invalid RGB model output values.")
    np.clip(output, 0.0, 1.0, out=output)
    output *= 255.0
    np.rint(output, out=output)
    pixels = np.ascontiguousarray(output.transpose(1, 2, 0), dtype=np.uint8)
    result = Image.fromarray(pixels)
    timings["postprocessing_ms"] = (perf_counter() - t0) * 1000
    return result


def enhance_image(
    image: Image.Image,
    runtime: "Runtime",
    *,
    fast_plan: TilePlan | None = None,
    timings: dict[str, float] | None = None,
    ensemble: int = 1,
) -> tuple[Image.Image, int]:
    """Enhance a PIL image using the fastest verified path for its model and backend.

    Returns (enhanced_image, tile_count) and populates timings when supplied.
    """
    validate_ensemble(ensemble)
    spec = runtime.spec
    if spec.input_channels not in {1, 3}:
        raise SRException("Temporal models require the NV12 video pipeline, not a still image.")
    local_timings: dict[str, float] = {}
    alpha = image.getchannel("A") if "A" in image.getbands() else None
    rgb = image.convert("RGB")
    width, height = rgb.size
    out_size = (width * spec.scale, height * spec.scale)

    if spec.color_space == "rgb":
        if runtime.io_dtype == "uint8" and runtime.layout == "nhwc" and fast_plan is not None:
            t0 = perf_counter()
            rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
            local_timings["preprocessing_ms"] = (perf_counter() - t0) * 1000
            out_hwc = _run_nhwc_u8_tiles(
                rgb_u8, runtime, fast_plan, local_timings, ensemble=ensemble
            )
            t0 = perf_counter()
            result = Image.fromarray(out_hwc)
            if alpha is not None:
                result.putalpha(
                    alpha.resize(out_size, Image.Resampling.BICUBIC) if spec.scale != 1 else alpha
                )
            local_timings["postprocessing_ms"] = (perf_counter() - t0) * 1000
            tile_count = fast_plan.tile_count
        else:
            result = _enhance_rgb_float(rgb, runtime, local_timings, ensemble=ensemble)
            if alpha is not None:
                t0 = perf_counter()
                result.putalpha(
                    alpha.resize(out_size, Image.Resampling.BICUBIC) if spec.scale != 1 else alpha
                )
                local_timings["postprocessing_ms"] += (perf_counter() - t0) * 1000
            tile_count = ((width + spec.core - 1) // spec.core) * (
                (height + spec.height - 1) // spec.height
            )
    elif runtime.io_dtype == "uint8" and runtime.layout == "nhwc" and fast_plan is not None:
        # Fast C/NEON Pillow BT.601 YCbCr + parallel Cb/Cr bicubic overlapped with Hexagon NPU Y!
        t0 = perf_counter()
        y_img, cb_img, cr_img = rgb.convert("YCbCr").split()
        y_u8 = np.asarray(y_img, dtype=np.uint8)[:, :, None]
        local_timings["preprocessing_ms"] = (perf_counter() - t0) * 1000
        if spec.scale != 1:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_cb = pool.submit(cb_img.resize, out_size, Image.Resampling.LANCZOS)
                fut_cr = pool.submit(cr_img.resize, out_size, Image.Resampling.LANCZOS)
                out_y = _run_nhwc_u8_tiles(
                    y_u8, runtime, fast_plan, local_timings, ensemble=ensemble
                )[:, :, 0]
                t0 = perf_counter()
                cb_hr = fut_cb.result()
                cr_hr = fut_cr.result()
        else:
            out_y = _run_nhwc_u8_tiles(y_u8, runtime, fast_plan, local_timings, ensemble=ensemble)[
                :, :, 0
            ]
            t0 = perf_counter()
            cb_hr, cr_hr = cb_img, cr_img
        result = Image.merge("YCbCr", (Image.fromarray(out_y, mode="L"), cb_hr, cr_hr)).convert(
            "RGB"
        )
        if alpha is not None:
            result.putalpha(
                alpha.resize(out_size, Image.Resampling.BICUBIC) if spec.scale != 1 else alpha
            )
        local_timings["postprocessing_ms"] = (perf_counter() - t0) * 1000
        tile_count = fast_plan.tile_count
    else:
        t0 = perf_counter()
        prepared = preprocess(image, spec)
        local_timings["preprocessing_ms"] = (perf_counter() - t0) * 1000
        y, _ = infer_y(prepared, runtime, local_timings, ensemble=ensemble)
        t0 = perf_counter()
        result = postprocess(y, prepared)
        local_timings["postprocessing_ms"] = (perf_counter() - t0) * 1000
        tile_count = prepared.tile_count

    if timings is not None:
        timings.update(local_timings)
    return result, tile_count
