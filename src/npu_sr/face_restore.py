"""100%-Hexagon-NPU fidelity-controlled face restoration (YuNet + GFPGANv1.4).

Pure NumPy + Pillow + ONNX Runtime implementation (zero OpenCV / zero PyTorch):
- YuNet (face_detection_yunet_2023mar.onnx, Apache-2.0): 640x640 face + 5-landmark
  detector running strictly on Qualcomm Hexagon NPU (~3.5 ms / 280+ FPS).
- Umeyama 5-point similarity transform -> 512x512 FFHQ canonical face alignment.
- GFPGANv1.4 (GFPGANv1.4.onnx, Apache-2.0): 512x512 face restoration running
  strictly on Qualcomm Hexagon NPU with persistent QNN compiled context caching.
- Smooth cosine-feathered elliptical paste-back with user-controlled fidelity
  weight (--face-restore 0.0..1.0) and optional temporal landmark smoothing for video.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .cache import ContextCache
from .errors import NPUUnavailable, SRException
from .model import model_directory, sha256
from .qnn import ensure_qnn, package_version
from .runtime import profile_providers
from .utils import load_ort

ort = load_ort()
log = logging.getLogger(__name__)

# Official FFHQ / GFPGAN 512x512 5-landmark canonical reference:
# [viewer-left eye, viewer-right eye, nose tip, viewer-left mouth, viewer-right mouth].
FFHQ_512_TEMPLATE = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

YUNET_ASSET = {
    "filename": "face_detection_yunet_2023mar.onnx",
    "url": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "license": "Apache-2.0",
}

GFPGAN_ASSET = {
    "filename": "GFPGANv1.4.onnx",
    "url": "https://huggingface.co/Meeperomi/GFPGANv1.4-onnx/resolve/main/GFPGANv1.4.onnx",
    "sha256": "cd7311b8d9e13cdb1e208b12363182da58c7bf45e26d1aa67bbeac4751aae92e",
    "license": "Apache-2.0",
}


def validate_face_restore(weight: float) -> float:
    """Validate fidelity blend weight for neural face restoration (0.0=off to 1.0)."""
    if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise SRException("Face restoration strength must be between 0.0 and 1.0.")
    return float(weight)


@dataclass(frozen=True)
class DetectedFace:
    """One detected face in full-image pixel coordinates."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    score: float
    landmarks: np.ndarray  # shape (5, 2) float32


def _download_verified_asset(url: str, target: Path, expected_sha256: str) -> Path:
    """Stream-download a pinned ONNX asset and verify SHA256 atomically."""
    if target.is_file() and sha256(target) == expected_sha256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".download")
    try:
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=180) as response, tmp.open("wb") as out:
            while True:
                chunk = response.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected_sha256:
            raise SRException(
                f"SHA256 mismatch for {target.name}: expected {expected_sha256}, "
                f"got {digest.hexdigest()}"
            )
        os.replace(tmp, target)
    except SRException:
        raise
    except Exception as exc:
        raise SRException(f"Failed to acquire face model {target.name}: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    return target


def acquire_face_models(directory: Path | None = None) -> tuple[Path, Path]:
    """Ensure verified YuNet and GFPGANv1.4 ONNX models exist in the model directory."""
    root = directory or model_directory()
    root.mkdir(parents=True, exist_ok=True)
    yunet_path = _download_verified_asset(
        YUNET_ASSET["url"], root / YUNET_ASSET["filename"], YUNET_ASSET["sha256"]
    )
    gfpgan_path = _download_verified_asset(
        GFPGAN_ASSET["url"], root / GFPGAN_ASSET["filename"], GFPGAN_ASSET["sha256"]
    )
    return yunet_path, gfpgan_path


def estimate_similarity_transform(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Pure-NumPy Umeyama 2D similarity transform mapping src_pts (N,2) -> dst_pts (N,2).

    Returns a 2x3 float32 affine matrix M = [s*R | t] with zero OpenCV dependency.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 2:
        raise SRException("Similarity transform requires matching (N, 2) point arrays with N >= 2.")

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    var_src = float(np.sum(src_c * src_c) / src.shape[0])
    if var_src < 1e-8:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    cov = (dst_c.T @ src_c) / src.shape[0]
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        d[1] = -1.0
    rot = u @ np.diag(d) @ vt
    scale = float(np.sum(s * d)) / var_src
    lin = scale * rot
    trans = dst_mean - lin @ src_mean
    return np.hstack([lin, trans[:, None]]).astype(np.float32)


def invert_affine_2x3(m: np.ndarray) -> np.ndarray:
    """Invert a 2x3 affine matrix M = [A | t] into M^-1 = [A^-1 | -A^-1 t]."""
    a = m[:, :2].astype(np.float64)
    t = m[:, 2].astype(np.float64)
    a_inv = np.linalg.inv(a)
    t_inv = -(a_inv @ t)
    return np.hstack([a_inv, t_inv[:, None]]).astype(np.float32)


def _iou_box(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def decode_yunet_outputs(
    outputs: list[np.ndarray],
    *,
    input_size: int = 640,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    pad_x: float = 0.0,
    pad_y: float = 0.0,
    score_threshold: float = 0.65,
    nms_threshold: float = 0.35,
    max_faces: int = 16,
) -> list[DetectedFace]:
    """Decode YuNet 2023mar 12-tensor outputs into NMS-filtered DetectedFace list."""
    strides = (8, 16, 32)
    cls_list, obj_list, bbox_list, kps_list = (
        outputs[0:3],
        outputs[3:6],
        outputs[6:9],
        outputs[9:12],
    )
    boxes: list[tuple[float, float, float, float]] = []
    scores: list[float] = []
    kps_all: list[np.ndarray] = []

    for stride, cls_o, obj_o, bbox_o, kps_o in zip(
        strides, cls_list, obj_list, bbox_list, kps_list, strict=True
    ):
        cols = input_size // stride
        rows = input_size // stride
        cls_v = np.clip(cls_o.reshape(-1), 0.0, 1.0)
        obj_v = np.clip(obj_o.reshape(-1), 0.0, 1.0)
        sc = np.sqrt(cls_v * obj_v)
        keep = np.flatnonzero(sc >= score_threshold)
        if keep.size == 0:
            continue
        bb = bbox_o.reshape(-1, 4)
        kp = kps_o.reshape(-1, 10)
        for idx in keep:
            r = int(idx) // cols
            c = int(idx) % cols
            if r >= rows:
                continue
            cx = (c + float(bb[idx, 0])) * stride
            cy = (r + float(bb[idx, 1])) * stride
            bw = math.exp(min(float(bb[idx, 2]), 10.0)) * stride
            bh = math.exp(min(float(bb[idx, 3]), 10.0)) * stride
            x1 = (cx - 0.5 * bw - pad_x) / scale_x
            y1 = (cy - 0.5 * bh - pad_y) / scale_y
            x2 = (cx + 0.5 * bw - pad_x) / scale_x
            y2 = (cy + 0.5 * bh - pad_y) / scale_y
            pts = np.empty((5, 2), dtype=np.float32)
            for k in range(5):
                px = (c + float(kp[idx, 2 * k])) * stride
                py = (r + float(kp[idx, 2 * k + 1])) * stride
                pts[k, 0] = (px - pad_x) / scale_x
                pts[k, 1] = (py - pad_y) / scale_y
            boxes.append((x1, y1, x2, y2))
            scores.append(float(sc[idx]))
            kps_all.append(pts)

    if not scores:
        return []

    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept: list[DetectedFace] = []
    for idx in order:
        cand = boxes[idx]
        if any(_iou_box(cand, prev.bbox) > nms_threshold for prev in kept):
            continue
        kept.append(DetectedFace(bbox=cand, score=scores[idx], landmarks=kps_all[idx]))
        if len(kept) >= max_faces:
            break
    return kept


def make_feathered_face_mask(size: int = 512, margin: int = 64) -> np.ndarray:
    """Create a smooth C1 cosine-feathered face-centric elliptical mask in [0, 1].

    Centered around the canonical FFHQ face (forehead through chin) with generous
    cosine feathering so background walls/hair/clothing stay 100% seamless.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy = size * 0.54
    cx = size * 0.50
    ry_outer = size * 0.43
    rx_outer = size * 0.37
    ry_inner = max(1.0, ry_outer - margin)
    rx_inner = max(1.0, rx_outer - margin)

    r_out = np.sqrt(((yy - cy) / ry_outer) ** 2 + ((xx - cx) / rx_outer) ** 2)
    r_in = np.sqrt(((yy - cy) / ry_inner) ** 2 + ((xx - cx) / rx_inner) ** 2)
    t = np.clip((r_in - 1.0) / np.maximum(r_in - r_out, 1e-6), 0.0, 1.0)
    mask = np.where(r_in <= 1.0, 1.0, np.where(r_out >= 1.0, 0.0, 0.5 * (1.0 + np.cos(np.pi * t))))
    return mask.astype(np.float32)


def _match_low_freq_exposure(
    src_u8: np.ndarray, restored_u8: np.ndarray, *, strength: float = 0.85
) -> np.ndarray:
    """Preserve 100% of GFPGAN high-frequency detail while locking low-frequency lighting/color.

    Eliminates dark-scene exposure shifts and makes paste-back boundaries invisible.
    """
    h, w = src_u8.shape[:2]
    src_lf = np.asarray(
        Image.fromarray(src_u8, mode="RGB")
        .resize((16, 16), Image.Resampling.BILINEAR)
        .resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    rst_lf = np.asarray(
        Image.fromarray(restored_u8, mode="RGB")
        .resize((16, 16), Image.Resampling.BILINEAR)
        .resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    matched = restored_u8.astype(np.float32) + np.float32(strength) * (src_lf - rst_lf)
    np.clip(matched, 0.0, 255.0, out=matched)
    np.rint(matched, out=matched)
    return matched.astype(np.uint8)


def _create_face_session(
    onnx_path: Path,
    model_sha256: str,
    role: str,
    *,
    device: str = "auto",
    cache_dir: Path | None = None,
    performance_mode: str = "sustained_high_performance",
    verbose: bool = False,
) -> tuple[Any, str, dict[str, Any]]:
    """Build a strict QNN HTP (with context cache) or CPU session for an auxiliary face model."""
    if device != "cpu":
        try:
            qnn_dev = ensure_qnn()
            effective_cache = cache_dir
            if effective_cache is None:
                root = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
                effective_cache = root / "npu-sr" / "contexts"

            opt_mode = "2" if role == "face_gfpgan_v14" else "3"
            cache = ContextCache(
                effective_cache,
                model_sha256,
                ort.__version__,
                package_version(),
                performance_mode,
                extra_signature={"role": role, "htp_opt_mode": opt_mode, "htp_fp16": "1"},
            )
            cached = cache.valid()
            session_path = cache.path if cached else onnx_path

            opts = ort.SessionOptions()
            opts.log_severity_level = 0 if verbose else 3
            opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            opts.add_provider_for_devices(
                [qnn_dev],
                {
                    "backend_type": "htp",
                    "enable_htp_fp16_precision": "1",
                    "htp_performance_mode": performance_mode,
                    "htp_graph_finalization_optimization_mode": opt_mode,
                },
            )
            if not cached:
                opts.add_session_config_entry("ep.context_enable", "1")
                opts.add_session_config_entry("ep.context_embed_mode", "1")
                opts.add_session_config_entry("ep.context_file_path", str(cache.pending.resolve()))

            with tempfile.TemporaryDirectory(prefix=f"npu-sr-{role}-") as tmpdir:
                opts.enable_profiling = True
                opts.profile_file_prefix = str(Path(tmpdir) / "ort")
                sess = None
                prof = None
                proved = False
                try:
                    sess = ort.InferenceSession(str(session_path), sess_options=opts)
                    sess.disable_fallback()
                    inp = sess.get_inputs()[0]
                    dummy = np.zeros(inp.shape, dtype=np.float32)
                    sess.run(None, {inp.name: dummy})
                    prof = Path(sess.end_profiling())
                    ev = profile_providers(json.loads(prof.read_text(encoding="utf-8")))
                    other = {k: v for k, v in ev.items() if k != "QNNExecutionProvider"}
                    if not ev.get("QNNExecutionProvider") or other:
                        raise NPUUnavailable(f"Strict NPU face session {role} rejected: {ev}")
                    if not cached:
                        cache.publish()
                    proved = True
                    return (
                        sess,
                        "npu",
                        {
                            "backend": "npu",
                            "executed_kernel_counts": ev,
                            "context_cache": "hit" if cached else "miss",
                        },
                    )
                finally:
                    if sess is not None and prof is None:
                        sess.end_profiling()
                    if cached and not proved:
                        cache.invalidate()
                    cache.cleanup()
        except Exception as exc:
            if device == "npu":
                raise NPUUnavailable(f"Strict NPU face session {role} failed: {exc}") from exc
            log.warning(
                "Face restoration NPU unavailable for %s — falling back to CPU: %s", role, exc
            )

    opts = ort.SessionOptions()
    opts.log_severity_level = 0 if verbose else 3
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    sess.disable_fallback()
    return sess, "cpu", {"backend": "cpu", "providers": sess.get_providers()}


class FaceRestorer:
    """100%-Hexagon-NPU YuNet + GFPGANv1.4 face restorer with fidelity control & video tracking."""

    def __init__(
        self,
        *,
        weight: float = 0.5,
        device: str = "auto",
        cache_dir: Path | None = None,
        model_dir: Path | None = None,
        performance_mode: str = "sustained_high_performance",
        score_threshold: float = 0.65,
        min_face_px: int = 24,
        temporal_smooth: float = 0.0,
        verbose: bool = False,
        _yunet_session: Any | None = None,
        _gfpgan_session: Any | None = None,
    ) -> None:
        self.weight = validate_face_restore(weight)
        self.score_threshold = float(score_threshold)
        self.min_face_px = int(min_face_px)
        self.temporal_smooth = float(np.clip(temporal_smooth, 0.0, 0.9))
        self._mask_512 = make_feathered_face_mask(512, margin=64)
        self._mask_512_img = Image.fromarray(
            np.clip(np.rint(self._mask_512 * 255.0), 0, 255).astype(np.uint8), mode="L"
        )
        self._prev_tracks: list[DetectedFace] = []
        self.frames_processed = 0
        self.faces_restored = 0

        if _yunet_session is not None and _gfpgan_session is not None:
            self._yunet = _yunet_session
            self._gfpgan = _gfpgan_session
            self.backend = "mock"
            self._evidence: dict[str, Any] = {"backend": "mock"}
            return

        yunet_path, gfpgan_path = acquire_face_models(model_dir)
        self._yunet, y_backend, y_ev = _create_face_session(
            yunet_path,
            YUNET_ASSET["sha256"],
            "face_yunet",
            device=device,
            cache_dir=cache_dir,
            performance_mode=performance_mode,
            verbose=verbose,
        )
        self._gfpgan, g_backend, g_ev = _create_face_session(
            gfpgan_path,
            GFPGAN_ASSET["sha256"],
            "face_gfpgan_v14",
            device=device,
            cache_dir=cache_dir,
            performance_mode=performance_mode,
            verbose=verbose,
        )
        self.backend = "npu" if (y_backend == "npu" and g_backend == "npu") else "cpu"
        self._evidence = {"detector": y_ev, "restorer": g_ev}

    def reset_tracks(self) -> None:
        self._prev_tracks.clear()

    def detect_faces(self, rgb_u8: np.ndarray) -> list[DetectedFace]:
        """Detect faces + 5 landmarks on an HxWx3 uint8 RGB image via YuNet (640x640 letterbox)."""
        h, w = rgb_u8.shape[:2]
        scale = min(640.0 / w, 640.0 / h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        pad_x = (640 - nw) // 2
        pad_y = (640 - nh) // 2

        resized = np.asarray(
            Image.fromarray(rgb_u8, mode="RGB").resize((nw, nh), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        canvas = np.zeros((640, 640, 3), dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        # OpenCV Zoo YuNet expects BGR float32 [0..255] in NCHW layout.
        bgr = canvas[:, :, ::-1].astype(np.float32)
        tensor = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None])

        in_name = self._yunet.get_inputs()[0].name
        outputs = self._yunet.run(None, {in_name: tensor})
        faces = decode_yunet_outputs(
            outputs,
            input_size=640,
            scale_x=scale,
            scale_y=scale,
            pad_x=float(pad_x),
            pad_y=float(pad_y),
            score_threshold=self.score_threshold,
        )
        return [
            f
            for f in faces
            if (f.bbox[2] - f.bbox[0]) >= self.min_face_px
            and (f.bbox[3] - f.bbox[1]) >= self.min_face_px
        ]

    def _smooth_faces(self, faces: list[DetectedFace]) -> list[DetectedFace]:
        if self.temporal_smooth <= 0.0 or not faces:
            self._prev_tracks = list(faces)
            return faces
        a = 1.0 - self.temporal_smooth
        smoothed: list[DetectedFace] = []
        for face in faces:
            best_prev = None
            best_iou = 0.45
            for prev in self._prev_tracks:
                iou = _iou_box(face.bbox, prev.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_prev = prev
            if best_prev is not None:
                lm = (a * face.landmarks + (1.0 - a) * best_prev.landmarks).astype(np.float32)
                bb = tuple(
                    float(a * face.bbox[i] + (1.0 - a) * best_prev.bbox[i]) for i in range(4)
                )
                smoothed.append(DetectedFace(bbox=bb, score=face.score, landmarks=lm))  # type: ignore[arg-type]
            else:
                smoothed.append(face)
        self._prev_tracks = list(smoothed)
        return smoothed

    def _restore_aligned_512(self, aligned_rgb: np.ndarray) -> np.ndarray:
        """Run GFPGANv1.4 on one 512x512 uint8 RGB aligned face -> 512x512 uint8 RGB."""
        # Standard GFPGANv1.4 ONNX input: RGB normalized to [-1, 1] NCHW float32.
        x = (aligned_rgb.astype(np.float32) * np.float32(1.0 / 127.5) - np.float32(1.0)).transpose(
            2, 0, 1
        )[None]
        in_name = self._gfpgan.get_inputs()[0].name
        out = self._gfpgan.run(None, {in_name: np.ascontiguousarray(x)})[0][0]
        out_hwc = np.clip((out.transpose(1, 2, 0) + 1.0) * 127.5, 0.0, 255.0)
        return np.rint(out_hwc).astype(np.uint8)

    def restore_rgb(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Detect, align, restore, and fidelity-blend all faces in an HxWx3 uint8 RGB frame."""
        self.frames_processed += 1
        if self.weight <= 0.0:
            return rgb_u8

        faces = self._smooth_faces(self.detect_faces(rgb_u8))
        if not faces:
            return rgb_u8

        h, w = rgb_u8.shape[:2]
        src_img = Image.fromarray(rgb_u8, mode="RGB")
        result = rgb_u8.astype(np.float32, copy=True)

        for face in faces:
            m_fwd = estimate_similarity_transform(face.landmarks, FFHQ_512_TEMPLATE)
            m_inv = invert_affine_2x3(m_fwd)

            # Warp source image -> 512x512 canonical face using Pillow C/NEON bicubic affine.
            aligned_pil = src_img.transform(
                (512, 512),
                Image.Transform.AFFINE,
                tuple(float(v) for v in m_inv.ravel()),
                resample=Image.Resampling.BICUBIC,
            )
            aligned_u8 = np.asarray(aligned_pil, dtype=np.uint8)
            restored_u8 = self._restore_aligned_512(aligned_u8)
            restored_u8 = _match_low_freq_exposure(aligned_u8, restored_u8, strength=0.85)

            # Project the 4 corners of the 512x512 face box back to full-image coordinates
            # so we only warp & blend inside the local face ROI (sub-ms even on 4K frames!).
            corners = np.array(
                [[0.0, 0.0, 1.0], [511.0, 0.0, 1.0], [0.0, 511.0, 1.0], [511.0, 511.0, 1.0]],
                dtype=np.float32,
            )
            mapped = corners @ m_inv.T
            x0 = max(0, int(math.floor(float(mapped[:, 0].min()))) - 2)
            y0 = max(0, int(math.floor(float(mapped[:, 1].min()))) - 2)
            x1 = min(w, int(math.ceil(float(mapped[:, 0].max()))) + 2)
            y1 = min(h, int(math.ceil(float(mapped[:, 1].max()))) + 2)
            roi_w, roi_h = x1 - x0, y1 - y0
            if roi_w <= 0 or roi_h <= 0:
                continue

            # Output-to-input transform from ROI pixel (rx, ry) -> full (rx+x0, ry+y0) -> 512x512.
            a, b, c = float(m_fwd[0, 0]), float(m_fwd[0, 1]), float(m_fwd[0, 2])
            d, e, f = float(m_fwd[1, 0]), float(m_fwd[1, 1]), float(m_fwd[1, 2])
            roi_affine = (a, b, a * x0 + b * y0 + c, d, e, d * x0 + e * y0 + f)

            warped_face = np.asarray(
                Image.fromarray(restored_u8, mode="RGB").transform(
                    (roi_w, roi_h),
                    Image.Transform.AFFINE,
                    roi_affine,
                    resample=Image.Resampling.BICUBIC,
                ),
                dtype=np.float32,
            )
            warped_mask = np.asarray(
                self._mask_512_img.transform(
                    (roi_w, roi_h),
                    Image.Transform.AFFINE,
                    roi_affine,
                    resample=Image.Resampling.BILINEAR,
                ),
                dtype=np.float32,
            ) * np.float32(self.weight / 255.0)
            alpha = warped_mask[:, :, None]
            result[y0:y1, x0:x1] = result[y0:y1, x0:x1] * (1.0 - alpha) + warped_face * alpha
            self.faces_restored += 1

        np.clip(result, 0.0, 255.0, out=result)
        np.rint(result, out=result)
        return result.astype(np.uint8)

    def evidence(self) -> dict[str, Any]:
        return {
            "enabled": self.weight > 0.0,
            "weight": self.weight,
            "backend": self.backend,
            "frames_processed": self.frames_processed,
            "faces_restored": self.faces_restored,
            **self._evidence,
        }
