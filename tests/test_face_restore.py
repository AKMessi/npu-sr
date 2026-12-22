"""Tests for pure-NumPy NPU face restoration pipeline (face_restore.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from npu_sr.errors import SRException
from npu_sr.face_restore import (
    FFHQ_512_TEMPLATE,
    FaceRestorer,
    decode_yunet_outputs,
    estimate_similarity_transform,
    invert_affine_2x3,
    make_feathered_face_mask,
    validate_face_restore,
)


def test_validate_face_restore_bounds() -> None:
    assert validate_face_restore(0.0) == 0.0
    assert validate_face_restore(0.5) == 0.5
    assert validate_face_restore(1.0) == 1.0
    for bad in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(SRException):
            validate_face_restore(bad)


def test_umeyama_similarity_transform_and_inverse_exact() -> None:
    """Umeyama 2D similarity recovers known scale + rotation + translation to <1e-4 px."""
    theta = math.radians(17.5)
    scale = 2.35
    tx, ty = 83.4, -42.1
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    src = (FFHQ_512_TEMPLATE @ (scale * rot).T) + np.array([tx, ty])

    m = estimate_similarity_transform(src, FFHQ_512_TEMPLATE)
    ones = np.ones((5, 1), dtype=np.float32)
    proj = np.hstack([src.astype(np.float32), ones]) @ m.T
    np.testing.assert_allclose(proj, FFHQ_512_TEMPLATE, atol=1e-3)

    m_inv = invert_affine_2x3(m)
    roundtrip = np.hstack([proj, ones]) @ m_inv.T
    np.testing.assert_allclose(roundtrip, src, atol=1e-3)


def test_yunet_decoder_and_nms() -> None:
    """YuNet 12-tensor decoder extracts box/landmarks and suppresses overlapping duplicates."""
    outputs = []
    # 3 strides: 8 (80x80=6400), 16 (40x40=1600), 32 (20x20=400)
    counts = (6400, 1600, 400)
    cls_list = [np.zeros((1, n, 1), dtype=np.float32) for n in counts]
    obj_list = [np.zeros((1, n, 1), dtype=np.float32) for n in counts]
    bbox_list = [np.zeros((1, n, 4), dtype=np.float32) for n in counts]
    kps_list = [np.zeros((1, n, 10), dtype=np.float32) for n in counts]

    # Put a strong face at stride=16, row=10, col=20 (cx=320, cy=160, w=128, h=128)
    idx_main = 10 * 40 + 20
    cls_list[1][0, idx_main, 0] = 0.95
    obj_list[1][0, idx_main, 0] = 0.90
    bbox_list[1][0, idx_main] = [0.0, 0.0, math.log(8.0), math.log(8.0)]
    kps_list[1][0, idx_main] = [-1.5, -1.0, 1.5, -1.0, 0.0, 0.2, -1.2, 1.5, 1.2, 1.5]

    # Put a slightly weaker overlapping duplicate at row=10, col=21 (should be NMS-suppressed)
    idx_dup = 10 * 40 + 21
    cls_list[1][0, idx_dup, 0] = 0.80
    obj_list[1][0, idx_dup, 0] = 0.80
    bbox_list[1][0, idx_dup] = [0.0, 0.0, math.log(8.0), math.log(8.0)]

    outputs = [*cls_list, *obj_list, *bbox_list, *kps_list]
    faces = decode_yunet_outputs(outputs, input_size=640, scale_x=0.5, scale_y=0.5)
    assert len(faces) == 1
    f = faces[0]
    assert abs(f.score - math.sqrt(0.95 * 0.90)) < 1e-4
    # At scale=0.5, cx=320 -> 640, bw=128 -> 256 -> x1=512, x2=768
    np.testing.assert_allclose(f.bbox, (512.0, 192.0, 768.0, 448.0), atol=1e-2)
    # Viewer-left eye < viewer-right eye
    assert f.landmarks[0, 0] < f.landmarks[1, 0]


def test_feathered_face_mask_smooth_and_border_zero() -> None:
    mask = make_feathered_face_mask(512, margin=48)
    assert mask.shape == (512, 512)
    assert float(mask[256, 256]) == 1.0
    assert float(mask[0, :].max()) == 0.0
    assert float(mask[-1, :].max()) == 0.0
    assert float(mask[:, 0].max()) == 0.0
    assert float(mask[:, -1].max()) == 0.0
    assert float(mask.min()) == 0.0 and float(mask.max()) == 1.0


class _DummyIO:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeYuNet:
    def get_inputs(self):
        return [_DummyIO("input")]

    def run(self, _outputs, _feeds):
        counts = (6400, 1600, 400)
        cls_l = [np.zeros((1, n, 1), dtype=np.float32) for n in counts]
        obj_l = [np.zeros((1, n, 1), dtype=np.float32) for n in counts]
        bb_l = [np.zeros((1, n, 4), dtype=np.float32) for n in counts]
        kp_l = [np.zeros((1, n, 10), dtype=np.float32) for n in counts]
        idx = 20 * 40 + 20  # center of 640x640 -> (320, 320)
        cls_l[1][0, idx, 0] = 0.95
        obj_l[1][0, idx, 0] = 0.95
        bb_l[1][0, idx] = [0.0, 0.0, math.log(12.0), math.log(12.0)]
        kp_l[1][0, idx] = [-2.5, -1.5, 2.5, -1.5, 0.0, 0.5, -2.0, 2.5, 2.0, 2.5]
        return [*cls_l, *obj_l, *bb_l, *kp_l]


class _FakeGFPGAN:
    """Outputs crisp high-frequency facial detail with an intentional dark DC shift."""

    def get_inputs(self):
        return [_DummyIO("input")]

    def run(self, _outputs, feeds):
        x = next(iter(feeds.values()))
        assert x.shape == (1, 3, 512, 512)
        # High-frequency stripe pattern centered lower than input (simulating darkening).
        yy, xx = np.mgrid[0:512, 0:512]
        detail = np.where(((yy // 2) + (xx // 2)) % 2 == 0, 0.35, -0.35).astype(np.float32)
        out = np.clip(-0.45 + detail[None, None, :, :], -1.0, 1.0)
        return [np.repeat(out, 3, axis=1)]


def test_face_restorer_fidelity_blend_and_background_preservation() -> None:
    """Verify ROI paste-back preserves exterior, locks exposure, and transfers sharp detail."""
    img = np.full((640, 640, 3), 120, dtype=np.uint8)
    restorer_half = FaceRestorer(
        weight=0.5,
        _yunet_session=_FakeYuNet(),
        _gfpgan_session=_FakeGFPGAN(),
    )
    out = restorer_half.restore_rgb(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert restorer_half.faces_restored == 1
    # Exterior corner far from face must remain 100% untouched.
    np.testing.assert_array_equal(out[:40, :40], img[:40, :40])
    # Center of face must preserve exposure near 120 (low-freq lock) while adding crisp detail!
    roi = out[280:360, 280:360, 0].astype(np.float32)
    assert 105.0 <= float(roi.mean()) <= 135.0
    assert float(roi.std()) >= 10.0


def test_cli_face_restore_flags() -> None:
    from npu_sr.cli import parser

    p = parser()
    a_up = p.parse_args(["upscale", "in.png", "-o", "out.png", "--face-restore", "0.5"])
    assert a_up.face_restore == pytest.approx(0.5)
    a_vid = p.parse_args(["video", "in.mp4", "-o", "out.mp4", "--face-restore", "0.6"])
    assert a_vid.face_restore == pytest.approx(0.6)
    a_bat = p.parse_args(["batch", "in_dir", "-o", "out_dir", "--face-restore", "0.4"])
    assert a_bat.face_restore == pytest.approx(0.4)
