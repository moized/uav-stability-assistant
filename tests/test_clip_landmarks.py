"""Offline checks of the landmark reader (decision 54, method A): exact targets, geometry, soft-argmax, augmentation."""
import numpy as np
import torch
from PIL import Image

from iha.clip_landmarks import (
    LANDMARKS,
    _affine,
    landmarks_px,
    physical_vector,
    soft_argmax,
    vector_from_landmarks,
)
from iha.dataset import _seed
from iha.geometry import sample_uav
from iha.render import CLASSES, render


def _uav(k=0):
    return sample_uav(np.random.default_rng(100 + k))


def test_landmarks_sit_on_the_rendered_parts():
    """Replaying the renderer's draws puts the tips and the nose on the drawn mask (within 1.5 px)."""
    for k in range(4):
        uav, gid = _uav(k), f"g{k:05d}"
        _, mask = render(uav, "sketch", rng=np.random.default_rng(_seed(1, gid, "sketch")))
        m = np.array(mask)
        p = landmarks_px(uav, gid, 1)
        for name, cls in (("wing_tip_le_right", "wing"), ("wing_tip_te_left", "wing"),
                          ("htail_tip_le_left", "htail"), ("nose", "fuselage")):
            rows, cols = np.nonzero(m == CLASSES[cls])
            c, r = p[LANDMARKS.index(name)]
            assert np.min(np.hypot(cols - c, rows - r)) < 1.5, (k, name)


def test_vector_from_landmarks_inverts_the_projection():
    """The 14 projected corners give back the aircraft's 11 planform numbers, whatever the drawing's rotation."""
    for k in range(4):
        uav = _uav(k)
        assert np.allclose(vector_from_landmarks(landmarks_px(uav, f"g{k:05d}", 1)), physical_vector(uav), atol=1e-9)


def test_soft_argmax_of_a_peak():
    logits = torch.full((1, 2, 56, 56), -1e4)
    logits[0, 0, 10, 30] = 0.0
    logits[0, 1, 55, 0] = 0.0
    xy = soft_argmax(logits)[0].numpy()
    assert np.allclose(xy[0], [(30 + 0.5) / 56, (10 + 0.5) / 56]) and np.allclose(xy[1], [0.5 / 56, 55.5 / 56])


def test_augmentation_moves_points_with_the_image():
    """A dark dot moves where the forward map sends its position (within 1 px)."""
    img = np.full((256, 256, 3), 255, np.uint8)
    img[100:103, 150:153] = 0
    for k in range(5):
        out, pts = _affine(Image.fromarray(img), np.array([[151.5, 101.5]]), np.random.default_rng(k))
        rows, cols = np.nonzero(np.asarray(out.convert("L")) < 128)
        assert abs(cols.mean() + 0.5 - pts[0, 0]) < 1.0 and abs(rows.mean() + 0.5 - pts[0, 1]) < 1.0
