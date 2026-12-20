"""Offline checks of the two-reader hybrid (decision 54, round d): pixel conventions, the deskew inverse, the dense
measurement of the nose and wing root on true masks, and what the hybrid changes."""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from iha.clip_landmarks import (
    LANDMARKS,
    landmarks_px,
    physical_vector,
    vector_from_landmarks,
)
from iha.clip_two_readers import (
    FROM_DENSE,
    IDX,
    body_axes,
    dense_points,
    hybrid_points,
    rotate_back,
)
from iha.dataset import _seed
from iha.geometry import sample_uav
from iha.render import render


def test_pil_fills_rows_floor_top_to_floor_bottom():
    """The masks' convention: a polygon from row t to row b fills rows floor(t) .. floor(b)."""
    for top in (10.0, 10.3, 10.6, 10.99):
        im = Image.new("L", (40, 40), 0)
        ImageDraw.Draw(im).polygon([(5, top), (30, top), (30, top + 12.4), (5, top + 12.4)], fill=1)
        rows = np.nonzero(np.array(im).any(axis=1))[0]
        assert rows.min() == int(np.floor(top)) and rows.max() == int(np.floor(top + 12.4))


def test_rotate_back_inverts_the_deskew_rotation():
    """A blob rotated by scipy.ndimage.rotate comes back to where it was (continuous = index + 0.5)."""
    yy, xx = np.mgrid[0:256, 0:256]
    for (r, c) in ((60.0, 180.0), (200.0, 40.0)):
        img = np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / 8.0)
        for ang in (5.0, -7.5, 12.0):
            out = ndimage.rotate(img, ang, reshape=False, order=1, mode="constant", cval=0)
            w = out / out.sum()
            back = rotate_back(np.array([(w * xx).sum() + 0.5, (w * yy).sum() + 0.5]), ang, 256)
            assert np.allclose(back, [c + 0.5, r + 0.5], atol=0.01)


def test_dense_points_on_true_masks_sit_on_the_true_points():
    """On true sketch masks (rotated up to 6 degrees) the measured nose and wing-root edges lie within 2 px of the
    true points along the body axis; their mean offsets are small (on 40 aircraft: nose +0.04, root LE +0.36, root
    TE +0.56 px, the dense reader's own measurement)."""
    offs = []
    for k in range(12):
        uav, gid = sample_uav(np.random.default_rng(300 + k)), f"g{k:05d}"
        _, mask = render(uav, "sketch", rng=np.random.default_rng(_seed(1, gid, "sketch")))
        d = dense_points(np.array(mask))
        assert d is not None
        T = landmarks_px(uav, gid, 1)
        e_x, _ = body_axes(T)
        offs.append([np.dot(d[n] - T[IDX[n]], e_x) for n in FROM_DENSE])
    offs = np.array(offs)
    assert np.abs(offs).max() < 2.0, offs
    assert np.abs(offs.mean(axis=0)).max() < 0.75, offs.mean(axis=0)


def test_hybrid_changes_only_three_points_along_the_body_axis():
    uav, gid = sample_uav(np.random.default_rng(7)), "g00007"
    T = landmarks_px(uav, gid, 1)
    e_x, e_y = body_axes(T)
    same = hybrid_points(T, {n: T[IDX[n]] for n in FROM_DENSE})
    assert np.allclose(same, T)
    assert np.allclose(vector_from_landmarks(same), physical_vector(uav), atol=1e-9)
    moved = {n: T[IDX[n]] + 2.0 * e_x + 3.0 * e_y for n in FROM_DENSE}
    H = hybrid_points(T, moved)
    for n in LANDMARKS:
        k = IDX[n]
        if n in FROM_DENSE:
            assert np.allclose(H[k] - T[k], 2.0 * e_x)
        else:
            assert np.allclose(H[k], T[k])
