"""Tests of the photo step (iha/photo.py): a phone's photo of a drawing on paper becomes a drawing; a drawing stays as it is."""
import numpy as np
import pytest
from PIL import Image

from iha.eval_photo import photo
from iha.geometry import sample_uav
from iha.photo import from_photo, homography, is_photo
from iha.render import render


def aircraft(seed: int, family: str = "classic"):
    return sample_uav(np.random.default_rng(seed), family)


def outline(im: Image.Image) -> tuple[float, float]:
    """Width over height of the drawn lines, and the share of them that has a line on the other side of the middle."""
    a = np.asarray(im.convert("L")) < 170
    ys, xs = np.nonzero(a)
    b = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    from scipy import ndimage as nd
    near = nd.maximum_filter(b[:, ::-1], 9)
    return b.shape[1] / b.shape[0], float((b & near).sum() / b.sum())


@pytest.mark.parametrize("style", ["sketch", "drawing", "technical"])
def test_a_drawing_is_not_taken_for_a_photo(style):
    from iha.assistant import sheet
    for seed in range(4):
        im = render(aircraft(seed), style, rng=np.random.default_rng(seed))[0]
        assert not is_photo(im)
        if style == "sketch":
            assert sheet(im) is im                                   # handed on untouched


def test_a_photo_becomes_a_straight_drawing():
    good = 0
    for seed in range(6):
        u = aircraft(seed)
        im = photo(u, np.random.default_rng([4, seed]))
        assert is_photo(im)
        d = from_photo(im)
        assert d.size == (256, 256) and not is_photo(d)
        ratio, mirror = outline(d)
        good += abs(np.log(ratio / (u.span / u.fus_len))) < 0.08 and mirror > 0.8
    assert good >= 5                                                 # the proportions within 8 %, the two halves alike


def test_a_photo_without_a_drawing_is_handed_back():
    rng = np.random.default_rng(0)
    y = np.linspace(120, 230, 400)[:, None, None] + rng.normal(0, 3, (400, 300, 3))
    im = Image.fromarray(np.clip(y, 0, 255).astype(np.uint8))
    assert is_photo(im) and from_photo(im).size == im.size


def test_four_points_give_the_plane_back():
    a = [(0, 0), (100, 0), (100, 140), (0, 140)]
    b = [(12, 7), (95, 14), (104, 133), (3, 151)]
    M = homography(a, b)
    q = np.c_[np.array(a, float), np.ones(4)] @ M.T
    assert np.allclose(q[:, :2] / q[:, 2:], b)
