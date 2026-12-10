"""Top-view images of a UAV and the matching segmentation mask.

Styles: "drawing" (clean three-view style: grey fill, black outline) and "sketch" (hand-drawn style:
wobbly pencil outlines, no fill, slight rotation and shift, paper noise). The nose points up. The image
carries no scale: the real size comes from the text.

Mask classes: 0 background, 1 fuselage, 2 wing, 3 horizontal tail, 4 fin.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from iha.geometry import UAV, planform

CLASSES = {"background": 0, "fuselage": 1, "wing": 2, "htail": 3, "vtail": 4}
DRAW_ORDER = ("wing", "htail", "fuselage", "vtail")  # later parts cover earlier ones in the mask


def _transform(uav: UAV, size: int, margin: int, rot_deg: float, shift: tuple, scale_jit: float):
    polys = planform(uav)
    pts = np.array([p for part in polys.values() for poly in part for p in poly])
    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_ext = np.abs(pts[:, 1]).max()
    s = min((size - 2 * margin) / (2 * y_ext), (size - 2 * margin) / (x_max - x_min)) * scale_jit
    xc = 0.5 * (x_min + x_max)
    th = math.radians(rot_deg)

    def to_px(x: float, y: float):
        u, v = y * s, (x - xc) * s                      # nose up: x grows downwards
        u, v = u * math.cos(th) - v * math.sin(th), u * math.sin(th) + v * math.cos(th)
        return (size / 2 + u + shift[0], size / 2 + v + shift[1])

    return polys, to_px, s


def _wobbly(points, rng: np.random.Generator, amp: float):
    """Densify a closed polygon and add smooth random displacement (hand-drawn look)."""
    pts = np.array(points + [points[0]], dtype=float)
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(2, int(np.linalg.norm(b - a) / 4))
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(a + t * (b - a))
    out = np.array(out)
    k = len(out)
    phase = rng.uniform(0, 2 * np.pi, 3)
    idx = np.arange(k) / k * 2 * np.pi
    noise = sum(np.sin((j + 2) * idx + phase[j]) / (j + 1) for j in range(3))
    normal = np.roll(out, -1, axis=0) - np.roll(out, 1, axis=0)
    normal = np.stack([-normal[:, 1], normal[:, 0]], axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
    out = out + (amp * noise)[:, None] * normal + rng.normal(0, amp * 0.25, out.shape)
    return [tuple(p) for p in np.vstack([out, out[:1]])]


def render(uav: UAV, style: str = "drawing", size: int = 256, rng: np.random.Generator | None = None):
    """Return (RGB image, mask) as PIL images."""
    rng = rng or np.random.default_rng(0)
    if style == "sketch":
        rot, shift, sj = rng.uniform(-6, 6), tuple(rng.uniform(-8, 8, 2)), rng.uniform(0.85, 1.0)
    else:
        rot, shift, sj = 0.0, (0.0, 0.0), 1.0
    polys, to_px, _ = _transform(uav, size, 12, rot, shift, sj)
    mask = Image.new("L", (size, size), 0)
    md = ImageDraw.Draw(mask)
    for part in DRAW_ORDER:
        for poly in polys[part]:
            md.polygon([to_px(x, y) for x, y in poly], fill=CLASSES[part])

    if style == "drawing":
        img = Image.new("RGB", (size, size), (255, 255, 255))
        d = ImageDraw.Draw(img)
        for part in DRAW_ORDER:
            for poly in polys[part]:
                d.polygon([to_px(x, y) for x, y in poly], fill=(205, 205, 205), outline=(0, 0, 0))
    elif style == "sketch":
        paper = rng.normal(246, 4, (size, size)).clip(225, 255).astype(np.uint8)
        img = Image.fromarray(np.stack([paper] * 3, axis=-1))
        d = ImageDraw.Draw(img)
        ink = tuple(int(c) for c in rng.integers(40, 90, 3))
        for part in DRAW_ORDER:
            for poly in polys[part]:
                px = [to_px(x, y) for x, y in poly]
                for _ in range(1 + int(rng.random() < 0.5)):
                    d.line(_wobbly(px, rng, amp=rng.uniform(0.4, 1.6)), fill=ink, width=int(rng.integers(1, 3)))
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.0, 0.6))))
    else:
        raise ValueError(f"unknown style {style!r}")
    return img, mask
