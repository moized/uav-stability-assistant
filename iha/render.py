"""Top-view images of a UAV and the matching segmentation mask.

Styles: "drawing" (clean three-view style: grey fill, black outline), "sketch" (hand-drawn style:
wobbly pencil outlines, no fill, slight rotation and shift, paper noise) and "technical" (decision 36: the look of
a real design-report drawing, randomised: no fill, grey fill or hatching; ribs, spar and hinge lines; a battery
bay; a propeller ahead of the nose; dimension lines, labels and sometimes graph paper). Everything outside the
parts' outlines (propeller, dimensions, labels) is background in the mask. The nose points up. The image carries
no scale: the real size comes from the text.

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
    elif style == "technical":
        rot, shift, sj = rng.uniform(-2, 2), tuple(rng.uniform(-6, 6, 2)), rng.uniform(0.78, 0.95)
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
    elif style == "technical":
        img = _technical(uav, polys, to_px, size, rng)
    else:
        raise ValueError(f"unknown style {style!r}")
    return img, mask


LABELS = ("TOP VIEW", "PLAN VIEW", "WING", "H. STAB", "V. STAB", "FUSELAGE", "SCALE 1:10", "ALL DIMS IN",
          "MOTOR", "BATTERY", "SERVO", "CG", "SPAR", "NOTE 1")


def _font(rng: np.random.Generator):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=int(rng.integers(8, 15)))
    except TypeError:                              # older Pillow without sized default font
        return ImageFont.load_default()


def _technical(uav: UAV, polys: dict, to_px, size: int, rng: np.random.Generator) -> Image.Image:
    """A randomised design-report drawing (domain randomisation, decision 36)."""
    paper = int(rng.integers(238, 256))
    img = Image.new("RGB", (size, size), (paper, paper, paper))
    d = ImageDraw.Draw(img)
    if rng.random() < 0.25:                        # graph paper
        step, g = int(rng.integers(8, 21)), int(rng.integers(205, 235))
        for k in range(0, size, step):
            d.line([(k, 0), (k, size)], fill=(g, g, g))
            d.line([(0, k), (size, k)], fill=(g, g, g))
    ink = int(rng.integers(0, 60))
    ink_c = (ink, ink, ink)
    lw = int(rng.integers(1, 3))
    fill_mode = rng.choice(["none", "grey", "hatch"], p=[0.35, 0.45, 0.2])
    grey = int(rng.integers(120, 231))
    for part in DRAW_ORDER:
        for poly in polys[part]:
            px = [to_px(x, y) for x, y in poly]
            if fill_mode == "grey":
                d.polygon(px, fill=(grey, grey, grey))
            elif fill_mode == "hatch":
                layer = Image.new("L", (size, size), 0)
                ImageDraw.Draw(layer).polygon(px, fill=255)
                hatch = Image.new("L", (size, size), 0)
                hd, sp = ImageDraw.Draw(hatch), int(rng.integers(4, 9))
                for k in range(-size, size, sp):
                    hd.line([(k, 0), (k + size, size)], fill=255)
                mask = Image.fromarray(np.minimum(np.array(layer), np.array(hatch)))
                img.paste(ink_c, (0, 0), mask)
            d.line(px + [px[0]], fill=ink_c, width=lw)
    thin = max(1, lw - 1)
    # internal structure: ribs, spar, hinge line (inside the outlines, so the mask is unchanged)
    for name, n_max in (("wing", 16), ("htail", 7)):
        t = getattr(uav, name)
        n = int(rng.integers(0, n_max))
        spar = rng.random() < 0.5
        hinge = rng.random() < 0.5
        f_s, f_h = rng.uniform(0.22, 0.35), rng.uniform(0.68, 0.8)
        h0, h1 = rng.uniform(0.1, 0.5), rng.uniform(0.8, 1.0)
        for sign in (1.0, -1.0):
            def at(f, c):                          # point at span fraction f and chord fraction c
                x_le = t.x_le_root + f * (t.x_le_tip - t.x_le_root)
                ch = t.chord_root + f * (t.chord_tip - t.chord_root)
                return to_px(x_le + c * ch, sign * f * t.semi_span)
            for f in np.linspace(0.05, 0.98, n) if n else []:
                d.line([at(f, 0.02), at(f, 0.98)], fill=ink_c, width=thin)
            if spar:
                d.line([at(0.02, f_s), at(0.98, f_s)], fill=ink_c, width=thin)
            if hinge:
                d.line([at(h0, f_h), at(h1, f_h)], fill=ink_c, width=thin)
    L, w = uav.fus_len, uav.fus_width / 2
    if rng.random() < 0.4:                         # dashed battery bay inside the fuselage
        x0, x1 = rng.uniform(0.15, 0.3) * L, rng.uniform(0.35, 0.5) * L
        box = [(x0, -0.6 * w), (x1, -0.6 * w), (x1, 0.6 * w), (x0, 0.6 * w), (x0, -0.6 * w)]
        for a, b in zip(box[:-1], box[1:]):
            for s0 in np.arange(0, 1, 0.2):
                d.line([to_px(a[0] + s0 * (b[0] - a[0]), a[1] + s0 * (b[1] - a[1])),
                        to_px(a[0] + (s0 + 0.1) * (b[0] - a[0]), a[1] + (s0 + 0.1) * (b[1] - a[1]))],
                       fill=ink_c, width=thin)
    if rng.random() < 0.6:                         # propeller and spinner ahead of the nose (background)
        xp = -rng.uniform(0.01, 0.04) * L
        half = rng.uniform(0.08, 0.2) * uav.wing.semi_span
        d.line([to_px(xp, -half), to_px(xp, half)], fill=ink_c, width=int(rng.integers(1, 4)))
        d.line([to_px(0.0, 0.5 * w), to_px(xp, 0.0), to_px(0.0, -0.5 * w)], fill=ink_c, width=thin)
    font = _font(rng)
    if rng.random() < 0.7:                         # span dimension line above the drawing, with extension lines
        tips = [to_px(uav.wing.x_le_tip, s * uav.wing.semi_span) for s in (1.0, -1.0)]
        v = rng.uniform(2, 9)
        (ua, va), (ub, vb) = tips
        d.line([(ua, va), (ua, v)], fill=ink_c, width=1)
        d.line([(ub, vb), (ub, v)], fill=ink_c, width=1)
        d.line([(ua, v), (ub, v)], fill=ink_c, width=1)
        for u, s in ((ua, 1), (ub, -1)):
            d.polygon([(u, v), (u - 4 * s, v - 2), (u - 4 * s, v + 2)], fill=ink_c)
        d.text((0.5 * (ua + ub) - 10, v + 1), f"{rng.uniform(30, 140):.1f}", fill=ink_c, font=font)
    if rng.random() < 0.5:                         # length dimension beside the fuselage
        top, bot = to_px(0.0, 0.0), to_px(L, 0.0)
        u = rng.choice([rng.uniform(3, 12), size - rng.uniform(3, 12)])
        d.line([(u, top[1]), (u, bot[1])], fill=ink_c, width=1)
        d.text((u + 2 if u < size / 2 else u - 30, 0.5 * (top[1] + bot[1])), f"{rng.uniform(20, 90):.1f}",
               fill=ink_c, font=font)
    for _ in range(int(rng.integers(0, 5))):       # labels, sometimes with a leader line to a part
        u, v = rng.uniform(0, size - 40), rng.uniform(0, size - 12)
        d.text((u, v), str(rng.choice(LABELS)), fill=ink_c, font=_font(rng))
        if rng.random() < 0.3:
            d.line([(u, v + 6), to_px(rng.uniform(0.2, 0.8) * L, rng.uniform(-1, 1) * w)], fill=ink_c, width=1)
    return img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.0, 0.5))))
