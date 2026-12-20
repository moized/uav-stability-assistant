"""Classical image-processing baseline (no learning): silhouette -> planform geometry -> analytic neutral point.

Steps
1. Silhouette: pixels darker than the background (Otsu-like threshold), morphological closing, hole filling,
   largest connected component. Works for filled drawings and for outline sketches.
2. Deskew: small rotations (sketches) are removed with the principal axis of the silhouette.
3. Geometry from row/column profiles (nose up): fuselage width = median width of the narrow rows; wing = the
   rows much wider than the fuselage in the front part; horizontal tail = the same in the rear part.
   Each lifting surface is fitted with a trapezoid (root and tip chord, leading-edge sweep, semi-span).
4. Scale from the text (wingspan in metres / wingspan in pixels).
5. Neutral point from the classical wing-tail formula with downwash (verified against the VLM in aero/verify.py):
   x_np = (a_w x_w + a_t (S_t/S)(1 - de/da) x_t) / (a_w + a_t (S_t/S)(1 - de/da)), a = 2 pi AR / (AR + 2),
   de/da = 2 a_w / (pi AR_w).
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image
from scipy import ndimage

from iha.geometry import Trapezoid


def silhouette(img: Image.Image) -> np.ndarray:
    g = np.asarray(img.convert("L"), dtype=float)
    bg = np.median(np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]]))
    fg = g < bg - 25
    fg = ndimage.binary_closing(fg, structure=np.ones((3, 3)), iterations=2)
    fg = ndimage.binary_fill_holes(fg)
    lab, n = ndimage.label(fg)
    if n == 0:
        return fg
    sizes = ndimage.sum(fg, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def deskew(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return mask
    c = np.cov(np.stack([xs - xs.mean(), ys - ys.mean()]))
    w, v = np.linalg.eigh(c)
    major = v[:, int(np.argmax(w))]                    # span direction (span > fuselage length)
    angle = math.degrees(math.atan2(major[1], major[0]))
    if angle > 90:
        angle -= 180
    if angle < -90:
        angle += 180
    if abs(angle) > 20:                                 # not a small skew: leave as is
        return mask
    return ndimage.rotate(mask.astype(float), angle, reshape=False, order=0) > 0.5


def _fit_trapezoid(block: np.ndarray, row0: int, center: float, fus_half: float) -> tuple[Trapezoid, float]:
    """Fit a trapezoid to one lifting surface given its rows (block[r, c] in that row band)."""
    rows, cols = np.nonzero(block)
    rows = rows + row0
    half = np.abs(cols - center)
    semi_px = float(half.max())
    # chord and leading edge per spanwise station (columns), outside the fuselage
    out = {}
    for c, r in zip(np.round(half).astype(int), rows):
        if c >= fus_half:
            lo, hi = out.get(c, (r, r))
            out[c] = (min(lo, r), max(hi, r))
    if not out:
        return None, semi_px
    stations = np.array(sorted(out))
    le = np.array([out[c][0] for c in stations], dtype=float)
    ch = np.array([out[c][1] - out[c][0] + 1 for c in stations], dtype=float)
    inner = stations <= stations.min() + 0.1 * (stations.max() - stations.min()) + 1
    outer = stations >= stations.max() - 0.1 * (stations.max() - stations.min()) - 1
    c_root, c_tip = float(np.median(ch[inner])), float(np.median(ch[outer]))
    # extrapolate root values to the centreline with a straight-line fit over the span
    A = np.vstack([stations, np.ones_like(stations)]).T
    k_le, b_le = np.linalg.lstsq(A, le, rcond=None)[0]
    k_ch, b_ch = np.linalg.lstsq(A, ch, rcond=None)[0]
    c_root = float(max(b_ch, 1.0))
    c_tip = float(max(k_ch * semi_px + b_ch, 1.0))
    return Trapezoid(float(b_le), c_root, float(k_le * semi_px + b_le), c_tip, semi_px), semi_px


def extract_geometry(img: Image.Image) -> dict | None:
    """Planform in pixel units (x down from the nose row). Returns None if the parts cannot be found."""
    m = deskew(silhouette(img))
    rows = np.nonzero(m.any(axis=1))[0]
    if len(rows) < 10:
        return None
    r0, r1 = int(rows.min()), int(rows.max())
    width = m.sum(axis=1).astype(float)
    cols = np.nonzero(m.any(axis=0))[0]
    center = float(np.median(np.nonzero(m[r0 + (r1 - r0) // 2])[0])) if m[r0 + (r1 - r0) // 2].any() else cols.mean()
    span_px = float(cols.max() - cols.min() + 1)
    fus_w = float(np.median(width[r0:r1 + 1][width[r0:r1 + 1] > 0][: max(3, (r1 - r0) // 8)]))  # near the nose
    wide = width > max(3.0 * fus_w, 0.12 * span_px)
    lab, n = ndimage.label(wide)
    blocks = [(int(np.nonzero(lab == i)[0].min()), int(np.nonzero(lab == i)[0].max())) for i in range(1, n + 1)]
    if not blocks:
        return None
    # wing: the block containing the widest row; tail: the widest block behind it
    wmax = int(np.argmax(width))
    wing_b = next((b for b in blocks if b[0] <= wmax <= b[1]), max(blocks, key=lambda b: b[1] - b[0]))
    rear = [b for b in blocks if b[0] > wing_b[1]]
    if not rear:
        return None
    tail_b = max(rear, key=lambda b: width[b[0]:b[1] + 1].max())
    pad = 2
    wing_rows = slice(max(r0, wing_b[0] - pad), wing_b[1] + pad + 1)
    tail_rows = slice(tail_b[0] - pad, min(r1, tail_b[1] + pad) + 1)
    wing, _ = _fit_trapezoid(m[wing_rows], wing_rows.start, center, fus_w / 2 + 1)
    tail, _ = _fit_trapezoid(m[tail_rows], tail_rows.start, center, fus_w / 2 + 1)
    if wing is None or tail is None:
        return None
    # shift to nose = 0
    for t in (wing, tail):
        t.x_le_root -= r0
        t.x_le_tip -= r0
    return {"wing": wing, "htail": tail, "fus_len": float(r1 - r0 + 1), "span_px": span_px, "fus_width": fus_w}


def analytic_neutral_point(wing: Trapezoid, tail: Trapezoid) -> float:
    ar_w = (2 * wing.semi_span) ** 2 / wing.area()
    ar_t = (2 * tail.semi_span) ** 2 / tail.area()
    a_w = 2 * math.pi * ar_w / (ar_w + 2)
    a_t = 2 * math.pi * ar_t / (ar_t + 2)
    de = 2 * a_w / (math.pi * ar_w)
    k = a_t * tail.area() / wing.area() * (1 - de)
    return (a_w * wing.x_frac_mac(0.25) + k * tail.x_frac_mac(0.25)) / (a_w + k)


def scale_geometry(g: dict, span_m: float) -> dict:
    s = span_m / g["span_px"]
    out = {"fus_len": g["fus_len"] * s, "scale": s}
    for k in ("wing", "htail"):
        t = g[k]
        out[k] = Trapezoid(t.x_le_root * s, t.chord_root * s, t.x_le_tip * s, t.chord_tip * s, t.semi_span * s)
    return out


def predict(img: Image.Image, parsed_text: dict) -> dict | None:
    """Classical baseline: static margin from an image and the parsed text. None if extraction fails."""
    g = extract_geometry(img)
    if g is None:
        return None
    G = scale_geometry(g, parsed_text["span"])
    wing, tail, L = G["wing"], G["htail"], G["fus_len"]
    x_np = analytic_neutral_point(wing, tail)
    pos = {"wing": wing.x_frac_mac(0.42), "htail": tail.x_frac_mac(0.42), "vtail": tail.x_frac_mac(0.42),
           "fuselage": 0.45 * L}
    st = parsed_text["struct"]
    m = sum(st.values()) + sum(c[0] for c in parsed_text["comps"].values())
    x_cg = (sum(st[k] * pos[k] for k in st) + sum(c[0] * c[1] for c in parsed_text["comps"].values())) / m
    mac = wing.mac()
    outside = [k for k, (_, x) in parsed_text["comps"].items() if x > 1.02 * L or x < -0.02 * L]
    return {"x_np": x_np, "x_cg": x_cg, "mac": mac, "static_margin": (x_np - x_cg) / mac, "fus_len": L,
            "conflict": bool(outside), "conflict_parts": outside}
