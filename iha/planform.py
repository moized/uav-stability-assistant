"""A planform as 11 numbers, lengths divided by the wingspan: the fuselage length and, for the wing and the horizontal tail,
the leading edge at root and tip, the root and tip chords and the semi-span. Every reader of a drawing gives these numbers, and
the same physics turns them into a static margin (margins)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

FIELDS = [("fus_len", None)] + [(p, a) for p in ("wing", "htail")
                                 for a in ("x_le_root", "chord_root", "x_le_tip", "chord_tip", "semi_span")]


def to_vector(g: dict) -> np.ndarray:
    """A planform in pixels (geometry_from_classes) as 11 numbers divided by the wingspan in pixels."""
    s = g["span_px"]
    return np.array([(g[p] if a is None else getattr(g[p], a)) / s for p, a in FIELDS], dtype=np.float64)


def from_vector(v: np.ndarray) -> dict:
    """The inverse of to_vector with the span set to 1; chords and semi-spans are kept positive."""
    from iha.geometry import Trapezoid
    d = dict(zip(FIELDS, np.asarray(v, dtype=float).tolist()))              # Python floats: the answer is written as JSON
    out = {"fus_len": max(d[("fus_len", None)], 1e-3), "span_px": 1.0}
    for p in ("wing", "htail"):
        out[p] = Trapezoid(d[(p, "x_le_root")], max(d[(p, "chord_root")], 1e-3), d[(p, "x_le_tip")],
                           max(d[(p, "chord_tip")], 1e-3), max(d[(p, "semi_span")], 1e-3))
    return out


def physical_vector(uav) -> np.ndarray:
    """The 11 planform numbers of the true aircraft (lengths divided by the wingspan), in to_vector's order."""
    b2, w, h = 2 * uav.wing.semi_span, uav.wing, uav.htail
    return np.array([uav.fus_len, w.x_le_root, w.chord_root, w.x_le_tip, w.chord_tip, w.semi_span,
                     h.x_le_root, h.chord_root, h.x_le_tip, h.chord_tip, h.semi_span], dtype=np.float64) / b2


def targets(data: Path, records: list, style: str) -> np.ndarray:
    """Planform vectors read from the true masks (NaN rows where the reader fails); one read per drawing."""
    from PIL import Image

    from iha.segment import geometry_from_classes
    seen, Y = {}, []
    for r in records:
        m = r["masks"][style]
        if m not in seen:
            g = geometry_from_classes(np.array(Image.open(data / m)))
            seen[m] = to_vector(g) if g is not None else np.full(len(FIELDS), np.nan)
        Y.append(seen[m])
    return np.stack(Y)


def margins(records: list, V: np.ndarray, z_ratio: float, style: str) -> dict:
    """Static margin with the formula and with the VLM from predicted planform vectors (rules read the list)."""
    from iha.baselines import _cg, perceived_positions, uav_from_perceived
    from iha.classical import analytic_neutral_point, scale_geometry
    from iha.physics import neutral_point
    from iha.text import parse
    out = {k: [] for k in ("formula", "vlm", "x_np_vlm", "x_cg", "mac")}
    vlm = {}
    for r, v in zip(records, V):
        parsed = parse(r["text"])
        G = scale_geometry(from_vector(v), parsed["span"])
        x_cg, mac = _cg(parsed, perceived_positions(G)), G["wing"].mac()
        key = (r["images"][style], parsed["span"])
        if key not in vlm:
            vlm[key] = neutral_point(uav_from_perceived(G, z_ratio))
        x_np_f = analytic_neutral_point(G["wing"], G["htail"])
        out["formula"].append((x_np_f - x_cg) / mac)
        out["vlm"].append((vlm[key] - x_cg) / mac)
        out["x_np_vlm"].append(vlm[key])
        out["x_cg"].append(x_cg)
        out["mac"].append(mac)
    return {k: np.array(v, dtype=float) for k, v in out.items()}
