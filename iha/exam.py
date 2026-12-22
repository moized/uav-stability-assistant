"""The range exam: does a design carry beyond the shapes it was trained on? It is measured inside the training data, so the
test splits are not touched.

The training geometries are split by the main driver of the shift to unseen shapes, the wing's aspect ratio: the top 30 % form the
outer part, the rest the inner part. A design learns from the inner part only (everything it fits, the assumed tail height
included) and is scored on the outer part, whose aspect ratios it has not seen.

Run: python -m iha.exam --data data/iha_v1 --out results/range_split_v1        # writes split.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

FRAC_OUTER = 0.30
STYLE = "sketch"
SURF = ("x_le_root", "chord_root", "x_le_tip", "chord_tip", "semi_span")


def shape_numbers(g: dict) -> tuple[float, float, float]:
    """Aspect ratio, leading-edge sweep (degrees) and horizontal-tail volume of a stored geometry, defined as in
    iha.geometry.sample_uav (tail arm between the quarter-MAC points)."""
    from iha.geometry import Trapezoid
    w = Trapezoid(**{k: g["wing"][k] for k in SURF})
    h = Trapezoid(**{k: g["htail"][k] for k in SURF})
    ar = g["span"] ** 2 / w.area()
    sweep = math.degrees(math.atan2(w.x_le_tip - w.x_le_root, w.semi_span))
    vh = h.area() * (h.x_frac_mac(0.25) - w.x_frac_mac(0.25)) / (w.area() * w.mac())
    return ar, sweep, vh


def split(data: Path, frac_outer: float = FRAC_OUTER) -> dict:
    from iha.baselines import load
    geo = {}
    for r in load(data, "train"):
        geo.setdefault(r["geometry_id"], r["geometry"])
    ids = sorted(geo)
    X = np.array([shape_numbers(geo[i]) for i in ids])
    z = X[:, 0]                                 # aspect ratio
    cut = float(np.quantile(z, 1 - frac_outer))
    outer = [i for i, v in zip(ids, z) if v > cut]
    inner = [i for i, v in zip(ids, z) if v <= cut]
    is_out = z > cut
    ranges = {name: {part: [float(X[m, k].min()), float(np.median(X[m, k])), float(X[m, k].max())]
                     for part, m in (("inner", ~is_out), ("outer", is_out))}
              for k, name in enumerate(("aspect_ratio", "le_sweep_deg", "tail_volume"))}
    return {"rule": f"aspect ratio of the training geometries; the top {100 * frac_outer:.0f} % are the outer part",
            "frac_outer": frac_outer, "z_cut": cut, "n_inner": len(inner), "n_outer": len(outer),
            "ranges_min_median_max": ranges, "inner": inner, "outer": outer}


def _score(recs: list, V: np.ndarray, Y: np.ndarray, y_sd: np.ndarray, z_ratio: float) -> dict:
    """Static-margin error (VLM and formula) and planform error of the planforms V read for the records."""
    from iha.planform import margins
    y = np.array([r["static_margin"] for r in recs])
    m = margins(recs, V, z_ratio, STYLE)
    mac = np.array([r["mac"] for r in recs])
    e_vlm, e_f = np.abs(m["vlm"] - y) * 100, np.abs(m["formula"] - y) * 100
    return {"n": len(recs), "sm_medae_pct_mac_vlm": float(np.median(e_vlm)),
            "sm_medae_pct_mac_formula": float(np.median(e_f)), "sm_mae_pct_mac_vlm": float(e_vlm.mean()),
            "stable_acc_vlm": float(((m["vlm"] > 0) == (y > 0)).mean()),
            "mac_rel_error_median_pct": float(np.median(np.abs(m["mac"] / mac - 1)) * 100),
            "planform_mae_standardised": float(np.nanmean(np.abs((V - Y) / y_sd)))}


def _parts(data: Path, sp: dict, limit: int | None):
    """The records of the inner part (to learn from) and of the outer part (the exam)."""
    from iha.baselines import load
    train = load(data, "train")
    inner, outer = set(sp["inner"]), set(sp["outer"])
    fit = [r for r in train if r["geometry_id"] in inner][:limit]
    ev = [r for r in train if r["geometry_id"] in outer][:limit]
    return fit, ev


def main():
    ap = argparse.ArgumentParser(description="Split the training geometries for the range exam.")
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--out", type=Path, default=Path("results/range_split_v1"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    s = split(a.data)
    (a.out / "split.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in s.items() if k not in ("inner", "outer")}, indent=1))


if __name__ == "__main__":
    main()
