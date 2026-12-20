"""How much do the structural centre-of-mass assumptions matter? (decision 21)

The labels and the hybrid path place each structural part's centre of mass by its shape: wing and tails at 42 %
of their mean aerodynamic chord, fuselage at 45 % of its length. A real aircraft can differ (VIPER's fuselage sits
at 32 % of its length). For every clean record of a split this script moves one assumption at a time, keeps the
true geometry, masses and neutral point, and reports how much the static margin changes (% MAC).

Run: python -m iha.eval_sensitivity --data data/iha_v1 --split test --out results/sensitivity_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from iha.baselines import load
from iha.geometry import UAV, structural_cg_positions

SHIFTS = {"fuselage_at_35pct_length": ("fuselage", 0.35), "fuselage_at_55pct_length": ("fuselage", 0.55),
          "fuselage_at_32pct_length (VIPER)": ("fuselage", 0.32),
          "wing_at_35pct_mac": ("wing", 0.35), "wing_at_50pct_mac": ("wing", 0.50),
          "tails_at_30pct_mac": ("tails", 0.30), "tails_at_55pct_mac": ("tails", 0.55)}


def shifted_positions(u: UAV, part: str, frac: float) -> dict:
    pos = structural_cg_positions(u)
    if part == "fuselage":
        pos["fuselage"] = frac * u.fus_len
    elif part == "wing":
        pos["wing"] = u.wing.x_frac_mac(frac)
    else:
        pos["htail"], pos["vtail"] = u.htail.x_frac_mac(frac), u.vtail.x_frac_mac(frac)
    return pos


def margin(rec: dict, pos: dict) -> float:
    st, comps = rec["struct_m"], {k: tuple(v) for k, v in rec["comps"].items()}
    m = sum(st.values()) + sum(c[0] for c in comps.values())
    x_cg = (sum(st[k] * pos[k] for k in st) + sum(c[0] * c[1] for c in comps.values())) / m
    return (rec["x_np"] - x_cg) / UAV.from_dict(rec["geometry"]).wing.mac()


def run(data: Path, split: str, out: Path) -> dict:
    recs = load(data, split)
    res = {"split": split, "n": len(recs), "baseline": "labels' assumptions (42 % MAC, fuselage 45 % length)",
           "shifts": {}}
    base = np.array([margin(r, structural_cg_positions(UAV.from_dict(r["geometry"]))) for r in recs])
    y = np.array([r["static_margin"] for r in recs])
    res["check_max_abs_vs_label_pct"] = float(np.max(np.abs(base - y)) * 100)
    for name, (part, frac) in SHIFTS.items():
        d = np.array([margin(r, shifted_positions(UAV.from_dict(r["geometry"]), part, frac)) for r in recs]) - base
        flips = float(np.mean((base > 0) != (base + d > 0)))
        res["shifts"][name] = {"median_abs_change_pct_mac": float(np.median(np.abs(d)) * 100),
                               "p90_abs_change_pct_mac": float(np.percentile(np.abs(d), 90) * 100),
                               "median_change_pct_mac": float(np.median(d) * 100), "stable_flip_rate": flips}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"sensitivity_{split}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def tail_height(data: Path, out: Path, split: str = "val") -> dict:
    """The tail height is not visible from above: the hybrid path assumes the training median of height / tail arm.
    How far does that move the VLM neutral point from the label, on the true geometries of a split (one record per
    geometry), in % MAC? Positive: aft."""
    from dataclasses import replace

    from iha.baselines import tail_height_ratio
    from iha.physics import neutral_point
    z_ratio = tail_height_ratio(load(data, "train"))
    seen, rows = set(), []
    for r in load(data, split):
        if r["geometry_id"] in seen:
            continue
        seen.add(r["geometry_id"])
        u = UAV.from_dict(r["geometry"])
        x = neutral_point(replace(u, htail=replace(u.htail, z=z_ratio * r["geometry"]["params"]["l_t"])))
        rows.append((r["family"], 100 * (x - r["x_np"]) / u.wing.mac()))
    res = {"what": "VLM neutral point with the assumed tail height minus the label's, % MAC", "split": split,
           "tail_height_ratio_assumed": z_ratio}
    for fam in ("classic", "t_tail", "all"):
        d = np.array([v for f, v in rows if fam == "all" or f == fam])
        res[fam] = ({"n": int(len(d)), "median": float(np.median(d)), "median_abs": float(np.median(np.abs(d))),
                     "p90_abs": float(np.percentile(np.abs(d), 90))} if len(d) else {"n": 0})   # a family may be absent
    out.mkdir(parents=True, exist_ok=True)
    (out / "tail_height.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/sensitivity_v1")
    ap.add_argument("--tail-height", action="store_true", help="only the effect of the assumed tail height")
    a = ap.parse_args()
    if a.tail_height:
        print(json.dumps(tail_height(Path(a.data), Path(a.out), a.split), indent=2))
        return
    r = run(Path(a.data), a.split, Path(a.out))
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
