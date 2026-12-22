"""System-level evaluation of the assistant's advice: does following it work on the true aircraft?

For each clean record of a split, the assistant (hybrid path) suggests a battery position for a 10 % margin from
the drawing and the text. The battery is then moved there on the TRUE geometry, and the true static margin after
the move is computed with the label physics (VLM neutral point, true structural positions). Reported:
  - success rate: true margin after the move inside the 5-25 % band (bootstrap CI)
  - error of the margin after the move against the 10 % target (median, % MAC)
  - agreement of "fits in the fuselage" with the truth
Records whose suggestion cannot be computed (perception failed) count as failures in the success rate.

Run: python -m iha.eval_system --data data/iha_v1 --unet results/seg_v2/unet.pt --split test --style sketch --out results/system_v1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from iha.assistant import Z_RATIO, assess
from iha.baselines import BOOTSTRAP_NOTE, load
from iha.dataset import SM_BAND, TARGET_SM
from iha.geometry import UAV
from iha.physics import BATTERY_X_LIMITS, centre_of_gravity
from iha.stats import boot_ci, geometry_of


def true_margin_after(rec: dict, x_battery: float) -> float:
    """True static margin after moving the battery to x_battery (exact masses of the record, label physics)."""
    u = UAV.from_dict(rec["geometry"])
    comps = {k: tuple(v) for k, v in rec["comps"].items()}
    comps["battery"] = (comps["battery"][0], x_battery)
    return (rec["x_np"] - centre_of_gravity(u, rec["struct_m"], comps)[1]) / u.wing.mac()


def run(data: Path, unet_path: Path | None, split: str, out: Path, style: str = "sketch", solver: str = "vlm",
        seed: int = 0, reader=None) -> dict:
    """reader: a perception that replaces the U-Net (iha.clip_dense.DenseReader, decision 56); no gate here either."""
    unet = None
    if unet_path is not None:
        from iha.segment import load_unet
        unet = load_unet(unet_path)
    recs = load(data, split)
    rows = []
    for r in recs:
        a = assess(data / r["images"][style], r["text"], unet, solver, reader=reader)
        row = {"id": r["id"], "geometry_id": r["geometry_id"], "family": r["family"],
               "sm_true_before": r["static_margin"], "ok": a["ok"]}
        if a["ok"] and "battery" in a:
            b = a["battery"]
            sm_after = true_margin_after(r, b["x_for_target_m"])
            L = r["fus_len"]
            fits_true = BATTERY_X_LIMITS[0] * L <= b["x_for_target_m"] <= BATTERY_X_LIMITS[1] * L
            u_true = UAV.from_dict(r["geometry"])
            ideal_true = r["x_np"] - TARGET_SM * u_true.wing.mac()
            row["ideal_cg_error_pct_mac"] = 100 * (a["cg_range"]["ideal_m"] - ideal_true) / u_true.wing.mac()
            row.update({"x_battery_suggested": b["x_for_target_m"], "sm_true_after": sm_after,
                        "in_band_after": SM_BAND[0] <= sm_after <= SM_BAND[1], "fits_said": b["fits_in_fuselage"],
                        "fits_true": fits_true, "seconds": a["seconds"]})
        rows.append(row)
    rng = np.random.default_rng(seed)
    succ = np.array([float(x.get("in_band_after", False)) for x in rows])
    groups = np.array([geometry_of(x["id"]) for x in rows])
    done = [x for x in rows if "sm_true_after" in x]
    err = np.array([abs(x["sm_true_after"] - TARGET_SM) * 100 for x in done])
    fit_ok = np.array([float(x["fits_said"] == x["fits_true"]) for x in done])
    t = np.array([x["seconds"] for x in done])
    res = {"split": split, "style": style, "solver": solver, "n": len(rows), "coverage": len(done) / len(rows),
           "perception": ("clip_multimodal" if hasattr(reader, "check") else "clip_dense" if reader is not None
                          else "unet" if unet is not None else "classical"),
           "tail_height_ratio_assumed": Z_RATIO,
           "success_in_band": float(succ.mean()), "success_in_band_95ci": boot_ci(succ, rng, groups=groups),
           "bootstrap": BOOTSTRAP_NOTE,
           "already_in_band_before": float(np.mean([SM_BAND[0] <= x["sm_true_before"] <= SM_BAND[1] for x in rows])),
           "target_error_median_pct_mac": float(np.median(err)) if len(err) else None,
           "target_error_p90_pct_mac": float(np.percentile(err, 90)) if len(err) else None,
           "fits_agreement": float(fit_ok.mean()) if len(fit_ok) else None,
           "ideal_cg_error_median_abs_pct_mac": float(np.median([abs(x["ideal_cg_error_pct_mac"]) for x in done]))
           if done else None,
           "latency_ms_p50": float(np.percentile(t, 50) * 1000) if len(t) else None,
           "latency_ms_p95": float(np.percentile(t, 95) * 1000) if len(t) else None}
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for x in rows for k in x})
    with open(out / f"system_{split}_{style}_{res['perception']}_{solver}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / f"system_{split}_{style}_{res['perception']}_{solver}.json").write_text(json.dumps(res, indent=2) + "\n",
                                                                                   encoding="utf-8")
    return res


def recompute_ci(json_path: Path, csv_path: Path, seed: int = 0) -> dict:
    """Recompute the success-rate interval of a saved run from its per-item CSV (cluster bootstrap)."""
    res = json.loads(Path(json_path).read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    succ = np.array([float(x.get("in_band_after") == "True") for x in rows])
    res["success_in_band_95ci"] = boot_ci(succ, np.random.default_rng(seed),
                                          groups=np.array([geometry_of(x["id"]) for x in rows]))
    res["bootstrap"] = BOOTSTRAP_NOTE
    Path(json_path).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


# Target ranges stated in the design reports we use (report Section 3): the widest is our band.
BANDS = {"5-25 %": (0.05, 0.25), "5-20 %": (0.05, 0.20), "5-15 %": (0.05, 0.15)}


def band_shares(csv_path: Path) -> dict:
    """Share of the answered aircraft whose true margin lies in each stated target range, before and after
    following the battery advice (from the saved per-aircraft results; the advice itself still targets 10 %)."""
    import csv
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if r["ok"] == "True"]
    after = np.array([float(r["sm_true_after"]) for r in rows])
    before = np.array([float(r["sm_true_before"]) for r in rows])
    inside = lambda v, lo, hi: float(np.mean((v >= lo) & (v <= hi)))
    return {"source": str(csv_path), "n": len(rows),
            "bands": {k: {"after": inside(after, *b), "before": inside(before, *b)} for k, b in BANDS.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--unet", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--style", default="sketch")
    ap.add_argument("--solver", default="vlm", choices=("vlm", "analytic"))
    ap.add_argument("--out", default="results/system_v1")
    ap.add_argument("--recompute-ci", action="store_true", help="only recompute the interval of a saved run in --out")
    ap.add_argument("--band-shares", action="store_true", help="only the shares inside each stated target range")
    a = ap.parse_args()
    if a.band_shares:
        stem = Path(a.out) / f"system_{a.split}_{a.style}_{'unet' if a.unet else 'classical'}_{a.solver}"
        r = band_shares(stem.with_suffix(".csv"))
        (Path(a.out) / "band_shares.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        return
    if a.recompute_ci:
        stem = Path(a.out) / f"system_{a.split}_{a.style}_{'unet' if a.unet else 'classical'}_{a.solver}"
        print(json.dumps(recompute_ci(stem.with_suffix(".json"), stem.with_suffix(".csv")), indent=2))
        return
    print(json.dumps(run(Path(a.data), Path(a.unet) if a.unet else None, a.split, Path(a.out), a.style, a.solver),
                     indent=2))


if __name__ == "__main__":
    main()
