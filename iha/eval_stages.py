"""Stage-wise error decomposition (the instructor's item 4): perception -> centre of gravity -> neutral point ->
decision, for each geometry-based method, from the per-item predictions saved by iha.baselines.

Per record, errors in % of the TRUE mean aerodynamic chord (MAC):
  NP error  = (x_np_pred - x_np_true) / mac_true     perception of the planform + the neutral-point solver
  CG error  = (x_cg_pred - x_cg_true) / mac_true     perceived structural positions (+ rounding in the text)
  MAC error = mac_pred / mac_true - 1                perceived size and shape of the wing (relative)
  SM error  = sm_pred - sm_true
Counterfactual swaps attribute the static-margin error to one stage at a time: only the neutral point perceived
(true CG and MAC), only the CG perceived, only the MAC perceived. The decision error is the share of records
whose "stable?" answer flips.

Run: python -m iha.eval_stages --pred results/baselines_v3/predictions_test_sketch.csv --out results/stages_v2
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METHODS = ("classical", "hybrid_unet", "hybrid_unet_vlm", "oracle_geom")


def _stats(x: np.ndarray) -> dict:
    return {"median_abs": float(np.median(np.abs(x)) * 100), "median": float(np.median(x) * 100),
            "p90_abs": float(np.percentile(np.abs(x), 90) * 100)}


def decompose(rows: list, method: str) -> dict | None:
    if not rows or f"{method}:x_np" not in rows[0]:
        return None
    ok = [r for r in rows if not np.isnan(float(r[f"{method}:x_np"]))]
    if not ok:
        return {"n": 0, "coverage": 0.0}
    col = lambda k: np.array([float(r[k]) for r in ok])
    xn_t, xc_t, c_t = col("x_np"), col("x_cg"), col("mac")
    xn_p, xc_p, c_p = col(f"{method}:x_np"), col(f"{method}:x_cg"), col(f"{method}:mac")
    sm_t, sm_p = (xn_t - xc_t) / c_t, (xn_p - xc_p) / c_p
    return {"n": len(ok), "coverage": len(ok) / len(rows),
            "np_error": _stats((xn_p - xn_t) / c_t), "cg_error": _stats((xc_p - xc_t) / c_t),
            "mac_rel_error": _stats(c_p / c_t - 1), "sm_error": _stats(sm_p - sm_t),
            "sm_error_only_np": _stats((xn_p - xc_t) / c_t - sm_t),
            "sm_error_only_cg": _stats((xn_t - xc_p) / c_t - sm_t),
            "sm_error_only_mac": _stats((xn_t - xc_t) / c_p - sm_t),
            "decision_flip_rate": float(np.mean((sm_p > 0) != (sm_t > 0)))}


def run(pred_csv: Path, out: Path) -> dict:
    rows = list(csv.DictReader(open(pred_csv, encoding="utf-8")))
    res = {"source": str(pred_csv), "n": len(rows), "methods": {}}
    for m in METHODS:
        d = decompose(rows, m)
        if d is not None:
            res["methods"][m] = d
    out.mkdir(parents=True, exist_ok=True)
    (out / f"stages_{Path(pred_csv).stem}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="results/stages_v2")
    a = ap.parse_args()
    run(Path(a.pred), Path(a.out))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
