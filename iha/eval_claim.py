"""Claim 1, tested with a paired bootstrap on the saved per-item predictions.

On the out-of-distribution split, the median static-margin error (% MAC) of the path through an explicit planform and physics
(here with the U-Net as its reader) is at least 30 % lower than that of CLIP used end to end. The same reduction is reported on the in-distribution test split for comparison.
Records are resampled together for both methods (paired), and whole geometries are drawn because the two records
of a geometry share the drawing (cluster bootstrap); 5000 resamples, seed 0.

Run: python -m iha.eval_claim --pred-dir results/baselines_v3 --style sketch
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from iha.stats import resample_indices

THRESHOLD = 0.30


def reduction(err_hybrid: np.ndarray, err_e2e: np.ndarray, rng: np.random.Generator, n: int = 5000,
              groups: np.ndarray | None = None) -> dict:
    red = 1 - np.median(err_hybrid) / np.median(err_e2e)
    boots = np.array([1 - np.median(err_hybrid[i]) / np.median(err_e2e[i])
                      for i in resample_indices(len(err_e2e), rng, n, groups)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"reduction": float(red), "ci95": [float(lo), float(hi)], "median_hybrid": float(np.median(err_hybrid)),
            "median_end2end": float(np.median(err_e2e))}


def run(pred_dir: Path, style: str = "sketch", seed: int = 0, n: int = 5000) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for split in ("test", "ood"):
        rows = list(csv.DictReader(open(pred_dir / f"predictions_{split}_{style}.csv", encoding="utf-8")))
        y = np.array([float(r["static_margin"]) for r in rows])
        e2e = np.abs(np.array([float(r["end2end"]) for r in rows]) - y) * 100
        groups = np.array([r["geometry_id"] for r in rows])
        for hyb in ("hybrid_unet_vlm", "hybrid_unet"):
            h = np.abs(np.array([float(r[hyb]) for r in rows]) - y) * 100
            out[f"{split}:{hyb}"] = reduction(h, e2e, rng, n, groups)
    main = out["ood:hybrid_unet_vlm"]
    res = {"claim": "Claim 1: on the OOD split the explicit path's median static-margin error is at least 30 % lower than "
                    "the end-to-end model's", "threshold": THRESHOLD, "paired_bootstrap_resamples": n, "bootstrap": "paired, clustered by geometry_id",
           "seed": seed,
           "holds": bool(main["ci95"][0] > THRESHOLD), "results": out}
    (pred_dir / "claim_I2.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default="results/baselines_v3")
    ap.add_argument("--style", default="sketch")
    a = ap.parse_args()
    r = run(Path(a.pred_dir), a.style)
    print(json.dumps({k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()}
                      for k, v in r["results"].items()}, indent=1), "\nholds:", r["holds"])


if __name__ == "__main__":
    main()
