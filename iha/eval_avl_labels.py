"""Scoring against labels from a second, independent solver (so that the labels are not judged by the solver that made them).

The labels of the benchmark come from AeroSandbox VLM, and the path through an explicit planform also computes its neutral point with
the VLM. Here every method's saved prediction is scored instead against the static margin computed with the AVL
neutral point of the same true geometry, (x_np_avl - x_cg) / MAC. No method used AVL. Claim 1 is
re-tested on these labels with the same paired cluster bootstrap as iha.eval_claim.

Run: python -m iha.eval_avl_labels --data data/iha_v1 --pred-dir results/baselines_v3 --out results/avl_labels_v2
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from iha.baselines import load
from iha.eval_claim import THRESHOLD, reduction
from iha.stats import boot_ci

METHODS = ("text_only", "image_only", "end2end", "classical", "hybrid_unet", "hybrid_unet_vlm", "oracle_geom")


def run(data: Path, pred_dir: Path, out: Path, style: str = "sketch", seed: int = 0, n: int = 5000) -> dict:
    res = {"labels": "static margin from the AVL 3.52 neutral point of the true geometry (no method used AVL)",
           "bootstrap": "paired, clustered by geometry_id", "resamples": n, "seed": seed, "splits": {}}
    rng = np.random.default_rng(seed)
    for split in ("test", "ood"):
        avl = {r["id"]: r["x_np_avl"] for r in load(data, split)}
        rows = [r for r in csv.DictReader(open(pred_dir / f"predictions_{split}_{style}.csv", encoding="utf-8"))
                if avl.get(r["id"]) is not None]
        if not rows:       # the dataset was made without AVL_BIN: say so instead of writing NaN
            raise SystemExit(f"no AVL labels in {data} ({split}): build AVL 3.52 (aero/build_avl.sh), set AVL_BIN "
                             "and generate the dataset again")
        x_cg = np.array([float(r["x_cg"]) for r in rows])
        mac = np.array([float(r["mac"]) for r in rows])
        y_vlm = np.array([float(r["static_margin"]) for r in rows])
        y_avl = (np.array([avl[r["id"]] for r in rows]) - x_cg) / mac
        groups = np.array([r["geometry_id"] for r in rows])
        s = {"n": len(rows),
             "label_difference": {"median_abs_pct_mac": float(np.median(np.abs(y_avl - y_vlm)) * 100),
                                  "median_signed_avl_minus_vlm_pct_mac": float(np.median(y_avl - y_vlm) * 100),
                                  "stable_label_flips": float(np.mean((y_avl > 0) != (y_vlm > 0))),
                                  "base_rate_stable_avl": float(np.mean(y_avl > 0))},
             "methods": {}}
        errs = {}
        for k in METHODS:
            p = np.array([float(r[k]) for r in rows])
            ok = ~np.isnan(p)
            e = np.abs(p[ok] - y_avl[ok]) * 100
            errs[k] = np.abs(p - y_avl) * 100
            s["methods"][k] = {"coverage": float(ok.mean()), "sm_medae_pct_mac": float(np.median(e)),
                               "sm_medae_vs_vlm_labels_pct_mac": float(np.median(np.abs(p[ok] - y_vlm[ok]) * 100)),
                               "stable_acc": float(np.mean((p[ok] > 0) == (y_avl[ok] > 0))),
                               "stable_acc_95ci": boot_ci(((p[ok] > 0) == (y_avl[ok] > 0)).astype(float), rng,
                                                          2000, groups[ok])}
        s["claim_I2"] = {hyb: reduction(errs[hyb], errs["end2end"], rng, n, groups)
                         for hyb in ("hybrid_unet_vlm", "hybrid_unet")}
        res["splits"][split] = s
    main = res["splits"]["ood"]["claim_I2"]["hybrid_unet_vlm"]
    res["claim_I2_holds_on_avl_labels"] = bool(main["ci95"][0] > THRESHOLD)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"avl_labels_{style}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--pred-dir", default="results/baselines_v3")
    ap.add_argument("--out", default="results/avl_labels_v2")
    ap.add_argument("--style", default="sketch")
    a = ap.parse_args()
    r = run(Path(a.data), Path(a.pred_dir), Path(a.out), a.style)
    for split, s in r["splits"].items():
        print(split, json.dumps(s["label_difference"]))
        for k, m in s["methods"].items():
            print(f"  {k:16s} medae(AVL) {m['sm_medae_pct_mac']:.2f}  medae(VLM) {m['sm_medae_vs_vlm_labels_pct_mac']:.2f}"
                  f"  acc {100 * m['stable_acc']:.1f}")
        for h, c in s["claim_I2"].items():
            print(f"  claim 1, {h}: {100 * c['reduction']:.1f} % [{100 * c['ci95'][0]:.1f}, {100 * c['ci95'][1]:.1f}]")
    print("Claim 1 holds on AVL labels:", r["claim_I2_holds_on_avl_labels"])


if __name__ == "__main__":
    main()
