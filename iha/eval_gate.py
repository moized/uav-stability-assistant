"""Evaluation of the reading-quality gate (decision 25).

For each condition of the test split (clean, the six corruptions of iha.eval_robustness, and the extra kinds
noise15, noise40, saltpepper), every drawing is scored by the gate (thresholds from clean validation drawings,
iha.gate) and the hybrid path's saved per-record predictions are split into accepted and rejected records.
Reported per condition: share rejected, median static-margin error and "stable?" accuracy on all, accepted and
rejected records. A good gate rejects few clean drawings, rejects many unreadable ones, and the accepted records
keep a low error.

Run: python -m iha.eval_gate --data data/iha_v1 --corrupt-root data/iha_v1_corrupt --unet results/seg_v3/unet.pt \
        --gate results/gate_v1/thresholds.json --pred results/baselines_v2 --pred-corrupt results/robustness_v1 \
        --pred-extra results/robustness_gate_v1 --out results/gate_v1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from iha.baselines import load
from iha.eval_robustness import GATE_KINDS, KINDS
from iha.gate import check, load_thresholds, scores
from iha.stats import boot_ci

METHOD = "hybrid_unet_vlm"


def _summ(err: np.ndarray, acc: np.ndarray) -> dict:
    """Records whose hybrid prediction failed (NaN: perception gave no planform) are counted, not scored."""
    ok = ~np.isnan(err)
    if ok.sum() == 0:
        return {"n": int(len(err)), "n_no_answer": int((~ok).sum()), "sm_medae_pct_mac": None, "stable_acc": None}
    return {"n": int(len(err)), "n_no_answer": int((~ok).sum()), "sm_medae_pct_mac": float(np.median(err[ok])),
            "stable_acc": float(acc[ok].mean())}


def run(data: Path, corrupt_root: Path, unet_path: Path, gate_path: Path, pred: Path, pred_corrupt: Path,
        pred_extra: Path, out: Path, style: str = "sketch", split: str = "test", seed: int = 0) -> dict:
    from iha.segment import load_unet, predict_classes
    unet, thr = load_unet(unet_path), load_thresholds(gate_path)
    recs = load(data, split)
    conds = [("clean", data, pred)] + [(k, corrupt_root / k, pred_corrupt / k) for k in KINDS] + \
            [(k, corrupt_root / k, pred_extra / k) for k in GATE_KINDS]
    rng = np.random.default_rng(seed)
    res = {"split": split, "style": style, "method": METHOD, "thresholds": thr, "conditions": {}}
    for name, root, pdir in conds:
        csv_path = pdir / f"predictions_{split}_{style}.csv"
        if not csv_path.exists():
            res["conditions"][name] = {"missing": str(csv_path)}
            continue
        rows = {r["id"]: r for r in csv.DictReader(open(csv_path, encoding="utf-8"))}
        img_score = {}
        for rel in sorted({r["images"][style] for r in recs}):
            s = scores(root / rel, predict_classes(unet, root / rel))
            img_score[rel] = {**s, "failed": check(s, thr)}
        y = np.array([float(rows[r["id"]]["static_margin"]) for r in recs])
        p = np.array([float(rows[r["id"]][METHOD]) for r in recs])
        rej = np.array([bool(img_score[r["images"][style]]["failed"]) for r in recs])
        groups = np.array([r["geometry_id"] for r in recs])
        err, acc = np.abs(p - y) * 100, ((p > 0) == (y > 0)).astype(float)
        why = {}
        for v in img_score.values():
            for k in v["failed"]:
                why[k] = why.get(k, 0) + 1
        res["conditions"][name] = {
            "rejected": float(rej.mean()), "rejected_95ci": boot_ci(rej.astype(float), rng, 2000, groups),
            "rejected_by_score_images": why, "n_images": len(img_score),
            "all": _summ(err, acc), "accepted": _summ(err[~rej], acc[~rej]), "rejected_records": _summ(err[rej], acc[rej]),
            "median_scores": {k: float(np.median([v[k] for v in img_score.values()])) for k in ("noise", "fragments",
                                                                                                 "asymmetry")}}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"gate_eval_{split}_{style}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--corrupt-root", default="data/iha_v1_corrupt")
    ap.add_argument("--unet", default="results/seg_v3/unet.pt")
    ap.add_argument("--gate", default="results/gate_v1/thresholds.json")
    ap.add_argument("--pred", default="results/baselines_v2")
    ap.add_argument("--pred-corrupt", default="results/robustness_v1")
    ap.add_argument("--pred-extra", default="results/robustness_gate_v1")
    ap.add_argument("--out", default="results/gate_v1")
    a = ap.parse_args()
    r = run(Path(a.data), Path(a.corrupt_root), Path(a.unet), Path(a.gate), Path(a.pred), Path(a.pred_corrupt),
            Path(a.pred_extra), Path(a.out))
    print(f"wrote {a.out}; conditions: {list(r['conditions'])}")


if __name__ == "__main__":
    main()
