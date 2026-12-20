"""Perception-stage evaluation (stage-wise error decomposition, instructor's item 4).

For each validation/test geometry and image style, the neutral point is computed from geometry read off
(a) the classical silhouette (iha/classical.py), (b) the U-Net class mask, (c) the true mask (oracle).
All three use the same trapezoid fits and the analytic neutral-point formula, so differences come from perception.
Error is reported against the VLM label in % of the wing's mean aerodynamic chord. Per-item rows are saved.

Run: python -m iha.eval_perception --data data/iha_v1 --model results/seg_v1/unet.pt --split val --out results/perception_v1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from iha.classical import analytic_neutral_point, extract_geometry, scale_geometry
from iha.segment import geometry_from_classes, geometry_records, load_unet, predict_classes


def _np_from_pixels(g: dict | None, span_m: float) -> float | None:
    if g is None:
        return None
    G = scale_geometry(g, span_m)
    return analytic_neutral_point(G["wing"], G["htail"])


def evaluate(data: Path, model_path: Path, split: str, out: Path) -> dict:
    torch.set_num_threads(4)
    model = load_unet(model_path)
    recs = geometry_records(data, split)
    rows = []
    for r in recs:
        mac = r["mac"]
        for style in ("drawing", "sketch"):
            img = Image.open(data / r["images"][style])
            cls = predict_classes(model, data / r["images"][style])
            true_cls = np.asarray(Image.open(data / r["masks"][style]))
            est = {"classical": _np_from_pixels(extract_geometry(img), r["span"]),
                   "unet": _np_from_pixels(geometry_from_classes(cls), r["span"]),
                   "oracle_mask": _np_from_pixels(geometry_from_classes(true_cls), r["span"])}
            row = {"geometry_id": r["geometry_id"], "style": style, "x_np_vlm": r["x_np"], "mac": mac}
            for k, v in est.items():
                row[f"x_np_{k}"] = v
                row[f"err_{k}_pct_mac"] = None if v is None else 100 * (v - r["x_np"]) / mac
            rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"perception_{split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    rng = np.random.default_rng(0)
    summary = {"split": split, "n_geometries": len(recs), "model": str(model_path), "methods": {}}
    for style in ("drawing", "sketch"):
        for k in ("classical", "unet", "oracle_mask"):
            e = np.array([row[f"err_{k}_pct_mac"] for row in rows if row["style"] == style and row[f"err_{k}_pct_mac"] is not None])
            fails = sum(1 for row in rows if row["style"] == style and row[f"err_{k}_pct_mac"] is None)
            a = np.abs(e)
            boot = [np.median(a[rng.integers(0, len(a), len(a))]) for _ in range(1000)]
            summary["methods"][f"{style}/{k}"] = {
                "n": int(len(e)), "failures": fails, "abs_median": float(np.median(a)),
                "abs_median_95ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "abs_p90": float(np.percentile(a, 90)), "bias_median": float(np.median(e))}
    (out / f"perception_{split}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--model", default="results/seg_v1/unet.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default="results/perception_v1")
    a = ap.parse_args()
    print(json.dumps(evaluate(Path(a.data), Path(a.model), a.split, Path(a.out)), indent=2))


if __name__ == "__main__":
    main()
