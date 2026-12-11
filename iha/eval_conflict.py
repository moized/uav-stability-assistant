"""Conflict detection: does the text contradict the image?

Rule (no learning): a component placed outside the fuselage seen in the image (x > 1.02 L or x < -0.02 L,
with L read from the image and scaled by the text's wingspan) is a conflict. Evaluated on the conflict variants
(battery outside the fuselage, or a wrong wingspan in the text) and on the same number of clean records.

Run: python -m iha.eval_conflict --data data/iha_v1 --split test --out results/conflict_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from iha.baselines import load
from iha.classical import extract_geometry, scale_geometry
from iha.geometry import UAV
from iha.text import parse


def detect(rec: dict, data: Path, source: str, style: str) -> bool | None:
    p = parse(rec["text"])
    if source == "oracle":
        L = UAV.from_dict(rec["geometry"]).fus_len * p["span"] / rec["span"]   # true shape, scale from the text
    else:
        g = extract_geometry(Image.open(data / rec["images"][style]))
        if g is None:
            return None
        L = scale_geometry(g, p["span"])["fus_len"]
    return any(x > 1.02 * L or x < -0.02 * L for _, x in p["comps"].values())


def run(data: Path, split: str, out: Path, style: str = "sketch") -> dict:
    conf, clean = load(data, split, conflicts=True), load(data, split)
    clean = [r for r in clean if r["id"].endswith("_l0")][: len(conf)]
    res = {"split": split, "style": style, "n_conflict": len(conf), "n_clean": len(clean), "sources": {}}
    for source in ("classical", "oracle"):
        d = {}
        for kind in ("battery_outside", "span_mismatch"):
            v = [detect(r, data, source, style) for r in conf if r["conflict"] == kind]
            v = [x for x in v if x is not None]
            d[f"recall_{kind}"] = float(np.mean(v)) if v else None
            d[f"n_{kind}"] = len(v)
        f = [detect(r, data, source, style) for r in clean]
        f = [x for x in f if x is not None]
        d["false_alarm_rate"] = float(np.mean(f)) if f else None
        res["sources"][source] = d
    out.mkdir(parents=True, exist_ok=True)
    (out / f"conflict_{split}_{style}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--style", default="sketch")
    ap.add_argument("--out", default="results/conflict_v1")
    a = ap.parse_args()
    print(json.dumps(run(Path(a.data), a.split, Path(a.out), a.style), indent=2))
