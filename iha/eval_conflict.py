"""Conflict detection (decision 14): does the text contradict the image?

Rules (no learning):
  outside      : a component placed outside the fuselage seen in the image (x > 1.02 L or x < -0.02 L, with L read
                 from the image and scaled by the text's wingspan)
  wing loading : total mass from the text / wing area (read from the image, scaled by the text's wingspan) outside
                 the 0.5-99.5 % range of the TRAINING aircraft (a wrong wingspan scales the area by its square).
                 The range reflects our generator, not every real aircraft: it is a warning, not a refusal.
Evaluated on the conflict variants (battery outside the fuselage, or a wrong wingspan in the text) and on the same
number of clean records; perception from the classical method, the U-Net, or the true shape (oracle).

Run: python -m iha.eval_conflict --data data/iha_v1 --split test --unet results/seg_v3/unet.pt --out results/conflict_v2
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


def wing_loading_band(data: Path, lo: float = 0.5, hi: float = 99.5) -> list:
    """Range of total mass / true wing area (kg/m2) over the training split."""
    wl = []
    for r in load(data, "train"):
        p = parse(r["text"])
        m = sum(p["struct"].values()) + sum(c[0] for c in p["comps"].values())
        wl.append(m / UAV.from_dict(r["geometry"]).wing.area())
    return [float(np.percentile(wl, lo)), float(np.percentile(wl, hi))]


def _planform(rec: dict, data: Path, source: str, style: str, unet=None, reader=None):
    """(fuselage length, wing area) in metres, scaled by the text's wingspan; None if perception fails."""
    p = parse(rec["text"])
    if source == "oracle":
        u, k = UAV.from_dict(rec["geometry"]), p["span"] / rec["span"]
        return u.fus_len * k, u.wing.area() * k * k
    if source == "clip_dense":
        from iha.segment import geometry_from_classes
        g = geometry_from_classes(reader.classes(data / rec["images"][style]))
    elif source == "unet":
        from iha.segment import geometry_from_classes, predict_classes
        g = geometry_from_classes(predict_classes(unet, data / rec["images"][style]))
    else:
        g = extract_geometry(Image.open(data / rec["images"][style]))
    if g is None:
        return None
    G = scale_geometry(g, p["span"])
    return G["fus_len"], G["wing"].area()


def detect(rec: dict, data: Path, source: str, style: str, band: list | None = None, unet=None,
           reader=None) -> dict | None:
    """Which rules fire for one record (None if perception fails)."""
    pf = _planform(rec, data, source, style, unet, reader)
    if pf is None:
        return None
    L, S = pf
    p = parse(rec["text"])
    out = {"outside": any(x > 1.02 * L or x < -0.02 * L for _, x in p["comps"].values())}
    if band is not None:
        m = sum(p["struct"].values()) + sum(c[0] for c in p["comps"].values())
        out["wing_loading"] = not (band[0] <= m / S <= band[1])
    return out


def run(data: Path, split: str, out: Path, style: str = "sketch", unet_path: Path | None = None,
        reader=None) -> dict:
    """reader: the dense CLIP reader as the only learned source (decision 56); the classical reading and the true
    shape are scored again alongside it."""
    conf, clean = load(data, split, conflicts=True), load(data, split)
    clean = [r for r in clean if r["id"].endswith("_l0")][: len(conf)]
    band = wing_loading_band(data)
    unet = None
    sources = ["classical", "oracle"]
    if reader is not None:
        sources = ["classical", "clip_dense", "oracle"]
    elif unet_path is not None:
        from iha.segment import load_unet
        unet, sources = load_unet(unet_path), ["classical", "unet", "oracle"]
    res = {"split": split, "style": style, "n_conflict": len(conf), "n_clean": len(clean),
           "wing_loading_band_kg_m2": band, "sources": {}}
    for source in sources:
        d = {}
        rows = {"clean": [detect(r, data, source, style, band, unet, reader) for r in clean]}
        for kind in ("battery_outside", "span_mismatch"):
            rows[kind] = [detect(r, data, source, style, band, unet, reader) for r in conf if r["conflict"] == kind]
        for rule in ("outside", "wing_loading", "either"):
            fire = lambda v: (v["outside"] or v["wing_loading"]) if rule == "either" else v[rule]
            for kind, vs in rows.items():
                v = [fire(x) for x in vs if x is not None]
                key = "false_alarm_rate" if kind == "clean" else f"recall_{kind}"
                d.setdefault(rule, {})[key] = float(np.mean(v)) if v else None
                d[rule][f"n_{kind}"] = len(v)
        res["sources"][source] = d
    out.mkdir(parents=True, exist_ok=True)
    (out / f"conflict_{split}_{style}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (out / "wing_loading_band.json").write_text(json.dumps(
        {"wing_loading_band_kg_m2": band, "from": "0.5-99.5 percentiles of the training split"}) + "\n",
        encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--style", default="sketch")
    ap.add_argument("--out", default="results/conflict_v2")
    ap.add_argument("--unet", default=None)
    a = ap.parse_args()
    print(json.dumps(run(Path(a.data), a.split, Path(a.out), a.style, Path(a.unet) if a.unet else None), indent=2))
