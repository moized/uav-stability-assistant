"""Baselines for the stability assistant, all run under the same harness on the same split (paired).

Methods (each returns a static-margin prediction per record; "stable" = margin > 0):
  text_only   : gradient-boosted regressor on text features only (no geometry)        [unimodal]
  image_only  : ridge regression on frozen CLIP image embeddings (no masses)           [unimodal]
  classical   : silhouette -> trapezoids -> analytic neutral point, CG from the text    [image + text, no learning]
  hybrid_unet : U-Net classes -> trapezoids -> analytic neutral point, CG from the text [image + text]
  oracle_geom : true geometry -> VLM neutral point, CG from the text (upper bound; equals the label up to rounding)
  shuffled    : text_only trained on shuffled targets (blind control)
Per-item predictions, metrics with bootstrap CIs and P50/P95 latencies are saved.

Run (only after the user's prediction is logged):
  python -m iha.baselines --data data/iha_v1 --unet results/seg_v1/unet.pt --split test --out results/baselines_v1
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from iha.text import parse

STRUCT = ("wing", "htail", "vtail", "fuselage")
COMPS = ("motor", "battery", "avionics", "camera")


def text_features(text: str) -> np.ndarray:
    p = parse(text)
    f = [p["span"]] + [p["struct"].get(k, 0.0) for k in STRUCT]
    for k in COMPS:
        m, x = p["comps"].get(k, (0.0, 0.0))
        f += [m, x, x / p["span"]]
    pm = sum(c[0] for c in p["comps"].values())
    px = sum(c[0] * c[1] for c in p["comps"].values()) / max(pm, 1e-9)
    f += [sum(p["struct"].values()) + pm, pm, px, px / p["span"]]
    return np.array(f, dtype=float)


def load(data: Path, split: str, conflicts: bool = False) -> list:
    out = []
    for line in open(data / "records.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["split"] == split and ((r["conflict"] is not None) == conflicts):
            out.append(r)
    return out


def _cg_from_text_and_geometry(parsed: dict, G: dict) -> float:
    wing, tail, L = G["wing"], G["htail"], G["fus_len"]
    pos = {"wing": wing.x_frac_mac(0.42), "htail": tail.x_frac_mac(0.42), "vtail": tail.x_frac_mac(0.42),
           "fuselage": 0.45 * L}
    st = parsed["struct"]
    m = sum(st.values()) + sum(c[0] for c in parsed["comps"].values())
    return (sum(st[k] * pos[k] for k in st) + sum(c[0] * c[1] for c in parsed["comps"].values())) / m


def boot_ci(v: np.ndarray, rng: np.random.Generator, n: int = 2000) -> list:
    idx = rng.integers(0, len(v), (n, len(v)))
    s = v[idx].mean(axis=1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def run(data: Path, unet_path: Path | None, split: str, out: Path, style: str = "sketch", seed: int = 0) -> dict:
    from PIL import Image
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    from iha.classical import analytic_neutral_point, extract_geometry, scale_geometry
    rng = np.random.default_rng(seed)
    train, test = load(data, "train"), load(data, split)
    y_tr = np.array([r["static_margin"] for r in train])
    y = np.array([r["static_margin"] for r in test])
    preds, lat = {}, {}

    Xtr = np.stack([text_features(r["text"]) for r in train])
    Xte = np.stack([text_features(r["text"]) for r in test])
    t0 = time.perf_counter()
    reg = HistGradientBoostingRegressor(random_state=seed).fit(Xtr, y_tr)
    preds["text_only"] = reg.predict(Xte)
    lat["text_only"] = [(time.perf_counter() - t0) / len(test)] * len(test)
    preds["shuffled"] = HistGradientBoostingRegressor(random_state=seed).fit(Xtr, rng.permutation(y_tr)).predict(Xte)

    # image only: frozen CLIP image embeddings -> ridge
    import open_clip
    import torch
    model, _, prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model.eval()

    def emb(recs):
        out_, t = [], []
        with torch.no_grad():
            for r in recs:
                t1 = time.perf_counter()
                e = model.encode_image(prep(Image.open(data / r["images"][style]).convert("RGB")).unsqueeze(0))
                out_.append((e / e.norm(dim=-1, keepdim=True))[0].numpy())
                t.append(time.perf_counter() - t1)
        return np.stack(out_), t
    Etr, _ = emb(train)
    Ete, t_img = emb(test)
    preds["image_only"] = Ridge(alpha=1.0).fit(Etr, y_tr).predict(Ete)
    lat["image_only"] = t_img

    unet = None
    if unet_path is not None:
        from iha.segment import UNet, geometry_from_classes, predict_classes
        unet = UNet()
        unet.load_state_dict(torch.load(unet_path, map_location="cpu"))
        unet.eval()
    from iha.geometry import UAV
    from iha.physics import neutral_point
    for name in ("classical", "hybrid_unet", "oracle_geom"):
        p_, t_ = [], []
        for r in test:
            t1 = time.perf_counter()
            parsed = parse(r["text"])
            if name == "oracle_geom":
                u = UAV.from_dict(r["geometry"])
                G = {"wing": u.wing, "htail": u.htail, "fus_len": u.fus_len}
                x_np = neutral_point(u)
            else:
                if name == "classical":
                    g = extract_geometry(Image.open(data / r["images"][style]))
                else:
                    if unet is None:
                        p_.append(np.nan)
                        t_.append(np.nan)
                        continue
                    g = geometry_from_classes(predict_classes(unet, data / r["images"][style]))
                if g is None:
                    p_.append(np.nan)
                    t_.append(time.perf_counter() - t1)
                    continue
                G = scale_geometry(g, parsed["span"])
                x_np = analytic_neutral_point(G["wing"], G["htail"])
            x_cg = _cg_from_text_and_geometry(parsed, G)
            p_.append((x_np - x_cg) / G["wing"].mac())
            t_.append(time.perf_counter() - t1)
        preds[name], lat[name] = np.array(p_), t_

    res = {"split": split, "style": style, "n": len(test), "seed": seed, "methods": {}}
    for k, p in preds.items():
        ok = ~np.isnan(p)
        err = np.abs(p[ok] - y[ok]) * 100
        acc = ((p[ok] > 0) == (y[ok] > 0)).astype(float)
        lt = np.array([t for t, o in zip(lat.get(k, [np.nan] * len(p)), ok) if o], dtype=float)
        res["methods"][k] = {
            "coverage": float(ok.mean()), "sm_mae_pct_mac": float(err.mean()), "sm_mae_95ci": boot_ci(err, rng),
            "stable_acc": float(acc.mean()), "stable_acc_95ci": boot_ci(acc, rng),
            "latency_ms_p50": float(np.nanpercentile(lt, 50) * 1000) if len(lt) else None,
            "latency_ms_p95": float(np.nanpercentile(lt, 95) * 1000) if len(lt) else None}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"predictions_{split}_{style}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "geometry_id", "static_margin"] + list(preds))
        for i, r in enumerate(test):
            w.writerow([r["id"], r["geometry_id"], r["static_margin"]] + [float(preds[k][i]) for k in preds])
    (out / f"summary_{split}_{style}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--unet", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--style", default="sketch")
    ap.add_argument("--out", default="results/baselines_v1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(run(Path(a.data), Path(a.unet) if a.unet else None, a.split, Path(a.out), a.style, a.seed), indent=2))


if __name__ == "__main__":
    main()
