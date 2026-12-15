"""Baselines for the stability assistant, all run under the same harness on the same split (paired).

Methods (each returns a static-margin prediction per record; "stable" = margin > 0):
  text_only        : gradient-boosted regressor on text features only (no geometry)        [unimodal]
  image_only       : ridge regression on frozen CLIP image embeddings (no masses)           [unimodal]
  end2end          : MLP on [frozen CLIP embedding | text features] -> static margin       [image + text, no physics]
  end2end_no_text  : the same MLP without the text features (ablation)
  end2end_no_image : the same MLP without the image embedding (ablation)
  classical        : silhouette -> trapezoids -> analytic neutral point, CG from the text  [image + text, no learning]
  hybrid_unet      : U-Net classes -> trapezoids -> analytic neutral point, CG from the text
  hybrid_unet_vlm  : U-Net classes -> trapezoids -> VLM neutral point (tail height assumed), CG from the text
  oracle_geom      : true geometry -> VLM neutral point, CG from the text (upper bound; equals the label up to
                     the rounding of the text)
  shuffled         : text_only trained on shuffled targets (blind control)
Per-item predictions, metrics with bootstrap CIs (static-margin error, stability and band accuracy; whole
geometries are resampled, a project decision), P50/P95
latencies, training times and the configuration are saved.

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

from iha.stats import boot_ci
from iha.text import parse

BOOTSTRAP_NOTE = "cluster bootstrap over geometry_id (records of one geometry share the drawing), 2000 resamples"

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


def _cg(parsed: dict, pos: dict) -> float:
    """Centre of gravity from the text masses; structural positions from `pos` unless the text gives them."""
    pos = {**pos, **parsed.get("struct_x", {})}
    st = parsed["struct"]
    m = sum(st.values()) + sum(c[0] for c in parsed["comps"].values())
    return (sum(st[k] * pos[k] for k in st) + sum(c[0] * c[1] for c in parsed["comps"].values())) / m


def perceived_positions(G: dict) -> dict:
    """Structural centre-of-mass positions from a perceived planform (as in the labels: 42 % MAC, 45 % length).
    The fin is not fitted from the top view; it is placed with the horizontal tail (a small mass; approximation)."""
    wing, tail = G["wing"], G["htail"]
    return {"wing": wing.x_frac_mac(0.42), "htail": tail.x_frac_mac(0.42), "vtail": tail.x_frac_mac(0.42),
            "fuselage": 0.45 * G["fus_len"]}


def _cg_from_text_and_geometry(parsed: dict, G: dict) -> float:
    return _cg(parsed, perceived_positions(G))


def tail_height_ratio(train: list) -> float:
    """Median tail height / tail arm of the training geometries. The height is not visible from above, so the
    hybrid VLM path assumes this value (a stated limitation)."""
    return float(np.median([r["geometry"]["htail"]["z"] / r["geometry"]["params"]["l_t"] for r in train]))


def uav_from_perceived(G: dict, z_ratio: float):
    """A UAV for the VLM from a perceived planform: wing and horizontal tail only (the fin does not move the
    longitudinal neutral point); tail height assumed as z_ratio x tail arm."""
    from dataclasses import replace

    from iha.geometry import UAV, Trapezoid
    wing, tail = G["wing"], G["htail"]
    l_t = max(tail.x_frac_mac(0.25) - wing.x_frac_mac(0.25), 1e-3)
    fin = Trapezoid(tail.x_le_root, tail.chord_root, tail.x_le_root, tail.chord_root, 0.1 * l_t)
    return UAV("perceived", 2 * wing.semi_span, G["fus_len"], 0.0, wing, replace(tail, z=z_ratio * l_t), fin, {})


def method_cis(p: np.ndarray, y: np.ndarray, groups: np.ndarray, rng: np.random.Generator, n: int = 2000) -> dict:
    """95 % intervals of the three metrics, resampling whole geometries (cluster bootstrap, a project decision)."""
    ok = ~np.isnan(p)
    err = np.abs(p[ok] - y[ok]) * 100
    acc = ((p[ok] > 0) == (y[ok] > 0)).astype(float)
    in_band = lambda v: (v >= 0.05) & (v <= 0.25)
    band = (in_band(p[ok]) == in_band(y[ok])).astype(float)
    g = np.asarray(groups)[ok]
    return {"sm_mae_95ci": boot_ci(err, rng, n, g), "stable_acc_95ci": boot_ci(acc, rng, n, g),
            "band_acc_95ci": boot_ci(band, rng, n, g)}


def recompute_cis(summary_path: Path, csv_path: Path) -> dict:
    """Recompute the intervals of a saved summary from its per-item CSV (same order and seed as run())."""
    res = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    y = np.array([float(r["static_margin"]) for r in rows])
    groups = np.array([r["geometry_id"] for r in rows])
    rng = np.random.default_rng(res["seed"])
    for k, m in res["methods"].items():
        m.update(method_cis(np.array([float(r[k]) for r in rows]), y, groups, rng))
    res["config"]["bootstrap"] = BOOTSTRAP_NOTE
    Path(summary_path).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _sha256(path: Path | None) -> str | None:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def run(data: Path, unet_path: Path | None, split: str, out: Path, style: str = "sketch", seed: int = 0) -> dict:
    import sklearn
    import torch
    from PIL import Image
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    from iha.classical import analytic_neutral_point, extract_geometry, scale_geometry
    from iha.end2end import CLIP_NAME, CLIP_WEIGHTS, QUICK_GELU, EndToEnd, embed
    from iha.geometry import UAV, structural_cg_positions
    from iha.physics import VLM_RES, neutral_point
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    train, test = load(data, "train"), load(data, split)
    y_tr = np.array([r["static_margin"] for r in train])
    y = np.array([r["static_margin"] for r in test])
    groups_tr = [r["geometry_id"] for r in train]
    preds, lat, info = {}, {}, {}

    def fit(name, make):
        t0 = time.perf_counter()
        model = make()
        info[name] = {"train_seconds": time.perf_counter() - t0}
        return model

    # Text side: the template parser is exact, so the text model sees the true numbers.
    Xtr = np.stack([text_features(r["text"]) for r in train])
    t0 = time.perf_counter()
    Xte = np.stack([text_features(r["text"]) for r in test])
    t_text = (time.perf_counter() - t0) / len(test)
    for name, target in (("text_only", y_tr), ("shuffled", rng.permutation(y_tr))):
        reg = fit(name, lambda: HistGradientBoostingRegressor(random_state=seed).fit(Xtr, target))
        t0 = time.perf_counter()
        preds[name] = reg.predict(Xte)
        lat[name] = [t_text + (time.perf_counter() - t0) / len(test)] * len(test)

    # Image side: frozen CLIP embeddings, cached per image file.
    Etr, _ = embed(data, train, style)
    Ete, t_img = embed(data, test, style)
    rid = fit("image_only", lambda: Ridge(alpha=1.0).fit(Etr, y_tr))
    preds["image_only"] = rid.predict(Ete)
    lat["image_only"] = list(t_img)

    # End-to-end (image + text -> static margin, no physics) and the same model with one input removed.
    for name, ui, ut in (("end2end", True, True), ("end2end_no_text", True, False), ("end2end_no_image", False, True)):
        m = fit(name, lambda: EndToEnd(seed=seed, use_image=ui, use_text=ut).fit(Etr, Xtr, y_tr, groups_tr))
        t0 = time.perf_counter()
        preds[name] = m.predict(Ete, Xte)
        per = (time.perf_counter() - t0) / len(test)
        lat[name] = [(ti if ui else 0.0) + (t_text if ut else 0.0) + per for ti in t_img]
        info[name].update({"fit": m.fit_info, "config": m.config()})

    # Geometry paths. Perception runs once per image (the layouts of a geometry share it).
    unet = None
    if unet_path is not None:
        from iha.segment import geometry_from_classes, load_unet, predict_classes
        unet = load_unet(unet_path)
    z_ratio = tail_height_ratio(train)
    seen = {}
    for r in test:
        p = r["images"][style]
        if p in seen:
            continue
        t0 = time.perf_counter()
        g_c = extract_geometry(Image.open(data / p))
        seen[p] = {"classical": (g_c, time.perf_counter() - t0), "unet": (None, np.nan)}
        if unet is not None:
            t0 = time.perf_counter()
            g_u = geometry_from_classes(predict_classes(unet, data / p))
            seen[p]["unet"] = (g_u, time.perf_counter() - t0)
    names = ("classical", "hybrid_unet", "hybrid_unet_vlm", "oracle_geom")
    P, L = {n: [] for n in names}, {n: [] for n in names}
    parts = {n: [] for n in names}        # (x_np, x_cg, mac) per record, for the stage-wise error decomposition
    vlm = {}
    for r in test:
        t0 = time.perf_counter()
        parsed = parse(r["text"])
        t_parse = time.perf_counter() - t0
        u = UAV.from_dict(r["geometry"])
        if r["geometry_id"] not in vlm:
            t0 = time.perf_counter()
            vlm[r["geometry_id"]] = (neutral_point(u), time.perf_counter() - t0)
        x_np, t_np = vlm[r["geometry_id"]]
        x_cg = _cg(parsed, structural_cg_positions(u))
        P["oracle_geom"].append((x_np - x_cg) / u.wing.mac())
        L["oracle_geom"].append(t_parse + t_np)
        parts["oracle_geom"].append((x_np, x_cg, u.wing.mac()))
        for name, src, solver in (("classical", "classical", "analytic"), ("hybrid_unet", "unet", "analytic"),
                                  ("hybrid_unet_vlm", "unet", "vlm")):
            g, t_g = seen[r["images"][style]][src]
            if g is None:
                P[name].append(np.nan)
                L[name].append(np.nan if src == "unet" and unet is None else t_parse + t_g)
                parts[name].append((np.nan, np.nan, np.nan))
                continue
            G = scale_geometry(g, parsed["span"])
            if solver == "analytic":
                t0 = time.perf_counter()
                x_np = analytic_neutral_point(G["wing"], G["htail"])
                t_s = time.perf_counter() - t0
            else:
                key = (r["images"][style], parsed["span"])
                if key not in vlm:
                    t0 = time.perf_counter()
                    vlm[key] = (neutral_point(uav_from_perceived(G, z_ratio)), time.perf_counter() - t0)
                x_np, t_s = vlm[key]
            x_cg = _cg(parsed, perceived_positions(G))
            P[name].append((x_np - x_cg) / G["wing"].mac())
            L[name].append(t_parse + t_g + t_s)
            parts[name].append((x_np, x_cg, G["wing"].mac()))
    for n in names:
        preds[n], lat[n] = np.array(P[n], dtype=float), L[n]

    res = {"split": split, "style": style, "n": len(test), "seed": seed,
           "config": {"data": str(data), "n_train": len(train), "unet": str(unet_path) if unet_path else None,
                      "unet_sha256": _sha256(unet_path), "clip": f"{CLIP_NAME}/{CLIP_WEIGHTS}", "clip_quick_gelu": QUICK_GELU,
                      "tail_height_ratio_assumed": z_ratio, "vlm_resolution": VLM_RES, "stable": "static margin > 0",
                      "band": [0.05, 0.25], "versions": {"torch": torch.__version__, "sklearn": sklearn.__version__,
                                                         "numpy": np.__version__}},
           "methods": {}}
    in_band = lambda v: (v >= 0.05) & (v <= 0.25)
    groups = np.array([r["geometry_id"] for r in test])
    ci_rng = np.random.default_rng(seed)
    res["config"]["bootstrap"] = BOOTSTRAP_NOTE
    for k, p in preds.items():
        ok = ~np.isnan(p)
        err = np.abs(p[ok] - y[ok]) * 100
        acc = ((p[ok] > 0) == (y[ok] > 0)).astype(float)
        band = (in_band(p[ok]) == in_band(y[ok])).astype(float)
        lt = np.array([t for t, o in zip(lat.get(k, [np.nan] * len(p)), ok) if o], dtype=float)
        res["methods"][k] = {
            "coverage": float(ok.mean()), "sm_mae_pct_mac": float(err.mean()),
            "sm_medae_pct_mac": float(np.median(err)),
            "stable_acc": float(acc.mean()), "band_acc": float(band.mean()),
            **method_cis(p, y, groups, ci_rng),
            "latency_ms_p50": float(np.nanpercentile(lt, 50) * 1000) if len(lt) else None,
            "latency_ms_p95": float(np.nanpercentile(lt, 95) * 1000) if len(lt) else None,
            **info.get(k, {})}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"predictions_{split}_{style}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        extra = [f"{n}:{q}" for n in names for q in ("x_np", "x_cg", "mac")]
        w.writerow(["id", "geometry_id", "family", "static_margin", "x_np", "x_cg", "mac"] + list(preds) + extra)
        for i, r in enumerate(test):
            w.writerow([r["id"], r["geometry_id"], r["family"], r["static_margin"], r["x_np"], r["x_cg"], r["mac"]]
                       + [float(preds[k][i]) for k in preds] + [float(v) for n in names for v in parts[n][i]])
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
    ap.add_argument("--recompute-cis", action="store_true",
                    help="only recompute the intervals of a saved summary from its CSV (in --out, for --split/--style)")
    a = ap.parse_args()
    if a.recompute_cis:
        out = Path(a.out)
        r = recompute_cis(out / f"summary_{a.split}_{a.style}.json", out / f"predictions_{a.split}_{a.style}.csv")
        print(json.dumps({k: {q: v[q] for q in ("sm_mae_95ci", "stable_acc_95ci")} for k, v in r["methods"].items()}))
        return
    print(json.dumps(run(Path(a.data), Path(a.unet) if a.unet else None, a.split, Path(a.out), a.style, a.seed), indent=2))


if __name__ == "__main__":
    main()
