"""Why does the hybrid path win? Perception x mapping decomposition (decision 31, ideas #43 and #45).

Perception (two rows): the TRUE planform of the record, or the planform the U-Net reads from the hand drawing.
Mapping from planform (+ text) to static margin (four columns):
  vlm        : VLM neutral point, centre of gravity from the text (the label physics)
  formula    : analytic wing-tail neutral point (iha.classical), same centre of gravity
  learned_np : an MLP learns the neutral point (in MAC from the MAC leading edge) from dimensionless planform
               numbers; the centre of gravity and the margin still come from the formula (aerodynamic solver
               replaced by a learned surrogate)
  learned_sm : an MLP learns the static margin directly from the planform numbers and the text numbers; no
               centre-of-gravity formula and no division by the MAC (the fusion itself is learned)
Both MLPs use the end-to-end model's training procedure (iha.end2end.EndToEnd without the image), are fitted on
the TRUE planforms of the training split, and see only 2D planform numbers that the U-Net can also read (no tail
height). Three seeds. The CLIP end-to-end model is the reference row. vlm/formula with U-Net perception and vlm
with the true planform are the saved harness predictions (hybrid_unet_vlm, hybrid_unet, oracle_geom).

Run: python -m iha.eval_mapping --data data/iha_v1 --unet results/seg_v3/unet.pt --pred results/baselines_v3 \
        --out results/mapping_v2
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from iha.baselines import load, text_features
from iha.text import parse

SEEDS = (0, 1, 2)


def planform(wing, tail, fus_len: float) -> np.ndarray:
    """Dimensionless 2D planform numbers (scale-free; a neutral point in MAC depends only on these)."""
    mac, S, b = wing.mac(), wing.area(), 2 * wing.semi_span
    St, bt = tail.area(), 2 * tail.semi_span
    return np.array([b * b / S, wing.taper, (wing.x_le_tip - wing.x_le_root) / wing.semi_span,
                     bt * bt / St, tail.taper, (tail.x_le_tip - tail.x_le_root) / tail.semi_span,
                     St / S, (tail.x_frac_mac(0.25) - wing.x_frac_mac(0.25)) / mac, bt / b, fus_len / mac])


def absolute(wing, fus_len: float) -> np.ndarray:
    return np.array([wing.x_le_mac(), wing.mac(), 2 * wing.semi_span, fus_len])


def _true(r):
    from iha.geometry import UAV
    u = UAV.from_dict(r["geometry"])
    return u.wing, u.htail, u.fus_len


def run(data: Path, unet_path: Path, pred: Path, out: Path, style: str = "sketch") -> dict:
    import torch

    from iha.classical import analytic_neutral_point, scale_geometry
    from iha.end2end import EndToEnd
    from iha.segment import geometry_from_classes, load_unet, predict_classes
    torch.set_num_threads(4)
    train = load(data, "train")
    tw = [_true(r) for r in train]
    F_np = np.stack([planform(*g) for g in tw])
    T_tr = np.stack([text_features(r["text"]) for r in train])
    F_sm = np.concatenate([F_np, np.stack([absolute(g[0], g[2]) for g in tw]), T_tr], axis=1)
    h_tr = np.array([(r["x_np"] - g[0].x_le_mac()) / g[0].mac() for r, g in zip(train, tw)])
    y_tr = np.array([r["static_margin"] for r in train])
    groups = [r["geometry_id"] for r in train]
    dummy = np.zeros((len(train), 1), dtype=np.float32)
    models = {s: {"np": EndToEnd(seed=s, use_image=False).fit(dummy, F_np, h_tr, groups),
                  "sm": EndToEnd(seed=s, use_image=False).fit(dummy, F_sm, y_tr, groups)} for s in SEEDS}
    unet = load_unet(unet_path)
    res = {"style": style, "seeds": SEEDS, "unet": str(unet_path), "splits": {}}
    for split in ("test", "ood"):
        recs = load(data, split)
        rows = {r["id"]: r for r in csv.DictReader(open(pred / f"predictions_{split}_{style}.csv", encoding="utf-8"))}
        y = np.array([r["static_margin"] for r in recs])
        cols = lambda name: np.array([float(rows[r["id"]][name]) for r in recs])
        T = np.stack([text_features(r["text"]) for r in recs])
        seen, perc = {}, []
        for r in recs:
            p = r["images"][style]
            if p not in seen:
                g = geometry_from_classes(predict_classes(unet, data / p))
                seen[p] = scale_geometry(g, parse(r["text"])["span"]) if g is not None else None
            G = seen[p]
            perc.append(None if G is None else (G["wing"], G["htail"], G["fus_len"]))
        true = [_true(r) for r in recs]
        out_s = {}
        for pname, geo, x_cg, mac in (("true", true, cols("oracle_geom:x_cg"), cols("oracle_geom:mac")),
                                      ("unet", perc, cols("hybrid_unet_vlm:x_cg"), cols("hybrid_unet_vlm:mac"))):
            ok = np.array([g is not None for g in geo])
            Fn = np.stack([planform(*g) if g is not None else np.zeros(10) for g in geo])
            Fs = np.concatenate([Fn, np.stack([absolute(g[0], g[2]) if g is not None else np.zeros(4) for g in geo]),
                                 T], axis=1)
            x_le = np.array([g[0].x_le_mac() if g is not None else np.nan for g in geo])
            mac_g = np.array([g[0].mac() if g is not None else np.nan for g in geo])
            preds = {"vlm": cols("oracle_geom" if pname == "true" else "hybrid_unet_vlm")}
            if pname == "true":
                x_np_f = np.array([analytic_neutral_point(g[0], g[1]) for g in geo])
                preds["formula"] = (x_np_f - x_cg) / mac
            else:
                preds["formula"] = cols("hybrid_unet")
            for s in SEEDS:
                h = models[s]["np"].predict(np.zeros((len(recs), 1), dtype=np.float32), Fn)
                preds[f"learned_np_s{s}"] = np.where(ok, (x_le + h * mac_g - x_cg) / mac, np.nan)
                preds[f"learned_sm_s{s}"] = np.where(ok, models[s]["sm"].predict(
                    np.zeros((len(recs), 1), dtype=np.float32), Fs), np.nan)
            stats = {}
            for k, p in preds.items():
                m = ~np.isnan(p)
                e = np.abs(p[m] - y[m]) * 100
                stats[k] = {"coverage": float(m.mean()), "sm_medae_pct_mac": float(np.median(e)),
                            "stable_acc": float(np.mean((p[m] > 0) == (y[m] > 0)))}
            for base in ("learned_np", "learned_sm"):
                v = [stats[f"{base}_s{s}"]["sm_medae_pct_mac"] for s in SEEDS]
                a = [stats[f"{base}_s{s}"]["stable_acc"] for s in SEEDS]
                stats[base] = {"sm_medae_pct_mac": float(np.mean(v)), "sm_medae_sd": float(np.std(v)),
                               "stable_acc": float(np.mean(a))}
            out_s[pname] = stats
        e2e = cols("end2end")
        out_s["end2end_clip"] = {"sm_medae_pct_mac": float(np.median(np.abs(e2e - y) * 100)),
                                 "stable_acc": float(np.mean((e2e > 0) == (y > 0)))}
        res["splits"][split] = out_s
    res["fits"] = {s: {k: {"holdout_mae": float(v.fit_info["holdout_mae"]), "chosen": v.best.cfg}
                       for k, v in models[s].items()} for s in SEEDS}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"mapping_{style}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def formula_bias(data: Path, out: Path) -> dict:
    """Signed neutral-point error of the analytic formula on the TRUE planform, % MAC (positive: aft of the VLM
    label). Explains the formula's out-of-distribution score with the U-Net planform (error cancellation)."""
    from iha.classical import analytic_neutral_point
    res = {"what": "analytic wing-tail formula on the true planform minus the VLM label's neutral point, % MAC"}
    for split in ("test", "ood"):
        b = []
        for r in load(data, split):
            w, t, _ = _true(r)
            b.append(100 * (analytic_neutral_point(w, t) - r["x_np"]) / r["mac"])
        b = np.array(b)
        res[split] = {"n": len(b), "median": float(np.median(b)), "median_abs": float(np.median(np.abs(b))),
                      "p90_abs": float(np.percentile(np.abs(b), 90))}
    out.mkdir(parents=True, exist_ok=True)
    (out / "formula_np_bias.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--unet", default="results/seg_v3/unet.pt")
    ap.add_argument("--pred", default="results/baselines_v3")
    ap.add_argument("--out", default="results/mapping_v2")
    ap.add_argument("--formula-bias", action="store_true",
                    help="only the formula's neutral-point bias on the true planform (no networks, seconds)")
    a = ap.parse_args()
    if a.formula_bias:
        print(json.dumps(formula_bias(Path(a.data), Path(a.out)), indent=1))
        return
    r = run(Path(a.data), Path(a.unet), Path(a.pred), Path(a.out))
    for split, s in r["splits"].items():
        print("==", split)
        for p in ("true", "unet"):
            print(" ", p, {k: round(v["sm_medae_pct_mac"], 2) for k, v in s[p].items() if "_s" not in k})
        print("  end2end_clip", round(s["end2end_clip"]["sm_medae_pct_mac"], 2))


if __name__ == "__main__":
    main()
