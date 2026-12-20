"""Learning curve of the end-to-end model (decision 31): would more training data close the gap?

The end-to-end model (frozen CLIP embedding + text features -> MLP, iha.end2end) is trained on 25, 50, 75 and
100 % of the training geometries (both layouts of a geometry stay together), with three seeds per fraction (the
subset and the model seed change together). Recorded per run: error on its own training records (to see whether it
underfits or overfits), on the held-out training geometries used for early stopping, on the test split and on the
out-of-distribution split. The 100 % run with seed 0 reproduces the harness's end-to-end model.

Run: python -m iha.eval_learning_curve --data data/iha_v1 --out results/learning_curve_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from iha.baselines import load, text_features

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
SEEDS = (0, 1, 2)


def run(data: Path, out: Path, style: str = "sketch") -> dict:
    import torch

    from iha.end2end import EndToEnd, embed
    torch.set_num_threads(4)
    train, test, ood = load(data, "train"), load(data, "test"), load(data, "ood")
    E = {k: embed(data, v, style)[0] for k, v in (("train", train), ("test", test), ("ood", ood))}
    T = {k: np.stack([text_features(r["text"]) for r in v]) for k, v in (("train", train), ("test", test), ("ood", ood))}
    y = {k: np.array([r["static_margin"] for r in v]) for k, v in (("train", train), ("test", test), ("ood", ood))}
    groups = np.array([r["geometry_id"] for r in train])
    geoms = np.array(sorted(set(groups)))
    runs = []
    for frac in FRACTIONS:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            keep = set(rng.choice(geoms, size=int(round(frac * len(geoms))), replace=False).tolist())
            m = np.array([g in keep for g in groups])
            model = EndToEnd(seed=seed).fit(E["train"][m], T["train"][m], y["train"][m], groups[m].tolist())
            row = {"fraction": frac, "seed": seed, "n_train_records": int(m.sum()),
                   "holdout_mae_pct_mac": 100 * float(model.fit_info["holdout_mae"]), "chosen": model.best.cfg}
            p_tr = model.predict(E["train"][m], T["train"][m])
            row["train_mae_pct_mac"] = 100 * float(np.mean(np.abs(p_tr - y["train"][m])))
            for split in ("test", "ood"):
                e = np.abs(model.predict(E[split], T[split]) - y[split]) * 100
                row[f"{split}_mae_pct_mac"], row[f"{split}_medae_pct_mac"] = float(e.mean()), float(np.median(e))
            runs.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "chosen"}),
                  flush=True)
    summary = {}
    for frac in FRACTIONS:
        rs = [r for r in runs if r["fraction"] == frac]
        summary[str(frac)] = {k: {"mean": float(np.mean([r[k] for r in rs])), "sd": float(np.std([r[k] for r in rs]))}
                              for k in ("train_mae_pct_mac", "holdout_mae_pct_mac", "test_mae_pct_mac",
                                        "test_medae_pct_mac", "ood_mae_pct_mac", "ood_medae_pct_mac")}
    res = {"style": style, "fractions": FRACTIONS, "seeds": SEEDS,
           "note": "train_mae is measured on the records the model was fitted on, including its early-stopping "
                   "holdout (10 % of those geometries)", "runs": runs, "summary": summary}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"learning_curve_{style}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--out", default="results/learning_curve_v1")
    a = ap.parse_args()
    run(Path(a.data), Path(a.out))


if __name__ == "__main__":
    main()
