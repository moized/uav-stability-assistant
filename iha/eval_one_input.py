"""Is the comparison with one input fair? Our model reads the drawing more finely than the one-input methods of the report and has the
physics. So here the one-input methods get more than that: a perfect reading. "Only the drawing" gets the exact shape and the exact
neutral point of the aircraft; "only the list" gets every number of the list without error. Three learners each (linear, boosted trees,
a small network), trained on the training aircraft; the best one on the validation aircraft is scored once on the test aircraft.

A second look needs no learner: every test aircraft appears twice, with the same drawing and two loadings. A method that sees only the
drawing must give both the same answer, so the difference of the two true margins cannot be explained by it.

Run: python -m iha.eval_one_input --data data/iha_v1          (about half a minute; results/one_input_v1/summary.json)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path("results/one_input_v1/summary.json")


def drawing(r: dict) -> list[float]:
    """Everything a perfect reader could know from above: the 11 planform numbers, and the neutral point and mean chord as shares of the length."""
    from iha.geometry import UAV
    from iha.planform import physical_vector
    u = UAV.from_dict(r["geometry"])
    v = physical_vector(u)
    s_w, s_h = (v[2] + v[4]) * v[5], (v[7] + v[9]) * v[10]
    return [*v, r["x_np"] / r["fus_len"], r["mac"] / r["fus_len"], r["x_np"] / r["mac"], 1 / s_w, s_h / s_w, float(r["family"] == "t_tail")]


def learners(seed: int) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {"linear": make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 13))),
            "boosted trees": HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=0.04, max_leaf_nodes=15, random_state=seed),
            "small network": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-2, early_stopping=True, max_iter=600, random_state=seed))}


def main():
    ap = argparse.ArgumentParser(description="One input with a perfect reading, against both inputs.")
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    from iha.baselines import load, text_features
    recs = {s: load(a.data, s) for s in ("train", "val", "test", "ood")}
    y = {s: 100 * np.array([r["static_margin"] for r in q]) for s, q in recs.items()}
    med = lambda p, s: float(np.median(np.abs(p - y[s])))
    res = {"what": __doc__.split("\n\n")[0], "constant": {s: med(np.full(len(y[s]), np.median(y["train"])), s) for s in ("test", "ood")}, "one_input": {}}
    for name, f in (("only the drawing, read perfectly", drawing), ("only the list, read perfectly", lambda r: np.nan_to_num(text_features(r["text"])))):
        X = {s: np.array([f(r) for r in q], float) for s, q in recs.items()}
        table = {}
        for seed in range(a.seeds):
            for kind, m in learners(seed).items():
                m.fit(X["train"], y["train"])
                table.setdefault(kind, []).append({s: med(m.predict(X[s]), s) for s in ("val", "test", "ood")})
        mean = {k: {s: float(np.mean([q[s] for q in v])) for s in ("val", "test", "ood")} for k, v in table.items()}
        best = min(mean, key=lambda k: mean[k]["val"])
        res["one_input"][name] = {"chosen_on_validation": best, "median_error": {s: mean[best][s] for s in ("test", "ood")}, "all": mean}
    res["same_drawing_two_loadings"] = {}
    for s in ("test", "ood"):
        by = {}
        for r, m in zip(recs[s], y[s]):
            by.setdefault(r["geometry_id"], []).append(m)
        d = np.array([abs(v[0] - v[1]) for v in by.values() if len(v) == 2])
        res["same_drawing_two_loadings"][s] = {"aircraft": len(d), "median_difference": float(np.median(d)), "p90_difference": float(np.percentile(d, 90)),
                                              "one_stable_one_not": float(np.mean([(v[0] > 0) != (v[1] > 0) for v in by.values() if len(v) == 2]))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "what"}, indent=1))


if __name__ == "__main__":
    main()
