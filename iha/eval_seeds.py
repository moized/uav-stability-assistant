"""Seed spread (K3, decision 31): how much the headline numbers move when the learned parts are retrained.

A seed retrains the U-Net (results/seg_v3, seg_v3_seed1, seg_v3_seed2: another initialisation and data order) and,
inside iha.baselines, the end-to-end model and the boosted-tree baselines. The physics on the true geometry
(oracle_geom) and the classical reader have no seed, so their errors must not move; the script checks this.
The claim test's bootstrap uses seed 0 in every run, so the spread reported here comes from the models only.

Run: python -m iha.eval_seeds --runs results/baselines_v2 results/baselines_v2_seed1 results/baselines_v2_seed2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SPLITS = ("test", "ood")
SEED_FREE = ("classical", "oracle_geom")
METRICS = ("sm_medae_pct_mac", "sm_mae_pct_mac", "stable_acc", "band_acc")


def spread(values) -> dict:
    """Values across seeds with their mean, sample standard deviation and range."""
    v = np.asarray(values, dtype=float)
    return {"values": [float(x) for x in v], "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "min": float(v.min()), "max": float(v.max())}


def load_run(d: Path, style: str = "sketch") -> dict:
    d = Path(d)
    return {"dir": str(d),
            "summary": {s: json.loads((d / f"summary_{s}_{style}.json").read_text()) for s in SPLITS},
            "claim": json.loads((d / "claim_I2.json").read_text())}


def run(dirs, style: str = "sketch") -> dict:
    runs = [load_run(d, style) for d in dirs]
    seeds = [r["summary"]["ood"]["seed"] for r in runs]
    checks = {"distinct_seeds": len(set(seeds)) == len(runs)}
    for s in SPLITS:
        cfg = [r["summary"][s]["config"] for r in runs]
        checks[f"{s}_same_data"] = (len({(c["data"], c["n_train"]) for c in cfg}) == 1
                                    and len({r["summary"][s]["n"] for r in runs}) == 1)
        checks[f"{s}_distinct_unets"] = len({c["unet_sha256"] for c in cfg}) == len(runs)
    drift = 0.0
    for s in SPLITS:
        for m in SEED_FREE:
            for k in ("sm_medae_pct_mac", "sm_mae_pct_mac"):
                v = [r["summary"][s]["methods"][m][k] for r in runs]
                drift = max(drift, max(v) - min(v))
    checks["seed_free_max_drift_pct_mac"] = drift
    checks["seed_free_unchanged"] = drift < 1e-9

    methods = {s: {m: {k: spread([r["summary"][s]["methods"][m][k] for r in runs]) for k in METRICS}
                   for m in runs[0]["summary"][s]["methods"]} for s in SPLITS}
    claim = {}
    for key in runs[0]["claim"]["results"]:
        rs = [r["claim"]["results"][key] for r in runs]
        claim[key] = {"reduction": spread([x["reduction"] for x in rs]), "ci95": [x["ci95"] for x in rs],
                      "median_hybrid": spread([x["median_hybrid"] for x in rs]),
                      "median_end2end": spread([x["median_end2end"] for x in rs])}
    thr = runs[0]["claim"]["threshold"]
    return {"what": "spread of the baselines and of claim I2 across training seeds (U-Net, end-to-end model, "
                    "boosted trees); std is the sample standard deviation over seeds",
            "seeds": seeds, "runs": [r["dir"] for r in runs], "style": style, "checks": checks,
            "claim": {"threshold": thr,
                      "holds_in_every_seed": all(r["claim"]["holds"] for r in runs),
                      "point_above_threshold_in_every_seed":
                          all(v > thr for v in claim["ood:hybrid_unet_vlm"]["reduction"]["values"]),
                      "results": claim},
            "methods": methods}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+",
                    default=["results/baselines_v2", "results/baselines_v2_seed1", "results/baselines_v2_seed2"])
    ap.add_argument("--style", default="sketch")
    ap.add_argument("--out", default="results/seeds_v1/seed_spread.json")
    a = ap.parse_args()
    r = run([Path(d) for d in a.runs], a.style)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1))
    print("checks:", json.dumps(r["checks"]), "\nwrote", out)


if __name__ == "__main__":
    main()
