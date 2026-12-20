"""Why the CLIP readers tried after the experiment freeze failed: three diagnoses on the range split's outer part
(aspect ratio 10-12, 840 records), from the saved predictions only (no training).

  oracle      the landmark reader with groups of its predicted points replaced by the true ones (the nose, the four
              root corners hidden under the fuselage, both, the eight tip corners), then the same conversion and
              physics; which points carry its loss
  components  each planform number's median error and bias for the landmark reader alone, the training-free
              combination of the two readers and the dense reader, against the true geometry and against the
              planform measured from the true masks (the dense reader's own measurement, so it favours that reader)
  np_cg       where each reader's static-margin error comes from: the VLM neutral point's error, the centre of
              gravity's error (the structural masses sit at their perceived positions), their correlation and the
              MAC's relative error

The three diagnoses were first run as working scripts during the experiment (20 December 2026) and moved here
unchanged in substance; their outputs are in results/clip_readers_diagnosis_v1/.

Run: python -m iha.eval_clip_readers --data data/iha_v1 --what components
     python -m iha.eval_clip_readers --data data/iha_v1 --what np_cg --seed 0
     python -m iha.eval_clip_readers --data data/iha_v1 --what oracle --seed 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from iha.eval_range_split import STYLE, _parts

OUT = Path("results/clip_readers_diagnosis_v1")
LANDMARK_RESULT = "results/clip_landmarks_v1/clip_landmarks_blocks8_seed{s}.json"
HYBRID_RESULT = "results/clip_two_readers_v1/clip_two_readers_seed{s}.json"
DENSE_RESULT = "results/clip_dense_v1/clip_dense_blocks8_seed{s}.json"


def _split(data: Path) -> list:
    sp = json.loads(Path("results/range_split_v1/split.json").read_text(encoding="utf-8"))
    return _parts(data, sp, None)[1]


def _planforms(ev: list, seed: int) -> dict:
    """The three readers' saved planform vectors on the outer part, in the order of ev."""
    out = {}
    for name, path, key in (("landmarks", LANDMARK_RESULT, "outer_predictions"), ("hybrid", HYBRID_RESULT, "predictions"),
                            ("round1_dense", DENSE_RESULT, "outer_predictions")):
        res = json.loads(Path(path.format(s=seed)).read_text(encoding="utf-8"))
        by_id = {p["id"]: p["planform"] for p in res[key]}
        out[name] = np.array([by_id[r["id"]] for r in ev], dtype=float)
    return out


def oracle(data: Path, seed: int) -> dict:
    """The landmark reader with groups of predicted points replaced by the true ones (VLM and formula medians)."""
    from iha.clip_hybrid import FIELDS, targets
    from iha.clip_landmarks import (
        LANDMARKS,
        landmarks_px,
        physical_vector,
        vector_from_landmarks,
    )
    from iha.eval_range_split import _score
    from iha.geometry import UAV
    ev = _split(data)
    ds_seed = json.loads((data / "summary.json").read_text(encoding="utf-8"))["seed"]
    Y = targets(data, ev, STYLE)
    P = np.stack([physical_vector(UAV.from_dict(r["geometry"])) for r in ev])
    T = np.stack([landmarks_px(UAV.from_dict(r["geometry"]), r["geometry_id"], ds_seed) for r in ev])
    idx = {n: k for k, n in enumerate(LANDMARKS)}
    roots = ["wing_root_le", "wing_root_te", "htail_root_le", "htail_root_te"]
    groups = {"nose": ["nose"], "hidden_roots_4": roots, "nose_and_hidden_roots": ["nose"] + roots,
              "tips_8": [n for n in LANDMARKS if "tip" in n]}
    names = [f"{p}.{a}" if a else p for p, a in FIELDS]
    a = json.loads(Path(LANDMARK_RESULT.format(s=seed)).read_text(encoding="utf-8"))
    pred = {p["id"]: np.array(p["landmarks_px"]) for p in a["outer_predictions"]}
    L = np.stack([pred[r["id"]] for r in ev])
    zr, sd = a["tail_height_ratio_inner"], np.ones(len(FIELDS))
    res = {"seed": seed, "reported": a["outer"]["sm_medae_pct_mac_vlm"], "oracle": {}}
    for g, pts in groups.items():
        M = L.copy()
        for n in pts:
            M[:, idx[n]] = T[:, idx[n]]
        sc = _score(ev, np.stack([vector_from_landmarks(m) for m in M]), Y, sd, zr)
        res["oracle"][g] = {"vlm": round(sc["sm_medae_pct_mac_vlm"], 3), "formula": round(sc["sm_medae_pct_mac_formula"], 3)}
    b = json.loads(Path(DENSE_RESULT.format(s=seed)).read_text(encoding="utf-8"))
    dp = {p["id"]: np.array(p["planform"], dtype=float) for p in b["outer_predictions"]}
    D = np.stack([dp[r["id"]] for r in ev])
    LV = np.stack([vector_from_landmarks(m) for m in L])
    res["dense_minus_physical_med_abs_x1000"] = {n: round(1000 * float(np.nanmedian(np.abs(D[:, k] - P[:, k]))), 2)
                                                 for k, n in enumerate(names)}
    res["dense_minus_physical_bias_x1000"] = {n: round(1000 * float(np.nanmean(D[:, k] - P[:, k])), 2)
                                              for k, n in enumerate(names)}
    res["landmarks_minus_physical_med_abs_x1000"] = {n: round(1000 * float(np.median(np.abs(LV[:, k] - P[:, k]))), 2)
                                                     for k, n in enumerate(names)}
    res["truemask_minus_physical_med_abs_x1000"] = {n: round(1000 * float(np.nanmedian(np.abs(Y[:, k] - P[:, k]))), 2)
                                                    for k, n in enumerate(names)}
    return res


def components(data: Path) -> dict:
    """Per-component planform error of the three readers, against the true geometry and the mask-measured planform."""
    from iha.clip_dense import FIELD_NAMES
    from iha.clip_hybrid import targets
    from iha.clip_landmarks import physical_vector
    from iha.geometry import UAV
    ev = _split(data)
    refs = {"true_geometry": np.stack([physical_vector(UAV.from_dict(r["geometry"])) for r in ev]),
            "true_mask_measured": targets(data, ev, STYLE)}
    out = {"fields": list(FIELD_NAMES), "unit": "median |error| and median error (bias), x 1e3 of the wingspan",
           "references": {"mask_minus_geometry_median_abs_all_fields":
                          float(np.nanmedian(np.abs(refs["true_mask_measured"] - refs["true_geometry"])) * 1e3)}}
    for ref, T in refs.items():
        out[ref] = {}
        for s in (0, 1, 2):
            rows = {}
            for name, V in _planforms(ev, s).items():
                E = (V - T) * 1e3
                rows[name] = {"abs": dict(zip(FIELD_NAMES, np.round(np.nanmedian(np.abs(E), 0), 2).tolist())),
                              "bias": dict(zip(FIELD_NAMES, np.round(np.nanmedian(E, 0), 2).tolist()))}
            out[ref][f"seed{s}"] = rows
    return out


def np_cg(data: Path, seed: int) -> dict:
    """Neutral-point and centre-of-gravity errors of each reader, in % of the true MAC (predicted minus true)."""
    from iha.clip_hybrid import margins
    ev = _split(data)
    z = json.loads(Path(LANDMARK_RESULT.format(s=seed)).read_text(encoding="utf-8"))["tail_height_ratio_inner"]
    x_np, x_cg, mac, y = (np.array([r[k] for r in ev]) for k in ("x_np", "x_cg", "mac", "static_margin"))
    out = {"seed": seed, "n": len(ev), "unit": "% of the true MAC; signed errors are predicted minus true"}
    for name, V in _planforms(ev, seed).items():
        m = margins(ev, V, z, STYLE)
        e_np = (m["x_np_vlm"] - x_np) / mac * 100
        e_cg = (m["x_cg"] - x_cg) / mac * 100
        e_sm = (m["vlm"] - y) * 100
        out[name] = {"sm_abs_median": float(np.median(np.abs(e_sm))),
                     "np_abs_median": float(np.median(np.abs(e_np))), "np_bias_median": float(np.median(e_np)),
                     "cg_abs_median": float(np.median(np.abs(e_cg))), "cg_bias_median": float(np.median(e_cg)),
                     "np_minus_cg_abs_median": float(np.median(np.abs(e_np - e_cg))),
                     "corr_np_cg": float(np.corrcoef(e_np, e_cg)[0, 1]),
                     "mac_rel_abs_median_pct": float(np.median(np.abs(m["mac"] / mac - 1)) * 100)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--what", choices=["oracle", "components", "np_cg"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "components":
        r, name = components(a.data), "component_errors.json"
    elif a.what == "np_cg":
        r, name = np_cg(a.data, a.seed), f"np_cg_seed{a.seed}.json"
    else:
        r, name = oracle(a.data, a.seed), f"oracle_seed{a.seed}.json"
    (a.out / name).write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1)[:2000])


if __name__ == "__main__":
    main()
