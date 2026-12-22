"""Leakage check: is anything of the evaluation data in the training data?

Data-level checks on the generated dataset, all splits against each other:
  1. Splits are by geometry: no geometry has records in two splits.
  2. No drawing is shared: no image file and no identical image content (decoded pixels) in two splits, per style.
  3. No text is shared: no identical text in two splits.
  4. No near-duplicate aircraft: the distance from each val/test/OOD geometry to its nearest training geometry
     (standardised, dimensionless planform numbers) against the same distance between training geometries.
  5. The out-of-distribution split is outside the training ranges: aspect ratio and leading-edge sweep of every
     OOD geometry against the largest values in training.
The fitted quantities and the data each is fitted on (code-level audit) are listed in FITTED.

Run: python -m iha.eval_leakage --data data/iha_v1 --out results/leakage_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test", "ood")
# What is fitted, on which data, and where (read from the code).
FITTED = [
    ("CLIP's image tower, first training stage (also the image-only CLIP of the comparison)", "train drawings; the epoch chosen on 10 % of "
     "the training geometries held out", "iha/clip_dense.py"),
    ("Two-tower model: both towers, the matching, the two small heads", "train geometries only: their drawings (85 % drawn anew) and newly "
     "written lists; the epoch, the number of looks and the threshold of the wingspan warning on the held-out 10 %", "iha/multimodal.py"),
    ("Two-tower model: its design", "the range exam: trained on training aircraft of aspect ratio up to 10, scored on training aircraft of "
     "10 to 12; test and ood not read", "iha/exam.py, iha/multimodal.py"),
    ("Sub-pixel measurement", "constants from exact masks of training drawings. It was written after the image-only CLIP's test errors had "
     "shown chords read too wide on unseen shapes, a reason for the confirmation on new aircraft", "iha/soft_measure.py, iha/eval_fresh.py"),
    ("Tail height when the list names the type of the tail", "medians over the training aircraft of each type; the rule was added after the "
     "final test", "iha/assistant.py"),
    ("Style of the technical drawings (12 % of the redrawn ones)", "designed after looking at six real drawings; three other real drawings held "
     "out from the design", "iha/render.py, iha/real_examples.py"),
    ("U-Net weights", "train drawings; a fixed 10 epochs, the last one kept; val drawings monitored", "iha/segment.py"),
    ("U-Net design and mask clean-up", "chosen on val drawings: 128 to 256 px, 6 to 10 epochs, masks upsampled and deskewed", "iha/segment.py"),
    ("Text-only, image-only and end-to-end models; their hyperparameters",
     "train records; choices on 10 % of the training geometries held out", "iha/baselines.py, iha/end2end.py"),
    ("CLIP end to end, fine-tuned", "train records; early stopping on 10 % of the training geometries held out; the text numbers standardised on "
     "all train records (the held-out 10 % included); the epoch cap raised from 12 to 30 because the best held-out epoch was the last "
     "one, after the 12-epoch run had computed its test and OOD errors (seed 0: 4.59 and 10.53)", "iha/clip_finetune.py"),
    ("Learned neutral-point and margin surrogates", "train records (true planforms)", "iha/eval_mapping.py"),
    ("Reading-quality gate thresholds", "clean val drawings (99.5th percentile, a fixed floor of 0.005 for the "
     "fragment score; the noise score's form refined on them); the two-tower model's noise threshold on noisy val drawings",
     "iha/gate.py, iha/eval_multimodal.py"),
    ("Reading-quality gate design (which scores)", "made after the six corruptions of the robustness check on test "
     "drawings were seen (Gaussian noise broke the U-Net)", "iha/gate.py"),
    ("Assumed tail height (0.157 x tail arm)", "median over the train records", "iha/baselines.py"),
    ("Wing-loading range of the conflict check", "train aircraft (0.5-99.5 %)", "iha/eval_conflict.py"),
    ("Free-text reader rules", "written after its 20 test texts were frozen; not changed for them",
     "iha/freetext.py, tests/freetext_cases.json"),
    ("Claim 1's threshold (30 %) and claim 2's criterion", "fixed before any of their results", "report Section 2"),
]


def _vector(g: dict) -> list[float]:
    """13 dimensionless planform numbers of a geometry (lengths divided by the span), plus the span. The wing's
    semi-span (half the span) and height (zero) are the same for every geometry and are left out."""
    s = g["span"]
    v = [s, g["fus_len"] / s, g["fus_width"] / s]
    v += [g["wing"][k] / s for k in ("x_le_root", "chord_root", "x_le_tip", "chord_tip")]
    v += [g["htail"][k] / s for k in ("x_le_root", "chord_root", "x_le_tip", "chord_tip", "semi_span", "z")]
    return v


def _pixels_hash(path: Path) -> str:
    from PIL import Image
    a = np.asarray(Image.open(path).convert("L"))
    return hashlib.sha256(a.tobytes()).hexdigest()


def check(data: Path, styles=("sketch", "drawing", "technical")) -> dict:
    recs = [json.loads(line) for line in (data / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    by = {s: [r for r in recs if r["split"] == s] for s in SPLITS}
    out = {"n_records": {s: len(v) for s, v in by.items()}, "checks": {}}
    geo = {s: {r["geometry_id"] for r in v} for s, v in by.items()}
    out["checks"]["geometries_shared"] = {f"{a}-{b}": len(geo[a] & geo[b]) for a, b in combinations(SPLITS, 2)}
    shared_img, shared_px = {}, {}
    for st in styles:
        files = {s: {r["images"][st] for r in v if st in r.get("images", {})} for s, v in by.items()}
        if not any(files.values()):
            continue
        hashes = {s: {_pixels_hash(data / p) for p in f} for s, f in files.items()}
        for a, b in combinations(SPLITS, 2):
            shared_img[f"{st}:{a}-{b}"] = len(files[a] & files[b])
            shared_px[f"{st}:{a}-{b}"] = len(hashes[a] & hashes[b])
    out["checks"]["image_files_shared"] = shared_img
    out["checks"]["identical_image_content_shared"] = shared_px
    texts = {s: {r["text"] for r in v} for s, v in by.items()}
    out["checks"]["texts_shared"] = {f"{a}-{b}": len(texts[a] & texts[b]) for a, b in combinations(SPLITS, 2)}
    # near duplicates: nearest training geometry, in units of the training standard deviation
    one = {s: {} for s in SPLITS}
    for s, v in by.items():
        for r in v:
            one[s].setdefault(r["geometry_id"], _vector(r["geometry"]))
    Xtr = np.array(list(one["train"].values()))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    Z = (Xtr - mu) / sd
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    nn_tr = D.min(1)
    near = {"train-train (leave one out)": {"min": float(nn_tr.min()), "p1": float(np.percentile(nn_tr, 1)),
                                            "median": float(np.median(nn_tr))}}
    for s in ("val", "test", "ood"):
        if not one[s]:
            continue
        Zs = (np.array(list(one[s].values())) - mu) / sd
        d = np.sqrt(((Zs[:, None, :] - Z[None, :, :]) ** 2).sum(-1)).min(1)
        near[f"{s}-train"] = {"min": float(d.min()), "p1": float(np.percentile(d, 1)), "median": float(np.median(d)),
                              "share_closer_than_train_p1": float((d < np.percentile(nn_tr, 1)).mean())}
    out["checks"]["nearest_training_geometry"] = near
    # the three numbers the out-of-distribution split shifts, per geometry, as the generator sampled them (stored in
    # params; recomputing the tail volume from the planform differs by up to 0.9 %, enough to blur the boundary)
    geos = {s: {} for s in SPLITS}
    for s, v in by.items():
        for r in v:
            geos[s].setdefault(r["geometry_id"], r["geometry"])
    shp = {s: np.array([[g["params"][k] for k in ("aspect_ratio", "sweep_deg", "vh")] for g in v.values()])
           for s, v in geos.items() if v}
    names = ("aspect_ratio", "le_sweep_deg", "tail_volume")
    tr_max = shp["train"].max(0)
    ranges = {f"train_max_{n}": float(tr_max[k]) for k, n in enumerate(names)}
    if "ood" in shp:
        inside = shp["ood"] <= tr_max
        ranges.update({f"ood_min_{n}": float(shp["ood"][:, k].min()) for k, n in enumerate(names)})
        ranges["ood_geometries"] = int(len(shp["ood"]))
        ranges["ood_within_both_training_maxima"] = int(inside[:, :2].all(1).sum())   # aspect ratio and sweep
        ranges["ood_not_beyond_on_each_axis"] = {n: int(inside[:, k].sum()) for k, n in enumerate(names)}
        ranges["ood_not_beyond_on_some_axis"] = int(inside.any(1).sum())
    out["checks"]["ood_outside_training_ranges"] = ranges
    c = out["checks"]
    out["no_shared_data"] = (not any(c["geometries_shared"].values()) and not any(c["image_files_shared"].values())
                             and not any(c["identical_image_content_shared"].values())
                             and not any(c["texts_shared"].values()))
    out["fitted_on"] = [{"what": a, "data": b, "code": f} for a, b, f in FITTED]
    return out


def main():
    ap = argparse.ArgumentParser(description="Check that no evaluation data is in the training data.")
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--out", default="results/leakage_v1")
    a = ap.parse_args()
    r = check(Path(a.data))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "leakage.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items() if k != "fitted_on"}, indent=1))


if __name__ == "__main__":
    main()
