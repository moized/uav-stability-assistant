"""A confirmation on aircraft nobody had looked at (decision 58): the finished models on newly generated ones, once.

The test and out-of-distribution splits of data/iha_v1 had been scored for earlier readers, and one finding there helped to
shape the two-tower model. A second dataset, from the same generator and the same ranges with a seed used for nothing else
(3), gives new aircraft. Only its test and out-of-distribution splits and their contradictory lists are read. Everything that
comes from training (weights, thresholds, the assumed tail height, what a missing input falls back on) comes from
data/iha_v1, as saved. Nothing is chosen here; the rule was written before the aircraft existed.

Three readers, three training seeds each, on the same records: the two-tower model (also with the type of the tail named in
the list), the dense CLIP reader and the U-Net; rules read the lists for the last two. Out: summary.json and one CSV of
per-record static margins (%) per split.

  python -m iha.dataset --out data/iha_fresh --n 2000 --n-ood 300 --layouts 2 --seed 3
  python -m iha.eval_fresh --data data/iha_v1 --fresh data/iha_fresh --out results/fresh_v1
  python -m iha.eval_fresh --data data/iha_v1 --self-check      # the two older readers on the old splits, against their saved results
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np

STYLE = "sketch"
OUT = Path("results/fresh_v1")
MODEL = "weights/multimodal_final_seed{s}.pt"
DENSE = "weights/clip_dense_blocks8_final_seed{s}.pt"
UNET = {0: "results/seg_v3/unet.pt", 1: "results/seg_v3_seed1/unet.pt", 2: "results/seg_v3_seed2/unet.pt"}


def disjoint(data: Path, fresh: Path) -> dict:
    """No new aircraft may equal one of the first dataset, in any split, and every new unseen shape must lie beyond the
    training maxima of aspect ratio, sweep and tail volume (the numbers the generator drew)."""
    from iha.baselines import load
    numbers = lambda root, sp: [[r["geometry"]["params"][k] for k in ("aspect_ratio", "sweep_deg", "vh")] for r in load(root, sp)]
    key = lambda r: json.dumps(r["geometry"], sort_keys=True)
    old = {key(r) for sp in ("train", "val", "test", "ood") for r in load(data, sp)}
    new = {sp: {key(r) for r in load(fresh, sp)} for sp in ("test", "ood")}
    if any(old & v for v in new.values()):
        raise ValueError("a new aircraft is already in the first dataset")
    top, low = np.max(numbers(data, "train"), 0), np.min(numbers(fresh, "ood"), 0)
    if not (low >= top).all():
        raise ValueError(f"unseen shapes {low} are not beyond the training maxima {top}")
    return {"new_aircraft": {sp: len(v) for sp, v in new.items()}, "shared_with_the_first_dataset": 0,
            "training_maxima": dict(zip(("aspect_ratio", "sweep", "tail_volume"), top.round(4).tolist())),
            "unseen_minima": dict(zip(("aspect_ratio", "sweep", "tail_volume"), low.round(4).tolist()))}


def _margins(job) -> np.ndarray:
    from iha.clip_hybrid import margins
    return margins(*job)["vlm"]


def reader_margins(recs: list, reads: dict, z_ratio: float, workers: int = 4) -> np.ndarray:
    """Static margin (%) of every record from its drawing's planform, the path of the two older readers (iha.clip_hybrid.
    margins): rules read the list, the vortex-lattice method gives the neutral point. nan when the planform is unreadable."""
    ok = [i for i, r in enumerate(recs) if reads[r["images"][STYLE]] is not None]
    out = np.full(len(recs), np.nan)
    if not ok:
        return out
    # the records of one drawing stay together, so that its neutral point is computed once
    names = sorted({recs[i]["images"][STYLE] for i in ok})
    part = {n: k % workers for k, n in enumerate(names)}
    groups = [[i for i in ok if part[recs[i]["images"][STYLE]] == w] for w in range(workers)]
    jobs = [([recs[i] for i in g], np.stack([reads[recs[i]["images"][STYLE]] for i in g]), z_ratio, STYLE) for g in groups if g]
    before = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({k: "1" for k in before})
    try:
        with get_context("spawn").Pool(len(jobs)) as pool:
            for g, v in zip([g for g in groups if g], pool.map(_margins, jobs)):
                out[g] = 100 * v
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.update({k: v})
    return out


def dense_reads(root: Path, names: list, seed: int) -> dict:
    from iha.clip_dense import DenseReader, _image, _predict
    r = DenseReader(Path(DENSE.format(s=seed)))
    return dict(zip(names, _predict(r.model, [_image(root / n) for n in names], r.prep, 8)))


def unet_reads(root: Path, names: list, seed: int) -> dict:
    from iha.clip_hybrid import to_vector
    from iha.segment import geometry_from_classes, load_unet, predict_classes
    net, out = load_unet(Path(UNET[seed])), {}
    for n in names:
        g = geometry_from_classes(predict_classes(net, root / n))
        out[n] = None if g is None else to_vector(g)
    return out


def with_tail_type(recs: list, rows: list) -> np.ndarray:
    """The two-tower model's margins (%) when the list also says "T-tail" or "low tail" (iha.assistant.Z_BY_TYPE): the same
    readings, another tail height."""
    from iha.assistant import Z_BY_TYPE
    from iha.multimodal import vlm_neutral_points
    kind = {"classic": "low", "t_tail": "t_tail"}
    first = {}
    for r, q in zip(recs, rows):
        first.setdefault(r["geometry_id"], (r, q))
    g = sorted(first)
    V = np.array([[float(first[i][1][f"v{k}"]) for k in range(11)] for i in g])
    x = dict(zip(g, vlm_neutral_points(V, np.array([Z_BY_TYPE[kind[first[i][0]["family"]]] for i in g]))))
    return np.array([100 * (x[r["geometry_id"]] - q["x_cg"]) / q["mac"] for r, q in zip(recs, rows)])


def score(p: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    from iha.multimodal import UNREADABLE
    from iha.stats import boot_ci_median
    e = np.where(np.isfinite(p), np.abs(p - y), UNREADABLE)
    return {"median": float(np.median(e)), "ci95": boot_ci_median(e, np.random.default_rng(0), 2000, groups),
            "stable_acc": float(np.mean(((p > 0) == (y > 0))[np.isfinite(p)])), "n_unanswered": int((~np.isfinite(p)).sum())}


def fresh_test(data: Path, root: Path, out: Path, seeds=(0, 1, 2)) -> dict:
    from iha.baselines import load, tail_height_ratio
    from iha.eval_claim import reduction
    from iha.multimodal import Lists, UNREADABLE, evaluate, load_model, typical
    out.mkdir(parents=True, exist_ok=True)
    train = load(data, "train")
    z_ratio, fallback, lists = tail_height_ratio(train), typical(train), Lists()
    res = {"what": __doc__.split("\n\n")[1].replace("\n", " "), "dataset": json.loads((root / "summary.json").read_text())["seed"],
           "disjoint": disjoint(data, root), "splits": {}}
    for sp in ("test", "ood"):
        recs, conflicts = load(root, sp), load(root, sp, conflicts=True)
        y, groups = 100 * np.array([r["static_margin"] for r in recs]), np.array([r["geometry_id"] for r in recs])
        names = sorted({r["images"][STYLE] for r in recs})
        col, checks, ablation, exact = {}, [], [], []
        for s in seeds:
            model, prep, meta = load_model(Path(MODEL.format(s=s)))
            r, rows, _ = evaluate(model, prep, lists, root, recs, conflicts, meta["tail_height_ratio"], fallback, meta["z_threshold"],
                                  meta["looks"], ablations=False)
            del model
            col[f"two_tower_seed{s}"] = np.array([q["vlm"] for q in rows])
            col[f"two_tower_tail_named_seed{s}"] = with_tail_type(recs, rows)
            checks.append(r["check"])
            exact.append(r["lists_read_exactly"])
            ablation.append({k: r["errors"][k]["median"] for k in ("no_text", "shuffled_text", "no_drawing", "no_span", "median_margin")})
            col[f"dense_clip_seed{s}"] = reader_margins(recs, dense_reads(root, names, s), z_ratio)
            col[f"unet_seed{s}"] = reader_margins(recs, unet_reads(root, names, s), z_ratio)
            print(sp, "seed", s, {k: round(score(v, y, groups)["median"], 3) for k, v in col.items() if k.endswith(f"seed{s}")}, flush=True)
        err = lambda k: np.where(np.isfinite(col[k]), np.abs(col[k] - y), UNREADABLE)
        res["splits"][sp] = {
            "n": len(recs), "lists_read_exactly": exact,
            "errors": {m: [score(col[f"{m}_seed{s}"], y, groups) for s in seeds] for m in ("two_tower", "two_tower_tail_named", "dense_clip", "unet")},
            "one_input_withheld": ablation, "check": checks,
            "two_tower_lower_than": {m: [reduction(err(f"two_tower_seed{s}"), err(f"{m}_seed{s}"), np.random.default_rng(0), 5000, groups)
                                         for s in seeds] for m in ("dense_clip", "unet")}}
        with open(out / f"predictions_{sp}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "geometry_id", "static_margin", *col])
            w.writerows([r["id"], r["geometry_id"], round(float(t), 4), *(round(float(v[i]), 4) for v in col.values())]
                        for i, (r, t) in enumerate(zip(recs, y)))
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


def self_check(data: Path, seed: int = 0) -> None:
    """The two older readers through this file's code on the first dataset's splits: the medians must be the saved ones."""
    from iha.baselines import load, tail_height_ratio
    z = tail_height_ratio(load(data, "train"))
    saved = json.loads(Path(f"results/clip_dense_final_v1/summary_sketch_seed{seed}.json").read_text())["splits"]
    for sp in ("test", "ood"):
        recs = load(data, sp)
        y, groups = 100 * np.array([r["static_margin"] for r in recs]), np.array([r["geometry_id"] for r in recs])
        names = sorted({r["images"][STYLE] for r in recs})
        for name, f, key in (("dense", dense_reads, "clip_dense_vlm"), ("unet", unet_reads, "hybrid_unet_vlm")):
            m = score(reader_margins(recs, f(data, names, seed), z), y, groups)["median"]
            print(sp, name, round(m, 4), "saved", round(saved[sp][key]["sm_medae_pct_mac"], 4), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--fresh", type=Path, default=Path("data/iha_fresh"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        self_check(a.data)
        return
    r = fresh_test(a.data, a.fresh, a.out)
    print(json.dumps({sp: {m: [round(e["median"], 2) for e in v] for m, v in q["errors"].items()} for sp, q in r["splits"].items()}, indent=1))


if __name__ == "__main__":
    main()
