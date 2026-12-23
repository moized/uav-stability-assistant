"""Where does the lower error come from: from one model for both inputs, or from reading the drawing more finely?

"CLIP + rules" of the report counts whole pixels on CLIP's coarse mask. Here it gets everything on the image side that our model
has: the same start weights, the network that sharpens the edges, the measurement below one pixel, 85 % of the training drawings
drawn anew, the same 9 epochs, learning rates and choice of the epoch. The text tower, the matching and the margin's signal are not
used at all; rules read the list. Three runs on the exam of claim 2 (iha/exam.py), and three on all training aircraft, scored once on
the final test and once on the fresh aircraft; always paired with our model's saved answers.

  python -m iha.eval_finer_clip --data data/iha_v1 --seed 0        (about half an hour per run on 4 cores)
  python -m iha.eval_finer_clip --data data/iha_v1 --check         (our own model's drawings with the rules' lists: must give its error)
  python -m iha.eval_finer_clip --summary                          (results/finer_clip_v1/summary.json from the three runs)
  python -m iha.eval_finer_clip --data data/iha_v1 --part final --seed 0       (the final test; the same half hour)
  python -m iha.eval_finer_clip --data data/iha_v1 --fresh data/iha_fresh      (the three final models on the fresh aircraft)
  python -m iha.eval_finer_clip --part final --summary             (results/finer_clip_v1/final_summary.json)
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from iha.multimodal import (DENSE, MOVES, STYLE, UNREADABLE, Batches, Lists, centre_of_gravity, exact_vector, formula_margin, huber, in_worker,
                            load_model, look, measure, neutral_point, new_model, split_records, trainable, vlm_neutral_points)

OUT, MM = Path("results/finer_clip_v1"), Path("results/multimodal_v1")
WEIGHTS = "weights/finer_clip_final_seed{s}.pt"
RATES = {"image_tower": 5e-6, "decoder": 2e-4, "detail": 2e-3}                  # as in iha.multimodal.train_joint


def read(model, prep, data: Path, recs: list, looks: int) -> tuple:
    """The planform of every record's drawing, whether it was found, and the list as the rules read it."""
    from iha.text import parse
    paths = sorted({r["images"][STYLE] for r in recs})
    at = {p: i for i, p in enumerate(paths)}
    seen = look(model, prep, [data / p for p in paths], looks=looks)
    return seen["v"], seen["ok"], np.array([at[r["images"][STYLE]] for r in recs]), [parse(r["text"]) for r in recs]


def holdout(model, prep, data: Path, recs: list, looks: int = 1) -> dict:
    """iha.multimodal.holdout_score with the rules in the text tower's place."""
    V, ok, ix, lists = read(model, prep, data, recs, looks)
    e = np.array([formula_margin(V[i], p) - formula_margin(exact_vector(r), p) if ok[i] else UNREADABLE for r, i, p in zip(recs, ix, lists)])
    return {"margin_error": float(np.median(np.abs(e))), "unreadable": int((~ok).sum())}


def train(model, prep, data: Path, draws: list, hold: list, seed: int, ds_seed: int, epochs: int = 9, batch: int = 8, redraw: float = 0.85) -> dict:
    """The joint stage of iha.multimodal without everything that belongs to the text."""
    groups = {k: v for k, v in trainable(model).items() if k in RATES}
    mine = {id(p) for ps in groups.values() for p in ps}
    for p in model.parameters():
        p.requires_grad_(id(p) in mine)
    opt = torch.optim.AdamW([{"params": ps, "lr": RATES[k], "weight_decay": 0.05 if k == "image_tower" else 1e-4} for k, ps in groups.items()], fused=True)
    per_epoch = len(draws) // batch
    steps = epochs * per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [RATES[k] for k in groups], total_steps=steps + 1, pct_start=0.1)
    ema = copy.deepcopy(model).eval()
    kept = dict(ema.named_parameters())
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    live, mean = [dict(model.named_parameters())[n] for n in names], [kept[n] for n in names]
    log, best, state, t0 = [{"epoch": -1, **holdout(ema, prep, data, hold)}], None, None, time.perf_counter()
    print(json.dumps(log[-1]), flush=True)
    model.train()
    batches = Batches(data, draws, prep, Lists(), np.random.default_rng([seed, 2]), batch, ds_seed, steps, redraw=redraw)
    for k, b in enumerate(in_worker(batches)):
        y = b["y"].float() / 255
        logits, _ = model.see(b["x"], b["gray"])
        lp = logits.log_softmax(1)
        prob = lp.exp()
        ce = -(y * lp).sum(1).mean()
        dice = 1 - ((2 * (prob * y)[:, 1:].sum((0, 2, 3)) + 1) / (prob[:, 1:].sum((0, 2, 3)) + y[:, 1:].sum((0, 2, 3)) + 1)).mean()
        v, span_px, ok, fin = measure(prob, with_fin=True)
        geo = torch.zeros(())
        if ok.any():
            geo = huber(((torch.cat([v, fin[:, None]], 1) - torch.cat([b["v"], b["fin"][:, None]], 1)) * span_px.detach()[:, None])[ok], 1.0).mean().float()
        opt.zero_grad(set_to_none=True)
        (5 * ce + dice + 0.3 * geo).backward()
        norms = [float(torch.nn.utils.clip_grad_norm_(ps, 1.0)) for ps in groups.values()]
        if np.isfinite(norms).all():
            opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(mean, live, 0.05 if k < per_epoch else 0.01)
        if (k + 1) % per_epoch == 0:
            h = holdout(ema, prep, data, hold)
            log.append({"epoch": (k + 1) // per_epoch - 1, **h, "seconds": round(time.perf_counter() - t0, 1)})
            print(json.dumps(log[-1]), flush=True)
            key = (h["unreadable"], h["margin_error"])
            if best is None or key < best:
                best, state = key, {n: kept[n].detach().clone() for n in names}
            model.train()
    model.load_state_dict(state, strict=False)
    model.eval()
    return {"log": log, "seconds": time.perf_counter() - t0, "epochs": epochs, "redraw": redraw, "drawings": len(draws)}


def score(model, prep, data: Path, recs: list, looks: int, z_ratio: float) -> list[dict]:
    """Static margin from the drawing as read and the list as the rules read it, with the same physics (the vortex-lattice method)."""
    V, ok, ix, lists = read(model, prep, data, recs, looks)
    x_np = vlm_neutral_points(np.where(ok[:, None], V, np.nan), np.full(len(V), z_ratio))
    mac = np.array([float(neutral_point(torch.from_numpy(v)[None])[1][0]) for v in V])
    return [{"id": r["id"], "geometry_id": r["geometry_id"], "static_margin": 100 * r["static_margin"],
             "margin": 100 * (x_np[j] - centre_of_gravity(V[j], p)) / mac[j] if ok[j] else float("nan")} for r, j, p in zip(recs, ix, lists)]


def error(rows: list[dict], key: str = "margin") -> np.ndarray:
    p, y = np.array([float(r[key]) for r in rows]), np.array([float(r["static_margin"]) for r in rows])
    return np.where(np.isfinite(p), np.abs(p - y), UNREADABLE)


def ours(seed: int) -> list[dict]:
    with open(MM / f"predictions_range_seed{seed}_redraw_outer.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compare(rows: list[dict], seed: int, mine: list[dict] | None = None, key: str = "vlm") -> dict:
    """Paired with our model on the same records: difference of the medians, 95 % interval from a bootstrap over aircraft."""
    mine = {r["id"]: r for r in (ours(seed) if mine is None else mine)}
    a, b = error(rows), error([mine[r["id"]] for r in rows], key)
    groups = np.array([r["geometry_id"] for r in rows])
    names, rng = np.unique(groups), np.random.default_rng(0)
    where = [np.flatnonzero(groups == g) for g in names]
    d = []
    for _ in range(2000):
        i = np.concatenate([where[k] for k in rng.integers(0, len(names), len(names))])
        d.append(np.median(a[i]) - np.median(b[i]))
    return {"seed": seed, "finer_clip_and_rules": float(np.median(a)), "our_model": float(np.median(b)), "difference": float(np.median(a) - np.median(b)),
            "difference_95ci": [float(q) for q in np.percentile(d, [2.5, 97.5])], "unanswered": int((a >= UNREADABLE).sum()), "n": len(a)}


def table(f: Path) -> list[dict]:
    with open(f, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(rows: list[dict], f: Path) -> None:
    with open(f, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def final(data: Path, seed: int, epochs: int) -> dict:
    """Trained on all training aircraft, like the finished model, and scored once on the final test."""
    from iha.baselines import load, tail_height_ratio
    draws, hold, evals = split_records(data, "final", seed)
    z_ratio = tail_height_ratio(load(data, "train"))
    model, prep = new_model(seed, Path(DENSE["final"].format(seed=seed)))
    log = train(model, prep, data, draws, hold, seed, json.loads((data / "summary.json").read_text())["seed"], epochs)
    tried = {n: holdout(model, prep, data, hold, n) for n in (1, len(MOVES))}
    looks = min(tried, key=lambda n: (tried[n]["unreadable"], tried[n]["margin_error"]))
    torch.save({n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}, WEIGHTS.format(s=seed))
    res = {"seed": seed, "looks": looks, "holdout_by_looks": tried, "tail_height_ratio": z_ratio, "training": log, "splits": {}}
    for split, recs in evals.items():
        rows = score(model, prep, data, recs, looks, z_ratio)
        res["splits"][split] = compare(rows, seed, table(MM / f"predictions_final_seed{seed}_{split}.csv"))
        write(rows, OUT / f"predictions_final_seed{seed}_{split}.csv")
    (OUT / f"final_seed{seed}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res["splits"]


def fresh(root: Path, seed: int) -> dict:
    """The same finished models on the 600 fresh aircraft (iha/eval_fresh.py), once."""
    from iha.baselines import load
    meta = json.loads((OUT / f"final_seed{seed}.json").read_text(encoding="utf-8"))
    model, prep = new_model(seed, Path(DENSE["final"].format(seed=seed)))
    model.load_state_dict(torch.load(WEIGHTS.format(s=seed), map_location="cpu"), strict=False)
    model.eval()
    res = {}
    for split in ("test", "ood"):
        rows = score(model, prep, root, load(root, split), meta["looks"], meta["tail_height_ratio"])
        res[split] = compare(rows, seed, table(Path(f"results/fresh_v1/predictions_{split}.csv")), f"two_tower_seed{seed}")
        write(rows, OUT / f"predictions_fresh_seed{seed}_{split}.csv")
    return res


def final_summary() -> dict:
    """Both tests from the saved answers: every run next to our model, the means, and "stable or not"."""
    res = {"what": __doc__.split("\n\n")[0]}
    for test, mine in (("final", lambda s, sp: (table(MM / f"predictions_final_seed{s}_{sp}.csv"), "vlm")),
                       ("fresh", lambda s, sp: (table(Path(f"results/fresh_v1/predictions_{sp}.csv")), f"two_tower_seed{s}"))):
        res[test] = {}
        for sp in ("test", "ood"):
            runs = []
            for s in range(3):
                f = OUT / f"predictions_{test}_seed{s}_{sp}.csv"
                if f.is_file():
                    rows = table(f)
                    p, y = np.array([float(r["margin"]) for r in rows]), np.array([float(r["static_margin"]) for r in rows])
                    runs.append({**compare(rows, s, *mine(s, sp)), "stable_acc": float(np.mean(((p > 0) == (y > 0))[np.isfinite(p)]))})
            if runs:
                res[test][sp] = {"runs": runs, "mean": {k: float(np.mean([r[k] for r in runs])) for k in ("finer_clip_and_rules", "our_model", "stable_acc")}}
    (OUT / "final_summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser(description="CLIP + rules with the image side of our model, on the exam of claim 2 and on the final test.")
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=9)
    ap.add_argument("--limit", type=int, default=None, help="first records only (code check, not a result)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--part", choices=("range", "final"), default="range", help="the exam, or the final test")
    ap.add_argument("--fresh", type=Path, default=None, help="the fresh dataset: score the three final models on it")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.summary and a.part == "final":
        r = final_summary()
        print(json.dumps({t: {sp: q["mean"] for sp, q in r[t].items()} for t in ("final", "fresh")}))
        return
    if a.fresh:
        for s in range(3):
            print(s, json.dumps(fresh(a.fresh, s)), flush=True)
        return
    if a.part == "final":
        print(json.dumps(final(a.data, a.seed, a.epochs)), flush=True)
        return
    if a.summary:
        runs = [json.loads((OUT / f"seed{s}.json").read_text(encoding="utf-8"))["exam"] for s in range(3) if (OUT / f"seed{s}.json").is_file()]
        res = {"what": __doc__.split("\n\n")[0], "runs": runs, "mean": {k: float(np.mean([r[k] for r in runs])) for k in ("finer_clip_and_rules", "our_model")}}
        (OUT / "summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(res["mean"]), json.dumps(runs))
        return
    from iha.baselines import load, tail_height_ratio
    draws, hold, evals = split_records(a.data, "range", a.seed)
    ids = {r["geometry_id"] for r in [*draws, *hold]}
    z_ratio = tail_height_ratio([r for r in load(a.data, "train") if r["geometry_id"] in ids])
    exam = evals["outer"][:a.limit]
    if a.check:
        model, prep, meta = load_model(Path(f"weights/multimodal_range_seed{a.seed}_redraw.pt"))
        rows = score(model, prep, a.data, exam, meta["looks"], meta["tail_height_ratio"])
        print("our model's reading of the drawings, the rules' reading of the lists:", json.dumps(compare(rows, a.seed)))
        return
    model, prep = new_model(a.seed, Path(DENSE["range"].format(seed=a.seed)))
    ds_seed = json.loads((a.data / "summary.json").read_text())["seed"]
    log = train(model, prep, a.data, draws[:a.limit], hold[:a.limit], a.seed, ds_seed, a.epochs)
    tried = {n: holdout(model, prep, a.data, hold[:a.limit], n) for n in (1, len(MOVES))}
    looks = min(tried, key=lambda n: (tried[n]["unreadable"], tried[n]["margin_error"]))
    rows = score(model, prep, a.data, exam, looks, z_ratio)
    res = {"seed": a.seed, "looks": looks, "holdout_by_looks": tried, "training": log, "exam": compare(rows, a.seed)}
    print(json.dumps(res["exam"]), flush=True)
    if a.limit:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"seed{a.seed}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    write(rows, OUT / f"predictions_seed{a.seed}.csv")


if __name__ == "__main__":
    main()
