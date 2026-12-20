"""Range-held-out validation (decision 49; the student's idea): does a design carry beyond the shapes it was
trained on? Measured inside the training data, without touching the test splits.

The training geometries are split by the main driver of the out-of-distribution shift, the wing's aspect ratio: the
top 30 % (aspect ratio above the 70th percentile) form the outer part, the rest the inner part, so a design trained
on the inner part meets aspect ratios it has not seen. (A first rule, the top 25 % of the summed standardised aspect
ratio, sweep and tail volume, was replaced before any model was trained: its outer part stayed inside the inner
part's range on every one of the three numbers.) A design is trained on the inner part only (everything it fits, the assumed tail-height ratio included,
comes from there) and is scored on the outer part by the median static-margin error with the VLM. No data are added:
every training geometry is used once, either for fitting or for this check.

Designs: the fine-tuned CLIP reader of iha.clip_ft_hybrid (pooled head with 4 or 8 trainable blocks, or the patch-token
head), chosen by this score; and the U-Net reader as a reference (not a candidate), trained with the settings of
results/seg_v3 on the inner drawings.

train_seconds in the saved files counts the training and the reading of the outer drawings, not the physics scoring.

Data-amount curve (decision 50; the student's idea): the same exam (the outer part) and the same training range (the
inner part's aspect ratios), only the number of training aircraft changes: nested subsets of the inner geometries
(245, 490, 980) and, beyond them, aircraft of a second dataset generated with another seed in the same ranges (only its
training records; see combined_data). Run: --design combine --data <base> --extra <second> --out <combined
folder>, then --design curve --size N --data <combined folder>.

Run: python -m iha.eval_range_split --data data/iha_v1 --out results/range_split_v1 --design clip --head pooled --blocks 4
     python -m iha.eval_range_split --data data/iha_v1 --out results/range_split_v1 --design unet
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

FRAC_OUTER = 0.30
STYLE = "sketch"
SURF = ("x_le_root", "chord_root", "x_le_tip", "chord_tip", "semi_span")


def shape_numbers(g: dict) -> tuple[float, float, float]:
    """Aspect ratio, leading-edge sweep (degrees) and horizontal-tail volume of a stored geometry, defined as in
    iha.geometry.sample_uav (tail arm between the quarter-MAC points)."""
    from iha.geometry import Trapezoid
    w = Trapezoid(**{k: g["wing"][k] for k in SURF})
    h = Trapezoid(**{k: g["htail"][k] for k in SURF})
    ar = g["span"] ** 2 / w.area()
    sweep = math.degrees(math.atan2(w.x_le_tip - w.x_le_root, w.semi_span))
    vh = h.area() * (h.x_frac_mac(0.25) - w.x_frac_mac(0.25)) / (w.area() * w.mac())
    return ar, sweep, vh


def split(data: Path, frac_outer: float = FRAC_OUTER) -> dict:
    from iha.baselines import load
    geo = {}
    for r in load(data, "train"):
        geo.setdefault(r["geometry_id"], r["geometry"])
    ids = sorted(geo)
    X = np.array([shape_numbers(geo[i]) for i in ids])
    z = X[:, 0]                                 # aspect ratio
    cut = float(np.quantile(z, 1 - frac_outer))
    outer = [i for i, v in zip(ids, z) if v > cut]
    inner = [i for i, v in zip(ids, z) if v <= cut]
    is_out = z > cut
    ranges = {name: {part: [float(X[m, k].min()), float(np.median(X[m, k])), float(X[m, k].max())]
                     for part, m in (("inner", ~is_out), ("outer", is_out))}
              for k, name in enumerate(("aspect_ratio", "le_sweep_deg", "tail_volume"))}
    return {"rule": f"aspect ratio of the training geometries; the top {100 * frac_outer:.0f} % are the outer part",
            "frac_outer": frac_outer, "z_cut": cut, "n_inner": len(inner), "n_outer": len(outer),
            "ranges_min_median_max": ranges, "inner": inner, "outer": outer}


def _score(recs: list, V: np.ndarray, Y: np.ndarray, y_sd: np.ndarray, z_ratio: float) -> dict:
    """Static-margin error (VLM and formula) and planform error of the planforms V read for the records."""
    from iha.clip_hybrid import margins
    y = np.array([r["static_margin"] for r in recs])
    m = margins(recs, V, z_ratio, STYLE)
    mac = np.array([r["mac"] for r in recs])
    e_vlm, e_f = np.abs(m["vlm"] - y) * 100, np.abs(m["formula"] - y) * 100
    return {"n": len(recs), "sm_medae_pct_mac_vlm": float(np.median(e_vlm)),
            "sm_medae_pct_mac_formula": float(np.median(e_f)), "sm_mae_pct_mac_vlm": float(e_vlm.mean()),
            "stable_acc_vlm": float(((m["vlm"] > 0) == (y > 0)).mean()),
            "mac_rel_error_median_pct": float(np.median(np.abs(m["mac"] / mac - 1)) * 100),
            "planform_mae_standardised": float(np.nanmean(np.abs((V - Y) / y_sd)))}


def _parts(data: Path, sp: dict, limit: int | None):
    from iha.baselines import load
    train = load(data, "train")
    inner, outer = set(sp["inner"]), set(sp["outer"])
    fit = [r for r in train if r["geometry_id"] in inner][:limit]
    ev = [r for r in train if r["geometry_id"] in outer][:limit]
    return fit, ev


def clip_reader(data: Path, sp: dict, seed: int = 0, head: str = "pooled", blocks: int = 4, epochs: int = 30,
                patience: int = 5, batch: int = 32, threads: int = 4, limit: int | None = None, lpft: bool = False,
                wise: tuple = ()) -> dict:
    """The CLIP reader of iha.clip_ft_hybrid, trained on the inner part (same settings), scored on the outer part.
    lpft (decision 51): the head is first trained on the frozen tower (LP-FT); wise: also score the WiSE-FT weights
    between that start and the fine-tuned end for these alphas (and alpha 0, the probe alone)."""
    from PIL import Image

    from iha.baselines import tail_height_ratio
    from iha.clip_finetune import _augment, _batches, trainable_tail
    from iha.clip_ft_hybrid import PlanformCLIP, interpolate, linear_probe
    from iha.clip_hybrid import FIELDS, targets
    from iha.end2end import clip_model
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    fit_recs, ev_recs = _parts(data, sp, limit)
    z_ratio = tail_height_ratio(fit_recs)
    first = {}
    for r in fit_recs:
        first.setdefault(r["images"][STYLE], r)
    draws = list(first.values())
    Y = targets(data, draws, STYLE)
    ok = ~np.isnan(Y).any(axis=1)
    draws, Y = [d for d, o in zip(draws, ok) if o], Y[ok]
    g = np.array(sorted({d["geometry_id"] for d in draws}))
    hold = set(rng.choice(g, size=max(1, len(g) // 10), replace=False).tolist())
    va = np.array([d["geometry_id"] in hold for d in draws])
    y_mu, y_sd = Y[~va].mean(0), Y[~va].std(0) + 1e-9
    Ys = torch.tensor(((Y - y_mu) / y_sd).astype(np.float32))
    clip, prep = clip_model()
    model = PlanformCLIP(clip.visual, len(FIELDS), head=head)
    enc = trainable_tail(model.visual, blocks)
    opt = torch.optim.AdamW([{"params": enc, "lr": 1e-5, "weight_decay": 0.05},
                             {"params": model.head_parameters(), "lr": 1e-3, "weight_decay": 1e-4}])
    aug, cache = _augment(), {}

    def images(paths, train_mode):
        out_ = []
        for p in paths:
            if p not in cache:
                cache[p] = Image.open(data / p).convert("RGB")
            out_.append(prep(aug(cache[p]) if train_mode else cache[p]))
        return torch.stack(out_)

    def predict(paths):
        model.eval()
        P = []
        with torch.no_grad():
            for i in range(0, len(paths), 64):
                P.append(model(images(paths[i:i + 64], False)).numpy())
        return np.concatenate(P).astype(float) * y_sd + y_mu

    paths = [d["images"][STYLE] for d in draws]
    fit_idx, va_paths = np.nonzero(~va)[0], [p for p, v in zip(paths, va) if v]
    best, best_ep, state, log, t0 = np.inf, -1, None, [], time.perf_counter()
    lp, lp_state = None, None
    if lpft:
        lp = linear_probe(model, images, paths, Ys, fit_idx, np.nonzero(va)[0], rng)
        lp_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(json.dumps({k: lp[k] for k in ("best_epoch", "holdout_planform_mae_standardised")}), flush=True)
    for ep in range(epochs):
        model.train()
        for b in _batches(fit_idx, batch, rng):
            loss = nn.functional.mse_loss(model(images([paths[i] for i in b], True)), Ys[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        hold_mae = float(np.mean(np.abs((predict(va_paths) - Y[va]) / y_sd)))
        log.append({"epoch": ep, "holdout_planform_mae_standardised": hold_mae, "seconds": time.perf_counter() - t0})
        print(json.dumps(log[-1]), flush=True)
        if hold_mae < best - 1e-6:
            best, best_ep = hold_mae, ep
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= patience:
            break
    train_seconds = time.perf_counter() - t0
    uniq = sorted({r["images"][STYLE] for r in ev_recs})
    Y_ev = targets(data, ev_recs, STYLE)

    def outer(weights):
        model.load_state_dict(weights)
        V_u = dict(zip(uniq, predict(uniq)))
        return _score(ev_recs, np.stack([V_u[r["images"][STYLE]] for r in ev_recs]), Y_ev, y_sd, z_ratio)

    res = {"design": f"clip_{head}_blocks{blocks}" + ("_lpft" if lpft else ""), "seed": seed, "best_epoch": best_ep,
           "inner_holdout_planform_mae_standardised": best, "train_seconds": train_seconds,
           "tail_height_ratio_inner": z_ratio, "log": log}
    if lpft:
        res["linear_probe"] = lp
        res["wise"] = {str(a): outer(interpolate(lp_state, state, a)) for a in (0.0, *wise)}
    res["outer"] = outer(state)
    return res


def unet_reader(data: Path, out: Path, sp: dict, seed: int = 0, epochs: int = 10, limit: int | None = None) -> dict:
    """The U-Net with the settings of results/seg_v3, trained on the inner drawings only, scored on the outer part."""
    from iha.baselines import tail_height_ratio
    from iha.clip_hybrid import targets, to_vector
    from iha.segment import geometry_from_classes, load_unet, predict_classes, train
    fit_recs, ev_recs = _parts(data, sp, limit)
    z_ratio = tail_height_ratio(fit_recs)
    t0 = time.perf_counter()
    d = out / f"unet_inner_seed{seed}"
    train(data, d, epochs, seed, batch=16, lr=2e-3, size=256, base=12, only=set(sp["inner"][:limit]))
    unet = load_unet(d / "unet.pt")
    reads = {}
    for p in sorted({r["images"][STYLE] for r in ev_recs}):
        g = geometry_from_classes(predict_classes(unet, data / p))
        reads[p] = to_vector(g) if g is not None else None
    ok = [r for r in ev_recs if reads[r["images"][STYLE]] is not None]
    res = {"design": "unet", "seed": seed, "train_seconds": time.perf_counter() - t0,
           "tail_height_ratio_inner": z_ratio, "coverage": len(ok) / max(1, len(ev_recs)), "outer": None}
    if not ok:                                  # nothing readable (e.g. an under-trained code-check network)
        return res
    V = np.stack([reads[r["images"][STYLE]] for r in ok])
    fit_first = {}
    for r in fit_recs:
        fit_first.setdefault(r["images"][STYLE], r)
    Y_fit = targets(data, list(fit_first.values()), STYLE)
    y_sd = np.nanstd(Y_fit, axis=0) + 1e-9
    res["outer"] = _score(ok, V, targets(data, ok, STYLE), y_sd, z_ratio)
    return res


EXTRA = "x2_"                                   # prefix of the second dataset's ids and folder in a combined folder


def combined_data(base: Path, extra: Path, out: Path) -> Path:
    """A data folder with every record of `base` and the TRAINING records of `extra` (another seed, same ranges). The
    extra records get prefixed ids and paths under `x2_/`; nothing of `base` changes, and no validation, test or
    out-of-distribution record of `extra` is used."""
    import os
    if out.resolve() in (base.resolve(), extra.resolve()):
        raise ValueError(f"--out must be a new folder, not {out}")
    if base.resolve() == extra.resolve():       # the same dataset twice would duplicate every training aircraft
        raise ValueError("--extra must be another dataset than --data")
    out.mkdir(parents=True, exist_ok=True)

    def link(target: Path, name: str):         # replace a stale or dangling link from an earlier run (review R4)
        if (out / name).is_symlink():
            (out / name).unlink()
        os.symlink(target.resolve(), out / name)

    for name in ("img", "cache"):
        if (base / name).exists():
            link(base / name, name)
    link(extra, EXTRA.rstrip("/"))
    lines = (base / "records.jsonl").read_text(encoding="utf-8").splitlines()
    n = 0
    for line in (extra / "records.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["split"] != "train" or r["conflict"] is not None:
            continue
        r["id"], r["geometry_id"] = EXTRA + r["id"], EXTRA + r["geometry_id"]
        for k in ("images", "masks"):
            r[k] = {s: f"{EXTRA.rstrip('/')}/{v}" for s, v in r[k].items()}
        lines.append(json.dumps(r))
        n += 1
    (out / "records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, n


def curve_split(data: Path, base_split: dict, n: int, order_seed: int = 0) -> dict:
    """The first n inner geometries in a fixed order: the base split's inner geometries first (shuffled), then extra
    geometries inside the same aspect-ratio range (shuffled), so smaller sets lie inside larger ones. The exam is the
    base split's outer part, whatever n is."""
    from iha.baselines import load
    rng = np.random.default_rng(order_seed)
    base_inner = list(base_split["inner"])
    order = [base_inner[i] for i in rng.permutation(len(base_inner))]
    extra = []
    if n > len(order):
        geo = {}
        for r in load(data, "train"):
            if r["geometry_id"].startswith(EXTRA):
                geo.setdefault(r["geometry_id"], r["geometry"])
        extra = sorted(g for g, v in geo.items() if shape_numbers(v)[0] <= base_split["z_cut"])
        order += [extra[i] for i in rng.permutation(len(extra))]
    inner = order[:n]
    if len(inner) < n:                          # never train on fewer aircraft than the file name says (review R4)
        raise ValueError(f"only {len(inner)} inner training geometries for --size {n}; build the combined folder "
                         "with a second dataset first (--design combine)")
    return {"rule": f"first {n} of the inner geometries in a fixed order (seed {order_seed}); exam: the base outer part",
            "z_cut": base_split["z_cut"], "n_requested": n, "n_inner": len(inner), "n_extra_available": len(extra),
            "n_extra_used": sum(g.startswith(EXTRA) for g in inner), "inner": inner, "outer": base_split["outer"]}


def tail_height_oracle(data: Path, base_split: dict, curve_dir: Path, design: str = "clip_pooled_blocks8",
                       seed: int = 0) -> dict:
    """How much of the curve's change can come from the assumed tail height alone. Each training size assumes the
    median tail-height ratio of its own aircraft; here the true planform (the reader's targets, read from the true
    masks) goes through the same physics with each size's ratio, on the exam (the outer part). The test and
    out-of-distribution splits get the same with the ratio of one training dataset and of two (the final test)."""
    from iha.baselines import load, tail_height_ratio
    from iha.clip_hybrid import targets

    def oracle(recs: list, z: float) -> dict:
        Y = targets(data, recs, STYLE)
        ok = ~np.isnan(Y).any(axis=1)
        kept = [r for r, o in zip(recs, ok) if o]
        s = _score(kept, Y[ok], Y[ok], np.ones(Y.shape[1]), z)
        return {"tail_height_ratio": z, "n_unreadable_true_masks": int((~ok).sum()),
                **{k: s[k] for k in ("n", "sm_medae_pct_mac_vlm", "sm_mae_pct_mac_vlm", "stable_acc_vlm")}}

    train = load(data, "train")
    if not any(r["geometry_id"].startswith(EXTRA) for r in train):   # "two datasets" needs the combined folder
        raise ValueError(f"{data} has no {EXTRA} records: give the combined folder (--design combine)")
    runs = sorted(curve_dir.glob(f"{design}_n*_seed{seed}.json"), key=lambda p: json.loads(p.read_text())["n_inner"])
    if not runs:
        raise ValueError(f"no curve runs {design}_n*_seed{seed}.json in {curve_dir}")
    _, ev = _parts(data, base_split, None)
    res = {"what": tail_height_oracle.__doc__.split("\n\n")[0], "outer_true_median_ratio": tail_height_ratio(ev),
           "outer": {}}
    for f in runs:
        r = json.loads(f.read_text())
        res["outer"][str(r["n_inner"])] = oracle(ev, r["tail_height_ratio_inner"])
    z1 = tail_height_ratio([r for r in train if not r["geometry_id"].startswith(EXTRA)])
    z2 = tail_height_ratio(train)
    for split in ("test", "ood"):
        recs = load(data, split)
        res[split] = {"one_dataset": oracle(recs, z1), "two_datasets": oracle(recs, z2)}
    return res


def main():
    ap = argparse.ArgumentParser(description="Train a reader on part of the training range, score it on the rest.")
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--out", default="results/range_split_v1")
    ap.add_argument("--design", choices=("split", "clip", "unet", "curve", "combine", "oracle"), default="split")
    ap.add_argument("--size", type=int, default=None, help="curve: number of inner training aircraft")
    ap.add_argument("--base-split", default="results/range_split_v1/split.json", help="curve: the fixed split")
    ap.add_argument("--extra", default=None, help="combine: a second dataset (another seed, the same ranges)")
    ap.add_argument("--head", default="pooled", choices=("pooled", "tokens", "attn"))
    ap.add_argument("--lpft", action="store_true", help="clip: LP-FT, and WiSE-FT at --wise alphas (decision 51)")
    ap.add_argument("--wise", type=float, nargs="*", default=[0.25, 0.5, 0.75])
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first records of each part only (code check)")
    a = ap.parse_args()
    if a.design == "combine":                   # decision 50: --data base, --extra second dataset, --out new folder
        if not a.extra:
            ap.error("--design combine needs --extra <second dataset>")
        c, n = combined_data(Path(a.data), Path(a.extra), Path(a.out))
        print(f"{c}: every record of {a.data} and the training records of {a.extra} ({n} records, ids {EXTRA}...)")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.design == "oracle":                    # decision 50: the assumed tail height alone, true planform
        r = tail_height_oracle(Path(a.data), json.loads(Path(a.base_split).read_text()), out,
                               f"clip_{a.head}_blocks{a.blocks}", a.seed)
        (out / "tail_height_oracle.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        return
    if a.design == "curve":                     # decision 50: only the number of training aircraft changes
        if a.size is None or a.size <= 0:
            ap.error("--design curve needs --size N (the number of inner training aircraft)")
        sp = curve_split(Path(a.data), json.loads(Path(a.base_split).read_text()), a.size)
        r = clip_reader(Path(a.data), sp, a.seed, a.head, a.blocks, a.epochs or 30, threads=a.threads, limit=a.limit)
        r.update({k: sp[k] for k in ("n_requested", "n_inner", "n_extra_used", "n_extra_available")})
        name = f"{r['design']}_n{a.size}_seed{a.seed}" + ("_limit" if a.limit else "")
        (out / f"{name}.json").write_text(json.dumps(r, indent=1, default=str))
        print(json.dumps({"design": r["design"], "n_inner": sp["n_inner"], **r["outer"]}, indent=1))
        return
    f = out / "split.json"
    if a.design == "split" or not f.exists():
        sp = split(Path(a.data))
        f.write_text(json.dumps(sp, indent=1))
        print(json.dumps({k: v for k, v in sp.items() if k not in ("inner", "outer")}, indent=1))
        if a.design == "split":
            return
    sp = json.loads(f.read_text())
    if a.design == "clip":
        r = clip_reader(Path(a.data), sp, a.seed, a.head, a.blocks, a.epochs or 30, threads=a.threads, limit=a.limit,
                        lpft=a.lpft, wise=tuple(a.wise) if a.lpft else ())
    else:
        r = unet_reader(Path(a.data), out, sp, a.seed, a.epochs or 10, limit=a.limit)
    name = f"{r['design']}_seed{a.seed}" + ("_limit" if a.limit else "")
    (out / f"{name}.json").write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({"design": r["design"], "coverage": r.get("coverage", 1.0), **(r["outer"] or {})}, indent=1))


if __name__ == "__main__":
    main()
