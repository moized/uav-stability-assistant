"""Fine-tuned CLIP as the perception of the hybrid path (decision 47): CLIP reads the planform, physics computes.

The student's question: can CLIP, rather than the U-Net, be the model of the assistant? The end-to-end CLIP (frozen
or fine-tuned) predicts the margin directly and does not generalise to unseen shapes; the frozen CLIP embedding read
the planform too coarsely for the physics (decision 35). Here the image tower is fine-tuned to read the planform
itself, and the same physics and centre-of-gravity steps as the U-Net hybrid follow.

Model: CLIP ViT-B/32 image tower (OpenAI weights, QuickGELU) -> L2-normalised 512-d embedding -> MLP (512-256-128-11)
-> the 11 dimensionless planform numbers of iha.clip_hybrid (targets read from the true masks). Trainable: the last
`blocks` transformer blocks, the final layer norm and projection, and the head. Training as iha.clip_finetune, fixed
before any result: one sample per training drawing (the two layouts of a geometry share it), small random affine
changes, AdamW (encoder 1e-5, head 1e-3), MSE on standardised targets, up to 30 epochs with early stopping (patience
5) on the planform error of 10 % of the training geometries held out. The text is not an input of the network: it
gives the scale and the masses to the physics, as in the U-Net hybrid.

Evaluation on the test and out-of-distribution splits, record by record against the models of the same seed: the
frozen end-to-end model and the U-Net hybrid (results/baselines_v3*), the fine-tuned end-to-end model
(results/clip_ft_v2) and the frozen CLIP-perception hybrid (results/clip_hybrid_v2); paired cluster bootstrap.

Run: python -m iha.clip_ft_hybrid --data data/iha_v1 --out results/clip_ft_hybrid_v1 --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from iha.clip_finetune import PRED_DIRS, _augment, _batches, trainable_tail
from iha.clip_hybrid import FIELDS, _Net, from_vector, margins, targets

FT_E2E = "results/clip_ft_v2/predictions_sketch_seed{seed}.csv"
FROZEN_HYBRID = "results/clip_hybrid_v2/predictions_sketch.csv"


class PlanformCLIP(nn.Module):
    """head "pooled": the L2-normalised 512-d embedding only (the run fixed before any result). head "tokens":
    also the 7 x 7 patch tokens (768-d, after the final layer norm), each projected to 32 numbers, so the head
    sees where in the drawing each part is (variant 1 of decision 48). head "attn": attention pooling as in
    AstroCLIP's heads (decision 51): one learned query attends over the patch tokens (4 heads, 256-d), then a
    layer norm and the same MLP."""

    def __init__(self, visual: nn.Module, n_out: int, hidden: int = 256, dropout: float = 0.1, head: str = "pooled"):
        super().__init__()
        self.visual, self.kind = visual, head
        if head == "tokens":
            visual.output_tokens = True
            n_tok = visual.grid_size[0] * visual.grid_size[1]
            self.tok = nn.Sequential(nn.Linear(visual.transformer.width, 32), nn.GELU())
            self.head = _Net(512 + 32 * n_tok, n_out, hidden, dropout)
        elif head == "attn":
            visual.output_tokens = True
            w = visual.transformer.width
            self.query = nn.Parameter(torch.randn(1, 1, 256) * 0.02)
            self.attn = nn.MultiheadAttention(256, 4, kdim=w, vdim=w, batch_first=True)
            self.norm = nn.LayerNorm(256)
            self.head = _Net(256, n_out, hidden, dropout)
        else:
            self.head = _Net(512, n_out, hidden, dropout)

    def head_parameters(self) -> list:
        extra = {"tokens": lambda: list(self.tok.parameters()),
                 "attn": lambda: [self.query, *self.attn.parameters(), *self.norm.parameters()]}
        return list(self.head.parameters()) + extra.get(self.kind, list)()

    def head_forward(self, out) -> torch.Tensor:
        """The head on the image tower's output (a tensor, or (embedding, tokens) for the token heads)."""
        if self.kind == "tokens":
            e, tok = out
            return self.head(torch.cat([e / e.norm(dim=-1, keepdim=True), self.tok(tok).flatten(1)], dim=1))
        if self.kind == "attn":
            _, tok = out
            pooled, _ = self.attn(self.query.expand(tok.shape[0], -1, -1), tok, tok, need_weights=False)
            return self.head(self.norm(pooled[:, 0]))
        return self.head(out / out.norm(dim=-1, keepdim=True))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.head_forward(self.visual(img))


def linear_probe(model: PlanformCLIP, images, paths: list, Ys: torch.Tensor, fit_idx, va_idx, rng,
                 epochs: int = 100, patience: int = 10, batch: int = 32) -> dict:
    """The first step of LP-FT (Kumar et al., ICLR 2022; decision 51): the image tower stays as pre-trained and only
    the head is trained, on the tower's outputs computed once (no augmentation), with early stopping on the held-out
    training geometries. Leaves the best head in `model` and returns its log."""
    model.eval()
    with torch.no_grad():
        outs = [model.visual(images(paths[i:i + 64], False)) for i in range(0, len(paths), 64)]
    feats = (tuple(torch.cat(t) for t in zip(*outs)) if isinstance(outs[0], tuple) else torch.cat(outs))

    def take(idx):
        idx = torch.as_tensor(np.asarray(idx))
        return tuple(f[idx] for f in feats) if isinstance(feats, tuple) else feats[idx]

    opt = torch.optim.AdamW(model.head_parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_ep, state, log = np.inf, -1, None, []
    for ep in range(epochs):
        model.train()
        for b in _batches(fit_idx, batch, rng):
            loss = nn.functional.mse_loss(model.head_forward(take(b)), Ys[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            mae = float(torch.mean(torch.abs(model.head_forward(take(va_idx)) - Ys[va_idx])))
        log.append({"lp_epoch": ep, "holdout_planform_mae_standardised": mae})
        if mae < best - 1e-6:
            best, best_ep = mae, ep
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= patience:
            break
    model.load_state_dict(state)
    return {"best_epoch": best_ep, "holdout_planform_mae_standardised": best, "log": log}


def interpolate(a: dict, b: dict, alpha: float) -> dict:
    """WiSE-FT (Wortsman et al., CVPR 2022; decision 51): the weights (1 - alpha) * a + alpha * b."""
    return {k: (1 - alpha) * a[k] + alpha * b[k] if a[k].is_floating_point() else b[k] for k in b}


READER_WEIGHTS = Path("weights/clip_reader_seed0.pt")
READER_SCALING = (Path(__file__).resolve().parent.parent / "results" / "clip_ft_hybrid_v1" / "variants" /
                  "pooled_blocks8_epochs30_seed0_scaling.json")


class ClipReader:
    """The fine-tuned CLIP planform reader as the assistant's perception (decision 47; the CLIP demo).

    The weights are those of the chosen variant (pooled head, last 8 blocks, 30 epochs, seed 0), written by
    --select-only --model-out (352 MB, not in git); READER_SCALING holds that run's target scaling. A drawing gives the
    11 planform numbers, and iha.clip_hybrid.from_vector turns them into the planform the U-Net path would give, so the
    same physics and centre-of-gravity steps follow. There is no reading-quality gate: the gate scores the U-Net's
    segmentation, which this reader does not produce."""

    def __init__(self, weights: Path = READER_WEIGHTS, scaling: Path = READER_SCALING, threads: int = 4):
        from iha.end2end import clip_model
        torch.set_num_threads(threads)
        clip, self.prep = clip_model()
        self.model = PlanformCLIP(clip.visual, len(FIELDS), head="pooled")
        self.model.load_state_dict(torch.load(Path(weights), map_location="cpu"))
        self.model.eval()
        s = json.loads(Path(scaling).read_text(encoding="utf-8"))
        self.y_mu, self.y_sd = np.asarray(s["y_mu"], dtype=float), np.asarray(s["y_sd"], dtype=float)

    def vector(self, image) -> np.ndarray:
        """The 11 planform numbers (lengths divided by the wingspan) read from a drawing (a path or a PIL image)."""
        from PIL import Image
        if isinstance(image, Image.Image):
            img = image.convert("RGB")
        else:
            with Image.open(image) as im:       # closes the file
                img = im.convert("RGB")
        with torch.no_grad():
            v = self.model(self.prep(img).unsqueeze(0)).numpy()[0]
        return v.astype(float) * self.y_sd + self.y_mu

    def read(self, image) -> dict:
        """The planform with the wingspan set to 1, as iha.classical.scale_geometry expects it."""
        return from_vector(self.vector(image))


def _column(path: str, col: str, split: str, seed: int | None = None) -> dict:
    """id -> prediction from a saved CSV that has split (and seed) columns."""
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == split and (seed is None or int(r["seed"]) == seed):
                out[r["id"]] = float(r[col])
    return out


def run(data: Path, out: Path, seed: int = 0, blocks: int = 4, epochs: int = 30, patience: int = 5,
        batch: int = 32, style: str = "sketch", threads: int = 4, limit: int | None = None,
        n_boot: int = 5000, head: str = "pooled", select_only: bool = False, model_out: Path | None = None,
        from_model: Path | None = None, lpft: bool = False, wise_alpha: float = 1.0,
        wise_extra: tuple = ()) -> dict:
    """limit: use only the first records of each split (a quick check of the code, not a result).
    Variants (decision 48) are chosen without the test splits: select_only trains, scores the planform on the
    held-out training geometries and stops before any test record is read (model_out keeps the weights);
    from_model then evaluates the chosen variant without training it again. lpft and wise_alpha (decision 51): the
    head is first trained on the frozen tower (LP-FT), and the evaluated weights are wise_alpha of the way from that
    start to the fine-tuned end (WiSE-FT; 1.0 is LP-FT itself)."""
    from PIL import Image

    from iha.baselines import load, tail_height_ratio
    from iha.end2end import clip_model
    from iha.eval_claim import reduction
    from iha.stats import boot_ci, boot_ci_median
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    clip, prep = clip_model()
    train_recs = load(data, "train")
    z_ratio = tail_height_ratio(train_recs)
    first = {}
    for r in train_recs[:limit]:
        first.setdefault(r["images"][style], r)               # one sample per drawing
    draws = list(first.values())
    Y = targets(data, draws, style)
    ok = ~np.isnan(Y).any(axis=1)
    draws, Y = [d for d, o in zip(draws, ok) if o], Y[ok]
    g = np.array(sorted({d["geometry_id"] for d in draws}))
    hold = set(rng.choice(g, size=max(1, len(g) // 10), replace=False).tolist())
    va = np.array([d["geometry_id"] in hold for d in draws])
    y_mu, y_sd = Y[~va].mean(0), Y[~va].std(0) + 1e-9
    Ys = torch.tensor(((Y - y_mu) / y_sd).astype(np.float32))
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

    paths = [d["images"][style] for d in draws]
    fit_idx = np.nonzero(~va)[0]
    va_paths = [p for p, v in zip(paths, va) if v]
    best, best_ep, state, log, t0 = np.inf, -1, None, [], time.perf_counter()
    variant, train_epochs, saved = f"{head}_blocks{blocks}_epochs{epochs}", epochs, None
    if lpft:
        variant += "_lpft" + (f"_wise{wise_alpha:g}" if wise_alpha < 1 else "")
    if from_model is not None:                 # a variant chosen on the held-out training geometries
        state = torch.load(from_model, map_location="cpu")
        saved = json.loads((out / "variants" / f"{variant}_seed{seed}.json").read_text())
        best, best_ep, log, train_epochs = saved["holdout_planform_mae_standardised"], saved["best_epoch"], saved["log"], 0
        if "y_mu" in saved:                    # the weights only fit the target scaling they were trained with
            assert np.allclose(saved["y_mu"], y_mu) and np.allclose(saved["y_sd"], y_sd), \
                "target scaling differs from the selection run (other data, style or limit?)"
    lp, lp_state = None, None
    if lpft and from_model is None:            # decision 51: the head first, on the frozen tower
        lp = linear_probe(model, images, paths, Ys, fit_idx, np.nonzero(va)[0], rng)
        lp_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for ep in range(train_epochs):
        model.train()
        tot = 0.0
        for b in _batches(fit_idx, batch, rng):
            loss = nn.functional.mse_loss(model(images([paths[i] for i in b], True)), Ys[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        hold_mae = float(np.mean(np.abs((predict(va_paths) - Y[va]) / y_sd)))
        log.append({"epoch": ep, "train_mse": tot / len(fit_idx), "holdout_planform_mae_standardised": hold_mae,
                    "seconds": time.perf_counter() - t0})
        print(json.dumps(log[-1]), flush=True)
        if hold_mae < best - 1e-6:
            best, best_ep = hold_mae, ep
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= patience:
            break
    model.load_state_dict(state)
    ft_state = state
    train_seconds = saved["config"]["train_seconds"] if saved else time.perf_counter() - t0

    def finish(alpha: float) -> dict:
        """Evaluate and save the weights alpha of the way from the LP-FT start to the fine-tuned end (decision 51;
        1.0 is the fine-tuned end itself, the only choice without lpft)."""
        variant_a = (variant if alpha == wise_alpha else
                     f"{head}_blocks{blocks}_epochs{epochs}_lpft" + (f"_wise{alpha:g}" if alpha < 1 else ""))
        model.load_state_dict(interpolate(lp_state, ft_state, alpha) if lp_state is not None and alpha < 1
                              else ft_state)
        res = {"what": __doc__.split("\n\n")[0], "seed": seed, "style": style,
               "config": {"data": str(data), "targets": [f"{p}.{a}" if a else p for p, a in FIELDS],
                          "trainable_blocks": blocks, "epochs_max": epochs, "patience": patience, "batch": batch,
                          "lr_encoder": 1e-5, "lr_head": 1e-3, "augmentation": "affine: 5 deg, 3 %, 0.9-1.05",
                          "n_fit_drawings": int(len(fit_idx)), "n_holdout_drawings": int(va.sum()),
                          "n_unreadable_true_masks": int((~ok).sum()), "best_epoch": best_ep,
                          "holdout_planform_mae_standardised": best,
                          "train_seconds": train_seconds,
                          "tail_height_ratio_assumed": z_ratio, "bootstrap": "paired, clustered by geometry_id",
                          "bootstrap_resamples": n_boot,
                          "trainable_params": int(sum(p.numel() for p in enc) + sum(p.numel() for p in model.head_parameters())),
                          "head": head, "variant": variant_a, "lpft": lpft, "wise_alpha": alpha,
                          "linear_probe": {k: lp[k] for k in ("best_epoch", "holdout_planform_mae_standardised")}
                          if lp else None},
               "log": log, "splits": {}}
        if select_only:                            # no test record is read in this mode
            (out / "variants").mkdir(parents=True, exist_ok=True)
            (out / "variants" / f"{variant_a}_seed{seed}.json").write_text(json.dumps(
                {"variant": variant_a, "seed": seed, "holdout_planform_mae_standardised": best, "best_epoch": best_ep,
                 "y_mu": y_mu.tolist(), "y_sd": y_sd.tolist(), "style": style, "limit": limit,
                 "config": res["config"], "log": log}, indent=1, default=str))
            if model_out is not None:
                torch.save(model.state_dict(), model_out)
            return res
        rows = []
        for split in ("test", "ood"):
            recs = load(data, split)[:limit]
            uniq = sorted({r["images"][style] for r in recs})
            V_u = dict(zip(uniq, predict(uniq)))
            V = np.stack([V_u[r["images"][style]] for r in recs])
            m = margins(recs, V, z_ratio, style)
            y = np.array([r["static_margin"] for r in recs])
            groups = np.array([r["geometry_id"] for r in recs])
            x_np, x_cg, mac = (np.array([r[k] for r in recs]) for k in ("x_np", "x_cg", "mac"))
            base = Path(PRED_DIRS[seed]) / f"predictions_{split}_{style}.csv"
            cols = {}
            with open(base, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    cols[r["id"]] = (float(r["end2end"]), float(r["hybrid_unet_vlm"]))
            preds = {"clip_ft_hybrid_vlm": m["vlm"], "clip_ft_hybrid_formula": m["formula"],
                     "end2end_frozen": np.array([cols[r["id"]][0] for r in recs]),
                     "hybrid_unet_vlm": np.array([cols[r["id"]][1] for r in recs])}
            for name, path, col, s in (("end2end_finetuned", FT_E2E.format(seed=seed), "clip_finetuned", None),
                                       ("clip_hybrid_frozen_vlm", FROZEN_HYBRID, "clip_hybrid_vlm", seed)):
                c = _column(path, col, split, s)
                if all(r["id"] in c for r in recs):
                    preds[name] = np.array([c[r["id"]] for r in recs])
            err = {n: np.abs(p - y) * 100 for n, p in preds.items()}
            d = {n: {"sm_medae_pct_mac": float(np.median(e)), "sm_mae_pct_mac": float(e.mean()),
                     "sm_medae_95ci": boot_ci_median(e, np.random.default_rng(0), 2000, groups),
                     "sm_mae_95ci": boot_ci(e, np.random.default_rng(0), 2000, groups),
                     "stable_acc": float(((preds[n] > 0) == (y > 0)).mean())} for n, e in err.items()}
            main = err["clip_ft_hybrid_vlm"]
            d["clip_ft_hybrid_vlm"]["reduction_vs"] = {
                other: reduction(main, err[other], np.random.default_rng(0), n_boot, groups)
                for other in ("end2end_frozen", "end2end_finetuned", "clip_hybrid_frozen_vlm") if other in err}
            d["hybrid_unet_vlm"]["reduction_vs_clip_ft_hybrid_vlm"] = reduction(err["hybrid_unet_vlm"], main,
                                                                               np.random.default_rng(0), n_boot, groups)
            # how well the fine-tuned CLIP reads the planform (true values from the record)
            d["perception"] = {"mac_rel_error_median_pct": float(np.median(np.abs(m["mac"] / mac - 1)) * 100),
                               "np_error_median_pct_mac": float(np.median(np.abs(m["x_np_vlm"] - x_np) / mac) * 100),
                               "np_bias_median_pct_mac": float(np.median((m["x_np_vlm"] - x_np) / mac) * 100),
                               "cg_error_median_pct_mac": float(np.median(np.abs(m["x_cg"] - x_cg) / mac) * 100)}
            res["splits"][split] = {"n": len(recs), "paired_with": str(base), **d}
            rows += [[split, r["id"], r["geometry_id"], r["static_margin"], a, b, c_, n_, g_]
                     for r, a, b, c_, n_, g_ in zip(recs, m["vlm"], m["formula"], m["x_np_vlm"], m["x_cg"], m["mac"])]
        out.mkdir(parents=True, exist_ok=True)
        tag = "" if variant_a == "pooled_blocks4_epochs30" else f"_{variant_a}"
        with open(out / f"predictions_{style}_seed{seed}{tag}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["split", "id", "geometry_id", "static_margin", "clip_ft_hybrid_vlm", "clip_ft_hybrid_formula",
                        "clip_ft_hybrid:x_np_vlm", "clip_ft_hybrid:x_cg", "clip_ft_hybrid:mac"])
            w.writerows(rows)
        (out / f"summary_{style}_seed{seed}{tag}.json").write_text(json.dumps(res, indent=1, default=str))
        return res

    res_main = finish(wise_alpha)
    for alpha in wise_extra:                   # more WiSE-FT points from the same training (decision 51)
        finish(alpha)
    return res_main


def rescore(out: Path, seed: int, style: str = "sketch", variant: str = "pooled_blocks4_epochs30") -> dict:
    """Recompute the error intervals of a saved run from its predictions: the runs of 17 December stored the mean's
    interval (stats.boot_ci) under the median's name; now "sm_medae_95ci" is the median's and "sm_mae_95ci" the
    mean's. Medians, accuracies and reductions are unchanged (they were right)."""
    from iha.stats import boot_ci, boot_ci_median
    tag = "" if variant == "pooled_blocks4_epochs30" else f"_{variant}"   # as run() names its files
    f = out / f"summary_{style}_seed{seed}{tag}.json"
    res = json.loads(f.read_text())
    own = {}
    with open(out / f"predictions_{style}_seed{seed}{tag}.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            own[(r["split"], r["id"])] = r
    for split, d in res["splits"].items():
        ids = [k[1] for k in own if k[0] == split]
        rows = [own[(split, i)] for i in ids]
        y = np.array([float(r["static_margin"]) for r in rows])
        groups = np.array([r["geometry_id"] for r in rows])
        base = {}
        with open(Path(PRED_DIRS[seed]) / f"predictions_{split}_{style}.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                base[r["id"]] = r
        cols = {"clip_ft_hybrid_vlm": [float(r["clip_ft_hybrid_vlm"]) for r in rows],
                "clip_ft_hybrid_formula": [float(r["clip_ft_hybrid_formula"]) for r in rows],
                "end2end_frozen": [float(base[i]["end2end"]) for i in ids],
                "hybrid_unet_vlm": [float(base[i]["hybrid_unet_vlm"]) for i in ids]}
        for name, path, col, s in (("end2end_finetuned", FT_E2E.format(seed=seed), "clip_finetuned", None),
                                   ("clip_hybrid_frozen_vlm", FROZEN_HYBRID, "clip_hybrid_vlm", seed)):
            c = _column(path, col, split, s)
            if all(i in c for i in ids):
                cols[name] = [c[i] for i in ids]
        for name, p in cols.items():
            e = np.abs(np.array(p) - y) * 100
            assert abs(float(np.median(e)) - d[name]["sm_medae_pct_mac"]) < 1e-9, (split, name)
            d[name]["sm_medae_95ci"] = boot_ci_median(e, np.random.default_rng(0), 2000, groups)
            d[name]["sm_mae_95ci"] = boot_ci(e, np.random.default_rng(0), 2000, groups)
    res["intervals_rescored"] = "17 December 2026: sm_medae_95ci is the median's interval, sm_mae_95ci the mean's"
    f.write_text(json.dumps(res, indent=1, default=str))
    return res


def main():
    ap = argparse.ArgumentParser(description="Fine-tuned CLIP reads the planform; the physics computes the margin.")
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--out", default="results/clip_ft_hybrid_v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first records of each split only (code check)")
    ap.add_argument("--rescore", action="store_true", help="only recompute the intervals of a saved run")
    ap.add_argument("--head", default="pooled", choices=("pooled", "tokens", "attn"))
    ap.add_argument("--lpft", action="store_true", help="LP-FT: the head first on the frozen tower (decision 51)")
    ap.add_argument("--wise-alpha", type=float, default=1.0, help="with --lpft: WiSE-FT weights (1.0 = LP-FT)")
    ap.add_argument("--wise-extra", type=float, nargs="*", default=[],
                    help="with --lpft: also evaluate and save these WiSE-FT points from the same training")
    ap.add_argument("--select-only", action="store_true",
                    help="train and score on held-out training geometries only; read no test record")
    ap.add_argument("--model-out", default=None, help="with --select-only: keep the weights here (not in git)")
    ap.add_argument("--from-model", default=None, help="evaluate saved weights of a chosen variant")
    a = ap.parse_args()
    if a.rescore:
        rescore(Path(a.out), a.seed, variant=f"{a.head}_blocks{a.blocks}_epochs{a.epochs}")
        return
    r = run(Path(a.data), Path(a.out), a.seed, a.blocks, a.epochs, threads=a.threads, limit=a.limit, head=a.head,
            select_only=a.select_only, model_out=Path(a.model_out) if a.model_out else None,
            from_model=Path(a.from_model) if a.from_model else None, lpft=a.lpft, wise_alpha=a.wise_alpha,
            wise_extra=tuple(a.wise_extra) if a.lpft else ())
    if a.select_only:
        print(json.dumps({"holdout_planform_mae_standardised": r["config"]["holdout_planform_mae_standardised"],
                          "best_epoch": r["config"]["best_epoch"]}))
        return
    print(json.dumps({s: {k: v["sm_medae_pct_mac"] for k, v in d.items() if isinstance(v, dict) and
                          "sm_medae_pct_mac" in v} for s, d in r["splits"].items()}, indent=1))


if __name__ == "__main__":
    main()
