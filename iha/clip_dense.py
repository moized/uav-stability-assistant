"""Dense CLIP planform reader: multilayer ViT tokens -> mask -> existing physics.

Draft by GPT-6.3 Astra (19 Dec 2026), revised by Claude after the model's review (rounds E and F): ln_post and proj
frozen, at most 25 epochs with patience counted from epoch 10, checkpoint key = (unreadable share, median |MAC
error|, held-out segmentation loss), per-class IoU and MAC errors logged, per-record outer predictions kept.
Decision 54 (19 Dec): run during the submission week as the Astra loop's first round. clip_reader trains on the
range split's inner part and scores the outer part (training data only); final_test, only for a method that passes
the range-split criterion, trains once on all training geometries (10 % held out for checkpoint selection, as the
scalar reader's final test) and scores the test and out-of-distribution splits once.

Run: python -m iha.clip_dense --data data/iha_v1 --out results/clip_dense_v1 --seed 0
     python -m iha.clip_dense --data data/iha_v1 --out results/clip_dense_final_v1 --seed 0 --final
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from iha import segment
from iha.clip_finetune import _batches, trainable_tail
from iha.clip_hybrid import from_vector, targets, to_vector
from iha.eval_range_split import STYLE, _parts, _score
from iha.render import CLASSES

SIZE = 256
TAPS = (3, 6, 9, 12)
N_CLASSES = len(CLASSES)
INF = float("inf")


def _conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(4, cout), nn.GELU())


class DenseCLIP(nn.Module):
    """Read intermediate residual-block outputs without reimplementing open_clip."""

    def __init__(self, visual: nn.Module, channels: int = 48):
        super().__init__()
        self.visual = visual
        self.grid = tuple(visual.grid_size)
        width = visual.transformer.width
        self.projections = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels), nn.GELU())
            for _ in TAPS
        ])
        self.decoder = nn.Sequential(
            _conv(4 * channels, 96),                         # 7 x 7
            nn.Conv2d(96, 64 * 4, 1), nn.PixelShuffle(2),   # 14
            _conv(64, 64),
            nn.Conv2d(64, 48 * 4, 1), nn.PixelShuffle(2),   # 28
            _conv(48, 48),
            nn.Conv2d(48, 24 * 4, 1), nn.PixelShuffle(2),   # 56
            _conv(24, 24),
            nn.Conv2d(24, 12 * 4, 1), nn.PixelShuffle(2),   # 112
            _conv(12, 12),
            nn.Conv2d(12, N_CLASSES, 1),
        )

    def head_parameters(self):
        return [*self.projections.parameters(), *self.decoder.parameters()]

    def _tokens(self, x):
        blocks = self.visual.transformer.resblocks
        outputs = {}

        def capture(k):
            def hook(module, inputs, output):
                outputs[k] = output
            return hook

        handles = []
        try:
            for k in TAPS:
                handles.append(blocks[k - 1].register_forward_hook(capture(k)))
            self.visual(x)
        finally:
            for h in handles:
                h.remove()

        n = self.grid[0] * self.grid[1] + 1
        tokens = []
        for k in TAPS:
            t = outputs[k]
            # open_clip versions differ in sequence-first vs batch-first layout.
            if t.ndim != 3:
                raise ValueError(f"Unexpected token shape: {t.shape}")
            if x.shape[0] == n:
                attn = getattr(blocks[k - 1], "attn", None)
                if not hasattr(attn, "batch_first"):
                    raise ValueError("Ambiguous token layout; use a batch other than 50")
                if not attn.batch_first:
                    t = t.transpose(0, 1)
            elif t.shape[:2] == (n, x.shape[0]):
                t = t.transpose(0, 1)
            if t.shape[:2] != (x.shape[0], n):
                raise ValueError(f"Expected {n} tokens per image, got {t.shape}")
            tokens.append(t[:, 1:])                         # discard CLS
        return tokens

    def forward(self, x):
        maps = []
        for proj, tok in zip(self.projections, self._tokens(x)):
            z = proj(tok).transpose(1, 2)
            maps.append(z.reshape(x.shape[0], -1, *self.grid))
        logits = self.decoder(torch.cat(maps, dim=1))
        return F.interpolate(logits, size=(SIZE, SIZE), mode="bilinear",
                             align_corners=False)


def configure_trainable(model: DenseCLIP, blocks: int = 8) -> list:
    """The last `blocks` transformer blocks train; ln_post and proj, which the dense taps do not use, stay frozen."""
    enc = trainable_tail(model.visual, blocks)
    for p in model.visual.ln_post.parameters():
        p.requires_grad_(False)
    model.visual.proj.requires_grad_(False)
    return [p for p in enc if p.requires_grad]


def selection_key(coverage: float, mac_err: float | None, val_loss: float) -> tuple:
    """Smaller is better: the unreadable share first, then the median |MAC error|, then the segmentation loss."""
    return (1.0 - coverage, INF if mac_err is None else mac_err, val_loss)


def should_stop(ep: int, best_ep: int, min_epochs: int, patience: int) -> bool:
    """Patience counts only from the minimum number of epochs on (round F)."""
    return ep - max(best_ep, min_epochs - 1) >= patience


def mac_rel_errors(pred: list, records: list) -> np.ndarray:
    """Absolute relative MAC error in percent against the record's physical MAC, as in _score (round F)."""
    return np.array([100 * abs(from_vector(v)["wing"].mac() * r["span"] / r["mac"] - 1)
                     for v, r in zip(pred, records) if v is not None])


def class_iou(pred: np.ndarray, true: np.ndarray) -> list:
    """IoU of each class over stacks of class maps (None when a class is absent from both: strict JSON)."""
    out = []
    for c in range(N_CLASSES):
        p, t = pred == c, true == c
        union = int((p | t).sum())
        out.append(float((p & t).sum() / union) if union else None)
    return out


def segmentation_loss(logits, y):
    """Weighted cross-entropy as in segment.train, plus foreground soft Dice."""
    weights = logits.new_tensor([0.2, 1.0, 1.0, 1.5, 2.0])
    ce = F.cross_entropy(logits, y, weight=weights)
    p = logits.softmax(1)[:, 1:]
    labels = torch.arange(1, N_CLASSES, device=y.device)[None, :, None, None]
    truth = (y[:, None] == labels).to(p.dtype)
    dims = (0, 2, 3)
    dice = (2 * (p * truth).sum(dims) + 1) / (p.sum(dims) + truth.sum(dims) + 1)
    return ce + 1 - dice.mean()


def _paired_affine(image, mask, rng, longitudinal: float = 1.0):
    """One inverse affine map for both PIL images, on the same 256 px canvas. longitudinal < 1 compresses the
    nose-to-tail axis (rows) before the rotation, the span kept (round 2, Astra G): a thinner, higher aspect-ratio
    drawing made from a training drawing. PIL maps output to input coordinates, so the second row is divided."""
    angle = np.deg2rad(rng.uniform(-5, 5))
    scale = rng.uniform(0.9, 1.05)
    dx, dy = rng.uniform(-0.03, 0.03, 2) * SIZE
    a, b = np.cos(angle) / scale, np.sin(angle) / scale
    c = SIZE / 2
    if longitudinal == 1.0:                       # round 1's matrix, bit for bit
        matrix = (a, b, c - a * (c + dx) - b * (c + dy),
                  -b, a, c + b * (c + dx) - a * (c + dy))
    else:
        matrix = (a, b, c - a * (c + dx) - b * (c + dy),
                  -b / longitudinal, a / longitudinal, c + (b * (c + dx) - a * (c + dy)) / longitudinal)
    im = image.transform(image.size, Image.AFFINE, matrix, Image.BILINEAR,
                         fillcolor=(255, 255, 255))
    m = mask.transform(mask.size, Image.AFFINE, matrix, Image.NEAREST, fillcolor=0)
    return im, m


def _image(path):
    with Image.open(path) as im:
        return im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)


def _training_pairs(data, draws):
    # load_mask uses segment.SIZE; restore it even if a mask cannot be read.
    previous = segment.SIZE
    segment.set_size(SIZE)
    try:
        pairs = []
        for r in draws:
            im = _image(data / r["images"][STYLE])
            m = segment.load_mask(data / r["masks"][STYLE]).numpy()
            if m.ndim != 2 or m.min() < 0 or m.max() >= N_CLASSES:
                raise ValueError(f"Invalid class mask: {r['masks'][STYLE]}")
            pairs.append((im, Image.fromarray(m.astype(np.uint8))))
        return pairs
    finally:
        segment.set_size(previous)


def _read(cls):
    g = segment.geometry_from_classes(cls)
    if g is None:
        return None
    v = to_vector(g)
    return v if np.isfinite(v).all() else None


@torch.no_grad()
def _predict(model, images, prep, batch, keep_maps: bool = False):
    """Planform readings (None when unreadable) and, with keep_maps, the class maps."""
    model.eval()
    reads, maps = [], []
    for i in range(0, len(images), batch):
        x = torch.stack([prep(im) for im in images[i:i + batch]])
        classes = model(x).argmax(1).numpy().astype(np.uint8)
        reads.extend(_read(cls) for cls in classes)
        if keep_maps:
            maps.append(classes)
    return (reads, np.concatenate(maps)) if keep_maps else reads


@torch.no_grad()
def _validate(model, pairs, idx, prep, batch):
    """Readings, class maps and the mean segmentation loss of the held-out drawings from one forward pass each."""
    model.eval()
    reads, maps, loss = [], [], 0.0
    for i in range(0, len(idx), batch):
        b = idx[i:i + batch]
        logits = model(torch.stack([prep(pairs[j][0]) for j in b]))
        y = torch.from_numpy(np.stack([np.asarray(pairs[j][1]) for j in b])).long()
        loss += segmentation_loss(logits, y).item() * len(b)
        classes = logits.argmax(1).numpy().astype(np.uint8)
        reads.extend(_read(c) for c in classes)
        maps.append(classes)
    return reads, np.concatenate(maps), loss / len(idx)


def _fit(data: Path, fit: list, seed: int, epochs: int, min_epochs: int, patience: int, batch: int,
         threads: int, budget_minutes: float, t0: float, compress: float | None = None):
    """Train on the readable drawings of `fit`, 10 % of its geometries held out for checkpoint selection.
    compress (round 2): half of the training drawings are compressed along the nose-to-tail axis by a factor drawn
    from [compress, 1], from a separate random stream so that batches and affine draws pair with round 1.
    Returns the model at the selected epoch, CLIP's preprocessing and the training record."""
    from iha.baselines import tail_height_ratio
    from iha.end2end import clip_model

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    shape_rng = np.random.default_rng([seed, 54, 2])
    z_ratio = tail_height_ratio(fit)
    first = {}
    for r in fit:
        first.setdefault(r["images"][STYLE], r)
    draws = list(first.values())
    Y = targets(data, draws, STYLE)
    ok = np.isfinite(Y).all(axis=1)
    draws, Y = [r for r, o in zip(draws, ok) if o], Y[ok]
    groups = np.array(sorted({r["geometry_id"] for r in draws}))
    if len(groups) < 2:
        raise ValueError("Need at least two readable training geometries")
    hold = set(rng.choice(groups, max(1, len(groups) // 10), replace=False).tolist())
    va = np.array([r["geometry_id"] in hold for r in draws])
    tr_idx, va_idx = np.flatnonzero(~va), np.flatnonzero(va)
    y_sd = Y[~va].std(0) + 1e-9

    clip, prep = clip_model()
    model = DenseCLIP(clip.visual).cpu().float()
    del clip
    enc = configure_trainable(model, 8)
    opt = torch.optim.AdamW([
        {"params": enc, "lr": 1e-5, "weight_decay": 0.05},
        {"params": model.head_parameters(), "lr": 1e-3, "weight_decay": 1e-4},
    ])
    pairs = _training_pairs(data, draws)
    va_masks = np.stack([np.asarray(pairs[i][1]) for i in va_idx])
    best_key, best_ep, state, log = None, -1, None, []
    stop_reason = "epochs"
    for ep in range(epochs):
        start = time.perf_counter()
        model.train()
        total = 0.0
        for b in _batches(tr_idx, batch, rng):
            aug = []
            for i in b:
                f = 1.0
                if compress is not None and shape_rng.random() < 0.5:
                    f = shape_rng.uniform(compress, 1.0)
                aug.append(_paired_affine(*pairs[i], rng, longitudinal=f))
            x = torch.stack([prep(im) for im, _ in aug])
            y = torch.from_numpy(np.stack([np.asarray(m) for _, m in aug])).long()
            opt.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)

        pred, maps, val_loss = _validate(model, pairs, va_idx, prep, batch)
        valid = np.array([v is not None for v in pred])
        coverage = float(valid.mean())
        mae = None
        if valid.any():
            V = np.stack([v for v in pred if v is not None])
            mae = float(np.abs((V - Y[va][valid]) / y_sd).mean())
        mac_err = mac_rel_errors(pred, [draws[i] for i in va_idx])
        med = float(np.median(mac_err)) if mac_err.size else None
        key = selection_key(coverage, med, val_loss)
        elapsed = time.perf_counter() - t0
        log.append({"epoch": ep, "train_loss": total / len(tr_idx), "val_loss": val_loss,
                    "holdout_coverage": coverage, "holdout_readable": int(valid.sum()),
                    "mac_rel_error_median_pct": med,
                    "mac_rel_error_p90_pct": float(np.percentile(mac_err, 90)) if mac_err.size else None,
                    "iou_per_class": class_iou(maps, va_masks),
                    "holdout_planform_mae_standardised": mae, "seconds": elapsed})
        print(json.dumps(log[-1]), flush=True)
        if best_key is None or key < best_key:
            best_key, best_ep = key, ep
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif should_stop(ep, best_ep, min_epochs, patience):
            stop_reason = "patience"
            break
        duration = time.perf_counter() - start
        if budget_minutes > 0 and elapsed + duration > 60 * budget_minutes:
            stop_reason = "time_budget"
            break

    model.load_state_dict(state)
    del state, opt, pairs
    return model, prep, {"best_epoch": best_ep, "log": log, "stop_reason": stop_reason, "y_sd": y_sd,
                         "tail_height_ratio": z_ratio, "n_fit_drawings": len(tr_idx),
                         "n_holdout_drawings": len(va_idx), "n_unreadable_true_masks": int((~ok).sum())}


def _check(epochs, patience, batch, threads):
    if min(epochs, patience, batch, threads) < 1:
        raise ValueError("epochs, patience, batch and threads must be positive")


def design_name(compress: float | None) -> str:
    return "clip_dense_blocks8" + ("" if compress is None else f"_compress{compress:g}")


def clip_reader(data: Path, sp: dict, seed: int = 0, epochs: int = 25, min_epochs: int = 10,
                patience: int = 6, batch: int = 8, threads: int = 4,
                limit: int | None = None, budget_minutes: float = 60, compress: float | None = None,
                model_out: Path | None = None) -> dict:
    _check(epochs, patience, batch, threads)
    t0 = time.perf_counter()
    fit, ev = _parts(data, sp, limit)
    if set(sp["inner"]) & set(sp["outer"]):
        raise ValueError("Overlapping geometry IDs")
    if {r["images"][STYLE] for r in fit} & {r["images"][STYLE] for r in ev}:
        raise ValueError("Overlapping drawing paths")
    if not fit or not ev:
        raise ValueError("Empty inner or outer split")
    model, prep, tr = _fit(data, fit, seed, epochs, min_epochs, patience, batch, threads, budget_minutes, t0,
                           compress)
    if model_out is not None:
        model_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_out)
    log, best_ep, y_sd, z_ratio = tr["log"], tr["best_epoch"], tr["y_sd"], tr["tail_height_ratio"]
    paths = sorted({r["images"][STYLE] for r in ev})
    reads = dict(zip(paths, _predict(model, [_image(data / p) for p in paths], prep, batch)))
    kept = [r for r in ev if reads[r["images"][STYLE]] is not None]
    outer_predictions = [{"id": r["id"], "geometry_id": r["geometry_id"],
                          "planform": None if reads[r["images"][STYLE]] is None
                          else [float(x) for x in reads[r["images"][STYLE]]]} for r in ev]
    res = {"design": design_name(compress), "seed": seed, "best_epoch": best_ep,
           "inner_holdout_planform_mae_standardised": log[best_ep]["holdout_planform_mae_standardised"],
           "train_seconds": time.perf_counter() - t0, "tail_height_ratio_inner": z_ratio,
           "log": log, "coverage": len(kept) / len(ev), "outer": None, "stop_reason": tr["stop_reason"],
           "outer_predictions": outer_predictions,
           "config": {"epochs_max": epochs, "min_epochs": min_epochs, "patience": patience, "batch": batch,
                      "budget_minutes": budget_minutes, "taps": list(TAPS), "trainable_blocks": 8,
                      "compress": compress}}
    if kept:
        V = np.stack([reads[r["images"][STYLE]] for r in kept])
        res["outer"] = _score(kept, V, targets(data, kept, STYLE), y_sd, z_ratio)
    return res


UNREADABLE = 1e6        # % MAC: an unreadable drawing counts as the largest error in median-based statistics
SCALAR = "results/clip_ft_hybrid_v1/predictions_sketch_seed{seed}_pooled_blocks8_epochs30.csv"
FIELD_NAMES = ["fus_len"] + [f"{p}.{a}" for p in ("wing", "htail")
                             for a in ("x_le_root", "chord_root", "x_le_tip", "chord_tip", "semi_span")]


def _comparators(recs: list, seed: int) -> tuple[str, dict]:
    """The saved static margins of the other methods for these records, same seed: the frozen end-to-end model and
    the U-Net hybrid (always), the scalar CLIP reader (required, complete and finite), the fine-tuned end-to-end
    model (when complete)."""
    from iha.clip_finetune import PRED_DIRS
    from iha.clip_ft_hybrid import FT_E2E, _column
    split = recs[0]["split"]
    base = Path(PRED_DIRS[seed]) / f"predictions_{split}_{STYLE}.csv"
    cols = {}
    with open(base, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cols[r["id"]] = (float(r["end2end"]), float(r["hybrid_unet_vlm"]))
    preds = {"end2end_frozen": np.array([cols[r["id"]][0] for r in recs]),
             "hybrid_unet_vlm": np.array([cols[r["id"]][1] for r in recs])}
    for name, path, col in (("clip_scalar_reader_vlm", SCALAR.format(seed=seed), "clip_ft_hybrid_vlm"),
                            ("end2end_finetuned", FT_E2E.format(seed=seed), "clip_finetuned")):
        c = _column(path, col, split)
        if name == "clip_scalar_reader_vlm" and not all(r["id"] in c and np.isfinite(c[r["id"]]) for r in recs):
            raise ValueError(f"Missing or non-finite scalar-reader predictions: {path}, {split}")
        if all(r["id"] in c for r in recs):
            preds[name] = np.array([c[r["id"]] for r in recs])
    return str(base), preds


def final_test(data: Path, seed: int = 0, epochs: int = 25, min_epochs: int = 10, patience: int = 6,
               batch: int = 8, threads: int = 4, limit: int | None = None, budget_minutes: float = 60,
               n_boot: int = 5000, compress: float | None = None,
               model_out: Path | None = None) -> tuple[dict, list]:
    """Decision 54 (3): train once on all training geometries and score the test and out-of-distribution splits
    once, paired record by record with the scalar CLIP reader, the U-Net hybrid and the end-to-end models of the
    same seed. Returns the summary and the per-record rows."""
    from iha.baselines import load
    from iha.clip_hybrid import margins
    from iha.eval_claim import reduction
    from iha.stats import boot_ci, boot_ci_median

    _check(epochs, patience, batch, threads)
    if limit is not None:
        raise ValueError("The final test is all or nothing: no --limit (check code on the range split)")
    t0 = time.perf_counter()
    train = load(data, "train")
    evals = {split: load(data, split) for split in ("test", "ood")}
    for split, recs in evals.items():          # the evaluation splits never reach training or selection
        if {r["geometry_id"] for r in train} & {r["geometry_id"] for r in recs}:
            raise ValueError(f"Training and {split} geometries overlap")
        if {r["images"][STYLE] for r in train} & {r["images"][STYLE] for r in recs}:
            raise ValueError(f"Training and {split} drawings overlap")
    others = {split: _comparators(recs, seed) for split, recs in evals.items()}   # fail before training
    model, prep, tr = _fit(data, train, seed, epochs, min_epochs, patience, batch, threads, budget_minutes, t0,
                           compress)
    train_seconds = time.perf_counter() - t0
    if model_out is not None:                  # the trained reader, for the assistant and the demo
        model_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_out)
    z_ratio = tr["tail_height_ratio"]
    res = {"what": "Dense CLIP reader, final test (decision 54): trained on all training geometries, scored once",
           "design": design_name(compress), "seed": seed, "style": STYLE,
           "config": {"data": str(data), "epochs_max": epochs, "min_epochs": min_epochs, "patience": patience,
                      "batch": batch, "budget_minutes": budget_minutes, "taps": list(TAPS), "trainable_blocks": 8,
                      "compress": compress, "model_out": None if model_out is None else str(model_out),
                      "best_epoch": tr["best_epoch"], "stop_reason": tr["stop_reason"],
                      "n_fit_drawings": tr["n_fit_drawings"], "n_holdout_drawings": tr["n_holdout_drawings"],
                      "n_unreadable_true_masks": tr["n_unreadable_true_masks"], "train_seconds": train_seconds,
                      "tail_height_ratio_assumed": z_ratio, "bootstrap": "paired, clustered by geometry_id",
                      "bootstrap_ci_resamples": 2000, "bootstrap_reduction_resamples": n_boot,
                      "unreadable": f"counts as {UNREADABLE:g} % MAC in medians; excluded from means"},
           "log": tr["log"], "splits": {}}
    rows = []
    for split, recs in evals.items():
        uniq = sorted({r["images"][STYLE] for r in recs})
        reads = dict(zip(uniq, _predict(model, [_image(data / p) for p in uniq], prep, batch)))
        ok = np.array([reads[r["images"][STYLE]] is not None for r in recs])
        kept = [r for r, o in zip(recs, ok) if o]
        y = np.array([r["static_margin"] for r in recs])
        groups = np.array([r["geometry_id"] for r in recs])
        sm_vlm, sm_f = np.full(len(recs), np.nan), np.full(len(recs), np.nan)
        m = None
        if kept:
            V = np.stack([reads[r["images"][STYLE]] for r in kept])
            m = margins(kept, V, z_ratio, STYLE)
            sm_vlm[ok], sm_f[ok] = m["vlm"], m["formula"]
        base, preds = others[split]
        err = {n: np.abs(p - y) * 100 for n, p in preds.items()}
        e_dense = np.where(ok, np.abs(sm_vlm - y) * 100, UNREADABLE)
        d = {"n": len(recs), "n_unreadable": int((~ok).sum()), "paired_with": base,
             "clip_dense_vlm": {
                 "sm_medae_pct_mac": float(np.median(e_dense)),
                 "sm_medae_95ci": boot_ci_median(e_dense, np.random.default_rng(0), 2000, groups),
                 "sm_mae_pct_mac_readable": float(e_dense[ok].mean()) if ok.any() else None,
                 "sm_medae_pct_mac_formula_readable": float(np.median(np.abs(sm_f[ok] - y[ok]) * 100))
                 if ok.any() else None,
                 "stable_acc_readable": float(((sm_vlm[ok] > 0) == (y[ok] > 0)).mean()) if ok.any() else None,
                 "reduction_vs": {n: reduction(e_dense, e, np.random.default_rng(0), n_boot, groups)
                                  for n, e in err.items()}}}
        for n, e in err.items():
            d[n] = {"sm_medae_pct_mac": float(np.median(e)), "sm_mae_pct_mac": float(e.mean()),
                    "sm_medae_95ci": boot_ci_median(e, np.random.default_rng(0), 2000, groups),
                    "sm_mae_95ci": boot_ci(e, np.random.default_rng(0), 2000, groups),
                    "stable_acc": float(((preds[n] > 0) == (y > 0)).mean())}
        if kept:                                   # how the dense reader reads the planform (readable drawings)
            x_np, x_cg, mac = (np.array([r[k] for r in kept]) for k in ("x_np", "x_cg", "mac"))
            E = (V - targets(data, kept, STYLE)) * 100
            d["perception"] = {
                "mac_rel_error_median_pct": float(np.median(np.abs(m["mac"] / mac - 1)) * 100),
                "np_error_median_pct_mac": float(np.median(np.abs(m["x_np_vlm"] - x_np) / mac) * 100),
                "np_bias_median_pct_mac": float(np.median((m["x_np_vlm"] - x_np) / mac) * 100),
                "cg_error_median_pct_mac": float(np.median(np.abs(m["x_cg"] - x_cg) / mac) * 100),
                "planform_medae_pct_span": dict(zip(FIELD_NAMES, np.nanmedian(np.abs(E), 0).tolist())),
                "planform_bias_pct_span": dict(zip(FIELD_NAMES, np.nanmedian(E, 0).tolist()))}
        res["splits"][split] = d
        it = iter(range(len(kept)))
        for r, o, a, b in zip(recs, ok, sm_vlm, sm_f):
            j = next(it) if o else None
            rows.append([split, r["id"], r["geometry_id"], r["static_margin"],
                         *(["", "", "", "", ""] if j is None else
                           [a, b, m["x_np_vlm"][j], m["x_cg"][j], m["mac"][j]])])
    return res, rows


DENSE_WEIGHTS = Path("weights/clip_dense_blocks8_final_seed0.pt")


class DenseReader:
    """The dense CLIP reader as the assistant's perception (decision 54): the reader of the final test (seed 0,
    trained on all training geometries; 353 MB, not in git, written by --final). It gives a class map like the
    U-Net's, so the same measurement (segment.geometry_from_classes) and the same reading-quality gate apply."""

    def __init__(self, weights: Path = DENSE_WEIGHTS, threads: int = 4):
        import logging

        import open_clip

        from iha.end2end import CLIP_NAME, QUICK_GELU
        torch.set_num_threads(threads)
        # The saved state holds every weight of the image tower and the decoder, so CLIP's architecture is built
        # without its pre-trained weights (no download; the same preprocessing, OpenAI's image mean and standard
        # deviation). Checked on 15 drawings: the same class maps and logits as with the downloaded weights loaded first.
        logging.disable(logging.WARNING)        # open_clip warns that the model starts from random weights
        try:
            clip, _, self.prep = open_clip.create_model_and_transforms(CLIP_NAME, pretrained=None,
                                                                       force_quick_gelu=QUICK_GELU)
        finally:
            logging.disable(logging.NOTSET)
        self.model = DenseCLIP(clip.visual).cpu().float()
        del clip
        self.model.load_state_dict(torch.load(Path(weights), map_location="cpu"))   # strict: every weight replaced
        self.model.eval()

    def classes(self, image) -> np.ndarray:
        """The 256 px class map of a drawing (a path or a PIL image), nose up."""
        if isinstance(image, Image.Image):
            img = image.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        else:
            img = _image(image)
        with torch.no_grad():
            return self.model(self.prep(img)[None]).argmax(1)[0].numpy().astype(np.uint8)


REAL_GOOD_MAC = 15.0   # % : a reading counts as right when the MAC is within 15 % (iha.real_examples.GOOD_MAC)


def real_drawings(weights: Path, earlier_dir: Path, heldout_dir: Path, threads: int = 4) -> dict:
    """The dense reader on the nine real top views of the perception stage (decisions 22, 26 and 36): the three
    held-out drawings and the six earlier ones, scored by iha.real_examples.perception_check exactly as the U-Net
    was (MAC and neutral-point errors against each drawing's published geometry). The drawings must be the ones
    scored before: their hashes are checked against results/real_v4/perception_dr.json."""
    import hashlib

    from iha import real_examples as rx
    from iha.end2end import clip_model
    torch.set_num_threads(threads)
    clip, prep = clip_model()
    model = DenseCLIP(clip.visual).cpu().float()
    del clip
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    saved = json.loads(Path("results/real_v4/perception_dr.json").read_text(encoding="utf-8"))
    sets = {"heldout": [(k, v["spec"], heldout_dir / f"{k.lower().replace(' ', '_')}.png")
                        for k, v in rx.HELDOUT_DRAWINGS.items()],
            "earlier": [(k, spec, earlier_dir / f) for k, (spec, f) in rx.EARLIER_DRAWINGS.items()]}
    out = {"_about": {"weights": str(weights), "scored_by": "iha.real_examples.perception_check",
                      "good_reading": f"|MAC error| < {REAL_GOOD_MAC} %",
                      "compare_with": "results/real_v4/perception_dr.json (U-Net before and after domain "
                                      "randomisation, classical reader)"}}
    for name, items in sets.items():
        out[name] = {}
        for key, spec, img in items:
            if hashlib.sha256(img.read_bytes()).hexdigest() != saved[name][key]["image_sha256"]:
                raise ValueError(f"{img} is not the drawing scored in results/real_v4")
            with torch.no_grad():
                cls = model(prep(_image(img))[None]).argmax(1)[0].numpy().astype(np.uint8)
            r = rx.perception_check(img, getattr(rx, spec), classes=cls)
            out[name][key] = {"clip_dense": r["read"]["unet"], "truth": r["truth"]}
        reads = [v["clip_dense"] for v in out[name].values()]
        ok = [x for x in reads if x is not None]
        out[name]["_summary"] = {
            "good": sum(abs(x["mac_error_pct"]) < REAL_GOOD_MAC for x in ok),
            "within_30_pct": sum(abs(x["mac_error_pct"]) < 30 for x in ok), "read": len(ok), "of": len(reads),
            "mac_error_abs_median": float(np.median([abs(x["mac_error_pct"]) for x in ok])) if ok else None,
            "np_error_abs_median": float(np.median([abs(x["np_error_pct_mac"]) for x in ok])) if ok else None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--out", type=Path, default=Path("results/clip_dense_v1"))
    ap.add_argument("--split", type=Path, default=Path("results/range_split_v1/split.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--min-epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--budget-minutes", type=float, default=60, help="Soft training budget; 0 disables")
    ap.add_argument("--compress", type=float, default=None,
                    help="round 2: compress half of the training drawings nose to tail by a factor in [x, 1]")
    ap.add_argument("--model-out", type=Path, default=None,
                    help="where to save the trained reader (final test default: weights/<design>_final_seed<S>.pt; "
                         "range split: not saved unless given)")
    ap.add_argument("--real-drawings", nargs=2, type=Path, metavar=("EARLIER_DIR", "HELDOUT_DIR"),
                    help="score the reader saved by the final test (--model-out or its default) on the real drawings")
    ap.add_argument("--final", action="store_true",
                    help="decision 54 (3): train on all training geometries, score test and OOD once")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.real_drawings:
        weights = a.model_out or Path("weights") / f"{design_name(a.compress)}_final_seed{a.seed}.pt"
        r = real_drawings(weights, *a.real_drawings, threads=a.threads)
        (a.out / f"real_drawings_seed{a.seed}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(json.dumps({k: v["_summary"] for k, v in r.items() if k != "_about"}, indent=1))
        return
    if a.final:
        model_out = a.model_out or Path("weights") / f"{design_name(a.compress)}_final_seed{a.seed}.pt"
        r, rows = final_test(a.data, a.seed, a.epochs, a.min_epochs, a.patience, a.batch, a.threads, a.limit,
                             a.budget_minutes, compress=a.compress, model_out=model_out)
        tag = f"seed{a.seed}" + ("" if a.compress is None else f"_compress{a.compress:g}")
        (a.out / f"summary_{STYLE}_{tag}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        with open(a.out / f"predictions_{STYLE}_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["split", "id", "geometry_id", "static_margin", "clip_dense_vlm", "clip_dense_formula",
                        "clip_dense:x_np_vlm", "clip_dense:x_cg", "clip_dense:mac"])
            w.writerows(rows)
        print(json.dumps({s_: {"n": v["n"], "n_unreadable": v["n_unreadable"],
                               **{k: v[k]["sm_medae_pct_mac"] for k in v if isinstance(v[k], dict)
                                  and "sm_medae_pct_mac" in v[k]}} for s_, v in r["splits"].items()}, indent=1))
        return
    sp = json.loads(a.split.read_text(encoding="utf-8"))
    r = clip_reader(a.data, sp, a.seed, a.epochs, a.min_epochs, a.patience, a.batch, a.threads,
                    a.limit, a.budget_minutes, a.compress, a.model_out)
    name = f"{r['design']}_seed{a.seed}" + ("_limit" if a.limit else "")
    (a.out / f"{name}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({"design": r["design"], "coverage": r["coverage"],
                      **(r["outer"] or {})}, indent=1))


if __name__ == "__main__":
    main()
