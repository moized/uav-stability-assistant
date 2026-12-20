"""CLIP landmark reader (decision 54, Astra round I, method A): CLIP finds where the aircraft's corners are.

Instead of painting every pixel (iha.clip_dense), the reader predicts 14 points: the nose, the fuselage end, and the
leading- and trailing-edge corners of the wing and the horizontal tail at the root (on the centre line, hidden under
the fuselage) and at both tips. Each point is a heatmap whose expected position is the reading (soft-argmax, as in
integral pose regression). The targets are exact: every drawing of the dataset is re-rendered from its seed, so the
renderer's own transform projects the true corners (the masks reproduce pixel for pixel). The 14 points give the 11
planform numbers of iha.clip_hybrid.to_vector directly (lengths divided by the wingspan), so the same physics and
centre-of-gravity steps follow. Same CLIP taps, trainable blocks, optimiser, augmentation, epochs, early stopping
and checkpoint key as the dense reader (round 1), so seeds pair with it.

Run: python -m iha.clip_landmarks --data data/iha_v1 --out results/clip_landmarks_v1 --seed 0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from iha.clip_dense import (
    SIZE,
    TAPS,
    DenseCLIP,
    _conv,
    _image,
    configure_trainable,
    mac_rel_errors,
    selection_key,
    should_stop,
)
from iha.clip_finetune import _batches
from iha.clip_hybrid import targets
from iha.eval_range_split import STYLE, _parts, _score

LANDMARKS = ("nose", "fuselage_end", "wing_root_le", "wing_root_te", "wing_tip_le_right", "wing_tip_te_right",
             "wing_tip_le_left", "wing_tip_te_left", "htail_root_le", "htail_root_te", "htail_tip_le_right",
             "htail_tip_te_right", "htail_tip_le_left", "htail_tip_te_left")
K = len(LANDMARKS)
GRID = 56


def landmarks_px(uav, gid: str, ds_seed: int, style: str = STYLE, size: int = SIZE) -> np.ndarray:
    """The 14 true corners of a dataset drawing in pixels (column, row): the renderer's first random draws (rotation,
    shift, scale) are replayed from the drawing's seed, then its transform projects the planform's corners."""
    from iha.dataset import _seed
    from iha.render import _transform
    rng = np.random.default_rng(_seed(ds_seed, gid, style))
    if style == "sketch":
        rot, shift, sj = rng.uniform(-6, 6), tuple(rng.uniform(-8, 8, 2)), rng.uniform(0.85, 1.0)
    elif style == "technical":
        rot, shift, sj = rng.uniform(-2, 2), tuple(rng.uniform(-6, 6, 2)), rng.uniform(0.78, 0.95)
    else:
        rot, shift, sj = 0.0, (0.0, 0.0), 1.0
    _, to_px, _ = _transform(uav, size, 12, rot, shift, sj)
    w, h = uav.wing, uav.htail
    pts = [(0.0, 0.0), (uav.fus_len, 0.0), (w.x_le_root, 0.0), (w.x_le_root + w.chord_root, 0.0),
           (w.x_le_tip, w.semi_span), (w.x_le_tip + w.chord_tip, w.semi_span),
           (w.x_le_tip, -w.semi_span), (w.x_le_tip + w.chord_tip, -w.semi_span),
           (h.x_le_root, 0.0), (h.x_le_root + h.chord_root, 0.0),
           (h.x_le_tip, h.semi_span), (h.x_le_tip + h.chord_tip, h.semi_span),
           (h.x_le_tip, -h.semi_span), (h.x_le_tip + h.chord_tip, -h.semi_span)]
    return np.array([to_px(x, y) for x, y in pts], dtype=np.float64)


def physical_vector(uav) -> np.ndarray:
    """The 11 planform numbers of the true aircraft (lengths divided by the wingspan), in to_vector's order."""
    b2, w, h = 2 * uav.wing.semi_span, uav.wing, uav.htail
    return np.array([uav.fus_len, w.x_le_root, w.chord_root, w.x_le_tip, w.chord_tip, w.semi_span,
                     h.x_le_root, h.chord_root, h.x_le_tip, h.chord_tip, h.semi_span], dtype=np.float64) / b2


def vector_from_landmarks(p: np.ndarray) -> np.ndarray:
    """The 11 planform numbers from the 14 points (pixels or any unit, any rotation and scale): the span axis comes
    from the four left-right tip pairs, the body axis is perpendicular to it pointing from the nose to the tail, the
    nose is the origin, and lengths are divided by the wingspan."""
    p = np.asarray(p, dtype=np.float64)
    i = {n: k for k, n in enumerate(LANDMARKS)}
    pairs = [("wing_tip_le_right", "wing_tip_le_left"), ("wing_tip_te_right", "wing_tip_te_left"),
             ("htail_tip_le_right", "htail_tip_le_left"), ("htail_tip_te_right", "htail_tip_te_left")]
    d = sum(p[i[r]] - p[i[left]] for r, left in pairs)
    e_y = d / np.linalg.norm(d)
    e_x = np.array([-e_y[1], e_y[0]])
    if np.dot(p[i["fuselage_end"]] - p[i["nose"]], e_x) < 0:
        e_x = -e_x
    q = p - p[i["nose"]]
    x, y = q @ e_x, q @ e_y
    span = 0.5 * ((y[i["wing_tip_le_right"]] - y[i["wing_tip_le_left"]])
                  + (y[i["wing_tip_te_right"]] - y[i["wing_tip_te_left"]]))

    def part(name):
        tip_le = 0.5 * (x[i[f"{name}_tip_le_right"]] + x[i[f"{name}_tip_le_left"]])
        tip_te = 0.5 * (x[i[f"{name}_tip_te_right"]] + x[i[f"{name}_tip_te_left"]])
        semi = 0.25 * ((y[i[f"{name}_tip_le_right"]] - y[i[f"{name}_tip_le_left"]])
                       + (y[i[f"{name}_tip_te_right"]] - y[i[f"{name}_tip_te_left"]]))
        return [x[i[f"{name}_root_le"]], x[i[f"{name}_root_te"]] - x[i[f"{name}_root_le"]], tip_le, tip_te - tip_le,
                semi]

    return np.array([x[i["fuselage_end"]], *part("wing"), *part("htail")], dtype=np.float64) / span


def soft_argmax(logits: torch.Tensor) -> torch.Tensor:
    """(B, K, H, W) heatmap logits -> (B, K, 2) expected positions (column, row) in [0, 1] of the image."""
    b, k, hgt, wid = logits.shape
    prob = logits.flatten(2).softmax(-1).view(b, k, hgt, wid)
    cols = (torch.arange(wid, dtype=prob.dtype) + 0.5) / wid
    rows = (torch.arange(hgt, dtype=prob.dtype) + 0.5) / hgt
    return torch.stack([(prob.sum(2) * cols).sum(-1), (prob.sum(3) * rows).sum(-1)], dim=-1)


class LandmarkCLIP(DenseCLIP):
    """The dense reader's CLIP taps and projections; the decoder ends in 14 heatmaps of 56 x 56."""

    def __init__(self, visual: nn.Module, channels: int = 48):
        super().__init__(visual, channels)
        self.decoder = nn.Sequential(
            _conv(4 * channels, 96),                         # 7 x 7
            nn.Conv2d(96, 64 * 4, 1), nn.PixelShuffle(2),   # 14
            _conv(64, 64),
            nn.Conv2d(64, 48 * 4, 1), nn.PixelShuffle(2),   # 28
            _conv(48, 48),
            nn.Conv2d(48, 32 * 4, 1), nn.PixelShuffle(2),   # 56
            _conv(32, 32),
            nn.Conv2d(32, K, 1),
        )

    def forward(self, x):
        maps = []
        for proj, tok in zip(self.projections, self._tokens(x)):
            z = proj(tok).transpose(1, 2)
            maps.append(z.reshape(x.shape[0], -1, *self.grid))
        return soft_argmax(self.decoder(torch.cat(maps, dim=1)))


def _affine(image: Image.Image, pts: np.ndarray, rng):
    """The dense reader's augmentation (same random draws, same inverse map) on the image, and its forward map on the
    points (pixels)."""
    angle = np.deg2rad(rng.uniform(-5, 5))
    scale = rng.uniform(0.9, 1.05)
    dx, dy = rng.uniform(-0.03, 0.03, 2) * SIZE
    a, b = np.cos(angle) / scale, np.sin(angle) / scale
    c = SIZE / 2
    matrix = (a, b, c - a * (c + dx) - b * (c + dy),
              -b, a, c + b * (c + dx) - a * (c + dy))
    im = image.transform(image.size, Image.AFFINE, matrix, Image.BILINEAR, fillcolor=(255, 255, 255))
    A = np.array([[matrix[0], matrix[1]], [matrix[3], matrix[4]]])
    t = np.array([matrix[2], matrix[5]])
    return im, (pts - t) @ np.linalg.inv(A).T


def _validate(model, images, idx, true_px, prep, batch):
    model.eval()
    reads, loss = [], 0.0
    with torch.no_grad():
        for j in range(0, len(idx), batch):
            b = idx[j:j + batch]
            pred = model(torch.stack([prep(images[i]) for i in b]))
            y = torch.from_numpy(true_px[b] / SIZE).float()
            loss += F.l1_loss(pred, y).item() * len(b)
            reads.extend(vector_from_landmarks(p) for p in pred.numpy())
    return reads, loss / len(idx)


def _read_all(model, images, prep, batch):
    model.eval()
    out = []
    with torch.no_grad():
        for j in range(0, len(images), batch):
            out.extend(model(torch.stack([prep(im) for im in images[j:j + batch]])).numpy())
    return out


def _fit(data: Path, fit: list, ds_seed: int, seed: int, epochs: int, min_epochs: int, patience: int, batch: int,
         threads: int, budget_minutes: float, t0: float):
    """Training as iha.clip_dense._fit (same hold-out of 10 % of the geometries, same optimiser, augmentation draws,
    epochs, early stopping and checkpoint key), with the 14 points and an L1 loss on their positions."""
    from iha.baselines import tail_height_ratio
    from iha.end2end import clip_model
    from iha.geometry import UAV

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    z_ratio = tail_height_ratio(fit)
    first = {}
    for r in fit:
        first.setdefault(r["images"][STYLE], r)
    draws = list(first.values())
    Y = targets(data, draws, STYLE)                   # only to drop the drawings the dense reader also dropped
    ok = np.isfinite(Y).all(axis=1)
    draws, Y = [r for r, o in zip(draws, ok) if o], Y[ok]
    groups = np.array(sorted({r["geometry_id"] for r in draws}))
    hold = set(rng.choice(groups, max(1, len(groups) // 10), replace=False).tolist())
    va = np.array([r["geometry_id"] in hold for r in draws])
    tr_idx, va_idx = np.flatnonzero(~va), np.flatnonzero(va)
    y_sd = Y[~va].std(0) + 1e-9
    true_px = np.stack([landmarks_px(UAV.from_dict(r["geometry"]), r["geometry_id"], ds_seed) for r in draws])

    clip, prep = clip_model()
    model = LandmarkCLIP(clip.visual).cpu().float()
    del clip
    enc = configure_trainable(model, 8)
    opt = torch.optim.AdamW([
        {"params": enc, "lr": 1e-5, "weight_decay": 0.05},
        {"params": model.head_parameters(), "lr": 1e-3, "weight_decay": 1e-4},
    ])
    images = [_image(data / r["images"][STYLE]) for r in draws]
    best_key, best_ep, state, log = None, -1, None, []
    stop_reason = "epochs"
    for ep in range(epochs):
        start = time.perf_counter()
        model.train()
        total = 0.0
        for b in _batches(tr_idx, batch, rng):
            aug = [_affine(images[i], true_px[i], rng) for i in b]
            x = torch.stack([prep(im) for im, _ in aug])
            y = torch.from_numpy(np.stack([p for _, p in aug]) / SIZE).float()
            opt.zero_grad(set_to_none=True)
            loss = F.l1_loss(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        pred, val_loss = _validate(model, images, va_idx, true_px, prep, batch)
        V = np.stack(pred)
        mae = float(np.abs((V - Y[va]) / y_sd).mean())
        mac_err = mac_rel_errors(pred, [draws[i] for i in va_idx])
        med = float(np.median(mac_err))
        key = selection_key(1.0, med, val_loss)
        elapsed = time.perf_counter() - t0
        log.append({"epoch": ep, "train_l1": total / len(tr_idx), "val_l1": val_loss,
                    "val_l1_px": val_loss * SIZE, "mac_rel_error_median_pct": med,
                    "mac_rel_error_p90_pct": float(np.percentile(mac_err, 90)),
                    "holdout_planform_mae_standardised": mae, "seconds": elapsed})
        print(json.dumps(log[-1]), flush=True)
        if best_key is None or key < best_key:
            best_key, best_ep = key, ep
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif should_stop(ep, best_ep, min_epochs, patience):
            stop_reason = "patience"
            break
        if budget_minutes > 0 and elapsed + (time.perf_counter() - start) > 60 * budget_minutes:
            stop_reason = "time_budget"
            break
    model.load_state_dict(state)
    return model, prep, {"best_epoch": best_ep, "log": log, "stop_reason": stop_reason, "y_sd": y_sd,
                         "tail_height_ratio": z_ratio, "n_fit_drawings": len(tr_idx),
                         "n_holdout_drawings": len(va_idx)}


def landmark_reader(data: Path, sp: dict, seed: int = 0, epochs: int = 25, min_epochs: int = 10, patience: int = 6,
                    batch: int = 8, threads: int = 4, limit: int | None = None, budget_minutes: float = 60,
                    model_out: Path | None = None) -> dict:
    """Range split (decision 54): train on the inner part, score the outer part, as iha.clip_dense.clip_reader."""
    t0 = time.perf_counter()
    ds_seed = json.loads((data / "summary.json").read_text(encoding="utf-8"))["seed"]
    fit, ev = _parts(data, sp, limit)
    if set(sp["inner"]) & set(sp["outer"]):
        raise ValueError("Overlapping geometry IDs")
    if {r["images"][STYLE] for r in fit} & {r["images"][STYLE] for r in ev}:
        raise ValueError("Overlapping drawing paths")
    if not fit or not ev:
        raise ValueError("Empty inner or outer split")
    model, prep, tr = _fit(data, fit, ds_seed, seed, epochs, min_epochs, patience, batch, threads, budget_minutes, t0)
    if model_out is not None:
        model_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_out)
    paths = sorted({r["images"][STYLE] for r in ev})
    pts = dict(zip(paths, _read_all(model, [_image(data / p) for p in paths], prep, batch)))
    V = np.stack([vector_from_landmarks(pts[r["images"][STYLE]] * SIZE) for r in ev])
    log = tr["log"]
    return {"design": "clip_landmarks_blocks8", "seed": seed, "best_epoch": tr["best_epoch"],
            "inner_holdout_planform_mae_standardised": log[tr["best_epoch"]]["holdout_planform_mae_standardised"],
            "train_seconds": time.perf_counter() - t0, "tail_height_ratio_inner": tr["tail_height_ratio"],
            "log": log, "coverage": 1.0, "stop_reason": tr["stop_reason"],
            "outer": _score(ev, V, targets(data, ev, STYLE), tr["y_sd"], tr["tail_height_ratio"]),
            "outer_predictions": [{"id": r["id"], "geometry_id": r["geometry_id"],
                                   "landmarks_px": (pts[r["images"][STYLE]] * SIZE).round(3).tolist(),
                                   "planform": v.tolist()} for r, v in zip(ev, V)],
            "config": {"epochs_max": epochs, "min_epochs": min_epochs, "patience": patience, "batch": batch,
                       "budget_minutes": budget_minutes, "taps": list(TAPS), "trainable_blocks": 8,
                       "landmarks": list(LANDMARKS), "heatmap": GRID, "loss": "L1 on positions / 256",
                       "dataset_seed": ds_seed, "model_out": None if model_out is None else str(model_out)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--out", type=Path, default=Path("results/clip_landmarks_v1"))
    ap.add_argument("--split", type=Path, default=Path("results/range_split_v1/split.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--min-epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--budget-minutes", type=float, default=60)
    ap.add_argument("--model-out", type=Path, default=None, help="save the trained reader here")
    a = ap.parse_args()
    sp = json.loads(a.split.read_text(encoding="utf-8"))
    r = landmark_reader(a.data, sp, a.seed, a.epochs, a.min_epochs, a.patience, a.batch, a.threads, a.limit,
                        a.budget_minutes, a.model_out)
    a.out.mkdir(parents=True, exist_ok=True)
    name = f"{r['design']}_seed{a.seed}" + ("_limit" if a.limit else "")
    (a.out / f"{name}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({"design": r["design"], **r["outer"]}, indent=1))


if __name__ == "__main__":
    main()
