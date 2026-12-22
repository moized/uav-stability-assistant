"""CLIP text-conditioned dense reader with a learned image-text consistency head.

The image tower produces the same five-class planform mask as iha.clip_dense. CLIP text
embeddings condition its patch features and decoder; a second head fuses image features,
the parts-list embedding and exact parsed numbers to classify consistency and estimate
mask quality. The numeric parser and VLM physics path remain unchanged.

Development runs use the geometry-disjoint range split first. Only a reader that improves
there should be trained on all training geometries and evaluated on test/OOD.

Run the vision-only warm start, then the paired multimodal experiment:
  python -m iha.clip_dense --out results/clip_multimodal_v1/dense_base --seed 0 \
      --model-out weights/clip_dense_range_seed0.pt
  python -m iha.clip_multimodal --dense-checkpoint weights/clip_dense_range_seed0.pt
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

from iha.clip_dense import (
    N_CLASSES,
    SIZE,
    TAPS,
    _conv,
    _image,
    _read,
    _training_pairs,
    class_iou,
    mac_rel_errors,
    segmentation_loss,
    selection_key,
    should_stop,
)
from iha.clip_finetune import _batches
from iha.clip_hybrid import margins, targets
from iha.eval_range_split import STYLE, _parts, _score

CLIP_MODEL = "hf-hub:timm/vit_base_patch32_clip_224.openai"
CLASS_PROMPTS = (
    "a top view technical drawing of blank white background",
    "a top view technical drawing of the UAV fuselage",
    "a top view technical drawing of the UAV wing",
    "a top view technical drawing of the UAV horizontal tail",
    "a top view technical drawing of the UAV vertical fin",
)
CONFLICT_NAMES = ("consistent", "battery_outside", "span_mismatch_unverifiable")
UNREADABLE = 1e6


def _text_dim(clip) -> int:
    projection = clip.text_projection
    if isinstance(projection, nn.Module):
        return int(projection.out_features)
    if projection is not None:
        return int(projection.shape[-1])
    return int(clip.transformer.width)


class MultimodalDenseCLIP(nn.Module):
    """CLIPSeg-style text-conditioned planform reader plus an image-text task head."""

    def __init__(self, clip: nn.Module, class_tokens: torch.Tensor, channels: int = 48):
        super().__init__()
        self.clip = clip
        self.grid = tuple(clip.visual.grid_size)
        self.text_dim = _text_dim(clip)
        width = clip.visual.transformer.width
        self.register_buffer("class_tokens", class_tokens.long(), persistent=False)
        self.projections = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels), nn.GELU())
            for _ in TAPS
        ])
        self.text_film = nn.ModuleList([nn.Linear(self.text_dim, 2 * channels) for _ in TAPS])
        self.patch_text = nn.ModuleList([nn.Linear(width, self.text_dim, bias=False) for _ in TAPS])
        self.decoder = nn.Sequential(
            _conv(4 * (channels + N_CLASSES), 96),
            nn.Conv2d(96, 64 * 4, 1), nn.PixelShuffle(2),
            _conv(64, 64),
            nn.Conv2d(64, 48 * 4, 1), nn.PixelShuffle(2),
            _conv(48, 48),
            nn.Conv2d(48, 24 * 4, 1), nn.PixelShuffle(2),
            _conv(24, 24),
            nn.Conv2d(24, 12 * 4, 1), nn.PixelShuffle(2),
            _conv(12, 12),
            nn.Conv2d(12, N_CLASSES, 1),
        )
        self.visual_global = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU())
        self.text_global = nn.Sequential(nn.LayerNorm(self.text_dim), nn.Linear(self.text_dim, 128), nn.GELU())
        head_in = 4 * 128 + N_CLASSES + 2 * N_CLASSES + 21
        self.cross_modal_head = nn.Sequential(
            nn.LayerNorm(head_in), nn.Linear(head_in, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.GELU(),
        )
        self.consistency = nn.Linear(128, len(CONFLICT_NAMES))
        self.read_quality = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1), nn.Sigmoid())
        self.similarity_scale = nn.Parameter(torch.tensor(10.0))

    def head_parameters(self) -> list:
        modules = (self.projections, self.text_film, self.patch_text, self.decoder, self.visual_global,
                   self.text_global, self.cross_modal_head, self.consistency, self.read_quality)
        return [p for module in modules for p in module.parameters()] + [self.similarity_scale]

    def _image_tokens(self, x: torch.Tensor) -> list[torch.Tensor]:
        blocks = self.clip.visual.transformer.resblocks
        outputs = {}

        def capture(k):
            def hook(_module, _inputs, output):
                outputs[k] = output
            return hook

        handles = []
        try:
            for k in TAPS:
                handles.append(blocks[k - 1].register_forward_hook(capture(k)))
            self.clip.visual(x)
        finally:
            for handle in handles:
                handle.remove()

        n = self.grid[0] * self.grid[1] + 1
        tokens = []
        for k in TAPS:
            t = outputs[k]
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
            elif t.shape[:2] != (x.shape[0], n):
                attn = getattr(blocks[k - 1], "attn", None)
                if not hasattr(attn, "batch_first"):
                    raise ValueError(f"Cannot determine token layout: {t.shape}")
                if not attn.batch_first:
                    t = t.transpose(0, 1)
            if t.shape[:2] != (x.shape[0], n):
                raise ValueError(f"Expected {n} tokens per image, got {t.shape}")
            tokens.append(t[:, 1:])
        return tokens

    def forward(self, image: torch.Tensor | None, text: torch.Tensor, numeric: torch.Tensor,
                image_tokens: list[torch.Tensor] | None = None):
        batch = text.shape[0]
        class_tokens = self.class_tokens.unsqueeze(0).expand(batch, -1, -1)
        class_tokens = class_tokens.reshape(batch * N_CLASSES, -1)
        text_tokens = torch.cat((text, class_tokens), dim=0)
        text_features = self.clip.encode_text(text_tokens, normalize=True).float()
        parts, classes = text_features[:batch], text_features[batch:].reshape(batch, N_CLASSES, self.text_dim)
        if image_tokens is None:
            if image is None:
                raise ValueError("Provide either an image batch or cached image tokens")
            image_tokens = self._image_tokens(image)
        feature_maps, similarity_maps, pooled_visual = [], [], None
        for projection, film, patch_projection, tokens in zip(
            self.projections, self.text_film, self.patch_text, image_tokens
        ):
            z = projection(tokens)
            gamma, beta = film(parts).chunk(2, dim=-1)
            z = z * (1 + gamma.tanh().unsqueeze(1)) + beta.unsqueeze(1)
            patch = F.normalize(patch_projection(tokens).float(), dim=-1)
            similarity = torch.einsum("bnd,bkd->bkn", patch, classes)
            similarity = similarity * self.similarity_scale.clamp(1.0, 100.0)
            feature_maps.append(z.transpose(1, 2).reshape(batch, -1, *self.grid))
            similarity_maps.append(similarity.reshape(batch, N_CLASSES, *self.grid))
            pooled_visual = tokens.mean(dim=1)

        logits = self.decoder(torch.cat((*feature_maps, *similarity_maps), dim=1))
        logits = F.interpolate(logits, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        probabilities = logits.softmax(dim=1)
        image_global = self.visual_global(pooled_visual.float())
        text_global = self.text_global(parts.float())
        proportions = probabilities.mean(dim=(2, 3))
        yy = torch.linspace(0, 1, SIZE, device=probabilities.device, dtype=probabilities.dtype).view(
            1, 1, SIZE, 1
        )
        xx = torch.linspace(0, 1, SIZE, device=probabilities.device, dtype=probabilities.dtype).view(
            1, 1, 1, SIZE
        )
        mass = probabilities.sum(dim=(2, 3)).clamp_min(1e-6)
        centroids = torch.stack(
            ((probabilities * xx).sum(dim=(2, 3)) / mass,
             (probabilities * yy).sum(dim=(2, 3)) / mass),
            dim=-1,
        ).flatten(1)
        fused = torch.cat(
            (image_global, text_global, image_global * text_global, (image_global - text_global).abs(),
             proportions, centroids, numeric.float()),
            dim=1,
        )
        fused = self.cross_modal_head(fused)
        return logits, self.consistency(fused), self.read_quality(fused).squeeze(-1)


def configure_trainable(model: MultimodalDenseCLIP, text_blocks: int = 2) -> tuple[list, list]:
    """Freeze reusable image tokens and fine-tune the text tower's final transformer blocks."""
    for p in model.clip.visual.parameters():
        p.requires_grad_(False)
    for p in model.clip.transformer.parameters():
        p.requires_grad_(False)
    text_resblocks = model.clip.transformer.resblocks
    text_params = [p for block in list(text_resblocks)[-text_blocks:] for p in block.parameters()]
    text_params += list(model.clip.ln_final.parameters())
    if isinstance(model.clip.text_projection, nn.Module):
        text_params += list(model.clip.text_projection.parameters())
    elif isinstance(model.clip.text_projection, nn.Parameter):
        text_params.append(model.clip.text_projection)
    for p in text_params:
        p.requires_grad_(True)
    return [], text_params


def initialize_from_dense(model: MultimodalDenseCLIP, checkpoint: Path) -> None:
    """Start from the trained vision-only dense reader; add zero-impact text paths before learning fusion."""
    from iha.clip_dense import DenseCLIP

    channels = model.projections[0][1].out_features
    dense = DenseCLIP(model.clip.visual, channels=channels)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    dense.load_state_dict(state, strict=True)
    model.clip.visual.load_state_dict(dense.visual.state_dict(), strict=True)
    model.projections.load_state_dict(dense.projections.state_dict(), strict=True)
    with torch.no_grad():
        target = model.decoder[0][0]
        source = dense.decoder[0][0]
        target.weight.zero_()
        target.weight[:, :source.in_channels].copy_(source.weight)
        model.decoder[0][1].load_state_dict(dense.decoder[0][1].state_dict(), strict=True)
        for i in range(1, len(model.decoder)):
            model.decoder[i].load_state_dict(dense.decoder[i].state_dict(), strict=True)
        for film in model.text_film:
            nn.init.zeros_(film.weight)
            nn.init.zeros_(film.bias)


def _checkpoint_state(model: MultimodalDenseCLIP, text_blocks: int = 2) -> dict:
    start = len(model.clip.transformer.resblocks) - text_blocks
    trainable_text = tuple(f"clip.transformer.resblocks.{i}." for i in range(start, start + text_blocks))
    prefixes = (*trainable_text, "clip.ln_final.", "clip.text_projection")
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if not key.startswith("clip.") or key.startswith(prefixes)
    }


def save_multimodal_checkpoint(model: MultimodalDenseCLIP, path: Path, dense_checkpoint: Path | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 1,
        "base_model": CLIP_MODEL,
        "dense_checkpoint": str(dense_checkpoint) if dense_checkpoint else None,
        "text_blocks": 2,
        "state_dict": _checkpoint_state(model),
    }, path)


def _conflict_text(rec: dict, kind: int, rng: np.random.Generator) -> str:
    from iha.text import describe

    if kind == 1:
        comps = {k: list(v) for k, v in rec["comps"].items()}
        mass, _ = comps["battery"]
        comps["battery"] = [mass, rec["fus_len"] * float(rng.uniform(1.10, 1.40))]
        span = rec["span"]
    elif kind == 2:
        comps = {k: list(v) for k, v in rec["comps"].items()}
        span = rec["span"] * float(rng.choice([0.6, 1.6]))
    else:
        return rec["text"]
    return describe(span, rec["struct_m"], {k: tuple(v) for k, v in comps.items()})


def _conflict_record(rec: dict, kind: int, rng: np.random.Generator) -> dict:
    name = CONFLICT_NAMES[kind]
    return {**rec, "text": _conflict_text(rec, kind, rng),
            "conflict": None if kind == 0 else name}


def _quality_targets(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    pred = logits.detach().argmax(1).cpu().numpy()
    truth = masks.detach().cpu().numpy()
    values = []
    for p, t in zip(pred, truth):
        ious = class_iou(p, t)[1:]
        values.append(float(np.mean([v for v in ious if v is not None])) if any(v is not None for v in ious) else 0.0)
    return torch.tensor(values, dtype=torch.float32, device=logits.device)


def _cache_image_tokens(model, data: Path, records: list, prep, batch: int,
                        device: torch.device) -> list[tuple[torch.Tensor, ...]]:
    """Cache frozen ViT tap features once so CPU training only updates the text tail and fusion decoder."""
    unique = {}
    for record in records:
        unique.setdefault(record["images"][STYLE], record)
    paths = list(unique)
    by_path = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(paths), batch):
            batch_paths = paths[start:start + batch]
            x = torch.stack([prep(_image(data / path)) for path in batch_paths]).to(device)
            tokens = model._image_tokens(x)
            for i, path in enumerate(batch_paths):
                by_path[path] = tuple(t[i].detach().cpu().half() for t in tokens)
    return [by_path[r["images"][STYLE]] for r in records]


def _token_batch(cache: list[tuple[torch.Tensor, ...]], indices: list[int] | np.ndarray,
                 device: torch.device) -> list[torch.Tensor]:
    return [
        torch.stack([cache[int(i)][k] for i in indices]).to(device=device, dtype=torch.float32)
        for k in range(len(TAPS))
    ]


def _validate(model, pairs, draws, indices, token_cache, tokenizer, numeric_fn,
              batch: int, device: torch.device) -> dict:
    model.eval()
    losses, reads, maps, q_pred, q_true = [], [], [], [], []
    with torch.no_grad():
        for start in range(0, len(indices), batch):
            ids = indices[start:start + batch]
            y = torch.from_numpy(np.stack([np.asarray(pairs[i][1]) for i in ids])).long().to(device)
            texts = [draws[i]["text"] for i in ids]
            tokens = tokenizer(texts).to(device)
            numeric = torch.tensor(np.stack([numeric_fn(t) for t in texts]), dtype=torch.float32, device=device)
            image_tokens = _token_batch(token_cache, ids, device)
            logits, _, quality = model(None, tokens, numeric, image_tokens=image_tokens)
            losses.append(segmentation_loss(logits, y).item() * len(ids))
            classes = logits.argmax(1).cpu().numpy().astype(np.uint8)
            maps.extend(classes)
            reads.extend(_read(c) for c in classes)
            q_pred.extend(quality.cpu().numpy().tolist())
            q_true.extend(_quality_targets(logits, y).cpu().numpy().tolist())
    mac_errors = mac_rel_errors(reads, [draws[i] for i in indices])
    valid = np.array([v is not None for v in reads])
    return {
        "loss": float(sum(losses) / len(indices)),
        "coverage": float(valid.mean()),
        "mac_rel_error_median_pct": float(np.median(mac_errors)) if mac_errors.size else None,
        "quality_mae_iou": float(np.mean(np.abs(np.asarray(q_pred) - np.asarray(q_true)))),
        "quality_gate_threshold": float(np.quantile(q_pred, 0.05)),
        "quality_gate_validation_rejected_fraction": float(
            np.mean(np.asarray(q_pred) < np.quantile(q_pred, 0.05))
        ),
    }


def _fit(data: Path, fit_records: list, seed: int, epochs: int, min_epochs: int, patience: int, batch: int,
         threads: int, budget_minutes: float, device: torch.device,
         dense_checkpoint: Path | None = None):
    import open_clip

    from iha.baselines import tail_height_ratio, text_features

    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    z_ratio = tail_height_ratio(fit_records)
    variants = {}
    first = {}
    for rec in fit_records:
        path = rec["images"][STYLE]
        variants.setdefault(path, []).append(rec)
        first.setdefault(path, rec)
    draws = list(first.values())
    Y = targets(data, draws, STYLE)
    valid = np.isfinite(Y).all(axis=1)
    draws, Y = [r for r, keep in zip(draws, valid) if keep], Y[valid]
    paths = {r["images"][STYLE] for r in draws}
    variants = {k: v for k, v in variants.items() if k in paths}
    groups = np.array(sorted({r["geometry_id"] for r in draws}))
    if len(groups) < 10:
        raise ValueError("Need at least 10 readable geometries for a grouped train/validation split")
    holdout = set(rng.choice(groups, max(1, len(groups) // 10), replace=False).tolist())
    is_val = np.array([r["geometry_id"] in holdout for r in draws])
    train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)

    clip, _, prep = open_clip.create_model_and_transforms(CLIP_MODEL, force_quick_gelu=True)
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    class_tokens = tokenizer(list(CLASS_PROMPTS))
    model = MultimodalDenseCLIP(clip, class_tokens).to(device).float()
    if dense_checkpoint is not None:
        initialize_from_dense(model, dense_checkpoint)
        model.to(device)
    image_params, text_params = configure_trainable(model)
    token_cache = _cache_image_tokens(model, data, draws, prep, batch, device)
    optimizer = torch.optim.AdamW([
        {"params": text_params, "lr": 5e-6, "weight_decay": 0.05},
        {"params": model.head_parameters(), "lr": 1e-3, "weight_decay": 1e-4},
    ])
    pairs = _training_pairs(data, draws)
    best_key, best_epoch, best_state, log = None, -1, None, []
    start_time = time.perf_counter()
    stop_reason = "epochs"
    for epoch in range(epochs):
        model.train()
        totals = np.zeros(4, dtype=float)
        for ids in _batches(train_idx, batch, rng):
            texts, labels = [], []
            for i in ids:
                source = variants[draws[i]["images"][STYLE]]
                rec = source[int(rng.integers(len(source)))]
                label = int(rng.integers(0, len(CONFLICT_NAMES)))
                texts.append(_conflict_text(rec, label, rng))
                labels.append(label)
            y = torch.from_numpy(np.stack([np.asarray(pairs[i][1]) for i in ids])).long().to(device)
            text = tokenizer(texts).to(device)
            numeric = torch.tensor(np.stack([text_features(t) for t in texts]), dtype=torch.float32, device=device)
            conflict = torch.tensor(labels, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            image_tokens = _token_batch(token_cache, ids, device)
            logits, conflict_logits, quality = model(None, text, numeric, image_tokens=image_tokens)
            seg_loss = segmentation_loss(logits, y)
            conflict_loss = F.cross_entropy(conflict_logits, conflict)
            quality_target = _quality_targets(logits, y)
            quality_loss = F.smooth_l1_loss(quality, quality_target)
            loss = seg_loss + 0.2 * conflict_loss + 0.1 * quality_loss
            loss.backward()
            optimizer.step()
            totals += np.array([seg_loss.item(), conflict_loss.item(), quality_loss.item(), len(ids)])

        val = _validate(model, pairs, draws, val_idx, token_cache, tokenizer, text_features, batch, device)
        key = selection_key(val["coverage"], val["mac_rel_error_median_pct"], val["loss"])
        row = {
            "epoch": epoch,
            "train_seg_loss": float(totals[0] / totals[3]),
            "train_consistency_loss": float(totals[1] / totals[3]),
            "train_quality_loss": float(totals[2] / totals[3]),
            **{f"val_{k}": v for k, v in val.items()},
            "seconds": time.perf_counter() - start_time,
        }
        log.append(row)
        print(json.dumps(row), flush=True)
        if best_key is None or key < best_key:
            best_key, best_epoch = key, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif should_stop(epoch, best_epoch, min_epochs, patience):
            stop_reason = "patience"
            break
        elapsed = time.perf_counter() - start_time
        if budget_minutes > 0 and elapsed > 60 * budget_minutes:
            stop_reason = "time_budget"
            break

    if best_state is None:
        raise RuntimeError("Training completed without a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    best_val = _validate(model, pairs, draws, val_idx, token_cache, tokenizer, text_features, batch, device)
    return model, prep, tokenizer, draws, Y, z_ratio, {
        "best_epoch": best_epoch, "log": log, "stop_reason": stop_reason,
        "n_fit_drawings": int(len(train_idx)), "n_holdout_drawings": int(len(val_idx)),
        "image_blocks_trainable": 0, "text_blocks_trainable": 2,
        "quality_gate_threshold": best_val["quality_gate_threshold"],
        "quality_gate_validation_rejected_fraction": best_val["quality_gate_validation_rejected_fraction"],
        "train_seconds": time.perf_counter() - start_time,
    }


def _predict_records(model, data: Path, records: list, prep, tokenizer, batch: int, device: torch.device):
    from iha.baselines import text_features

    vectors, quality, consistency, mask_quality = [], [], [], []
    image_cache = _cache_image_tokens(model, data, records, prep, batch, device)
    with torch.no_grad():
        for start in range(0, len(records), batch):
            rows = records[start:start + batch]
            texts = [r["text"] for r in rows]
            tokens = tokenizer(texts).to(device)
            numeric = torch.tensor(np.stack([text_features(t) for t in texts]), dtype=torch.float32, device=device)
            indices = range(start, start + len(rows))
            image_tokens = _token_batch(image_cache, list(indices), device)
            logits, conflict_logits, q = model(None, tokens, numeric, image_tokens=image_tokens)
            classes = logits.argmax(1).cpu().numpy().astype(np.uint8)
            vectors.extend(_read(c) for c in classes)
            consistency.extend(conflict_logits.softmax(-1).cpu().numpy().tolist())
            quality.extend(q.cpu().numpy().tolist())
            mask_batch = []
            for record in rows:
                with Image.open(data / record["masks"][STYLE]) as mask:
                    mask_batch.append(torch.from_numpy(np.asarray(mask).astype(np.int64)))
            mask_quality.extend(_quality_targets(logits, torch.stack(mask_batch).to(device)).cpu().numpy().tolist())
    return vectors, np.asarray(consistency), np.asarray(quality), np.asarray(mask_quality)


def _metrics(records: list, vectors: list, z_ratio: float, quality: np.ndarray,
             mask_quality: np.ndarray, consistency: np.ndarray) -> dict:
    from iha.stats import boot_ci_median

    valid = np.array([v is not None for v in vectors])
    errors = np.full(len(records), UNREADABLE, dtype=float)
    stable = np.full(len(records), np.nan, dtype=float)
    if valid.any():
        ix = np.flatnonzero(valid)
        m = margins([records[i] for i in ix], np.stack([vectors[i] for i in ix]), z_ratio, STYLE)
        truth = np.array([records[i]["static_margin"] for i in ix])
        errors[ix] = np.abs(m["vlm"] - truth) * 100
        stable[ix] = ((m["vlm"] > 0) == (truth > 0)).astype(float)
    groups = np.array([r["geometry_id"] for r in records])
    ci = boot_ci_median(errors, np.random.default_rng(0), 2000, groups)
    return {
        "n": len(records), "coverage": float(valid.mean()),
        "sm_medae_pct_mac": float(np.median(errors)),
        "sm_medae_95ci": ci,
        "sm_mae_pct_mac_readable": float(errors[valid].mean()) if valid.any() else None,
        "stable_acc_readable": float(np.nanmean(stable)) if valid.any() else None,
        "quality_iou_mae": float(np.mean(np.abs(quality - mask_quality))),
        "quality_iou_correlation": float(np.corrcoef(quality, mask_quality)[0, 1])
        if np.std(quality) > 0 and np.std(mask_quality) > 0 else None,
        "consistency": _consistency_metrics(records, consistency),
    }


def _consistency_metrics(records: list, probabilities: np.ndarray) -> dict:
    labels = np.array([
        0 if r.get("conflict") is None else 1 if r["conflict"] == "battery_outside" else 2
        for r in records
    ])
    pred = probabilities.argmax(1)
    recalls = {}
    for label, name in enumerate(CONFLICT_NAMES):
        ix = labels == label
        recalls[name] = float((pred[ix] == label).mean()) if ix.any() else None
    clean = labels == 0
    return {
        "accuracy": float((pred == labels).mean()),
        "clean_false_alarm_rate": float((pred[clean] != 0).mean()) if clean.any() else None,
        "recall": recalls,
        "note": "span mismatch is classified as unverifiable because a top-view image has no absolute scale",
    }


def run_range(data: Path, split_path: Path, out: Path, seed: int = 0, epochs: int = 25,
              min_epochs: int = 10, patience: int = 6, batch: int = 8, threads: int = 4,
              budget_minutes: float = 60, limit: int | None = None, device: str = "auto",
              dense_checkpoint: Path | None = None, model_out: Path | None = None) -> dict:
    sp = json.loads(split_path.read_text(encoding="utf-8"))
    fit_records, outer_records = _parts(data, sp, limit)
    if set(sp["inner"]) & set(sp["outer"]):
        raise ValueError("Range split geometry IDs overlap")
    if {r["images"][STYLE] for r in fit_records} & {r["images"][STYLE] for r in outer_records}:
        raise ValueError("Range split drawings overlap")
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                       "cpu" if device == "auto" else device)
    model, prep, tokenizer, draws, Y, z_ratio, training = _fit(
        data, fit_records, seed, epochs, min_epochs, patience, batch, threads, budget_minutes, dev,
        dense_checkpoint,
    )
    vectors, consistency, quality, mask_quality = _predict_records(model, data, outer_records, prep, tokenizer,
                                                                    batch, dev)
    metrics = _metrics(outer_records, vectors, z_ratio, quality, mask_quality, consistency)
    gated_vectors = _apply_quality_gate(vectors, quality, training["quality_gate_threshold"])
    metrics["learned_quality_gate"] = {
        "threshold": training["quality_gate_threshold"],
        "calibration_rejected_fraction": training["quality_gate_validation_rejected_fraction"],
        "range_outer": _metrics(outer_records, gated_vectors, z_ratio, quality, mask_quality, consistency),
        "calibration": "5th percentile of predicted mask IoU on clean inner validation drawings",
    }
    outer_by_geometry = {}
    for record in outer_records:
        outer_by_geometry.setdefault(record["geometry_id"], record)
    conflict_rng = np.random.default_rng([seed, 5110])
    conflict_eval = [
        _conflict_record(record, kind, conflict_rng)
        for record in outer_by_geometry.values()
        for kind in range(len(CONFLICT_NAMES))
    ]
    _, conflict_probs, _, _ = _predict_records(
        model, data, conflict_eval, prep, tokenizer, batch, dev
    )
    metrics["consistency"] = _consistency_metrics(conflict_eval, conflict_probs)
    target_vectors = targets(data, outer_records, STYLE)
    valid = np.array([v is not None for v in vectors])
    if valid.any():
        y_sd = Y.std(0) + 1e-9
        metrics.update(_score([r for r, ok in zip(outer_records, valid) if ok],
                              np.stack([v for v in vectors if v is not None]),
                              target_vectors[valid], y_sd, z_ratio))
    if dense_checkpoint is not None:
        dense_summary_path = out / "dense_base" / f"clip_dense_blocks8_seed{seed}.json"
        if not dense_summary_path.is_file():
            raise FileNotFoundError(f"Matching dense-reader results are required: {dense_summary_path}")
        dense_summary = json.loads(dense_summary_path.read_text(encoding="utf-8"))
        if dense_summary["seed"] != seed:
            raise ValueError("Dense checkpoint seed does not match the multimodal seed")
        if abs(dense_summary["tail_height_ratio_inner"] - z_ratio) > 1e-12:
            raise ValueError("Dense and multimodal readers used different inner training geometries")
        dense_by_id = {r["id"]: r["planform"] for r in dense_summary["outer_predictions"]}
        if set(dense_by_id) != {r["id"] for r in outer_records}:
            raise ValueError("Dense baseline predictions do not match the range outer records")
        dense_vectors = [None if dense_by_id[r["id"]] is None else np.asarray(dense_by_id[r["id"]])
                         for r in outer_records]
        groups = np.array([r["geometry_id"] for r in outer_records])
        candidate_errors = _record_errors(outer_records, vectors, z_ratio)
        dense_errors = _record_errors(outer_records, dense_vectors, z_ratio)
        comparison = _paired_median_comparison(candidate_errors, dense_errors, groups)
        gated_errors = _record_errors(outer_records, gated_vectors, z_ratio)
        comparison["learned_quality_gate"] = {
            "coverage": metrics["learned_quality_gate"]["range_outer"]["coverage"],
            "paired_vs_dense": _paired_median_comparison(gated_errors, dense_errors, groups),
        }
        dense_coverage = float(dense_summary["coverage"])
        dense_stable = float(dense_summary["outer"]["stable_acc_vlm"])
        candidate_stable = float(metrics["stable_acc_readable"] or 0.0)
        comparison["dense_coverage"] = dense_coverage
        comparison["dense_stable_acc"] = dense_stable
        comparison["range_go_criterion"] = {
            "minimum_median_error_reduction_pct": 10.0,
            "paired_reduction_ci_lower_above_zero": comparison["reduction_ci95"][0] > 0,
            "coverage_not_below_dense": metrics["coverage"] >= dense_coverage,
            "stable_accuracy_drop_at_most_1_point": candidate_stable >= dense_stable - 0.01,
            "passed": bool(
                comparison["reduction_pct"] >= 10.0
                and comparison["reduction_ci95"][0] > 0
                and metrics["coverage"] >= dense_coverage
                and candidate_stable >= dense_stable - 0.01
            ),
        }
        metrics["comparison_vs_dense"] = comparison
    result = {
        "design": "clip_multimodal_dense",
        "seed": seed,
        "split": "range_outer",
        "clip_model": CLIP_MODEL,
        "architecture": {
            "text_to_image": "CLIP class-prompt similarity maps plus parts-list FiLM on four visual taps",
            "image_to_text": "fused visual pooling, predicted-mask geometry, CLIP text embedding and exact parsed values",
            "text_tower_trainable_blocks": training["text_blocks_trainable"],
            "image_tower_trainable_blocks": training["image_blocks_trainable"],
            "image_tower": "frozen OpenAI CLIP ViT-B/32; multi-level features cached for efficient training",
            "consistency_classes": list(CONFLICT_NAMES),
            "read_quality_target": "foreground mask IoU",
        },
        "config": {"data": str(data), "split": str(split_path), "device": str(dev),
                   "epochs_max": epochs, "min_epochs": min_epochs, "patience": patience, "batch": batch,
                   "budget_minutes": budget_minutes, "n_fit_records": len(fit_records),
                   "n_outer_records": len(outer_records),
                   "dense_checkpoint": str(dense_checkpoint) if dense_checkpoint else None, **training},
        "metrics": metrics,
        "outer_predictions": [
            {"id": r["id"], "geometry_id": r["geometry_id"],
             "planform": None if v is None else [float(x) for x in v],
             "planform_quality_gated": None if gv is None else [float(x) for x in gv],
             "quality_gate_passed": gv is not None,
             "consistency_probabilities": [float(x) for x in p],
             "quality_iou_predicted": float(q), "quality_iou_true": float(qt),
             "abs_error_pct_mac": float(e)}
            for r, v, gv, p, q, qt, e in zip(
                outer_records, vectors, gated_vectors, consistency, quality, mask_quality,
                _record_errors(outer_records, vectors, z_ratio),
            )
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = model_out or Path("weights") / f"clip_multimodal_range_seed{seed}.pt"
    save_multimodal_checkpoint(model, checkpoint, dense_checkpoint)
    result["config"]["checkpoint"] = str(checkpoint)
    (out / f"clip_multimodal_seed{seed}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _record_errors(records: list, vectors: list, z_ratio: float) -> np.ndarray:
    errors = np.full(len(records), UNREADABLE, dtype=float)
    ix = [i for i, v in enumerate(vectors) if v is not None]
    if ix:
        m = margins([records[i] for i in ix], np.stack([vectors[i] for i in ix]), z_ratio, STYLE)
        truth = np.array([records[i]["static_margin"] for i in ix])
        errors[ix] = np.abs(m["vlm"] - truth) * 100
    return errors


def _apply_quality_gate(vectors: list, quality: np.ndarray, threshold: float) -> list:
    return [None if score < threshold else vector for vector, score in zip(vectors, quality)]


def _paired_median_comparison(new_error: np.ndarray, baseline_error: np.ndarray,
                              groups: np.ndarray, seed: int = 0, n_boot: int = 5000) -> dict:
    from iha.stats import resample_indices

    rng = np.random.default_rng(seed)
    differences, reductions = [], []
    for indices in resample_indices(len(new_error), rng, n_boot, groups):
        new_median = float(np.median(new_error[indices]))
        base_median = float(np.median(baseline_error[indices]))
        differences.append(new_median - base_median)
        reductions.append(100 * (1 - new_median / base_median) if base_median else 0.0)
    new_median, base_median = float(np.median(new_error)), float(np.median(baseline_error))
    return {
        "new_median": new_median,
        "dense_baseline_median": base_median,
        "difference_new_minus_baseline": new_median - base_median,
        "difference_ci95": [float(x) for x in np.percentile(differences, [2.5, 97.5])],
        "reduction_pct": 100 * (1 - new_median / base_median) if base_median else 0.0,
        "reduction_ci95": [float(x) for x in np.percentile(reductions, [2.5, 97.5])],
        "bootstrap_resamples": n_boot,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    parser.add_argument("--split", type=Path, default=Path("results/range_split_v1/split.json"))
    parser.add_argument("--out", type=Path, default=Path("results/clip_multimodal_v1"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--budget-minutes", type=float, default=60)
    parser.add_argument("--limit", type=int, default=None, help="quick code check only; not a result")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dense-checkpoint", type=Path, default=None,
                        help="initialize image tower, multiscale projections and mask decoder from clip_dense")
    parser.add_argument("--model-out", type=Path, default=None,
                        help="trainable model weights (default: weights/clip_multimodal_range_seed<S>.pt)")
    args = parser.parse_args()
    result = run_range(args.data, args.split, args.out, args.seed, args.epochs, args.min_epochs,
                       args.patience, args.batch, args.threads, args.budget_minutes, args.limit, args.device,
                       args.dense_checkpoint, args.model_out)
    print(json.dumps({"design": result["design"], "seed": result["seed"], "metrics": result["metrics"],
                      "training": {k: result["config"][k] for k in
                                   ("device", "best_epoch", "stop_reason", "train_seconds")}}, indent=2))


if __name__ == "__main__":
    main()
