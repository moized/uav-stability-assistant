"""CLIP end to end, fine-tuned: the usual way to use CLIP for a task, its image embedding and the numbers of the text into
one network that predicts the margin, with the image encoder trained on our drawings instead of frozen.

Model: CLIP ViT-B/32 image tower (OpenAI weights) -> L2-normalised 512-d embedding, joined with the 21 standardised
text numbers (iha.baselines.text_features) -> MLP head (as iha.end2end.MLP, 256 hidden) -> static margin. Trainable:
the last `blocks` transformer blocks, the final layer norm and projection of the image tower, and the head; the
earlier blocks stay frozen (a fixed choice, made before any result, to fit the CPU budget). Training: sketch-style
training drawings with small random affine changes, AdamW (encoder 1e-5, head 1e-3), MSE, up to 30 epochs with early
stopping (patience 5) on 10 % of the training geometries held out (grouped, as iha.end2end). A first run capped at
12 epochs was still improving on those held-out geometries at its last epoch, so the cap was raised; that run had
already computed its test and out-of-distribution errors (4.59 and 10.53 % MAC, seed 0). Evaluation on the test and out-of-distribution splits,
paired with the U-Net and physics and with the frozen end-to-end model of the same seed (results/baselines_v3*), and the
main-claim reduction against this stronger baseline (paired cluster bootstrap).

Run: python -m iha.clip_finetune --data data/iha_v1 --out results/clip_ft_v2 --seed 0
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

# Frozen end-to-end and hybrid predictions of the same seed, with CLIP loaded correctly (QuickGELU; v3).
PRED_DIRS = {0: "results/baselines_v3", 1: "results/baselines_v3_seed1", 2: "results/baselines_v3_seed2"}
FT_E2E = "results/clip_ft_v2/predictions_sketch_seed{seed}.csv"          # this model's own saved predictions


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


def trainable_tail(visual: nn.Module, blocks: int) -> list:
    """Freeze the image tower except its last `blocks` transformer blocks, final layer norm and projection;
    return the parameters left trainable."""
    for p in visual.parameters():
        p.requires_grad = False
    res = visual.transformer.resblocks
    params = [p for b in list(res)[len(res) - blocks:] for p in b.parameters()]
    params += list(visual.ln_post.parameters()) + [visual.proj]
    for p in params:
        p.requires_grad = True
    return params


class FineTunedCLIP(nn.Module):
    def __init__(self, visual: nn.Module, n_text: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        from iha.end2end import MLP
        self.visual = visual
        self.head = MLP(512 + n_text, hidden, dropout)

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        e = self.visual(img)
        e = e / e.norm(dim=-1, keepdim=True)
        return self.head(torch.cat([e, txt], dim=1))


def _augment():
    from torchvision import transforms
    return transforms.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.9, 1.05), fill=255)


def _batches(idx, size, rng):
    idx = np.array(idx)
    rng.shuffle(idx)
    return [idx[i:i + size] for i in range(0, len(idx), size)]


def compare(recs: list, p_ft: np.ndarray, seed: int, split: str, style: str = "sketch") -> dict:
    """The fine-tuned model against the frozen end-to-end model and the U-Net with physics of the same seed, record by
    record, with the main-claim reduction against the fine-tuned model (paired cluster bootstrap)."""
    from iha.eval_claim import reduction
    yt = np.array([r["static_margin"] for r in recs])
    groups = np.array([r["geometry_id"] for r in recs])
    cols = {}
    with open(Path(PRED_DIRS[seed]) / f"predictions_{split}_{style}.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cols[r["id"]] = (float(r["end2end"]), float(r["hybrid_unet_vlm"]), float(r["hybrid_unet"]))
    p_fr, p_hv, p_hf = (np.array([cols[r["id"]][k] for r in recs]) for k in range(3))
    preds = {"clip_finetuned": p_ft, "end2end_frozen": p_fr, "hybrid_unet_vlm": p_hv, "hybrid_unet": p_hf}
    err = {n: np.abs(p - yt) * 100 for n, p in preds.items()}
    d = {n: {"sm_medae_pct_mac": float(np.median(err[n])), "sm_mae_pct_mac": float(err[n].mean()),
             "stable_acc": float(((p > 0) == (yt > 0)).mean())} for n, p in preds.items()}
    for n in ("hybrid_unet_vlm", "hybrid_unet"):
        d[n]["reduction_vs_clip_finetuned"] = reduction(err[n], err["clip_finetuned"], np.random.default_rng(0),
                                                        5000, groups)
    d["clip_finetuned"]["reduction_vs_frozen"] = reduction(err["clip_finetuned"], err["end2end_frozen"],
                                                           np.random.default_rng(0), 5000, groups)
    return {"n": len(recs), "paired_with": PRED_DIRS[seed], **d}


def recompare(data: Path, out: Path, seed: int, style: str = "sketch") -> dict:
    """Redo the comparisons of a saved run from its predictions (after the paired baselines were re-run)."""
    from iha.baselines import load
    f = out / f"summary_{style}_seed{seed}.json"
    res = json.loads(f.read_text())
    saved = {}
    with open(out / f"predictions_{style}_seed{seed}.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            saved[(r["split"], r["id"])] = float(r["clip_finetuned"])
    for split in ("test", "ood"):
        recs = [r for r in load(data, split) if (split, r["id"]) in saved]
        res["splits"][split] = compare(recs, np.array([saved[(split, r["id"])] for r in recs]), seed, split, style)
    f.write_text(json.dumps(res, indent=1, default=str))
    return res


def run(data: Path, out: Path, seed: int = 0, blocks: int = 4, epochs: int = 30, patience: int = 5,
        batch: int = 32, style: str = "sketch", threads: int = 4, limit: int | None = None) -> dict:
    """limit: use only the first records of each split (a quick check of the code, not a result)."""
    from PIL import Image

    from iha.baselines import load, text_features
    from iha.end2end import clip_model
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    clip, prep = clip_model()
    train = load(data, "train")[:limit]
    T = np.stack([text_features(r["text"]) for r in train])
    t_mu, t_sd = T.mean(0), T.std(0) + 1e-6
    y = np.array([r["static_margin"] for r in train], dtype=np.float32)
    g = np.array(sorted({r["geometry_id"] for r in train}))
    hold = set(rng.choice(g, size=max(1, len(g) // 10), replace=False).tolist())
    va = np.array([r["geometry_id"] in hold for r in train])
    model = FineTunedCLIP(clip.visual, T.shape[1])
    enc = trainable_tail(model.visual, blocks)
    opt = torch.optim.AdamW([{"params": enc, "lr": 1e-5, "weight_decay": 0.05},
                             {"params": model.head.parameters(), "lr": 1e-3, "weight_decay": 1e-4}])
    aug = _augment()
    cache = {}

    def images(recs, train_mode):
        out_ = []
        for r in recs:
            p = data / r["images"][style]
            if p not in cache:
                cache[p] = Image.open(p).convert("RGB")
            im = cache[p]
            out_.append(prep(aug(im) if train_mode else im))
        return torch.stack(out_)

    def texts(recs):
        return torch.tensor(((np.stack([text_features(r["text"]) for r in recs]) - t_mu) / t_sd).astype(np.float32))

    def predict(recs):
        model.eval()
        P = []
        with torch.no_grad():
            for i in range(0, len(recs), 64):
                b = recs[i:i + 64]
                P.append(model(images(b, False), texts(b)).numpy())
        return np.concatenate(P).astype(float)

    fit_idx, va_recs = np.nonzero(~va)[0], [r for r, v in zip(train, va) if v]
    best, best_ep, state, log, t0 = np.inf, -1, None, [], time.perf_counter()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for b in _batches(fit_idx, batch, rng):
            recs = [train[i] for i in b]
            loss = nn.functional.mse_loss(model(images(recs, True), texts(recs)), torch.tensor(y[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        mae = float(np.mean(np.abs(predict(va_recs) - y[va])) * 100)
        log.append({"epoch": ep, "train_mse": tot / len(fit_idx), "holdout_mae_pct_mac": mae,
                    "seconds": time.perf_counter() - t0})
        print(json.dumps(log[-1]), flush=True)
        if mae < best - 1e-6:
            best, best_ep = mae, ep
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= patience:
            break
    model.load_state_dict(state)
    res = {"what": __doc__.split("\n\n")[0], "seed": seed, "style": style,
           "config": {"data": str(data), "trainable_blocks": blocks, "epochs_max": epochs, "patience": patience,
                      "batch": batch, "lr_encoder": 1e-5, "lr_head": 1e-3, "augmentation": "affine: 5 deg, 3 %, 0.9-1.05",
                      "n_fit": int(len(fit_idx)), "n_holdout": int(va.sum()), "best_epoch": best_ep,
                      "holdout_mae_pct_mac": best, "train_seconds": time.perf_counter() - t0,
                      "trainable_params": int(sum(p.numel() for p in enc) + sum(p.numel() for p in model.head.parameters()))},
           "log": log, "splits": {}}
    rows = []
    for split in ("test", "ood"):
        recs = load(data, split)[:limit]
        p_ft = predict(recs)
        res["splits"][split] = compare(recs, p_ft, seed, split, style)
        rows += [[split, r["id"], r["geometry_id"], r["static_margin"], a] for r, a in zip(recs, p_ft)]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"predictions_{style}_seed{seed}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "id", "geometry_id", "static_margin", "clip_finetuned"])
        w.writerows(rows)
    (out / f"summary_{style}_seed{seed}.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--out", default="results/clip_ft_v2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first records of each split only (code check)")
    ap.add_argument("--recompare", action="store_true", help="only redo the comparisons of a saved run")
    a = ap.parse_args()
    if a.recompare:
        r = recompare(Path(a.data), Path(a.out), a.seed)
        print(json.dumps({s: {k: v["sm_medae_pct_mac"] for k, v in d.items() if isinstance(v, dict)}
                          for s, d in r["splits"].items()}, indent=1))
        return
    r = run(Path(a.data), Path(a.out), a.seed, a.blocks, a.epochs, threads=a.threads, limit=a.limit)
    print(json.dumps({s: {k: v["sm_medae_pct_mac"] for k, v in d.items() if isinstance(v, dict)}
                      for s, d in r["splits"].items()}, indent=1))


if __name__ == "__main__":
    main()
