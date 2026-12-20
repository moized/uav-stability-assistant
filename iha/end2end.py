"""End-to-end path (no physics at inference): frozen CLIP ViT-B/32 image embedding + numbers parsed from the
text -> static margin, with a small MLP. Trained on the same VLM labels as every other method.

The image is shared by the layouts of one geometry, so embeddings are cached per image file in
<cache>/clip_vitb32.npz (path -> 512-d L2-normalised embedding and the measured encode time in seconds).
Ablations of the same model: use_image=False (text only) and use_text=False (image only).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

CLIP_NAME, CLIP_WEIGHTS = "ViT-B-32", "openai"
# OpenAI's weights were trained with QuickGELU, but open_clip's "ViT-B-32" config uses GELU unless told otherwise.
# Results saved up to 15 December 2026 used GELU by mistake (the warning was missed); fixed on 15 December. On the
# sketch drawings the two embeddings have a median cosine similarity of 0.965, and the frozen end-to-end model
# (seed 0) moves from 7.98 to 8.03 % MAC on the test split and from 12.49 to 11.99 out of distribution.
QUICK_GELU = True


def clip_model():
    import open_clip
    model, _, prep = open_clip.create_model_and_transforms(CLIP_NAME, pretrained=CLIP_WEIGHTS,
                                                           force_quick_gelu=QUICK_GELU)
    model.eval()
    return model, prep


def embed(data: Path, records: list, style: str, cache_dir: Path | None = None, clip=None):
    """Embeddings (n, 512) float32 and per-image encode times [s] for `records` in `style`.

    Each image is encoded once; the time measured then is reused for every record that shares the image."""
    from PIL import Image
    data = Path(data)
    cache_dir = Path(cache_dir) if cache_dir is not None else data / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / ("clip_vitb32_quickgelu.npz" if QUICK_GELU else "clip_vitb32.npz")
    store = {}
    if f.exists():
        z = np.load(f, allow_pickle=False)
        store = {str(p): (e, float(t)) for p, e, t in zip(z["paths"], z["emb"], z["sec"])}
    paths = [r["images"][style] for r in records]
    missing = sorted({p for p in paths if p not in store})
    if missing:
        model, prep = clip if clip is not None else clip_model()
        with torch.no_grad():
            for p in missing:
                t0 = time.perf_counter()
                e = model.encode_image(prep(Image.open(data / p).convert("RGB")).unsqueeze(0))
                store[p] = ((e / e.norm(dim=-1, keepdim=True))[0].numpy().astype(np.float32), time.perf_counter() - t0)
        keys = sorted(store)
        np.savez(f, paths=np.array(keys), emb=np.stack([store[k][0] for k in keys]),
                 sec=np.array([store[k][1] for k in keys]))
    E = np.stack([store[p][0] for p in paths]).astype(np.float32)
    return E, [store[p][1] for p in paths]


class MLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 256, p: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hidden // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


# Regularisation grid, selected on the held-out training geometries only (validation and test are not used).
GRID = [dict(hidden=h, dropout=d, wd=w, pca=k) for h in (64, 256) for d in (0.1, 0.3) for w in (1e-4, 1e-2)
        for k in (None, 64)]


class _Candidate:
    """One configuration: optional PCA of the image embedding, standardisation, MLP."""

    def __init__(self, cfg: dict, use_image: bool, use_text: bool):
        self.cfg, self.use_image, self.use_text = cfg, use_image, use_text

    def features(self, E: np.ndarray, T: np.ndarray, fit: bool = False) -> np.ndarray:
        parts = []
        if self.use_image:
            k = self.cfg["pca"]
            if k:
                if fit:
                    self.e_mu = E.mean(0)
                    self.V = np.linalg.svd(E - self.e_mu, full_matrices=False)[2][:k].T
                parts.append((E - self.e_mu) @ self.V)
            else:
                parts.append(E)
        if self.use_text:
            parts.append(T)
        X = np.concatenate(parts, axis=1).astype(np.float32)
        if fit:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return ((X - self.mu) / self.sd).astype(np.float32)


class EndToEnd:
    """[image embedding | text features] -> MLP (MSE). Early stopping and the choice among GRID both use 10 % of
    the training geometries held out (grouped, so the two layouts of a geometry stay together)."""

    def __init__(self, seed: int = 0, epochs: int = 400, patience: int = 40, lr: float = 1e-3, batch: int = 128,
                 use_image: bool = True, use_text: bool = True, grid: list | None = None):
        assert use_image or use_text
        self.seed, self.epochs, self.patience, self.lr, self.batch = seed, epochs, patience, lr, batch
        self.use_image, self.use_text = use_image, use_text
        grid = GRID if grid is None else grid
        # PCA only applies to the image embedding
        self.grid = [g for g in grid if use_image or not g["pca"]]

    def config(self) -> dict:
        return {"model": "MLP (2 hidden layers, GELU)", "grid": self.grid, "chosen": self.best.cfg,
                "epochs_max": self.epochs, "patience": self.patience, "lr": self.lr, "batch": self.batch,
                "use_image": self.use_image, "use_text": self.use_text,
                "image_encoder": f"{CLIP_NAME}/{CLIP_WEIGHTS} (frozen, quick_gelu={QUICK_GELU})", "seed": self.seed}

    def _train(self, c: _Candidate, Xt, yt, Xv, yv):
        torch.manual_seed(self.seed)
        c.model = MLP(Xt.shape[1], c.cfg["hidden"], c.cfg["dropout"])
        opt = torch.optim.AdamW(c.model.parameters(), lr=self.lr, weight_decay=c.cfg["wd"])
        best, best_ep, state = np.inf, -1, None
        for ep in range(self.epochs):
            c.model.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.batch):
                idx = perm[i:i + self.batch]
                loss = nn.functional.mse_loss(c.model(Xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            c.model.eval()
            with torch.no_grad():
                v = float(nn.functional.l1_loss(c.model(Xv), yv))
            if v < best - 1e-6:
                best, best_ep = v, ep
                state = {k: t.detach().clone() for k, t in c.model.state_dict().items()}
            elif ep - best_ep >= self.patience:
                break
        c.model.load_state_dict(state)
        c.model.eval()
        c.holdout_mae, c.best_epoch, c.epochs_run = best, best_ep, ep + 1
        return c

    def fit(self, E: np.ndarray, T: np.ndarray, y: np.ndarray, groups: list) -> "EndToEnd":
        rng = np.random.default_rng(self.seed)
        g = np.array(sorted(set(groups)))
        hold = set(rng.choice(g, size=max(1, len(g) // 10), replace=False).tolist())
        va = np.array([x in hold for x in groups])
        t0 = time.perf_counter()
        yt, yv = torch.tensor(y[~va], dtype=torch.float32), torch.tensor(y[va], dtype=torch.float32)
        tried = []
        for cfg in self.grid:
            c = _Candidate(cfg, self.use_image, self.use_text)
            Xt = torch.tensor(c.features(E[~va], T[~va], fit=True))
            Xv = torch.tensor(c.features(E[va], T[va]))
            tried.append(self._train(c, Xt, yt, Xv, yv))
        self.best = min(tried, key=lambda c: c.holdout_mae)
        self.fit_info = {"holdout_mae": self.best.holdout_mae, "best_epoch": self.best.best_epoch,
                         "epochs_run": self.best.epochs_run, "n_fit": int((~va).sum()), "n_holdout": int(va.sum()),
                         "grid_holdout_mae": [[c.cfg, c.holdout_mae] for c in tried],
                         "seconds": time.perf_counter() - t0}
        return self

    def predict(self, E: np.ndarray, T: np.ndarray) -> np.ndarray:
        X = torch.tensor(self.best.features(E, T))
        with torch.no_grad():
            return self.best.model(X).numpy().astype(float)
