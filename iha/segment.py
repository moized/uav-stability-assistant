"""Hybrid path, perception stage: a small U-Net segments the top view into fuselage / wing / tail / fin.

Geometry is then read from the predicted class masks (trapezoid fits, as in iha/classical.py) and passed to the
physics (analytic formula or VLM). Trained on CPU, at 256 x 256 pixels in the final version.
The input size and width are saved next to the weights (unet.json) and read back by load_unet().

Run: python -m iha.segment --data data/iha_v1 --out results/seg_v3 --epochs 10 --seed 0 --size 256 --base 12
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from iha.classical import _fit_trapezoid

N_CLASSES = 5
SIZE = 128   # network input size in pixels; set by train() and load_unet()


def set_size(size: int) -> None:
    global SIZE
    SIZE = int(size)


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base: int = 16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.d1, self.d2, self.d3, self.d4 = _block(3, c[0]), _block(c[0], c[1]), _block(c[1], c[2]), _block(c[2], c[3])
        self.u3, self.u2, self.u1 = _block(c[3] + c[2], c[2]), _block(c[2] + c[1], c[1]), _block(c[1] + c[0], c[0])
        self.head = nn.Conv2d(c[0], N_CLASSES, 1)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(F.max_pool2d(x1, 2))
        x3 = self.d3(F.max_pool2d(x2, 2))
        x4 = self.d4(F.max_pool2d(x3, 2))
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        y = self.u3(up(x4, x3))
        y = self.u2(up(y, x2))
        y = self.u1(up(y, x1))
        return self.head(y)


def load_image(path: Path | Image.Image) -> torch.Tensor:
    im = (path if isinstance(path, Image.Image) else Image.open(path)).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)


def load_mask(path: Path) -> torch.Tensor:
    m = Image.open(path).resize((SIZE, SIZE), Image.NEAREST)
    return torch.from_numpy(np.asarray(m, dtype=np.int64))


def geometry_records(data: Path, split: str) -> list:
    seen, out = set(), []
    for line in open(data / "records.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["split"] == split and r["conflict"] is None and r["geometry_id"] not in seen:
            seen.add(r["geometry_id"])
            out.append(r)
    return out


def tensors(data: Path, recs: list, styles=("drawing", "sketch")):
    X, Y = [], []
    for r in recs:
        for s in styles:
            X.append(load_image(data / r["images"][s]))
            Y.append(load_mask(data / r["masks"][s]))
    return torch.stack(X), torch.stack(Y)


def miou(pred: torch.Tensor, y: torch.Tensor) -> dict:
    out = {}
    for c, name in enumerate(["background", "fuselage", "wing", "htail", "vtail"]):
        inter = ((pred == c) & (y == c)).sum().item()
        union = ((pred == c) | (y == c)).sum().item()
        out[name] = inter / union if union else float("nan")
    out["mean_parts"] = float(np.nanmean([out[k] for k in ("fuselage", "wing", "htail", "vtail")]))
    return out


def deskew_classes(cls: np.ndarray) -> np.ndarray:
    """Remove a small rotation (sketch style) using the principal axis of the whole body (nearest-label rotate)."""
    from scipy import ndimage
    ys, xs = np.nonzero(cls > 0)
    if len(xs) < 10:
        return cls
    w, v = np.linalg.eigh(np.cov(np.stack([xs - xs.mean(), ys - ys.mean()])))
    major = v[:, int(np.argmax(w))]
    angle = float(np.degrees(np.arctan2(major[1], major[0])))
    angle = angle - 180 if angle > 90 else angle + 180 if angle < -90 else angle
    if abs(angle) > 20 or abs(angle) < 0.3:
        return cls
    return ndimage.rotate(cls, angle, reshape=False, order=0, mode="constant", cval=0)


def load_unet(path: Path) -> UNet:
    """Weights plus the sidecar unet.json (input size, width). Without a sidecar: v0 defaults (128 px, base 16)."""
    path = Path(path)
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    set_size(meta.get("size", 128))
    model = UNet(base=meta.get("base", 16))
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def predict_classes(model: nn.Module, img_path: Path | Image.Image, out_size: int = 256) -> np.ndarray:
    """U-Net class map at full resolution (logits upsampled before the argmax)."""
    with torch.no_grad():
        logits = model(load_image(img_path).unsqueeze(0))
        logits = F.interpolate(logits, size=(out_size, out_size), mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].numpy().astype(np.uint8)


def geometry_from_classes(cls: np.ndarray) -> dict | None:
    """Planform in pixels from a class map (nose up); small rotations are removed first."""
    cls = deskew_classes(cls)
    body = cls > 0
    rows = np.nonzero(body.any(axis=1))[0]
    if len(rows) < 5:
        return None
    r0, r1 = int(rows.min()), int(rows.max())
    fus = cls == 1
    center = float(np.median(np.nonzero(fus)[1])) if fus.any() else float(np.nonzero(body.any(axis=0))[0].mean())
    fus_w = float(np.median(fus.sum(axis=1)[fus.sum(axis=1) > 0])) if fus.any() else 2.0
    out = {"fus_len": float(r1 - r0 + 1)}
    for name, c in (("wing", 2), ("htail", 3)):
        m = cls == c
        if m.sum() < 5:
            return None
        rr = np.nonzero(m.any(axis=1))[0]
        t, semi = _fit_trapezoid(m[rr.min():rr.max() + 1], int(rr.min()), center, fus_w / 2)
        if t is None:
            return None
        t.x_le_root -= r0
        t.x_le_tip -= r0
        out[name] = t
        if name == "wing":
            out["span_px"] = 2 * semi + 1
    return out


def train(data: Path, out: Path, epochs: int, seed: int, batch: int = 16, lr: float = 2e-3, size: int = 128,
          base: int = 16, styles=("drawing", "sketch"), only: set | None = None) -> dict:
    """only: train on these training geometries alone (iha.eval_range_split); validation is unchanged."""
    set_size(size)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    tr = [r for r in geometry_records(data, "train") if only is None or r["geometry_id"] in only]
    Xtr, Ytr = tensors(data, tr, styles)
    Xva, Yva = tensors(data, geometry_records(data, "val"), styles)
    model = UNet(base=base)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(Xtr) + batch - 1) // batch))
    w = torch.tensor([0.2, 1.0, 1.0, 1.5, 2.0])   # rare thin parts (tail, fin) weigh more
    log = []
    for ep in range(epochs):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(Xtr), batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(model(Xtr[idx]), Ytr[idx], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(Xva[i:i + 64]).argmax(1) for i in range(0, len(Xva), 64)])
        m = miou(pred, Yva)
        log.append({"epoch": ep, "train_loss": tot / len(Xtr), "val_miou_parts": m["mean_parts"],
                    "seconds": time.perf_counter() - t0})
        print(json.dumps(log[-1]), flush=True)
        torch.save(model.state_dict(), out / "unet.pt")   # saved every epoch, so a cut-off run keeps its weights
        (out / "unet.json").write_text(json.dumps({"size": SIZE, "base": base, "epochs_done": ep + 1}) + "\n",
                                       encoding="utf-8")
    res = {"seed": seed, "epochs": epochs, "batch": batch, "lr": lr, "size": SIZE, "base": base, "styles": list(styles),
           "n_train_images": len(Xtr),
           "n_val_images": len(Xva), "params": sum(p.numel() for p in model.parameters()), "log": log,
           "val_miou": m}
    (out / "train_log.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--out", default="results/seg_v3")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--styles", default="drawing,sketch", help="image styles to train on (decision 36 adds technical)")
    a = ap.parse_args()
    train(Path(a.data), Path(a.out), a.epochs, a.seed, size=a.size, base=a.base, styles=tuple(a.styles.split(",")))


if __name__ == "__main__":
    main()
