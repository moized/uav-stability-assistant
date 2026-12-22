"""Corrupted inputs (course guideline §4, "missing, corrupted, or conflicting inputs"): how do the methods behave
when the drawing becomes unreliable?

Image corruptions, applied to every image of one split (all other files are linked unchanged):
  noise   : Gaussian pixel noise, sigma 25/255
  blur    : Gaussian blur, radius 2 px
  lowres  : down to 96 px and back up
  rotate  : 15 degrees, sign random per image, white fill (training sketches rotate up to 6 degrees)
  occlude : a white rectangle over 15 % of the image at a random place (may hide part of the aircraft)
  jpeg    : JPEG quality 10
Extra kinds for the reading-quality gate (decision 25; not part of KINDS):
  noise15, noise40 : Gaussian pixel noise with sigma 15/255 and 40/255
  saltpepper       : 5 % of the pixels set to black or white
Each corrupted split goes through the same harness as the clean one (iha.baselines.run), so all methods stay
paired with the clean run. Missing text is handled by the assistant, which abstains and says what is missing
(iha.text.parse, iha.assistant); conflicting inputs are in iha.eval_conflict.

Run: python -m iha.eval_robustness --data data/iha_v1 --unet results/seg_v3/unet.pt --split test --kinds noise blur
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from iha.baselines import load

KINDS = ("noise", "blur", "lowres", "rotate", "occlude", "jpeg")
GATE_KINDS = ("noise15", "noise40", "saltpepper")


def corrupt(img: Image.Image, kind: str, rng: np.random.Generator) -> Image.Image:
    img = img.convert("RGB")
    W, H = img.size
    if kind.startswith("noise"):
        sigma = 25.0 if kind == "noise" else float(kind[len("noise"):])
        a = np.asarray(img, dtype=np.float32) + rng.normal(0.0, sigma, size=(H, W, 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == "saltpepper":
        a = np.asarray(img).copy()
        hit = rng.random((H, W)) < 0.05
        a[hit] = np.where(rng.random(int(hit.sum())) < 0.5, 0, 255)[:, None]
        return Image.fromarray(a)
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(2))
    if kind == "lowres":
        return img.resize((96, 96), Image.BILINEAR).resize((W, H), Image.BILINEAR)
    if kind == "rotate":
        return img.rotate(15.0 * float(rng.choice([-1.0, 1.0])), resample=Image.BILINEAR, fillcolor=(255, 255, 255))
    if kind == "occlude":
        w, h = int(W * 0.15 ** 0.5), int(H * 0.15 ** 0.5)
        x0, y0 = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
        out = img.copy()
        ImageDraw.Draw(out).rectangle([x0, y0, x0 + w, y0 + h], fill=(255, 255, 255))
        return out
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=10)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(kind)


def make_view(data: Path, split: str, kind: str, root: Path, seed: int = 0) -> Path:
    """A copy of the dataset in which the images of `split` are corrupted; other files are symbolic links.
    The CLIP embedding cache is carried over without the corrupted images."""
    data, view = Path(data), Path(root) / kind
    recs = load(data, split) + load(data, split, conflicts=True)
    targets = {r["images"][s] for r in recs for s in r["images"]}
    if not (view / "records.jsonl").exists():
        (view / "img").mkdir(parents=True, exist_ok=True)
        for p in sorted((data / "img").iterdir()):
            rel, dst = f"img/{p.name}", view / "img" / p.name
            if dst.exists() or dst.is_symlink():
                continue
            if rel in targets:
                rng = np.random.default_rng([seed, zlib.crc32(f"{kind}/{rel}".encode())])
                corrupt(Image.open(p), kind, rng).save(dst)
            else:
                dst.symlink_to(p.resolve())
        src = data / "cache" / "clip_vitb32.npz"
        if src.exists():
            z = np.load(src, allow_pickle=False)
            keep = [i for i, q in enumerate(z["paths"]) if str(q) not in targets]
            (view / "cache").mkdir(exist_ok=True)
            np.savez(view / "cache" / "clip_vitb32.npz", paths=z["paths"][keep], emb=z["emb"][keep],
                     sec=z["sec"][keep])
        shutil.copy(data / "records.jsonl", view / "records.jsonl")   # written last: marks the view complete
    return view


def run(data: Path, unet_path: Path | None, split: str, out: Path, kinds=KINDS, style: str = "sketch",
        seed: int = 0, root: Path | None = None) -> dict:
    from iha.baselines import run as run_methods
    data = Path(data)
    root = Path(root) if root is not None else data.parent / f"{data.name}_corrupt"
    res = {"split": split, "style": style, "seed": seed, "kinds": {}}
    for k in kinds:
        r = run_methods(make_view(data, split, k, root, seed), unet_path, split, Path(out) / k, style, seed)
        res["kinds"][k] = {m: {f: v[f] for f in ("coverage", "sm_mae_pct_mac", "sm_mae_95ci", "sm_medae_pct_mac",
                                                 "stable_acc", "stable_acc_95ci", "band_acc")}
                           for m, v in r["methods"].items()}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"robustness_{split}_{style}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--unet", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--style", default="sketch")
    ap.add_argument("--kinds", nargs="*", default=list(KINDS))
    ap.add_argument("--out", default="results/robustness_v2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(Path(a.data), Path(a.unet) if a.unet else None, a.split, Path(a.out), a.kinds, a.style, a.seed)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
