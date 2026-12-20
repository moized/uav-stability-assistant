"""Reading-quality gate (decision 25): the assistant abstains when the drawing cannot be read reliably.

Three scores per drawing:
  noise      : pixel noise on the paper (grey residual against a 3x3 median, away from the pen lines)
  fragments  : share of the U-Net's body pixels outside the largest connected piece (noise makes scattered blobs)
  asymmetry  : 1 - IoU of the U-Net body mask with its mirror image about the fuselage axis (after deskewing);
               a planform seen from above is symmetric
The thresholds are the 99.5th percentiles of the scores on CLEAN validation drawings of both styles (one-class
calibration). No corrupted image is used to set them, so the gate is not tuned to the corruption benchmark; it was
designed after that benchmark showed the failure under noise, which the report states.

Run: python -m iha.gate --data data/iha_v1 --unet results/seg_v3/unet.pt --out results/gate_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

SCORES = ("noise", "fragments", "asymmetry")
PERCENTILE = 99.5
# Clean drawings have no stray pieces at all (the percentile is 0), so a floor that cannot change the measured
# geometry is set before any corrupted image was scored: stray pieces up to 0.5 % of the body area are tolerated.
FLOORS = {"fragments": 0.005}


def noise_level(img: Image.Image) -> float:
    """Pixel noise on the paper only: grey residual against a 3x3 median, on pixels whose 7x7 neighbourhood
    median is bright (paper, away from the pen lines, whose edges would otherwise count as noise)."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    paper = ndimage.median_filter(g, size=7) > 200
    if paper.sum() < 100:
        return 255.0
    r = (g - ndimage.median_filter(g, size=3))[paper]
    return float(1.4826 * np.median(np.abs(r - np.median(r))) + np.mean(np.abs(r)))


def mask_scores(cls: np.ndarray) -> dict:
    from iha.segment import deskew_classes
    cls = deskew_classes(cls)
    body = cls > 0
    if body.sum() < 10:
        return {"fragments": 1.0, "asymmetry": 1.0}
    lab, n = ndimage.label(body, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(lab.ravel())[1:]
    fragments = 1.0 - sizes.max() / sizes.sum()
    main = lab == (int(np.argmax(sizes)) + 1)
    fus = (cls == 1) & main
    cols = np.nonzero(fus)[1] if fus.any() else np.nonzero(main)[1]
    two_c = int(round(2 * float(np.median(cols))))
    ys, xs = np.nonzero(body)
    xm = two_c - xs
    inside = (xm >= 0) & (xm < body.shape[1])
    mirror = np.zeros_like(body)
    mirror[ys[inside], xm[inside]] = True
    inter, union = np.logical_and(body, mirror).sum(), np.logical_or(body, mirror).sum()
    return {"fragments": float(fragments), "asymmetry": float(1.0 - inter / max(union, 1))}


def scores(image: Path | Image.Image, cls: np.ndarray) -> dict:
    img = Image.open(image) if not isinstance(image, Image.Image) else image
    return {"noise": noise_level(img), **mask_scores(cls)}


def check(s: dict, thresholds: dict) -> list:
    """Names of the scores above their thresholds (empty list: the drawing passes)."""
    return [k for k in SCORES if s[k] > thresholds[k]]


def message(failed: list) -> str:
    why = {"noise": "the image is noisy", "fragments": "the parts read from it are scattered",
           "asymmetry": "the planform read from it is not symmetric"}
    return ("The drawing could not be read reliably (" + "; ".join(why[k] for k in failed) +
            "), so no stability answer is given. Please send a cleaner top view, nose up.")


def load_thresholds(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["thresholds"]


def calibrate(data: Path, unet_path: Path, out: Path, split: str = "val", styles=("sketch", "drawing")) -> dict:
    from iha.baselines import load
    from iha.segment import load_unet, predict_classes
    unet = load_unet(unet_path)
    paths = sorted({r["images"][s] for r in load(data, split) for s in styles})
    rows = []
    for rel in paths:
        s = scores(data / rel, predict_classes(unet, data / rel))
        rows.append({"image": rel, **s})
    thr = {k: max(float(np.percentile([r[k] for r in rows], PERCENTILE)), FLOORS.get(k, 0.0)) for k in SCORES}
    res = {"calibration": f"{PERCENTILE}th percentile of each score on clean {split} drawings ({', '.join(styles)}), "
                          f"with floors {FLOORS}",
           "n_images": len(rows), "unet": str(unet_path), "thresholds": thr,
           "clean_score_quantiles": {k: {q: float(np.percentile([r[k] for r in rows], q)) for q in (50, 90, 99, 100)}
                                     for k in SCORES},
           "clean_rejected_fraction": float(np.mean([bool(check(r, thr)) for r in rows]))}
    out.mkdir(parents=True, exist_ok=True)
    (out / "thresholds.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--unet", default="results/seg_v3/unet.pt")
    ap.add_argument("--out", default="results/gate_v1")
    ap.add_argument("--styles", default="sketch,drawing", help="clean styles to calibrate on (decision 36 adds technical)")
    a = ap.parse_args()
    print(json.dumps(calibrate(Path(a.data), Path(a.unet), Path(a.out), styles=tuple(a.styles.split(","))), indent=2))


if __name__ == "__main__":
    main()
