"""How well does the assistant read a phone's photo of a hand drawing? (iha.photo)

We have few real photos, so they are simulated: each aircraft is drawn by hand on an A4 sheet (a pen or a pencil, lines gone over twice, one in three sheets
squared), and the sheet is photographed: a table around it, a view that is not quite straight down, light that changes over the sheet, shadows, the lamp's
colour, blur, noise and JPEG. The ranges were set by eye before any result. The same photos are given to the assistant with and without the photo step.

  python -m iha.eval_photo --data data/iha_v1 --split test --out results/photo_v1/test.json
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from iha.photo import homography
from iha.render import DRAW_ORDER, _transform, _wobbly

PAPER = (1240, 1754)                                     # A4 at 150 dots per inch


def on_paper(uav, rng) -> Image.Image:
    """The drawing on an A4 sheet, nose up, drawn by hand."""
    W, H = PAPER
    tone = rng.uniform(0.93, 1.0)
    im = Image.new("RGB", PAPER, tuple(int(255 * tone * c) for c in (1.0, rng.uniform(0.985, 1.0), rng.uniform(0.95, 1.0))))
    d = ImageDraw.Draw(im)
    if rng.random() < 0.35:                              # squared paper, 5 mm
        blue = tuple(int(c) for c in rng.integers((165, 190, 215), (205, 220, 240)))
        for k in np.arange(rng.uniform(0, 30), max(W, H), 29.53):
            d.line([(k, 0), (k, H)], fill=blue, width=1)
            d.line([(0, k), (W, k)], fill=blue, width=1)
    side = int(rng.uniform(0.72, 0.92) * W)              # the aircraft's box on the sheet
    polys, to_px, _ = _transform(uav, side, 6, rng.uniform(-4, 4), (0.0, 0.0), 1.0)
    ox, oy = (W - side) / 2 + rng.uniform(-0.03, 0.03) * W, (H - side) / 2 + rng.uniform(-0.12, 0.12) * H
    pen = tuple(int(c) for c in (rng.integers(20, 70, 3) if rng.random() < 0.6 else (rng.integers(15, 50), rng.integers(30, 80), rng.integers(110, 170))))      # black, grey or blue
    wide = rng.uniform(2.5, 6.0)                         # a pen or a pencil: 0.4-1 mm
    for part in DRAW_ORDER:
        for poly in polys[part]:
            px = [(ox + a, oy + b) for a, b in (to_px(x, y) for x, y in poly)]
            for _ in range(1 + int(rng.random() < 0.5)):
                d.line(_wobbly(px, rng, amp=rng.uniform(1.5, 6.0)), fill=pen, width=max(2, int(round(wide * rng.uniform(0.8, 1.2)))), joint="curve")
    return im.filter(ImageFilter.GaussianBlur(0.8))


def smooth_field(shape, rng, scale: float) -> np.ndarray:
    small = rng.normal(0, 1, (6, 5))
    im = Image.fromarray(small.astype(np.float32)).resize((shape[1], shape[0]), Image.BICUBIC)
    return np.asarray(im) * scale


def photo(uav, rng, size=(1200, 1600)) -> Image.Image:
    """The phone's picture of that sheet."""
    W, H = size
    paper = on_paper(uav, rng)
    pw, ph = paper.size
    full = rng.random() < 0.4                            # the paper fills the frame, or the table shows around it
    s = rng.uniform(1.02, 1.12) if full else rng.uniform(0.80, 0.94)
    s *= min(W / pw, H / ph)
    turn = np.radians(rng.uniform(-6, 6))
    R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    corners = np.array([[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]]) * s @ R.T + [W / 2 + rng.uniform(-0.02, 0.02) * W, H / 2 + rng.uniform(-0.02, 0.02) * H]
    corners += rng.uniform(-0.035, 0.035, (4, 2)) * W    # the phone is not quite parallel to the sheet
    M = homography(corners, [(0, 0), (pw, 0), (pw, ph), (0, ph)])        # photo -> paper, as PIL wants it
    M = M / M[2, 2]
    warped = paper.convert("RGBA").transform((W, H), Image.PERSPECTIVE, M.flatten()[:8], Image.BICUBIC, fillcolor=(0, 0, 0, 0))
    base = np.array([rng.uniform(60, 190), rng.uniform(50, 150), rng.uniform(35, 120)])
    grain = smooth_field((H, W), rng, 14)[..., None] + (np.sin(np.arange(H) / rng.uniform(4, 14) + rng.uniform(0, 6))[:, None, None] * rng.uniform(0, 9))
    table = np.clip(base + grain, 0, 255)
    a = np.asarray(warped).astype(np.float32)
    im = table * (1 - a[..., 3:] / 255) + a[..., :3] * a[..., 3:] / 255
    yy, xx = np.mgrid[0:H, 0:W]
    ang = rng.uniform(0, 2 * np.pi)
    ramp = (np.cos(ang) * (xx / W - 0.5) + np.sin(ang) * (yy / H - 0.5))
    light = rng.uniform(0.72, 0.98) * (1 + rng.uniform(0.1, 0.45) * ramp) + smooth_field((H, W), rng, 0.02)
    if rng.random() < 0.6:                               # the phone's or the hand's shadow
        sh = Image.new("L", (W // 4, H // 4), 0)
        c, r = rng.uniform(0, 1, 2) * [W / 4, H / 4], rng.uniform(0.2, 0.55) * W / 4
        ImageDraw.Draw(sh).polygon([tuple(c + r * rng.uniform(0.7, 1.4) * np.array([np.cos(t), np.sin(t)])) for t in np.sort(rng.uniform(0, 2 * np.pi, 7))], fill=255)
        sh = sh.filter(ImageFilter.GaussianBlur(rng.uniform(4, 25))).resize((W, H), Image.BILINEAR)
        light = light * (1 - rng.uniform(0.15, 0.45) * np.asarray(sh) / 255)
    im = im * light[..., None] * np.array([1.0, rng.uniform(0.92, 1.0), rng.uniform(0.78, 1.0)])
    out = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.8)))
    out = np.asarray(out).astype(np.float32) + rng.normal(0, rng.uniform(2, 8), (H, W, 1)) + rng.normal(0, 2, (H, W, 3))
    buf = io.BytesIO()
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(rng.integers(70, 93)))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def records(data: Path, split: str, n: int) -> list:
    """The first loading of the first n aircraft of a split."""
    out = [json.loads(line) for line in open(data / "records.jsonl", encoding="utf-8")]
    return [r for r in out if r["split"] == split and r["conflict"] is None and r["id"].endswith("_l0")][:n]


def summary(rows: list, key: str) -> dict:
    e = [100 * abs(r[key] - r["true"]) for r in rows if r[key] is not None]
    return {"answered": len(e), "photos": len(rows), "median_error_pct_mac": float(np.median(e)) if e else None, "p90_error_pct_mac": float(np.quantile(e, 0.9)) if e else None,
            "stable_right_pct": 100 * float(np.mean([(r[key] > 0) == (r["true"] > 0) for r in rows if r[key] is not None])) if e else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    from iha import assistant
    from iha.gate import load_thresholds
    from iha.geometry import UAV
    from iha.multimodal import MultimodalReader
    eye, gate, step = MultimodalReader(assistant.MODEL_FILE, a.threads), load_thresholds(assistant.MODEL_GATE_FILE), assistant.is_photo
    rows, t = [], time.time()
    for i, r in enumerate(records(a.data, a.split, a.n)):
        im = photo(UAV.from_dict(r["geometry"]), np.random.default_rng([a.seed, i]))
        row = {"id": r["id"], "true": r["static_margin"], "taken_for_a_photo": step(im)}
        for key, use in (("with_the_photo_step", step), ("without", lambda im: False)):
            assistant.is_photo = use
            q = assistant.assess(im, r["text"], reader=eye, gate=gate)
            row[key] = q.get("static_margin") if q.get("ok") else None
        rows.append(row)
    assistant.is_photo = step
    out = {"split": a.split, "seed": a.seed, "with_the_photo_step": summary(rows, "with_the_photo_step"), "without": summary(rows, "without"),
           "taken_for_a_photo": sum(r["taken_for_a_photo"] for r in rows), "rows": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1), f"{time.time() - t:.0f} s")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
