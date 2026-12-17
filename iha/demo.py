"""Demo for the presentation: one aircraft, seven scenes.

The example aircraft in examples/ (synthetic test record g00058_l0, never used in training) with the pinned U-Net:
  1. As given: unstable; the assistant says where to move the battery.
  2. The battery moved where the assistant said: the assistant now reads a margin near the 10 % target. On the true
     aircraft the same move gives the margin saved by iha.eval_system (results/system_v2), printed next to it.
  3. The text without the wingspan: refused, with the reason.
  4. The drawing with pixel noise (sigma 25/255, as in the corruption test): the reading-quality gate refuses it.
  5. The nose hidden under a white square (15 % of the image, the size used in the corruption test): the gate lets
     it through and the margin is wrong, because every position measured from the nose shifts (a known failure,
     report Section 6, reading-quality gate).
  6. The drawing only, no text: where to balance the aircraft, as a share of the fuselage length.
  7. The text only, no drawing: the planform typed as the team would measure it (examples/uav_planform.txt) plus the
     parts list: the full answer without an image.
The two altered drawings are written to examples/demo_out/ so they can be shown.

Run: python -m iha.demo            (CPU, a few seconds; --json prints the full answers)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from iha.assistant import draw_answer, GATE_FILE, assess
from iha.eval_robustness import corrupt

EXAMPLE = Path("examples")
UNET = Path("results/seg_v3/unet.pt")
SYSTEM_CSV = Path("results/system_v2/system_test_sketch_unet_vlm.csv")


def move_battery(text: str, x_cm: int) -> str:
    """The same text with the battery at x_cm from the nose."""
    return re.sub(r"(battery \d+ g at )\d+( cm)", rf"\g<1>{x_cm}\g<2>", text)


def drop_wingspan(text: str) -> str:
    return re.sub(r"Wingspan \d+ cm\.\s*", "", text)


def hide_nose(img: Image.Image) -> Image.Image:
    """A white square of 15 % of the image area at the top of the drawing, centred on the nose (nose up)."""
    W, _ = img.size
    side = int(W * 0.15 ** 0.5)
    dark = np.asarray(img.convert("L")) < 128
    top = int(np.where(dark.any(axis=1))[0][0])
    cx = int(np.median(np.where(dark[top:top + 10].any(axis=0))[0]))
    out = img.convert("RGB").copy()
    ImageDraw.Draw(out).rectangle([cx - side // 2, 0, cx + side // 2, side], fill=(255, 255, 255))
    return out


def scenes(unet, gate, out_dir: Path, example: Path = EXAMPLE) -> list[dict]:
    img = example / "uav_sketch.png"
    text = (example / "uav_text.txt").read_text().strip()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    r1 = assess(img, text, unet, gate=gate)
    rows.append({"scene": 1, "what": "as given", "result": r1})
    x_new = round(100 * r1["battery"]["x_for_target_m"])
    rows.append({"scene": 2, "what": f"battery moved to {x_new} cm from the nose, as advised",
                 "result": assess(img, move_battery(text, x_new), unet, gate=gate)})
    rows.append({"scene": 3, "what": "text without the wingspan",
                 "result": assess(img, drop_wingspan(text), unet, gate=gate)})
    noisy = out_dir / "noise.png"
    corrupt(Image.open(img), "noise", np.random.default_rng(0)).save(noisy)
    rows.append({"scene": 4, "what": f"pixel noise, sigma 25/255 ({noisy})", "result": assess(noisy, text, unet, gate=gate)})
    hidden = out_dir / "nose_hidden.png"
    hide_nose(Image.open(img)).save(hidden)
    rows.append({"scene": 5, "what": f"nose hidden under a white square ({hidden})",
                 "result": assess(hidden, text, unet, gate=gate)})
    rows.append({"scene": 6, "what": "the drawing only, no text", "result": assess(img, None, unet, gate=gate)})
    planform = (example / "uav_planform.txt").read_text().strip()
    rows.append({"scene": 7, "what": "the text only: the planform typed in centimetres and the parts list, no drawing",
                 "result": assess(None, text + " " + planform)})
    return rows


def true_margin_after_advice(record: str, path: Path = SYSTEM_CSV) -> float | None:
    """True margin after following the advice, as saved by iha.eval_system for this record."""
    if not path.exists():
        return None
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["id"] == record:
                return float(row["sm_true_after"])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet", default=str(UNET))
    ap.add_argument("--out", default=str(EXAMPLE / "demo_out"))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--save", default=None, help="write the scenes' answers to this JSON file")
    a = ap.parse_args()
    from iha.gate import load_thresholds
    from iha.segment import load_unet
    rows = scenes(load_unet(Path(a.unet)), load_thresholds(Path(GATE_FILE)), Path(a.out))
    truth = json.loads((EXAMPLE / "uav_truth.json").read_text())
    record = re.search(r"record (\S+?),", truth["source"]).group(1)
    for row in rows:
        r = row["result"]
        print(f"\nScene {row['scene']}: {row['what']}\n  {r['message']}")
        if r.get("ok"):                     # a picture of the answer for the video
            print(f"  Picture: {draw_answer(r, Path(a.out) / f'scene{row['scene']}.png')}")
        if row["scene"] == 1:
            print(f"  Truth: static margin {100 * truth['true_static_margin']:.1f} % "
                  f"(examples/uav_truth.json); a 10 % margin needs the battery at "
                  f"{100 * truth['true_battery_x_for_10pct_margin_m']:.0f} cm.")
        if row["scene"] == 2:
            sm = true_margin_after_advice(record)
            if sm is not None:
                print(f"  On the true aircraft this move gives a {100 * sm:.1f} % margin ({SYSTEM_CSV}).")
        if row["scene"] == 5 and r.get("ok"):
            print(f"  Truth: {100 * truth['true_static_margin']:.1f} %. The gate passed this drawing; the answer is "
                  "wrong (a known failure, report Section 6).")
        if a.json:
            print(json.dumps(r, indent=2))
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        keep = ("ok", "partial", "abstained", "static_margin", "geometry_source", "balance", "missing", "message")
        Path(a.save).write_text(json.dumps([{"scene": row["scene"], "what": row["what"],
                                             **{k: row["result"][k] for k in keep if k in row["result"]}}
                                            for row in rows], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
