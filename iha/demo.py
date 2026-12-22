"""Demo for the presentation: twelve scenes, read by the two-tower model.

The assistant's model (iha.multimodal) reads the drawing and the parts list together, with its own reading-quality
gate. On the example aircraft in examples/ (synthetic test record g00058_l0, never used in training):
  1. As given: unstable; the assistant says where to move the battery.
  2. The battery moved where the assistant said; the margin this gives on the true aircraft is printed next to it.
  3. The same list in a student's own Turkish words (examples/uav_text_tr.txt): the same answer.
  4. A wrong wingspan in the list: the masses and the drawing's proportions contradict it, and the assistant says so.
  5. The list without the wingspan: what is missing, and the wingspan the two inputs imply together.
  6. The drawing with pixel noise (sigma 25/255, as in the corruption test): the model still reads it.
  7. The nose hidden under a white square: a failure. Every distance is measured from the nose, so the answer is wrong;
     what the assistant can do is notice that it makes no sense.
  8. The drawing only, no list: where to balance the aircraft, as a share of the fuselage length.
  9. The list only, with the planform typed as the team would measure it (examples/uav_planform.txt), no drawing.
  10. A new shape, unlike any in training (examples/ood/).
  11. The same new shape, and the list also says "T-tail": the height of the tail, which no top view shows.
  12. A real aircraft (examples/real/, chosen by iha.eval_real_aircraft): its published dimensions, drawn by us, and its team's
      own parts list, next to the static margin the team reports.
The altered drawings and a picture of every full answer are written to examples/demo_out/.

With --reader unet the U-Net reads the drawing and rules read the list, in seven scenes; it is also the fallback when the model's
weights are missing.

Run: python -m iha.demo            (CPU, under a minute; --json prints the full answers)
     python -m iha.demo --reader unet
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from iha.assistant import GATE_FILE, MODEL_FILE, MODEL_GATE_FILE, assess, draw_answer
from iha.dataset import TARGET_SM
from iha.eval_robustness import corrupt

EXAMPLE = Path("examples")
OOD_EXAMPLE = EXAMPLE / "ood"
REAL_EXAMPLE = EXAMPLE / "real"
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
    """The seven scenes with the U-Net."""
    img = example / "uav_sketch.png"
    text = (example / "uav_text.txt").read_text().strip()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    r1 = assess(img, text, unet, gate=gate)
    rows.append({"scene": 1, "what": "as given", "result": r1})
    x_new = round(100 * r1["battery"]["x_for_target_m"])
    rows.append({"scene": 2, "what": f"battery moved to {x_new} cm from the nose, as advised",
                 "result": assess(img, move_battery(text, x_new), unet, gate=gate), "x_battery_m": x_new / 100})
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


def wrong_wingspan(text: str, factor: float = 0.6) -> str:
    """The same text with the wingspan multiplied by `factor` (a unit or typing error)."""
    return re.sub(r"Wingspan (\d+) cm", lambda m: f"Wingspan {round(factor * int(m.group(1)))} cm", text)


def multimodal_scenes(reader, gate, out_dir: Path, example: Path = EXAMPLE, ood: Path = OOD_EXAMPLE,
                      real: Path = REAL_EXAMPLE) -> list[dict]:
    """The demo with the two-tower model (iha.multimodal): it reads the drawing and the parts list
    together in every scene but those with one input (8: no list, 9: no drawing)."""
    img = example / "uav_sketch.png"
    text = (example / "uav_text.txt").read_text(encoding="utf-8").strip()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(what, image, txt, **extra):
        rows.append({"scene": len(rows) + 1, "what": what, "result": assess(image, txt, gate=gate, reader=reader), **extra})
        return rows[-1]["result"]

    r1 = add("as given: one drawing and one parts list, read together", img, text)
    x_new = round(100 * r1["battery"]["x_for_target_m"])
    add(f"battery moved to {x_new} cm from the nose, as advised", img, move_battery(text, x_new), x_battery_m=x_new / 100)
    add("the same list in a student's own Turkish words (examples/uav_text_tr.txt)", img,
        (example / "uav_text_tr.txt").read_text(encoding="utf-8").strip())
    add("a wrong wingspan in the list (60 % of the true one): do the drawing and the masses agree with it?", img, wrong_wingspan(text))
    add("the list without the wingspan", img, drop_wingspan(text))
    noisy = out_dir / "noise.png"
    corrupt(Image.open(img), "noise", np.random.default_rng(0)).save(noisy)
    add(f"pixel noise, sigma 25/255 ({noisy})", noisy, text)
    hidden = out_dir / "nose_hidden.png"
    hide_nose(Image.open(img)).save(hidden)
    add(f"nose hidden under a white square ({hidden})", hidden, text)
    add("the drawing only, no list", img, None)
    add("the list only, with the planform typed in centimetres, no drawing", None,
        text + " " + (example / "uav_planform.txt").read_text(encoding="utf-8").strip())
    ood_img, ood_text = ood / "uav_sketch.png", (ood / "uav_text.txt").read_text(encoding="utf-8").strip()
    add(f"a new shape, unlike any in training ({ood_img})", ood_img, ood_text)
    add("the same new shape, and the list also says 'T-tail', which no top view shows", ood_img, ood_text + " T-tail.")
    r_img, r_text = real / "uav_sketch.png", (real / "uav_text.txt").read_text(encoding="utf-8").strip()
    name = json.loads((real / "uav_truth.json").read_text(encoding="utf-8"))["name"]
    add(f"a real aircraft, {name}: its published sizes drawn by us ({r_img}), its team's own parts list", r_img, r_text,
        low_tail=assess(r_img, r_text + " Low tail.", gate=gate, reader=reader))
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


def true_margin_after_move(truth: dict, x_battery: float) -> float:
    """True margin with the battery at x_battery (m from the nose). The margin is linear in the battery position, and
    the truth file gives two points of that line: the margin now and the position that gives the 10 % target."""
    sm0, x0 = truth["true_static_margin"], truth["battery_x_now_m"]
    x_target = truth["true_battery_x_for_10pct_margin_m"]
    return sm0 + (TARGET_SM - sm0) * (x_battery - x0) / (x_target - x0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet", default=str(UNET))
    ap.add_argument("--out", default=str(EXAMPLE / "demo_out"))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--save", default=None, help="write the scenes' answers to this JSON file")
    ap.add_argument("--reader", default="auto", choices=("auto", "multimodal", "unet"),
                    help="who reads the inputs: auto (default) is the two-tower model when its weights are there, else the U-Net")
    ap.add_argument("--model", default=None, help="the two-tower model's weights (default: weights/multimodal_final_seed0.pt)")
    a = ap.parse_args()
    from iha.gate import load_thresholds
    from iha.segment import load_unet
    from iha.weights import ensure              # joins the stored parts into the weights file on first use
    model = Path(a.model) if a.model else MODEL_FILE
    have_model = model.is_file() or (model.resolve() == MODEL_FILE and ensure(MODEL_FILE))
    if a.reader == "auto":
        a.reader = "multimodal" if have_model else "unet"
        if a.reader == "unet":
            print("Note: the model's weights are not in weights/ (README: 'The model's weights'), so the U-Net reads the "
                  "drawings and rules read the lists.")
    if a.reader == "multimodal" and not have_model:
        ap.error(f"model weights not found: {model} (README: 'The model's weights')")
    unet, gate = load_unet(Path(a.unet)), load_thresholds(Path(GATE_FILE))
    if a.reader == "multimodal":
        from iha.multimodal import MultimodalReader
        rows = multimodal_scenes(MultimodalReader(model), load_thresholds(Path(MODEL_GATE_FILE)), Path(a.out))
    else:
        rows = scenes(unet, gate, Path(a.out))
    truth = json.loads((EXAMPLE / "uav_truth.json").read_text())
    record = re.search(r"record (\S+?),", truth["source"]).group(1)
    for row in rows:
        r = row["result"]
        print(f"\nScene {row['scene']}: {row['what']}\n  {r['message']}")
        if r.get("ok"):                     # a picture of the answer
            print(f"  Picture: {draw_answer(r, Path(a.out) / f'scene{row['scene']}.png')}")
        if row["scene"] == 1:
            print(f"  Truth: static margin {100 * truth['true_static_margin']:.1f} % "
                  f"(examples/uav_truth.json); a 10 % margin needs the battery at "
                  f"{100 * truth['true_battery_x_for_10pct_margin_m']:.0f} cm.")
        if a.reader == "multimodal":
            if row["scene"] == 2:
                print(f"  On the true aircraft this move gives a {100 * true_margin_after_move(truth, row['x_battery_m']):.1f} % "
                      "margin (examples/uav_truth.json).")
            if row["scene"] == 4:
                print(f"  Truth: the wingspan is {100 * truth['span_m']:.0f} cm (examples/uav_truth.json).")
            if row["scene"] in (6, 7):
                print(f"  Truth: static margin {100 * truth['true_static_margin']:.1f} % (examples/uav_truth.json)."
                      + (" The nose is hidden, so every distance is measured from the wrong point: a known failure."
                         if row["scene"] == 7 else ""))
            if row["scene"] in (10, 11):
                ood = json.loads((OOD_EXAMPLE / "uav_truth.json").read_text())
                print(f"  Truth: static margin {100 * ood['true_static_margin']:.1f} % ({OOD_EXAMPLE}/uav_truth.json); "
                      f"a 10 % margin needs the battery at {100 * ood['true_battery_x_for_10pct_margin_m']:.0f} cm.")
            if row["scene"] == 12:
                real = json.loads((REAL_EXAMPLE / "uav_truth.json").read_text(encoding="utf-8"))
                lo, hi = real["team_static_margin_pct"]
                print(f"  The team's own margin ({real['source']}): {f'{lo:.1f}' if lo == hi else f'{lo:.1f}-{hi:.1f}'} % "
                      f"({REAL_EXAMPLE}/uav_truth.json).")
                if row["low_tail"].get("ok"):
                    print(f"  With 'Low tail.' added to the list, as the answer asks: static margin {100 * row['low_tail']['static_margin']:.0f} %.")
                if r.get("size_check") and not r["size_check"]["agrees"]:
                    print(f"  The wingspan in the list is right, so its warning is a false alarm. {real['wingspan_check']}")
        else:
            if row["scene"] == 2:
                sm = true_margin_after_advice(record)
                if sm is not None:
                    print(f"  On the true aircraft this move gives a {100 * sm:.1f} % margin ({SYSTEM_CSV}).")
            if row["scene"] == 5 and r.get("ok"):
                print(f"  Truth: {100 * truth['true_static_margin']:.1f} %. The gate passed this drawing; the answer is "
                      "wrong (a known failure).")
        if a.json:
            print(json.dumps(r, indent=2))
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        keep = ("ok", "partial", "abstained", "static_margin", "geometry_source", "balance", "missing", "conflicts",
                "size_check", "message")
        Path(a.save).write_text(json.dumps([{"scene": row["scene"], "what": row["what"],
                                             **{k: row["result"][k] for k in keep if k in row["result"]},
                                             **({"static_margin_low_tail": row["low_tail"].get("static_margin")} if "low_tail" in row else {})}
                                            for row in rows], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
