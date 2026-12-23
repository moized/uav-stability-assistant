"""Demo of the other direction, five scenes. The pictures go to build/drawn/ (ours are in examples/drawn/).

  1. A sentence with masses and a margin: a UAV is drawn, balanced, and read back by the assistant.
  2. A Turkish sentence that also says what the UAV should look like.
  3. A drawing and its list whose battery cannot be moved far enough (examples/nofit/): the drawing is corrected.
  4. The example aircraft (examples/) and a wish in words: only what the wish is about changes.
  5. A failure: a request for a kind of aircraft the drawer never saw. It draws an ordinary one instead.

Run: python -m iha.draw.demo            (CPU, about half a minute)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

EXAMPLES = Path("examples")
ENGLISH = "Wing 400 g, fuselage 700 g, battery 500 g, tail 60 g, motor 120 g. Draw the UAV with a static margin of 10 %."
TURKISH = "Uzun ince kanatlı, T kuyruklu bir İHA çiz. Kanat 650 g, gövde 800 g, kuyruk 110 g, pil 600 g, motor 150 g, kamera 200 g. Marj %12 olsun."
WISH = "Give it a T-tail and a long slender wing."
STRANGE = "Draw a flying wing without a tail. Wing 900 g, battery 500 g, motor 150 g. Static margin 8 %."


def scenes(out: Path, seed: int = 0) -> list[dict]:
    from iha.draw.correct import advice, correct
    from iha.draw.correct import save as save_fix
    from iha.draw.design import Designer, save, summary
    from iha.draw.edit import edit, words
    des, rows = Designer(), []

    def row(n: int, what: str, said: str, d: dict, picture: Path, t: float):
        picture = picture.replace(out / f"scene{n}.png")
        old = d.get("before")
        rows.append({"scene": n, "what": what, "answer": said, "margin": d["margin"], "read_back": None if old else (d.get("answer") or {}).get("static_margin"), "margin_before": old["margin"] if old else None,
                     "picture": picture.as_posix(), "seconds": round(time.perf_counter() - t, 1), "aircraft": d["uav"].to_dict(), "equipment_kg_m": {k: list(v) for k, v in d["comps"].items()},
                     "x_cg_m": d["x_cg"], "x_np_m": d["x_np"], "before": {"aircraft": old["uav"].to_dict(), "equipment_kg_m": {k: list(v) for k, v in old["comps"].items()}} if old else None})
        print(f"\nScene {n}: {what}\n{said}\n-> {picture.as_posix()}", flush=True)
    for n, what, text in ((1, f'words: "{ENGLISH}"', ENGLISH), (2, f'words: "{TURKISH}"', TURKISH)):
        t = time.perf_counter()
        d = des(text, seed=seed)
        row(n, what, summary(d), d, save(d, out), t)
    t, f = time.perf_counter(), EXAMPLES / "nofit"
    d = correct(f / "uav_sketch.png", (f / "uav_text.txt").read_text(encoding="utf-8"), des.eye, des.gate)
    row(3, "a drawing whose balance the battery alone cannot save", advice(d), d, save_fix(d, out), t)
    t = time.perf_counter()
    d = edit(EXAMPLES / "uav_sketch.png", (EXAMPLES / "uav_text.txt").read_text(encoding="utf-8"), WISH, des, seed=seed)
    row(4, f'the example drawing and a wish: "{WISH}"', words(d) + " " + advice(d), d, save_fix(d, out), t)
    t = time.perf_counter()
    d = des(STRANGE, seed=seed)
    row(5, f'a failure: "{STRANGE}"', summary(d) + " The drawer knows only aircraft with a tail behind the wing and does not say that it was asked for something else.", d, save(d, out), t)
    for f in ("drawing.png", "design.json"):
        (out / f).unlink(missing_ok=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("build/drawn"))
    ap.add_argument("--json", type=Path, default=None, help="also write the answers to this file")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")                                 # a terminal without Turkish letters prints ? instead of failing
    a.out.mkdir(parents=True, exist_ok=True)
    rows = scenes(a.out)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
