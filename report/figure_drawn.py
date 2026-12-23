"""Draw the report's figure of the drawer from the saved demonstration (results/drawer_v1/demo.json; no model is needed).

Run: python report/figure_drawn.py [--out report/figures/drawn.png]
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iha.draw.picture import picture
from iha.draw.sheet import top_view
from iha.geometry import UAV

SIZE = (900, 560)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "report/figures/drawn.png")
    a = ap.parse_args()
    rows = {r["scene"]: r for r in json.loads((ROOT / "results/drawer_v1/demo.json").read_text(encoding="utf-8"))}
    plt.rcParams["font.family"] = "DejaVu Sans"
    W, col, pic, row = 6.85, 2.2, 1.14, 2.05                                    # inches: page width, column, height of a picture, height of the first row
    H = row + 1.98
    fig = plt.figure(figsize=(W, H), dpi=230, facecolor="white")
    said = lambda r: r["what"].split('"')[1]
    aircraft = lambda r: (UAV.from_dict(r["aircraft"]), {k: tuple(v) for k, v in r["equipment_kg_m"].items()})

    def cell(i: int, j: int, title: str, words: str):
        x, top = 0.06 + i * (col + 0.11), H - j * row - 0.05
        fig.text(x / W, top / H, title, fontsize=8, fontweight="bold", color="#191919", va="top")
        fig.text(x / W, (top - 0.22 - pic) / H, "\n".join(textwrap.wrap(words, 34)), fontsize=8, color="#5f6368", va="top", linespacing=1.25)
        ax = fig.add_axes([x / W, (top - 0.18 - pic) / H, (col - 0.06) / W, pic / H])
        ax.axis("off")
        return ax
    for i, (n, title) in enumerate(((1, "A. Masses and a margin"), (2, "B. Words about the shape"), (5, "C. A failure"))):
        u, parts = aircraft(rows[n])
        cell(i, 0, title, "\u201c" + said(rows[n]) + "\u201d").imshow(picture(u, parts, SIZE, 2))
    r = rows[3]
    u, parts = aircraft(r)
    old = {"uav": UAV.from_dict(r["before"]["aircraft"]), "comps": {k: tuple(v) for k, v in r["before"]["equipment_kg_m"].items()}}
    way = lambda x: f"{abs(100 * x):.0f} cm {'aft' if x > 0 else 'forward'}"
    cell(0, 1, "D. A user's drawing", f"With its parts list: margin {100 * r['margin_before']:.0f} %. No place in the fuselage lets the battery bring it to 10 %.").imshow(Image.open(ROOT / "examples/nofit/uav_sketch.png").convert("RGB"))
    ax = cell(1, 1, "E. The smallest change", f"The wing {way(u.wing.x_le_root - old['uav'].wing.x_le_root)} (dashed: as it was), the battery {way(parts['battery'][1] - old['comps']['battery'][1])}.")
    top_view(ax, u, parts, r["x_cg_m"], r["x_np_m"], sizes=False, before=old, labels=False)
    cell(2, 1, "F. The corrected aircraft", f"Margin {100 * r['margin']:.0f} % by physics on the shape as read.").imshow(picture(u, parts, SIZE, 2))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor="white")
    print(a.out, Image.open(a.out).size)


if __name__ == "__main__":
    main()
