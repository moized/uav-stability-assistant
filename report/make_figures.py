"""Draw Figures 1 and 2 of the report from the saved results (Figure 3 comes from the demo, iha.demo):
  - two_tower.png          : the assistant's model, both CLIP towers, with its final-test numbers
  - two_tower_failures.png : two of its failures (results/multimodal_v1/failures.json)

Run: python report/make_figures.py [--out-dir report/figures]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

# Match the class palette used by iha.error_examples
CLASS_COLORS = [
    ("Fuselage", (140, 140, 140)),
    ("Wing", (31, 119, 180)),
    ("Horizontal tail", (255, 127, 14)),
    ("Fin", (44, 160, 44)),
]

# Exact subplot crops inside the (810, 306) images written by iha.error_examples
SUBPLOT_BOXES = (
    (14, 41, 265, 293),
    (280, 41, 531, 293),
    (546, 41, 797, 293),
)

# A4 text width in scripts/build_pdf.py: 210 mm - 2*18 mm = 174 mm (= 493.23 pt);
# checking against 170 mm (= 481.89 pt) guarantees >= 8 pt even at 17.0 cm width.
A4_TEXT_WIDTH_PT_17CM = 170.0 / 25.4 * 72.0


def _load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _find_font(bold: bool = False, mono: bool = False) -> Path | None:
    if mono:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf" if bold
            else "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        ]
    for p in candidates:
        path = Path(p)
        if path.exists():
            return path
    try:
        import matplotlib
        mpl_font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / (
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        )
        if mpl_font.exists():
            return mpl_font
    except ImportError:
        pass
    return None


def _font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    p = _find_font(bold=bold, mono=mono)
    if p is not None:
        return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default(size=size)


def _assert_a4_legible(final_sizes_px: list[int], canvas_w_px: int, label: str) -> None:
    min_req_px = 8.0 * canvas_w_px / A4_TEXT_WIDTH_PT_17CM
    smallest = min(final_sizes_px)
    assert smallest >= min_req_px, (
        f"{label}: smallest font {smallest}px is below 8 pt ({min_req_px:.1f}px) at 17 cm A4 width"
    )


def _rounded_box(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], radius: int,
                 fill: str | tuple, outline: str | tuple, width: int) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _dashed_segment(draw: ImageDraw.ImageDraw, p0: tuple[float, float], p1: tuple[float, float],
                    fill: str | tuple, width: int, dash: float = 20.0, gap: float = 14.0) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-6:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
                  fill=fill, width=width)
        pos += dash + gap


def _arrow(draw: ImageDraw.ImageDraw, pts: list[tuple[float, float]], fill: str | tuple,
           width: int = 6, head_len: float = 22.0, head_w: float = 15.0, dashed: bool = False) -> None:
    if len(pts) < 2:
        return
    x0, y0 = pts[-2]
    x1, y1 = pts[-1]
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-6:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    tip_base = (x1 - ux * head_len * 0.85, y1 - uy * head_len * 0.85)
    body_pts = list(pts[:-1]) + [tip_base]
    if dashed:
        for a, b in zip(body_pts[:-1], body_pts[1:]):
            _dashed_segment(draw, a, b, fill, width)
    else:
        draw.line(body_pts, fill=fill, width=width, joint="curve")
    px, py = -uy, ux
    left = (x1 - ux * head_len + px * (head_w / 2.0), y1 - uy * head_len + py * (head_w / 2.0))
    right = (x1 - ux * head_len - px * (head_w / 2.0), y1 - uy * head_len - py * (head_w / 2.0))
    draw.polygon([(x1, y1), left, right], fill=fill)


def _draw_lines(draw: ImageDraw.ImageDraw, x: int, y: int,
                entries: list[tuple[str, ImageFont.ImageFont, str | tuple, int]],
                max_right: int | None = None, max_bottom: int | None = None,
                label: str = "lines") -> int:
    cur_y = y
    for text, fnt, color, extra_gap in entries:
        if not text:
            cur_y += extra_gap
            continue
        bbox = draw.textbbox((0, 0), text, font=fnt)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if max_right is not None:
            assert x + tw <= max_right, (
                f"{label}: line {text!r} reaches x={x + tw}, past max_right={max_right}"
            )
        draw.text((x - bbox[0], cur_y - bbox[1]), text, font=fnt, fill=color)
        cur_y += th + extra_gap
    if max_bottom is not None:
        assert cur_y <= max_bottom, f"{label}: text bottom y={cur_y} exceeds max_bottom={max_bottom}"
    return cur_y


def _centered_text(draw: ImageDraw.ImageDraw, cx: float, y: float, text: str, font, fill,
                   max_w: int | None = None, label: str = "centered") -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if max_w is not None:
        assert tw <= max_w, f"{label}: text {text!r} width {tw} exceeds max_w={max_w}"
    draw.text((cx - tw / 2 - bbox[0], y - bbox[1]), text, font=font, fill=fill)
    return int(y + th)


def _multimodal_numbers() -> dict:
    """The three seeds of the two-tower model's final test (iha.multimodal --part final)."""
    import statistics
    runs = [_load(f"results/multimodal_v1/final_seed{s}.json") for s in (0, 1, 2)]
    med = lambda split, k: statistics.mean(r["splits"][split]["errors"][k]["median"] for r in runs)
    chk = [r["splits"]["test"]["check"] for r in runs]
    return {"test": med("test", "vlm"), "ood": med("ood", "vlm"), "ood_no_text": med("ood", "no_text"),
            "ood_shuffled": med("ood", "shuffled_text"), "ood_no_drawing": med("ood", "no_drawing"),
            "ood_constant": med("ood", "median_margin"), "caught": 100 * statistics.mean(c["span_mismatch"]["caught_by_either"] for c in chk),
            "false": 100 * statistics.mean(c["false_alarm_either"] for c in chk)}


def build_two_tower(out_path: Path, n: dict | None = None) -> Path:
    """The assistant's model: both CLIP towers, where they meet, and the error that trains both."""
    n = n or _multimodal_numbers()
    S = 2
    FINAL_W, FINAL_H = 2400, 1760
    img = Image.new("RGB", (FINAL_W * S, FINAL_H * S), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    _assert_a4_legible([56, 44, 40], FINAL_W, "two-tower figure")
    f_title, f_h = _font(56 * S, bold=True), _font(44 * S, bold=True)
    f_b, f_bold, f_mono = _font(40 * S), _font(40 * S, bold=True), _font(40 * S, mono=True)
    sx = lambda v: int(round(v * S))
    pts = lambda ps: [(x * S, y * S) for x, y in ps]

    def card(x0, y0, x1, y1, title, lines, fill, edge, ink, y_text=16):
        _rounded_box(draw, (sx(x0), sx(y0), sx(x1), sx(y1)), sx(16), fill, edge, sx(4))
        _draw_lines(draw, sx(x0 + 26), sx(y0 + y_text), [(title, f_h, ink, sx(16))] +
                    [(t, f_bold if b else f_b, "#1E293B" if b else "#334155", sx(12)) for t, b in lines],
                    max_right=sx(x1 - 14), max_bottom=sx(y1 - 4), label=title)

    _centered_text(draw, FINAL_W * S / 2, sx(20), "One model, two inputs: CLIP's two towers, trained together", f_title,
                   "#0F172A", max_w=sx(2360), label="title")
    # inputs
    _rounded_box(draw, (sx(40), sx(116), sx(1150), sx(400)), sx(16), "#F8FAFC", "#475569", sx(3))
    thumb = Image.open(ROOT / "examples" / "uav_sketch.png").convert("RGB").resize((sx(250), sx(250)), Image.Resampling.LANCZOS)
    img.paste(thumb, (sx(64), sx(133)))
    draw.rectangle((sx(64), sx(133), sx(314), sx(383)), outline="#94A3B8", width=sx(2))
    _draw_lines(draw, sx(350), sx(140), [("Drawing", f_h, "#0F172A", sx(16)), ("top view, nose up", f_b, "#334155", sx(12)),
                                          ("shows the shape;", f_b, "#334155", sx(12)),
                                          ("has no scale, no masses", f_b, "#334155", sx(12))], label="drawing")
    _rounded_box(draw, (sx(1250), sx(116), sx(2360), sx(400)), sx(16), "#F8FAFC", "#475569", sx(3))
    _draw_lines(draw, sx(1276), sx(140), [("Parts list", f_h, "#0F172A", sx(16)),
                                           ("Wingspan 180 cm. Wing 862 g,", f_mono, "#334155", sx(12)),
                                           ("horizontal tail 89 g, ...", f_mono, "#334155", sx(12)),
                                           ("battery 470 g at 30 cm", f_mono, "#334155", sx(12))], max_right=sx(2350), label="list")
    # towers
    card(40, 460, 1150, 722, "1  See: CLIP's image tower", [
        ("finds wing, tail, fin and fuselage;", False), ("edges refined on the drawing's pixels", False),
        ("measured below one pixel", True)], "#EFF6FF", "#2563EB", "#1E3A8A")
    card(1250, 460, 2360, 722, "2  Read: CLIP's text tower", [
        ("reads the whole list, piece by piece;", False), ("gives every number its meaning;", False),
        ("digits are copied, never generated", True)], "#F5F3FF", "#7C3AED", "#4C1D95")
    _arrow(draw, pts([(595, 400), (595, 460)]), "#2563EB", sx(6), 24 * S, 18 * S)
    _arrow(draw, pts([(1805, 400), (1805, 460)]), "#7C3AED", sx(6), 24 * S, 18 * S)
    # where they meet
    card(40, 806, 1150, 1068, "3  Match: CLIP's similarity", [
        ("\"wing 862 g\" is matched with the wing", False), ("in the drawing: text gives the mass,", False),
        ("the drawing gives its position", True)], "#ECFEFF", "#0891B2", "#155E75")
    card(1250, 806, 2360, 1068, "4  Check: both together", [
        ("masses + drawn proportions imply a", False), ("wingspan; neither input can alone.", False),
        (f"Wrong wingspans caught: {n['caught']:.0f} %", True)], "#FFFBEB", "#D97706", "#92400E")
    for x, c in ((595, "#2563EB"), (1805, "#7C3AED")):
        _arrow(draw, pts([(x, 722), (x, 806)]), c, sx(6), 24 * S, 18 * S)
    _arrow(draw, pts([(1010, 722), (1010, 756), (1450, 756), (1450, 806)]), "#2563EB", sx(6), 24 * S, 18 * S)
    _arrow(draw, pts([(1390, 722), (1390, 774), (950, 774), (950, 806)]), "#7C3AED", sx(6), 24 * S, 18 * S)
    # physics
    card(40, 1140, 2360, 1350, "5  Compute: physics", [
        ("centre of gravity from the matched masses; neutral point from the vortex-lattice method;", False),
        ("static margin = (neutral point - centre of gravity) / mean chord", True)], "#ECFDF5", "#059669", "#065F46")
    _arrow(draw, pts([(595, 1068), (595, 1140)]), "#0891B2", sx(6), 24 * S, 18 * S)
    _arrow(draw, pts([(1805, 1068), (1805, 1140)]), "#D97706", sx(6), 24 * S, 18 * S)
    # the training signal
    red = "#DC2626"
    _arrow(draw, pts([(1200, 1140), (1200, 591), (1150, 591)]), red, sx(6), 24 * S, 18 * S, dashed=True)
    _arrow(draw, pts([(1200, 620), (1200, 591), (1250, 591)]), red, sx(6), 24 * S, 18 * S, dashed=True)
    _centered_text(draw, sx(1200), sx(1374), "Training: the static-margin error goes back into both towers (dashed)",
                   f_bold, red, max_w=sx(2320), label="training")
    # result
    _rounded_box(draw, (sx(40), sx(1444), sx(2360), sx(1736)), sx(16), "#F1F5F9", "#64748B", sx(3))
    _centered_text(draw, sx(1200), sx(1466), f"Median error, % of the mean chord: familiar shapes {n['test']:.1f}, unseen shapes "
                   f"{n['ood']:.1f}", f_h, "#0F172A", max_w=sx(2280), label="result")
    _centered_text(draw, sx(1200), sx(1540), "Unseen shapes, the same model with one input taken away:", f_b, "#334155",
                   max_w=sx(2280), label="ablation title")
    _centered_text(draw, sx(1200), sx(1602), f"without the list {n['ood_no_text']:.1f}   |   another aircraft's list "
                   f"{n['ood_shuffled']:.1f}   |   without the drawing {n['ood_no_drawing']:.1f}", f_bold, "#1E293B",
                   max_w=sx(2280), label="ablation")
    _centered_text(draw, sx(1200), sx(1668), f"always the training median margin, no input at all: {n['ood_constant']:.1f}   "
                   "(means of three seeds)", f_b, "#475569", max_w=sx(2280), label="constant and seeds")
    img = img.resize((FINAL_W, FINAL_H), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _extract_subplots(png_path: Path) -> list[Image.Image]:
    src = Image.open(png_path).convert("RGB")
    if src.size != (810, 306):
        sx, sy = src.size[0] / 810.0, src.size[1] / 306.0
        boxes = [(round(a * sx), round(b * sy), round(c * sx), round(d * sy)) for a, b, c, d in SUBPLOT_BOXES]
    else:
        boxes = SUBPLOT_BOXES
    return [src.crop(b) for b in boxes]


def build_two_tower_failures(out_path: Path) -> Path:
    """Two failures of the assistant's model, chosen by the rules saved in failures.json: drawing, reading, true parts."""
    folder = ROOT / "results" / "multimodal_v1"
    cases = json.loads((folder / "failures.json").read_text(encoding="utf-8"))["cases"]
    spec = [(k, t) for k, t in (("unseen_95th", ("A. Unseen shape,", "95th percentile of error")),
                                ("familiar_wrong_call", ("B. Familiar shape,", "wrong \"stable?\" answer")))
            if k in cases]
    W, side, text_w, cell, gap, top, between = 2100, 30, 640, 440, 30, 176, 40
    H = top + len(spec) * cell + (len(spec) - 1) * between + 24
    _assert_a4_legible([38, 36, 35], W, out_path.name)
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    at = lambda i: side + text_w + gap + i * (cell + gap)
    f_leg, x = _font(36, bold=True), side
    for name, colour in CLASS_COLORS:                                       # legend
        draw.rectangle((x, 28, x + 34, 62), fill=colour, outline="#334155", width=2)
        draw.text((x + 48, 22), name, font=f_leg, fill="#1E293B")
        x += 48 + int(draw.textlength(name, font=f_leg)) + 56
    assert x < W - side, "legend too wide"
    for i, name in enumerate(("Drawing (input)", "Reading", "True parts")):
        _centered_text(draw, at(i) + cell / 2, 114, name, _font(38, bold=True), "#0F172A", max_w=cell, label=name)
    y, sign = top, _fmt_signed
    for key, title in spec:
        c, tail = cases[key], "T-tail" if cases[key]["family"] == "t_tail" else "low tail"
        f_b, f_t = _font(35), _font(36, bold=True)
        _rounded_box(draw, (side, y, side + text_w, y + cell), 14, "#F8FAFC", "#CBD5E1", 2)
        lines = [(title[0], f_t, "#0F172A"), (title[1], f_t, "#0F172A"),
                 (f"true {sign(c['true_margin'])} %, answer {sign(c['answer'])} %", f_t, "#1E40AF"),
                 (f"aspect ratio {c['aspect_ratio']:.1f}, {tail}", f_b, "#334155"),
                 (f"chord error {sign(c['chord_error_pct'])} %", f_b, "#334155"),
                 (f"neutral point {sign(c['np_error_pct_mac'])} % MAC", f_b, "#334155"),
                 ("Answer with the true ...", _font(35, bold=True), "#334155"),
                 (f"   wing: {sign(c['answers']['true_wing'])} %", f_b, "#334155"),
                 (f"   tail height: {sign(c['answers']['true_height'])} %", f_b, "#334155")]
        for k, (text, font, colour) in enumerate(lines):
            assert draw.textlength(text, font=font) <= text_w - 32, text
            draw.text((side + 20, y + 13 + 46 * k), text, font=font, fill=colour)
        for i, tile in enumerate(_extract_subplots(folder / c["png"])):
            tile = tile.resize((cell, cell), Image.Resampling.LANCZOS)
            img.paste(tile, (at(i), y))
            draw.rectangle((at(i), y, at(i) + cell, y + cell), outline="#CBD5E1", width=2)
        y += cell + between
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _fmt_signed(v: float, nd: int = 1) -> str:
    return f"{v:+.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(ROOT / "report" / "figures"),
                    help="output directory for generated report figures (demo/ is never modified)")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)

    for p in (build_two_tower(out_dir / "two_tower.png"), build_two_tower_failures(out_dir / "two_tower_failures.png")):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
