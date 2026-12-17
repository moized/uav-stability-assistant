"""Generate the architecture diagram and error-example panels for the report from saved results.

Creates three figures under report/figures/ (leaving report/figures/demo/ untouched):
  - architecture.png            : Hybrid (U-Net, gate, physics) vs. End-to-end (CLIP, MLP) paths
  - error_examples_comparison.png : Hybrid vs. end-to-end contrast (hybrid_wins_ood, e2e_wins_test)
  - error_examples_failures.png   : Perception bottlenecks (perception_ood, occlusion_passed)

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


def _badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font, fill: str | tuple,
           text_fill: str | tuple, outline: str | tuple | None = None,
           pad_x: int = 24, pad_y: int = 12, radius: int = 14, width: int = 3) -> tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    box = (x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y)
    _rounded_box(draw, box, radius=radius, fill=fill, outline=outline or fill, width=width)
    draw.text((x + pad_x - bbox[0], y + pad_y - bbox[1]), text, font=font, fill=text_fill)
    return box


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


def build_architecture(out_path: Path) -> Path:
    seg_log = _load("results/seg_v3/train_log.json")
    gate_thr = _load("results/gate_v1/thresholds.json")
    gate_eval = _load("results/gate_v1/gate_eval_test_sketch.json")["conditions"]
    wl_band = _load("results/conflict_v2/wing_loading_band.json")["wing_loading_band_kg_m2"]
    res_json = _load("results/resources_v1/resources_sketch.json")["paths"]
    test_sum = _load("results/baselines_v3/summary_test_sketch.json")
    ood_sum = _load("results/baselines_v3/summary_ood_sketch.json")
    claim_i2 = _load("results/baselines_v3/claim_I2.json")["results"]
    seeds_i2 = _load("results/seeds_v2/seed_spread.json")["claim"]["results"]
    sys_sum = _load("results/system_v2/system_test_sketch_unet_vlm.json")
    typed_test = _load("results/freetext_v1/typed_test.json")
    ft_s0 = _load("results/clip_ft_v2/summary_sketch_seed0.json")
    ft_s1 = _load("results/clip_ft_v2/summary_sketch_seed1.json")
    ft_s2 = _load("results/clip_ft_v2/summary_sketch_seed2.json")
    real_v3 = _load("results/real_v3/perception_stage.json")
    real_v4 = _load("results/real_v4/perception_dr.json")["heldout"]

    n_real_refused = (
        sum(bool(real_v3[k]["gate"]["failed"]) for k in real_v3 if not k.startswith("_"))
        + sum(bool(real_v4[k]["unet_old"]["gate_failed"]) for k in real_v4 if not k.startswith("_"))
    )

    val_miou = seg_log["val_miou"]["mean_parts"]
    clean_rej = 100.0 * gate_thr["clean_rejected_fraction"]
    noisy_rej = 100.0 * min(gate_eval[k]["rejected"] for k in ("noise", "noise15", "noise40", "saltpepper"))
    n_gate_val = gate_thr["n_images"]
    tail_z = test_sum["config"]["tail_height_ratio_assumed"]
    vlm_s = test_sum["config"]["vlm_resolution"]["spanwise_resolution"]
    vlm_c = test_sum["config"]["vlm_resolution"]["chordwise_resolution"]
    sm_band = ood_sum["config"]["band"]
    hyb_seed = test_sum["seed"]
    n_ood = ood_sum["n"]

    hyb_test_med = test_sum["methods"]["hybrid_unet_vlm"]["sm_medae_pct_mac"]
    hyb_ood_med = ood_sum["methods"]["hybrid_unet_vlm"]["sm_medae_pct_mac"]
    band_after = 100.0 * sys_sum["success_in_band"]
    typed_med = typed_test["sm_medae_pct_mac"]

    n_vis_tok = res_json["end2end"]["models"]["visual_tokens"]
    n_txt_num = res_json["end2end"]["models"]["text_numbers"]
    ft_blocks = ft_s0["config"]["trainable_blocks"]
    ft_seed = ft_s0["seed"]

    e2e_test_med = test_sum["methods"]["end2end"]["sm_medae_pct_mac"]
    e2e_ood_med = ood_sum["methods"]["end2end"]["sm_medae_pct_mac"]
    ft_test_med = ft_s0["splits"]["test"]["clip_finetuned"]["sm_medae_pct_mac"]
    ft_ood_med = ft_s0["splits"]["ood"]["clip_finetuned"]["sm_medae_pct_mac"]

    i2_red = 100.0 * claim_i2["ood:hybrid_unet_vlm"]["reduction"]
    i2_ci_lo, i2_ci_hi = (100.0 * v for v in claim_i2["ood:hybrid_unet_vlm"]["ci95"])
    i2_form_red = 100.0 * claim_i2["ood:hybrid_unet"]["reduction"]
    seed_min = 100.0 * seeds_i2["ood:hybrid_unet_vlm"]["reduction"]["min"]
    seed_max = 100.0 * seeds_i2["ood:hybrid_unet_vlm"]["reduction"]["max"]
    ft_reds = [
        100.0 * ft["splits"]["ood"]["hybrid_unet_vlm"]["reduction_vs_clip_finetuned"]["reduction"]
        for ft in (ft_s0, ft_s1, ft_s2)
    ]

    # Supersampled 2x canvas -> resized cleanly to 2400 x 2100.
    # Every font is >= 40 px in the 2400 px output (>= 8.0 pt at 17 cm A4 width).
    S = 2
    FINAL_W, FINAL_H = 2400, 2100
    W, H = FINAL_W * S, FINAL_H * S
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    font_sizes = [56, 44, 42, 40]
    _assert_a4_legible(font_sizes, FINAL_W, "architecture")

    f_title = _font(56 * S, bold=True)
    f_sub = _font(40 * S, bold=False)
    f_band = _font(44 * S, bold=True)
    f_pill = _font(40 * S, bold=True)
    f_h = _font(42 * S, bold=True)
    f_b = _font(40 * S, bold=False)
    f_b_bold = _font(40 * S, bold=True)
    f_lbl = _font(40 * S, bold=True)

    def sx(v: float) -> int:
        return int(round(v * S))

    def spts(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(x * S, y * S) for x, y in pts]

    # ---------------- Header ----------------
    _centered_text(
        draw, W / 2, sx(22),
        "Two multimodal stability paths compared under one harness",
        f_title, "#0F172A", max_w=sx(2320), label="arch title",
    )
    _centered_text(
        draw, W / 2, sx(90),
        "Hybrid explicit-geometry + physics assistant vs. end-to-end CLIP + MLP baseline",
        f_sub, "#475569", max_w=sx(2320), label="arch subtitle",
    )

    # ---------------- Shared Inputs Row (y = 156..498) ----------------
    # Drawing input card (x = 40..840)
    _rounded_box(draw, (sx(40), sx(156), sx(840), sx(498)), sx(16), "#F8FAFC", "#475569", sx(3))
    _draw_lines(draw, sx(64), sx(174), [
        ("Drawing input (image)", f_h, "#0F172A", sx(6)),
    ], max_right=sx(820), max_bottom=sx(235), label="drawing title")
    sketch_path = ROOT / "examples" / "uav_sketch.png"
    thumb = Image.open(sketch_path).convert("RGB").resize((sx(236), sx(236)), Image.Resampling.LANCZOS)
    tx, ty = sx(64), sx(238)
    img.paste(thumb, (tx, ty))
    draw.rectangle((tx, ty, tx + sx(236), ty + sx(236)), outline="#94A3B8", width=sx(2))
    _draw_lines(draw, sx(324), sx(240), [
        (f"{seg_log['size']} x {seg_log['size']} top view,", f_b, "#334155", sx(8)),
        ("nose up", f_b, "#334155", sx(12)),
        ("Clean or sketch style", f_b_bold, "#1E293B", sx(10)),
        ("Planform shape only", f_b, "#475569", sx(8)),
        ("(no scale in pixels)", f_b, "#475569", sx(4)),
    ], max_right=sx(826), max_bottom=sx(490), label="drawing card")

    # Parts list & scale card (x = 876..2360)
    _rounded_box(draw, (sx(876), sx(156), sx(2360), sx(498)), sx(16), "#F8FAFC", "#475569", sx(3))
    _draw_lines(draw, sx(900), sx(174), [
        ("Parts list & scale (text)", f_h, "#0F172A", sx(12)),
        ("• Wingspan, 4 struct. masses", f_b_bold, "#1E293B", sx(10)),
        ("• 4 payloads: mass & pos. (cm)", f_b_bold, "#1E293B", sx(10)),
        ("• Parsers: template (eval),", f_b, "#334155", sx(6)),
        ("  EN / TR free text (iha/freetext.py)", f_b, "#334155", sx(4)),
    ], max_right=sx(1720), max_bottom=sx(490), label="parts main")

    _rounded_box(draw, (sx(1736), sx(176), sx(2338), sx(478)), sx(12), "#EFF6FF", "#93C5FD", sx(2))
    _draw_lines(draw, sx(1756), sx(194), [
        ("Free-text extras:", f_b_bold, "#1E40AF", sx(14)),
        ("• Struct. pos. (vs 0.42/0.45)", f_b, "#1E3A8A", sx(12)),
        ("• Stated centre of gravity", f_b, "#1E3A8A", sx(12)),
        ("• Typed planform fallback", f_b, "#1E3A8A", sx(4)),
    ], max_right=sx(2324), max_bottom=sx(470), label="parts extras")

    # ---------------- Middle Band: Hybrid Path (y = 552..1310) ----------------
    _rounded_box(draw, (sx(56), sx(552), sx(2344), sx(1310)), sx(18), "#F0F7FF", "#2563EB", sx(3))
    hyb_title = "HYBRID PATH (assistant)"
    draw.text((sx(78), sx(570)), hyb_title, font=f_band, fill="#1E3A8A")
    hyb_pill = f"Seed {hyb_seed} MedAE: test {hyb_test_med:.1f} % | OOD {hyb_ood_med:.1f} %"
    hpb = draw.textbbox((0, 0), hyb_pill, font=f_pill)
    hyb_title_right = sx(78) + draw.textbbox((0, 0), hyb_title, font=f_band)[2]
    hyb_pill_x = sx(2324) - (hpb[2] - hpb[0]) - sx(36)
    assert hyb_title_right + sx(40) < hyb_pill_x, "hybrid pill overlaps the title"
    _badge(draw, hyb_pill_x, sx(564), hyb_pill, f_pill,
           "#DBEAFE", "#1E40AF", outline="#93C5FD", pad_x=sx(18), pad_y=sx(8), radius=sx(12), width=sx(2))

    # Row 1 of Hybrid (y = 642..958)
    # H1: U-Net segmenter (x = 76..580, w = 504)
    _rounded_box(draw, (sx(76), sx(642), sx(580), sx(958)), sx(14), "#FFFFFF", "#2563EB", sx(3))
    _draw_lines(draw, sx(96), sx(662), [
        ("1. U-Net segmenter", f_h, "#1E3A8A", sx(16)),
        (f"{seg_log['size']} x {seg_log['size']} -> 5 classes", f_b, "#1E293B", sx(10)),
        ("bg, fus, wing, tail, fin", f_b, "#475569", sx(18)),
        (f"Val part IoU: {val_miou:.3f}", f_b_bold, "#0F766E", sx(4)),
    ], max_right=sx(564), max_bottom=sx(946), label="H1")

    # H2: Reading gate (x = 614..1144, w = 530)
    _rounded_box(draw, (sx(614), sx(642), sx(1144), sx(958)), sx(14), "#FFFBEB", "#D97706", sx(3))
    _draw_lines(draw, sx(634), sx(662), [
        ("2. Reading gate", f_h, "#92400E", sx(14)),
        (f"99.5th pct ({n_gate_val} val):", f_b, "#1E293B", sx(10)),
        ("noise, stray, asymm.", f_b, "#475569", sx(14)),
        (f"Refuses {clean_rej:.1f} % clean,", f_b_bold, "#B45309", sx(8)),
        (f"{noisy_rej:.0f} % noisy", f_b_bold, "#B45309", sx(4)),
    ], max_right=sx(1128), max_bottom=sx(946), label="H2")

    # H3: Trapezoids & scale (x = 1178..1732, w = 554)
    _rounded_box(draw, (sx(1178), sx(642), sx(1732), sx(958)), sx(14), "#FFFFFF", "#2563EB", sx(3))
    _draw_lines(draw, sx(1198), sx(662), [
        ("3. Planform & scale", f_h, "#1E3A8A", sx(16)),
        ("Deskew & fit wing/tail", f_b, "#1E293B", sx(16)),
        ("[Meet 1] Scale px -> m", f_b_bold, "#0369A1", sx(10)),
        ("via text wingspan", f_b, "#0369A1", sx(4)),
    ], max_right=sx(1716), max_bottom=sx(946), label="H3")

    # H4: Physics solver & CG (x = 1766..2324, w = 558)
    _rounded_box(draw, (sx(1766), sx(642), sx(2324), sx(958)), sx(14), "#FFFFFF", "#0F766E", sx(3))
    _draw_lines(draw, sx(1786), sx(662), [
        ("4. Physics & CG", f_h, "#115E59", sx(10)),
        (f"VLM ({vlm_s}x{vlm_c}), z={tail_z:.3f} l_t", f_b, "#0F172A", sx(6)),
        ("-> Neutral pt x_NP & MAC", f_b, "#0F766E", sx(9)),
        ("[Meet 2] Text + struct.", f_b_bold, "#0369A1", sx(7)),
        ("-> x_CG", f_b, "#334155", sx(11)),
        (f"WL {wl_band[0]:.2f}-{wl_band[1]:.2f} kg/m2", f_b, "#334155", sx(4)),
    ], max_right=sx(2308), max_bottom=sx(946), label="H4")

    # Row 2 of Hybrid (y = 1026..1294)
    # Modality meeting callout (x = 76..580)
    _rounded_box(draw, (sx(76), sx(1026), sx(580), sx(1294)), sx(14), "#E0F2FE", "#0284C7", sx(2))
    _draw_lines(draw, sx(96), sx(1042), [
        ("Modality meetings:", f_b_bold, "#0C4A6E", sx(12)),
        ("[Meet 1] wingspan:", f_b, "#075985", sx(6)),
        ("  scales px -> metres", f_b, "#075985", sx(12)),
        ("[Meet 2] text + struct.:", f_b, "#075985", sx(6)),
        ("  pos. -> x_CG vs. x_NP", f_b, "#075985", sx(4)),
    ], max_right=sx(564), max_bottom=sx(1288), label="meet card")

    # H2-Fail: Abstain & ask planform (x = 614..1260)
    _rounded_box(draw, (sx(614), sx(1026), sx(1260), sx(1294)), sx(14), "#FEF2F2", "#DC2626", sx(3))
    _draw_lines(draw, sx(634), sx(1044), [
        ("Abstain & ask planform", f_h, "#991B1B", sx(14)),
        (f"Refuses all {n_real_refused} real CAD & noisy", f_b, "#7F1D1D", sx(10)),
        ("Asks user for typed planform", f_b, "#7F1D1D", sx(12)),
        (f"(text-only: {typed_med:.2f} % test)", f_b_bold, "#991B1B", sx(4)),
    ], max_right=sx(1244), max_bottom=sx(1288), label="H2-Fail")

    # H5: Assistant output (x = 1706..2324)
    _rounded_box(draw, (sx(1706), sx(1026), sx(2324), sx(1294)), sx(14), "#ECFDF5", "#059669", sx(3))
    _draw_lines(draw, sx(1724), sx(1042), [
        ("5. Assistant output", f_h, "#065F46", sx(10)),
        ("• x_CG, x_NP, MAC", f_b, "#064E3B", sx(8)),
        ("• SM = (x_NP-x_CG)/MAC", f_b_bold, "#064E3B", sx(8)),
        (f"• {100*sm_band[0]:.0f}-{100*sm_band[1]:.0f}% band; move {band_after:.1f} %", f_b, "#047857", sx(8)),
        ("• Conflicts & --plot", f_b, "#064E3B", sx(4)),
    ], max_right=sx(2310), max_bottom=sx(1288), label="H5")

    # ---------------- Bottom Band: End-to-End Path (y = 1368..1832) ----------------
    _rounded_box(draw, (sx(56), sx(1368), sx(2344), sx(1832)), sx(18), "#F5F3FF", "#6D28D9", sx(3))
    e2e_title = "END-TO-END PATH (baseline)"
    draw.text((sx(78), sx(1386)), e2e_title, font=f_band, fill="#4C1D95")
    e2e_pill = (f"Seed {ft_seed}: frozen {e2e_test_med:.1f}/{e2e_ood_med:.1f} % | "
                f"FT {ft_test_med:.1f}/{ft_ood_med:.1f} %")
    epb = draw.textbbox((0, 0), e2e_pill, font=f_pill)
    e2e_title_right = sx(78) + draw.textbbox((0, 0), e2e_title, font=f_band)[2]
    e2e_pill_x = sx(2324) - (epb[2] - epb[0]) - sx(36)
    assert e2e_title_right + sx(40) < e2e_pill_x, "end-to-end pill overlaps the title"
    _badge(draw, e2e_pill_x, sx(1380), e2e_pill, f_pill,
           "#EDE9FE", "#4C1D95", outline="#C4B5FD", pad_x=sx(18), pad_y=sx(8), radius=sx(12), width=sx(2))

    # Col 1: E1 CLIP encoder (x = 76..660, y = 1456..1814)
    _rounded_box(draw, (sx(76), sx(1456), sx(660), sx(1814)), sx(14), "#FFFFFF", "#6D28D9", sx(3))
    _draw_lines(draw, sx(96), sx(1476), [
        ("1. CLIP ViT-B/32 tower", f_h, "#4C1D95", sx(12)),
        (f"224x224 -> {n_vis_tok} tok, 512-d", f_b, "#1E293B", sx(10)),
        ("QuickGELU; 0 text tokens", f_b, "#475569", sx(18)),
        ("• Frozen (baseline), OR", f_b_bold, "#5B21B6", sx(10)),
        (f"• Fine-tuned {ft_blocks} blocks", f_b_bold, "#5B21B6", sx(4)),
    ], max_right=sx(644), max_bottom=sx(1804), label="E1")

    # Col 2: E2 Text vector (top) & E3 Fusion (bottom) (x = 696..1256)
    _rounded_box(draw, (sx(696), sx(1456), sx(1256), sx(1624)), sx(14), "#FFFFFF", "#6D28D9", sx(3))
    _draw_lines(draw, sx(716), sx(1468), [
        (f"2. Text vector ({n_txt_num})", f_h, "#4C1D95", sx(8)),
        ("Span, 4 struct., 4 payl.", f_b, "#475569", sx(6)),
        ("(m, x, x/b), totals, CG", f_b, "#475569", sx(4)),
    ], max_right=sx(1240), max_bottom=sx(1618), label="E2")

    _rounded_box(draw, (sx(696), sx(1650), sx(1256), sx(1814)), sx(14), "#EDE9FE", "#6D28D9", sx(3))
    _draw_lines(draw, sx(716), sx(1662), [
        ("3. Modality fusion", f_h, "#4C1D95", sx(8)),
        (f"[512-d | {n_txt_num}] = {512 + n_txt_num}-d", f_b_bold, "#5B21B6", sx(6)),
        ("(opt. PCA); no physics", f_b, "#334155", sx(4)),
    ], max_right=sx(1240), max_bottom=sx(1808), label="E3")

    # Col 3: E4 MLP Head (x = 1292..1768)
    _rounded_box(draw, (sx(1292), sx(1456), sx(1768), sx(1814)), sx(14), "#FFFFFF", "#6D28D9", sx(3))
    _draw_lines(draw, sx(1312), sx(1476), [
        ("4. 2-layer MLP", f_h, "#4C1D95", sx(14)),
        ("Hidden 64/256, GELU", f_b, "#1E293B", sx(18)),
        ("Selected on 10 %", f_b, "#475569", sx(8)),
        ("train-geom holdout", f_b, "#475569", sx(8)),
        ("(no test leakage)", f_b, "#475569", sx(4)),
    ], max_right=sx(1752), max_bottom=sx(1804), label="E4")

    # Col 4: E5 Direct SM Prediction (x = 1804..2324)
    _rounded_box(draw, (sx(1804), sx(1456), sx(2324), sx(1814)), sx(14), "#FFFBEB", "#B45309", sx(3))
    _draw_lines(draw, sx(1824), sx(1474), [
        ("5. Direct SM output", f_h, "#92400E", sx(10)),
        ("Predicts scalar SM", f_b_bold, "#78350F", sx(12)),
        (f"Frozen s{hyb_seed}: {e2e_test_med:.1f}/{e2e_ood_med:.1f} %", f_b, "#1E293B", sx(6)),
        (f"  (OOD stable: {100 * ood_sum['methods']['end2end']['stable_acc']:.1f} %)", f_b, "#475569", sx(10)),
        (f"FT s{ft_seed}: {ft_test_med:.1f}/{ft_ood_med:.1f} %", f_b, "#1E293B", sx(6)),
        (f"  (OOD stable: {100 * ft_s0['splits']['ood']['clip_finetuned']['stable_acc']:.1f} %)", f_b, "#475569", sx(4)),
    ], max_right=sx(2308), max_bottom=sx(1806), label="E5")

    # ---------------- Arrows ----------------
    c_hyb = "#1D4ED8"
    c_txt = "#0369A1"
    c_fail = "#DC2626"
    c_e2e = "#6D28D9"

    # Drawing -> separate clean rails on left margin: x=34 (Hybrid H1) and x=16 (E2E E1)
    _arrow(draw, spts([(40, 445), (32, 445), (32, 800), (76, 800)]), c_hyb)
    _arrow(draw, spts([(40, 415), (16, 415), (16, 1635), (76, 1635)]), c_e2e)

    # Parts list -> [Meet 1] straight down into H3 through open header gap (x = 1350)
    meet1_x = 1350
    assert hyb_title_right + sx(20) < sx(meet1_x) < hyb_pill_x - sx(20), "Meet 1 arrow hits Hybrid header"
    _arrow(draw, spts([(meet1_x, 498), (meet1_x, 642)]), c_txt)
    _draw_lines(draw, sx(1108), sx(570), [("wingspan", f_lbl, c_txt, sx(2))],
                max_right=sx(meet1_x - 16), max_bottom=sx(620), label="wingspan label")

    # Parts list -> separate clean rails on right margin: x=2368 (Hybrid H4) and x=2386 (E2E E2)
    _arrow(draw, spts([(2360, 445), (2368, 445), (2368, 800), (2324, 800)]), c_txt)
    e2_drop_x = 976
    assert e2e_title_right + sx(20) < sx(e2_drop_x) < e2e_pill_x - sx(20), "E2 arrow hits E2E header"
    _arrow(draw, spts([(2360, 415), (2386, 415), (2386, 1338), (e2_drop_x, 1338), (e2_drop_x, 1456)]), c_e2e)
    draw.text((sx(1960), sx(504)), "masses & pos.", font=f_lbl, fill=c_txt)

    # Hybrid Row 1: H1 -> H2 -> H3 -> H4 -> H5
    _arrow(draw, spts([(580, 800), (614, 800)]), c_hyb)
    _arrow(draw, spts([(1144, 800), (1178, 800)]), c_hyb)
    _arrow(draw, spts([(1732, 800), (1766, 800)]), c_hyb)
    _arrow(draw, spts([(2045, 958), (2045, 1026)]), "#059669")

    # H2 -> Abstain (FAIL)
    _arrow(draw, spts([(879, 958), (879, 1026)]), c_fail, dashed=True)
    draw.text((sx(896), sx(970)), "FAIL", font=f_lbl, fill=c_fail)

    # Abstain -> H4 (if typed planform) through open Row 2 gap & corridor y = 986
    _arrow(draw, spts([(1260, 1160), (1672, 1160), (1672, 986), (1860, 986), (1860, 958)]), c_txt, dashed=True)
    _draw_lines(draw, sx(1292), sx(1056), [
        ("if typed", f_lbl, c_txt, sx(6)),
        ("planform", f_lbl, c_txt, sx(4)),
    ], max_right=sx(1656), max_bottom=sx(1152), label="if typed label top")
    _draw_lines(draw, sx(1292), sx(1176), [
        ("(deployment)", f_lbl, c_txt, sx(4)),
    ], max_right=sx(1656), max_bottom=sx(1235), label="if typed label bot")

    # End-to-End arrows: E1 -> E3, E2 -> E3, E3 -> E4, E4 -> E5
    _arrow(draw, spts([(660, 1732), (696, 1732)]), c_e2e)
    _arrow(draw, spts([(976, 1624), (976, 1650)]), c_e2e)
    _arrow(draw, spts([(1256, 1732), (1292, 1732)]), c_e2e)
    _arrow(draw, spts([(1768, 1635), (1804, 1635)]), c_e2e)

    # ---------------- Footer Comparison Banner (y = 1852..2070) ----------------
    _rounded_box(draw, (sx(40), sx(1852), sx(2360), sx(2070)), sx(14), "#F1F5F9", "#64748B", sx(2))
    _centered_text(
        draw, W / 2, sx(1870),
        f"Main claim I2 (OOD {n_ood} sketch records): hybrid U-Net + VLM reduces",
        f_b_bold, "#0F172A", max_w=sx(2280), label="footer 1",
    )
    _centered_text(
        draw, W / 2, sx(1916),
        f"median static-margin error by {i2_red:.1f} % [{i2_ci_lo:.1f}, {i2_ci_hi:.1f}] vs. frozen CLIP.",
        f_b_bold, "#0F172A", max_w=sx(2280), label="footer 2",
    )
    _centered_text(
        draw, W / 2, sx(1966),
        (f"Across 3 seeds: {seed_min:.1f}-{seed_max:.1f} % vs. frozen CLIP and "
         f"{min(ft_reds):.1f}-{max(ft_reds):.1f} % vs. fine-tuned CLIP;"),
        f_b, "#334155", max_w=sx(2280), label="footer 3",
    )
    _centered_text(
        draw, W / 2, sx(2012),
        f"analytic formula cuts error by {i2_form_red:.1f} % (seed {hyb_seed}).",
        f_b, "#334155", max_w=sx(2280), label="footer 4",
    )

    final = img.resize((FINAL_W, FINAL_H), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path, optimize=True)
    return out_path


def _extract_subplots(png_path: Path) -> list[Image.Image]:
    src = Image.open(png_path).convert("RGB")
    if src.size != (810, 306):
        sx, sy = src.size[0] / 810.0, src.size[1] / 306.0
        boxes = [(round(a * sx), round(b * sy), round(c * sx), round(d * sy)) for a, b, c, d in SUBPLOT_BOXES]
    else:
        boxes = SUBPLOT_BOXES
    return [src.crop(b) for b in boxes]


def _fmt_signed(v: float, nd: int = 1) -> str:
    return f"{v:+.{nd}f}"


def build_error_panel(cases_spec: list[tuple[str, str, str]], title: str, subtitle: str,
                      out_path: Path) -> Path:
    meta = _load("results/error_examples_v2/error_examples_sketch.json")
    occ_gate = meta["occlusion_gate"]
    cases = meta["cases"]

    # High-res panel (2100 px wide) keeping discrete masks crisp with NEAREST.
    # Every font is >= 36 px in the 2100 px output (>= 8.2 pt at 17 cm A4 width).
    W = 2100
    cell_w, cell_h = 620, 622
    col_gap = 60
    left_m = (W - (3 * cell_w + 2 * col_gap)) // 2  # 60 px -> symmetric margins
    row_header_h = 216
    row_gap = 46
    top_header_h = 198
    col_title_h = 56
    bottom_pad = 34
    H = top_header_h + col_title_h + len(cases_spec) * (row_header_h + cell_h) + (len(cases_spec) - 1) * row_gap + bottom_pad

    font_sizes = [46, 40, 38, 36]
    _assert_a4_legible(font_sizes, W, out_path.name)

    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    f_title = _font(46, bold=True)
    f_sub = _font(36, bold=False)
    f_leg = _font(36, bold=True)
    f_col = _font(40, bold=True)
    f_row_t = _font(38, bold=True)
    f_row_m = _font(36, bold=False)
    f_row_mb = _font(36, bold=True)

    _centered_text(draw, W / 2, 22, title, f_title, "#0F172A", max_w=W - 80, label="panel title")
    _centered_text(draw, W / 2, 82, subtitle, f_sub, "#475569", max_w=W - 80, label="panel subtitle")

    # Shared part-class colour legend centered below subtitle
    sw = 34
    item_gap = 56
    items = []
    total_w = 0
    for name, color in CLASS_COLORS:
        bb = draw.textbbox((0, 0), name, font=f_leg)
        tw = bb[2] - bb[0]
        items.append((name, color, tw))
        total_w += sw + 14 + tw
    total_w += item_gap * (len(items) - 1)
    assert total_w <= W - 80, f"legend width {total_w} too wide"
    lx = (W - total_w) // 2
    ly = 134
    for name, color, tw in items:
        draw.rectangle((lx, ly + 2, lx + sw, ly + 2 + sw), fill=color, outline="#334155", width=2)
        bb = draw.textbbox((0, 0), name, font=f_leg)
        draw.text((lx + sw + 14 - bb[0], ly + 2 - bb[1]), name, font=f_leg, fill="#1E293B")
        lx += sw + 14 + tw + item_gap

    # Column headers once at the top
    col_names = ("Drawing (input)", "U-Net reading", "True parts")
    col_y = top_header_h
    for ci, cname in enumerate(col_names):
        cx = left_m + ci * (cell_w + col_gap) + cell_w / 2
        _centered_text(draw, cx, col_y, cname, f_col, "#0F172A", max_w=cell_w, label=f"col {ci}")

    cur_y = top_header_h + col_title_h
    banner_right = W - left_m - 18
    for key, label, note in cases_spec:
        c = cases[key]
        src_png = ROOT / "results" / "error_examples_v2" / c["png"]
        tiles = _extract_subplots(src_png)

        # Row banner
        banner = (left_m, cur_y, W - left_m, cur_y + row_header_h - 14)
        _rounded_box(draw, banner, 14, "#F8FAFC", "#CBD5E1", 2)
        split_txt = f"{c['split'].upper()}" if c["split"] != "ood" else "OOD"
        if key == "occlusion_passed":
            split_txt = "TEST, 15 % occluded"
        left_head = f"{label}  [{split_txt}, {c['id']}, {c['family']}]"
        note_line = note
        if key == "perception_ood":
            oracle_err = abs(c["oracle_pct"] - c["true_static_margin_pct"])
            note_line = f"{note} {oracle_err:.1f} % MAC"
        elif key == "occlusion_passed":
            note_line = f"{note} ({occ_gate['passed']} / {occ_gate['drawings']} pass gate)"

        line2 = (
            f"Static margin — True: {_fmt_signed(c['true_static_margin_pct'])} %  |  "
            f"Hybrid: {_fmt_signed(c['hybrid_pct'])} %  |  "
            f"E2E: {_fmt_signed(c['end2end_pct'])} %  |  "
            f"Oracle: {_fmt_signed(c['oracle_pct'])} %"
        )
        line3 = (
            f"Hybrid errors — MAC read: {c['hybrid_mac_error_pct']:+.1f} %  |  "
            f"NP: {c['hybrid_np_error_pct_mac']:+.1f} % MAC  |  "
            f"CG: {c['hybrid_cg_error_pct_mac']:+.1f} % MAC"
        )
        _draw_lines(
            draw, left_m + 18, cur_y + 12,
            [
                (left_head, f_row_t, "#0F172A", 10),
                (note_line, f_row_mb, "#1E40AF", 10),
                (line2, f_row_mb, "#1E293B", 8),
                (line3, f_row_m, "#475569", 4),
            ],
            max_right=banner_right, max_bottom=cur_y + row_header_h - 18,
            label=f"panel banner {key}",
        )

        tile_y = cur_y + row_header_h
        for ci, tile in enumerate(tiles):
            resample = Image.Resampling.LANCZOS if ci == 0 else Image.Resampling.NEAREST
            scaled = tile.resize((cell_w, cell_h), resample)
            tx = left_m + ci * (cell_w + col_gap)
            img.paste(scaled, (tx, tile_y))
            draw.rectangle((tx, tile_y, tx + cell_w, tile_y + cell_h), outline="#CBD5E1", width=2)

        cur_y = tile_y + cell_h + row_gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, optimize=True)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(ROOT / "report" / "figures"),
                    help="output directory for generated report figures (demo/ is never modified)")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)

    p_arch = build_architecture(out_dir / "architecture.png")
    p_comp = build_error_panel(
        [
            ("hybrid_wins_ood", "A. Hybrid wins out of distribution", "Largest OOD error gap (both stable/unstable)"),
            ("e2e_wins_test", "B. End-to-end wins on test split", "U-Net NP forward shift flips hybrid sign"),
        ],
        "Error analysis I: hybrid vs. end-to-end contrast",
        "Selected by fixed rules from seed-0 sketch predictions (results/error_examples_v2/)",
        out_dir / "error_examples_comparison.png",
    )
    p_fail = build_error_panel(
        [
            ("perception_ood", "A. OOD perception limit (95th-pct hybrid error)", "Oracle physics is within"),
            ("occlusion_passed", "B. Hidden nose passes reading-quality gate", "Nose positions shift"),
        ],
        "Error analysis II: unseen shapes and occlusion",
        "Selected by fixed rules from seed-0 sketch predictions (results/error_examples_v2/)",
        out_dir / "error_examples_failures.png",
    )
    for p in (p_arch, p_comp, p_fail):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
