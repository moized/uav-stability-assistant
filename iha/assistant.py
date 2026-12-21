"""The stability assistant (hybrid path): one top-view drawing + one short text ->
centre of gravity, neutral point, static margin, stable?, inside the 5-25 % band?, the allowed centre-of-gravity
range for the band with its ideal point (10 % margin), the battery position for that margin (and whether it fits
in the fuselage), and conflicts between the text and the drawing.

Perception (decision 56): the dense CLIP reader (iha.clip_dense.DenseReader) when its weights are in weights/, else the
U-Net; or the classical silhouette method. With either learned reader, a reading-quality gate (iha.gate, decision 25;
calibrated for each reader on its own class maps of clean validation drawings) makes the assistant abstain when the
drawing cannot be read reliably (noise, scattered parts, asymmetric planform). Physics: VLM (default) or the analytic
formula. The tail height is not visible from above; the VLM uses the median of the training geometries.

Inputs (decision 40, draft awaiting the user's approval): drawing and text; drawing only (the balance range, as a
share of the mean chord and of the fuselage length); text only, when it gives the planform (iha.freetext). The text may
be the generated template or ordinary English or Turkish sentences.

Run: python -m iha.assistant --image drawing.png --text "Wingspan 180 cm. Structure: ..."   (dense CLIP reader if present)
     python -m iha.assistant --image drawing.png --text "..." --unet results/seg_v3/unet.pt   (the U-Net)
     python -m iha.assistant --image drawing.png                                 (drawing only)
     python -m iha.assistant --text "Wingspan 183 cm. Wing: root chord 43 cm, ..."  (text only)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

from iha.baselines import _cg, perceived_positions, uav_from_perceived
from iha.classical import analytic_neutral_point, extract_geometry, scale_geometry
from iha.dataset import SM_BAND, TARGET_SM
from iha.physics import BATTERY_X_LIMITS, neutral_point
from iha.freetext import PLANFORM_EXAMPLE, parse_free, planform_missing, planform_trapezoids
from iha.text import parse

Z_RATIO = 0.157   # median tail height / tail arm of the v1 training geometries (iha.baselines.tail_height_ratio)
GATE_FILE = Path(__file__).resolve().parent.parent / "results" / "gate_v1" / "thresholds.json"
UNET_FILE = Path(__file__).resolve().parent.parent / "results" / "seg_v3" / "unet.pt"   # pinned U-Net weights
# Decision 56: the dense CLIP reader of the final test (seed 0; 353 MB, not in git: README, "The CLIP reader's
# weights") and the gate calibrated on its class maps (iha.eval_clip_path --what gate)
DENSE_FILE = Path(__file__).resolve().parent.parent / "weights" / "clip_dense_blocks8_final_seed0.pt"
DENSE_GATE_FILE = Path(__file__).resolve().parent.parent / "results" / "clip_path_v1" / "gate_thresholds.json"
WL_FILE = Path(__file__).resolve().parent.parent / "results" / "conflict_v2" / "wing_loading_band.json"


def _wing_loading_band() -> list | None:
    try:
        return json.loads(WL_FILE.read_text(encoding="utf-8"))["wing_loading_band_kg_m2"]
    except (OSError, ValueError, KeyError):
        return None


ASK_PLANFORM = ("Or write the planform in the text instead of sending a drawing, for example: " + PLANFORM_EXAMPLE)


def _read_text(text: str | None) -> dict | None:
    """The generated template keeps its exact parser; any other text goes to the free-text parser (decision 40)."""
    if text is None or not text.strip():
        return None
    if "Structure:" in text and "Equipment:" in text:
        p = parse(text)
        extra = parse_free(text)
        p["planform"], p["cg_x"] = extra["planform"], extra["cg_x"]
        if p["span"] is None and extra["span"] is not None:     # e.g. "Wingspan 72 in." before the template
            p["span"] = extra["span"]
            p["missing"] = [m for m in p["missing"] if m != "the wingspan"]
        # The template parser reads only its own units (g, cm): a template edited by hand ("battery 470 g at 0.9 m")
        # would lose that part, so the free-text reading is used when it leaves less missing (review R3, 18 December)
        if p["missing"] and len(extra["missing"]) < len(p["missing"]):
            return extra
        return p
    return parse_free(text)


def _uav(G: dict, z_ratio: float):
    u = uav_from_perceived(G, z_ratio)
    if G.get("tail_height_given"):            # the text gave the tail height: keep it instead of the assumed one
        from dataclasses import replace
        u = replace(u, htail=replace(u.htail, z=G["htail"].z))
    return u


def assess(image: Path | None, text: str | None, unet=None, solver: str = "vlm", z_ratio: float = Z_RATIO,
           gate: dict | None = None, reader=None) -> dict:
    """Image and text, image only, or text only (decision 40, draft awaiting the user's approval).

    The planform comes from the text when the text gives it, else from the drawing (U-Net with the reading-quality
    gate, the fine-tuned CLIP reader, or the classical method). With a planform but without the wingspan or the parts
    list, the answer is partial: where the centre of gravity should be (the balance range), and what is missing for
    the full check.
    gate: thresholds from iha.gate (None: no reading-quality check; the gate needs a class map: the U-Net's or the
    dense CLIP reader's).
    reader: an object whose read(path) gives the planform with the wingspan set to 1 (iha.clip_ft_hybrid.ClipReader);
    it reads the drawing instead of the U-Net, without a reading-quality gate. A reader with classes(path) instead
    (iha.clip_dense.DenseReader, decision 54) gives a class map, which goes through the U-Net's measurement and gate."""
    t0 = time.perf_counter()
    dense = reader is not None and hasattr(reader, "classes")
    parsed = _read_text(text)
    span = parsed["span"] if parsed else None
    notes = []
    pf = parsed.get("planform") if parsed else None
    if pf is not None and not planform_missing(pf, span):
        G, source = planform_trapezoids(pf, span), "text"
        if image is not None:
            notes.append("the planform written in the text was used, not the drawing")
    elif image is None:
        need = planform_missing(pf, span)
        return {"ok": False, "missing": need, "seconds": time.perf_counter() - t0,
                "message": "Cannot assess the stability without a drawing: send a top view (nose up), or write the "
                           "planform in the text (missing: " + ", ".join(need) + "). For example: " + PLANFORM_EXAMPLE}
    else:
        if reader is not None and not dense:    # the fine-tuned CLIP reads the planform (decision 47); no gate
            g = reader.read(Path(image))
            notes.append("the drawing was read by the fine-tuned CLIP, which has no reading-quality gate")
        elif dense or unet is not None:         # a class map: the dense CLIP reader's (decision 54) or the U-Net's
            from iha.segment import geometry_from_classes, predict_classes
            cls = reader.classes(Path(image)) if dense else predict_classes(unet, Path(image))
            if dense:
                notes.append("the drawing was read by the dense CLIP reader")
            if gate is not None:
                from iha.gate import check, message, scores
                s = scores(Path(image), cls)
                failed = check(s, gate)
                if failed:
                    return {"ok": False, "abstained": True, "gate_scores": s, "gate_failed": failed,
                            "message": message(failed) + " " + ASK_PLANFORM, "seconds": time.perf_counter() - t0}
            g = geometry_from_classes(cls)
        else:
            g = extract_geometry(Image.open(image))
        if g is None:
            return {"ok": False, "message": "Could not read the wing and tail from the drawing. " + ASK_PLANFORM}
        G, source = scale_geometry(g, span if span else 1.0), "drawing"
    # who read the planform: "none" when the text gave it
    perception = "none" if source == "text" else ("clip_dense" if dense else "clip" if reader is not None
                                                  else "unet" if unet is not None else "classical")
    scaled = span is not None
    wing, L = G["wing"], G["fus_len"]
    if solver == "vlm":
        x_np = neutral_point(_uav(G, z_ratio))
    else:
        x_np = analytic_neutral_point(wing, G["htail"])
    mac = wing.mac()
    np_frac = (x_np - wing.x_le_mac()) / mac
    balance = {"np_pct_mac": 100 * np_frac, "forward_pct_mac": 100 * (np_frac - SM_BAND[1]),
               "aft_pct_mac": 100 * (np_frac - SM_BAND[0]), "ideal_pct_mac": 100 * (np_frac - TARGET_SM)}
    lim = {"forward": x_np - SM_BAND[1] * mac, "aft": x_np - SM_BAND[0] * mac, "ideal": x_np - TARGET_SM * mac}
    if scaled:
        balance.update({f"{k}_m": v for k, v in lim.items()})
    else:
        balance.update({f"{k}_frac_length": v / L for k, v in lim.items()})
    missing = [] if scaled else ["the wingspan"]
    if parsed is None:
        missing.append("the parts list (each part's mass and distance from the nose)")
    elif parsed.get("cg_x") is None:
        missing += [m for m in parsed["missing"] if m != "the wingspan"]
    if missing:
        return {"ok": False, "partial": True, "geometry_source": source, "perception": perception, "missing": missing,
                "balance": balance,
                "message": balance_summary(balance, missing, scaled, source, no_text=parsed is None),
                "seconds": time.perf_counter() - t0}
    st, comps = parsed["struct"], parsed["comps"]
    m_tot = sum(st.values()) + sum(c[0] for c in comps.values())
    if parsed.get("cg_x") is not None:
        x_cg = parsed["cg_x"]
        notes.append("the centre of gravity stated in the text was used")
    else:
        x_cg = _cg(parsed, perceived_positions(G))
    sm = (x_np - x_cg) / mac
    if source == "text" and not (parsed.get("planform") or {}).get("fus_len"):
        notes.append("the fuselage length was not given; the horizontal tail's trailing edge was taken as its end")
    # perception "none": the planform came from the text; mass None: the text gave the CG and no masses
    out = {"ok": True, "solver": solver,
           "perception": perception,
           "geometry_source": source, "mass_kg": m_tot if (st or comps) else None, "x_cg_m": x_cg, "x_np_m": x_np,
           "mac_m": mac,
           "static_margin": sm, "stable": sm > 0, "in_band": SM_BAND[0] <= sm <= SM_BAND[1], "fuselage_length_m": L,
           # where the centre of gravity may sit for a 5-25 % margin, and the ideal point for the 10 % target
           "cg_range": {"forward_limit_m": lim["forward"], "aft_limit_m": lim["aft"], "ideal_m": lim["ideal"],
                        "now_m": x_cg},
           # the planform the answer used (from the text or read from the drawing), in metres from the nose
           "planform_m": {"wing": _trap(wing), "htail": _trap(G["htail"]), "fuselage_length": L}}
    if "battery" in comps and parsed.get("cg_x") is None:
        m_b, x_b = comps["battery"]
        x_new = (m_tot * (x_np - TARGET_SM * mac) - (m_tot * x_cg - m_b * x_b)) / m_b
        out["battery"] = {"x_now_m": x_b, "x_for_target_m": x_new, "move_m": x_new - x_b,
                          "fits_in_fuselage": BATTERY_X_LIMITS[0] * L <= x_new <= BATTERY_X_LIMITS[1] * L}
    out["conflicts"] = [f"{k} at {100 * x:.0f} cm from the nose is outside the fuselage read from the drawing "
                        f"({100 * L:.0f} cm)" for k, (_, x) in comps.items() if x > 1.02 * L or x < -0.02 * L]
    band = _wing_loading_band()
    if band is not None and m_tot > 0:
        wl = m_tot / wing.area()
        if not band[0] <= wl <= band[1]:
            out["conflicts"].append(f"the wing loading {wl:.1f} kg/m2 (total mass / wing area from the drawing and "
                                    f"the wingspan) is outside the training range {band[0]:.1f}-{band[1]:.1f}; "
                                    "check the wingspan")
    # Decision 32: on real pod-and-boom aircraft the shape-based fuselage position was 10-46 % MAC off.
    if "battery" not in comps and parsed.get("cg_x") is None:
        notes.append("no part named battery (or LiPo, batarya, pil) in the text, so no battery advice")
    out["notes"] = notes
    if parsed.get("cg_x") is None and st.get("fuselage", 0.0) > 0 and "fuselage" not in parsed.get("struct_x", {}):
        out["notes"].append(f"the fuselage's centre of mass was taken at 45 % of its length ({100 * 0.45 * L:.0f} cm "
                            "from the nose); for a short pod with a tail boom, write its position, e.g. 'fuselage "
                            "950 g at 43 cm from the nose'")
    out["seconds"] = time.perf_counter() - t0
    out["message"] = summary(out)
    return out


def balance_summary(b: dict, missing: list, scaled: bool, source: str, no_text: bool = False) -> str:
    """The partial answer: where the centre of gravity should be, from the planform alone."""
    s = ("Cannot check the stability: no text was given (needed: " + ", ".join(missing) + ")." if no_text else
         "Cannot check the stability: the text does not give " + ", ".join(missing) + ".")
    s += (f" From the {source}: the neutral point is at {b['np_pct_mac']:.0f} % of the mean chord behind its "
          f"leading edge.")
    if scaled:
        s += (f" Balance the aircraft at {100 * b['ideal_m']:.0f} cm from the nose for a 10 % margin; keep the centre "
              f"of gravity between {100 * b['forward_m']:.0f} and {100 * b['aft_m']:.0f} cm (5-25 % margin).")
    else:
        s += (f" Balance it at {100 * b['ideal_frac_length']:.0f} % of the fuselage length from the nose for a 10 % "
              f"margin; keep the centre of gravity between {100 * b['forward_frac_length']:.0f} and "
              f"{100 * b['aft_frac_length']:.0f} % of the length (5-25 % margin). Give the wingspan to get "
              "centimetres.")
    if any("mass" in m or "position" in m or "parts list" in m for m in missing):
        s += " Send each part's mass and distance from the nose to check the present centre of gravity and get battery advice."
    return s


def _trap(t) -> dict:
    return {"x_le_root": t.x_le_root, "chord_root": t.chord_root, "x_le_tip": t.x_le_tip, "chord_tip": t.chord_tip,
            "semi_span": t.semi_span}


def draw_answer(r: dict, path: Path) -> Path:
    """A picture of a full answer (decision 46). Left: the planform the answer used, nose up, with the centre of
    gravity and the neutral point. Right: a balance ruler along the fuselage, zoomed in, with the allowed
    centre-of-gravity range (5-25 % margin), its ideal point (10 %), the CG now, the neutral point and the battery
    advice, each with its distance from the nose. The fuselage is drawn with a nominal width, for orientation only."""
    if not r.get("ok") or "planform_m" not in r:
        raise ValueError("only a full answer (planform, wingspan and parts list) can be drawn")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm, pf, c, b = 100.0, r["planform_m"], r["cg_range"], r.get("battery")
    L, x_cg, x_np = cm * pf["fuselage_length"], cm * r["x_cg_m"], cm * r["x_np_m"]
    lo, hi, ideal = cm * c["forward_limit_m"], cm * c["aft_limit_m"], cm * c["ideal_m"]
    fig, (ax, ar) = plt.subplots(1, 2, figsize=(9, 6), dpi=150, gridspec_kw={"width_ratios": [2.2, 1]})
    for name, colour in (("wing", "#9ecae1"), ("htail", "#c6dbef")):
        t = {k: cm * v for k, v in pf[name].items()}
        xs = [t["x_le_root"], t["x_le_tip"], t["x_le_tip"] + t["chord_tip"], t["x_le_root"] + t["chord_root"]]
        for side in (1, -1):
            ax.fill([0, side * t["semi_span"], side * t["semi_span"], 0], xs, color=colour, ec="#3b6e95", lw=1)
    w = 0.07 * L
    ax.add_patch(plt.Rectangle((-w / 2, 0), w, L, color="#d9d9d9", ec="#636363", lw=1, zorder=2))
    ax.plot([0, 0], [lo, hi], color="#31a354", lw=6, zorder=3, solid_capstyle="butt")
    ax.plot(0, x_cg, "o", ms=8, mfc="white", mec="black", mew=2, zorder=5)
    ax.plot(0, x_np, "^", ms=8, color="#de2d26", zorder=5)
    ax.set_aspect("equal")
    ax.invert_yaxis()                          # the nose at the top, as in the drawings
    ax.set_xlabel("spanwise position (cm)")
    ax.set_ylabel("distance from the nose (cm)")
    # the balance ruler: the same distances, zoomed in on where the decision is made
    marks = [lo, hi, x_cg, x_np] + ([cm * b["x_now_m"], cm * b["x_for_target_m"]] if b else [])
    pad = 0.15 * (max(marks) - min(marks)) + 2
    ar.set_ylim(max(marks) + pad, min(marks) - pad)
    ar.set_xlim(-0.6, 2.6)
    ar.axvline(0, color="#bdbdbd", lw=1, zorder=1)
    ar.plot([0, 0], [lo, hi], color="#31a354", lw=10, zorder=2, solid_capstyle="butt")
    ar.plot([-0.25, 0.25], [ideal] * 2, color="#006d2c", lw=2, zorder=3)
    ar.plot(0, x_cg, "o", ms=10, mfc="white", mec="black", mew=2, zorder=4)
    ar.plot(0, x_np, "^", ms=10, color="#de2d26", zorder=4)
    labels = [(lo + hi) / 2, f"allowed CG {lo:.0f}-{hi:.0f} cm\n(5-25 % margin; ideal {ideal:.0f})", "#31a354"], \
        [x_cg, f"CG now {x_cg:.0f} cm", "black"], [x_np, f"neutral point {x_np:.0f} cm", "#de2d26"]
    if b:
        xb, xt = cm * b["x_now_m"], cm * b["x_for_target_m"]
        ar.plot(-0.35, xb, "s", ms=8, color="#756bb1", zorder=4)
        if abs(xt - xb) >= 0.5:
            ar.annotate("", xy=(-0.35, xt), xytext=(-0.35, xb), zorder=4,
                        arrowprops={"arrowstyle": "->", "color": "#756bb1", "lw": 2})
        labels += ([xb, f"battery {xb:.0f} -> {xt:.0f} cm", "#756bb1"],)
    labels = sorted(labels, key=lambda l: l[0])
    gap = 0.07 * (ar.get_ylim()[0] - ar.get_ylim()[1])
    for i in range(1, len(labels)):            # keep the labels apart where the marks are close together
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + gap)
    for y, text, colour in labels:
        ar.text(0.45, y, text, va="center", fontsize=8, color=colour)
    ar.set_xticks([])
    ar.set_ylabel("distance from the nose (cm)")
    ar.set_title("balance", fontsize=9)
    fig.suptitle(r["message"].split(". ")[0] + ".", fontsize=11)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def summary(r: dict) -> str:
    if not r["ok"]:
        return r["message"]
    sm = 100 * r["static_margin"]
    state = "unstable" if sm <= 0 else ("stable, inside the 5-25 % band" if r["in_band"] else
                                         "stable, below the 5-25 % band" if sm < 5 else "stable, above the 5-25 % band")
    s = f"Static margin {sm:.0f} % of the mean chord ({state})."
    c = r.get("cg_range")
    if c is not None:
        s += (f" Keep the centre of gravity between {100 * c['forward_limit_m']:.0f} and {100 * c['aft_limit_m']:.0f} cm "
              f"from the nose (ideal {100 * c['ideal_m']:.0f} cm; now {100 * c['now_m']:.0f} cm).")
    b = r.get("battery")
    if b is not None:
        d = 100 * b["move_m"]
        where = "forward" if d < 0 else "aft"
        fit = "inside the fuselage" if b["fits_in_fuselage"] else "NOT inside the fuselage: change another mass"
        if abs(d) < 0.5:  # would print as "move the battery 0 cm"
            s += f" The battery is already where a {100 * TARGET_SM:.0f} % margin needs it."
        else:
            s += (f" For a {100 * TARGET_SM:.0f} % margin, move the battery {abs(d):.0f} cm {where} "
                  f"(to {100 * b['x_for_target_m']:.0f} cm from the nose; {fit}).")
    if r["conflicts"]:
        s += " Check the input: " + "; ".join(r["conflicts"]) + "."
    if r.get("notes"):
        s += " Note: " + "; ".join(r["notes"]) + "."
    return s


def main():
    ap = argparse.ArgumentParser(description="Static stability of a small fixed-wing UAV from a top-view drawing, "
                                 "a text, or both.")
    ap.add_argument("--image", default=None, help="top view of the aircraft, nose up (PNG or JPG)")
    ap.add_argument("--text", default=None,
                    help="the wingspan and the parts list (mass and distance from the nose of each part), as the "
                         "template or as English or Turkish sentences; may give the planform instead of a drawing")
    ap.add_argument("--unet", default=None,
                    help="read the drawing with these U-Net weights (results/seg_v3/unet.pt is the pinned U-Net, "
                         "which also reads the drawing when the dense CLIP reader's weights are absent); 'none' for "
                         "the classical silhouette reader, which has no reading-quality gate")
    ap.add_argument("--solver", default="vlm", choices=("vlm", "analytic"),
                    help="neutral point from the vortex-lattice solver (default) or the analytic formula")
    ap.add_argument("--gate", default=None,
                    help="gate thresholds (iha.gate; default: the ones calibrated for the reader in use); 'none' to "
                         "switch it off")
    ap.add_argument("--clip-reader", default=None, metavar="WEIGHTS",
                    help="read the drawing with the fine-tuned CLIP instead of the U-Net (the weights written by "
                         "iha.clip_ft_hybrid --select-only --model-out; this reader has no reading-quality gate)")
    ap.add_argument("--dense-reader", nargs="?", const=str(DENSE_FILE), default="auto", metavar="WEIGHTS",
                    help="the dense CLIP reader's weights (default: weights/clip_dense_blocks8_final_seed0.pt, used "
                         "whenever that file exists; README, 'The CLIP reader's weights'); 'none' for the U-Net")
    ap.add_argument("--plot", default=None, metavar="PNG",
                    help="also draw the planform with the CG, the neutral point and the allowed CG range")
    a = ap.parse_args()
    if not a.image and not a.text:
        ap.error("give --image, --text or both")
    if a.image:                                 # a clear message instead of a traceback for a wrong file
        from PIL import Image, UnidentifiedImageError
        if not Path(a.image).is_file():
            ap.error(f"drawing not found: {a.image}")
        try:                                    # load(), not verify(): verify() passes a truncated JPEG (review R4)
            with Image.open(a.image) as im:
                im.load()
        except (UnidentifiedImageError, OSError):
            ap.error(f"cannot read {a.image} as an image; give a PNG or JPG top view, nose up")
    unet, gate, reader = None, None, None
    dense = None                                # the dense CLIP reader's weights, when it reads the drawing
    if a.image and a.unet is not None and a.clip_reader:
        ap.error("give one reader: --dense-reader, --unet or --clip-reader")
    if a.image and a.dense_reader not in ("auto", "none"):
        if a.unet is not None or a.clip_reader:
            ap.error("give one reader: --dense-reader, --unet or --clip-reader")
        dense = Path(a.dense_reader)
        from iha.weights import ensure          # the repository stores the default weights in parts
        if not (ensure(dense) if dense.resolve() == DENSE_FILE else dense.is_file()):
            ap.error(f"dense CLIP reader weights not found: {dense} (README: 'The CLIP reader's weights')")
    elif a.image and a.dense_reader == "auto" and a.unet is None and not a.clip_reader:
        from iha.weights import ensure          # joins the stored parts into the weights file on first use
        if ensure(DENSE_FILE):
            dense = DENSE_FILE
        else:
            print(f"Note: the dense CLIP reader's weights are not in {DENSE_FILE.parent.name}/ (README: 'The CLIP "
                  "reader's weights'), so the U-Net reads the drawing.", file=sys.stderr)
    a.unet = a.unet if a.unet is not None else str(UNET_FILE)
    if dense is not None:                       # the dense CLIP reader replaces the U-Net, with its own gate
        from iha.clip_dense import DenseReader
        reader = DenseReader(dense)
        gate_file = Path(a.gate) if a.gate else DENSE_GATE_FILE
        if a.gate != "none":                    # a missing threshold file is an error, never a silent "no gate"
            if not gate_file.is_file():
                ap.error(f"gate thresholds not found: {gate_file}; give --gate none to switch the gate off")
            from iha.gate import load_thresholds
            gate = load_thresholds(gate_file)
    elif a.image and a.clip_reader:             # the CLIP reader replaces the U-Net (and its gate)
        if not Path(a.clip_reader).is_file():
            ap.error(f"CLIP reader weights not found: {a.clip_reader} (README: 'Optional demonstration: the fine-tuned scalar CLIP reader')")
        from iha.clip_ft_hybrid import ClipReader
        reader = ClipReader(Path(a.clip_reader))
    elif a.image and a.unet != "none" and not Path(a.unet).exists():   # text only needs no U-Net
        ap.error(f"U-Net weights not found: {a.unet}; give --unet none for the classical reader")
    elif a.unet != "none" and a.image:
        from iha.segment import load_unet
        unet = load_unet(Path(a.unet))
        gate_file = Path(a.gate) if a.gate else GATE_FILE
        if a.gate != "none":                    # a missing threshold file is an error, never a silent "no gate"
            if not gate_file.is_file():
                ap.error(f"gate thresholds not found: {gate_file}; give --gate none to switch the gate off")
            from iha.gate import load_thresholds
            gate = load_thresholds(gate_file)
    r = assess(Path(a.image) if a.image else None, a.text, unet, a.solver, gate=gate, reader=reader)
    print(r["message"])
    if a.plot:
        print(f"Drawing: {draw_answer(r, Path(a.plot))}" if r.get("ok") else
              "No drawing: only a full answer (planform, wingspan and parts list) can be drawn.")
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
