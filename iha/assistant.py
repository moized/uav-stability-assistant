"""The stability assistant (hybrid path): one top-view drawing + one short text ->
centre of gravity, neutral point, static margin, stable?, inside the 5-25 % band?, the allowed centre-of-gravity
range for the band with its ideal point (10 % margin), the battery position for that margin (and whether it fits
in the fuselage), and conflicts between the text and the drawing.

The model (decision 58): a two-tower CLIP trained on drawings and parts lists together (iha.multimodal). Its image tower
reads the drawing, its text tower the list; it matches every mass with its place in the drawing and checks the written
wingspan against the one that the masses and the drawing's proportions imply. It is used when its weights are in weights/. The earlier readers of the drawing alone remain as
options, with the list read by rules: the U-Net (also the fallback without the weights), the dense CLIP reader, the
classical silhouette method. With a learned reader, a reading-quality gate (iha.gate, decision 25; calibrated for each
reader on clean validation drawings) makes the assistant abstain when the drawing cannot be read reliably (noise,
scattered parts, asymmetric planform). Physics: VLM (default) or the analytic formula.

Inputs (decision 40): drawing and text; drawing only (the balance range, as a
share of the mean chord and of the fuselage length); text only, when it gives the planform (iha.freetext). The text may
be the generated template or ordinary English or Turkish sentences.

Run: python -m iha.assistant --image drawing.png --text "Wingspan 180 cm. Structure: ..."   (the two-tower model)
     python -m iha.assistant --image drawing.png --text-file parts.txt             (the text from a file)
     python -m iha.assistant --image drawing.png --text "..." --unet results/seg_v3/unet.pt   (the U-Net)
     python -m iha.assistant --image drawing.png                                 (drawing only)
     python -m iha.assistant --text "Wingspan 183 cm. Wing: root chord 43 cm, ..."  (text only)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from iha.baselines import _cg, perceived_positions, uav_from_perceived
from iha.classical import analytic_neutral_point, extract_geometry, scale_geometry
from iha.dataset import SM_BAND, TARGET_SM
from iha.physics import BATTERY_X_LIMITS, neutral_point
from iha.freetext import PLANFORM_EXAMPLE, parse_free, planform_missing, planform_trapezoids, tail_type
from iha.text import parse

Z_RATIO = 0.157   # median tail height / tail arm of the v1 training geometries (iha.baselines.tail_height_ratio)
# the same medians by the type of the tail, used when the text names it (iha.eval_multimodal --what sources): T-tails sit five
# times higher than low tails, and a top view does not show the difference
Z_BY_TYPE = {"low": 0.073, "t_tail": 0.352}
GATE_FILE = Path(__file__).resolve().parent.parent / "results" / "gate_v1" / "thresholds.json"
UNET_FILE = Path(__file__).resolve().parent.parent / "results" / "seg_v3" / "unet.pt"   # pinned U-Net weights
# Decision 58: the two-tower model of the final test (seed 0; README, "The model's weights") and the gate calibrated on
# its class maps (iha.eval_multimodal --what gate)
MODEL_FILE = Path(__file__).resolve().parent.parent / "weights" / "multimodal_final_seed0.pt"
MODEL_GATE_FILE = Path(__file__).resolve().parent.parent / "results" / "multimodal_v1" / "gate_thresholds.json"
# Decision 56: the earlier dense CLIP reader (seed 0; not in the repository) and its gate (iha.eval_clip_path --what gate)
DENSE_FILE = Path(__file__).resolve().parent.parent / "weights" / "clip_dense_blocks8_final_seed0.pt"
DENSE_GATE_FILE = Path(__file__).resolve().parent.parent / "results" / "clip_path_v1" / "gate_thresholds.json"
# Margins no sensible design has; the generator's own limits (iha.physics.realistic_layout clips its targets to them). An
# answer outside them comes from a drawing or a list that is not what it seems: a hidden nose, a wrong unit
PLAUSIBLE_SM = (-0.60, 0.80)
WL_FILE = Path(__file__).resolve().parent.parent / "results" / "conflict_v2" / "wing_loading_band.json"


def _wing_loading_band() -> list | None:
    try:
        return json.loads(WL_FILE.read_text(encoding="utf-8"))["wing_loading_band_kg_m2"]
    except (OSError, ValueError, KeyError):
        return None


# The readers' square picture, and how much of its side a drawing fills: 0.71-0.91 in the training drawings. A drawing that
# fills less than SMALL is enlarged; a sheet made by sheet() is SHEET times as long as the drawing, or READER pixels when the
# drawing fits that size as it is (up to LARGE; its lines then stay sharp)
READER, SMALL, LARGE, SHEET = 256, 0.65, 0.93, 1.15
# Readings of the two-tower model that belong to no aircraft it knows; an upside-down drawing is read so. The tail begins less
# than TAIL_BEHIND wingspans behind the wing (training aircraft: at least 0.16), is smaller than TAIL_AREA of the wing (0.06), or
# the wingspan implied by masses and drawing is uncertain by more than a factor exp(SIZE_UNSURE) (at most exp(0.10) on every
# list of the test splits and of the real aircraft)
TAIL_BEHIND, TAIL_AREA, SIZE_UNSURE = 0.08, 0.03, 0.5


def drawn_box(im: Image.Image) -> tuple[int, int, int, int] | None:
    """(left, top, right, bottom) of what is drawn: everything clearly darker than the paper after a light smoothing. A label,
    a stain or strong noise only makes the box larger. None for an empty sheet."""
    k = max(1, round(max(im.size) / 512))                                    # a large scan is searched at a smaller size
    g = np.asarray(im.convert("L").reduce(k), dtype=np.float32)
    rows, cols = np.nonzero(np.median(g) - ndimage.gaussian_filter(g, 1) > 15)
    if len(rows) == 0:
        return None
    return (k * int(cols.min()), k * int(rows.min()), min(k * (int(cols.max()) + 1), im.size[0]), min(k * (int(rows.max()) + 1), im.size[1]))


def sheet(image: Path | Image.Image) -> Path | Image.Image:
    """The drawing as its readers know drawings: on a square sheet and large enough. They shrink every picture to a square
    of 256 pixels, which would squeeze a wide or a tall one and change the wing's proportions. So the drawing in a picture
    that is not square, or in which it is small, is laid in the middle of a square sheet of the paper's colour. A
    transparent background becomes white, and a phone's rotation mark is applied. A picture that needs none of this is
    handed on as it is, which holds for every drawing of the dataset and of the evaluations."""
    im = image if isinstance(image, Image.Image) else Image.open(image)
    turned, clear = im.getexif().get(0x0112, 1) not in (0, 1), "A" in im.getbands() or "transparency" in im.info
    flat = ImageOps.exif_transpose(im)
    if clear:
        flat = flat.convert("RGBA")
        flat = Image.alpha_composite(Image.new("RGBA", flat.size, "white"), flat)
    flat = flat.convert("RGB")
    (w, h), box = flat.size, drawn_box(flat)
    left, top, right, bottom = box or (0, 0, w, h)
    long = max(right - left, bottom - top)
    if w == h and (box is None or long >= SMALL * w):
        return flat if turned or clear else image
    side = READER if SMALL * READER <= long <= LARGE * READER else int(np.ceil(SHEET * long))
    paper = np.median(np.asarray(flat.reduce(max(1, round(max(w, h) / 512)))).reshape(-1, 3), axis=0)
    out = Image.new("RGB", (side, side), tuple(int(c) for c in paper))
    out.paste(flat, (round((side - left - right) / 2), round((side - top - bottom) / 2)))
    return out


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
        p["listed"] = _listed(text, p)
        return p
    return parse_free(text)


def _listed(text: str, p: dict) -> bool:
    """Whether the rules read every item of a list in the documented form ("Structure: name mass, ...; Equipment: name mass at
    position; ..."): nothing missing, and as many parts as items, so that none was dropped (another unit, a repeated name)."""
    end = lambda s: re.split(r"\.(?:\s|$)", s, maxsplit=1)[0]              # a decimal point has a digit behind it
    structure, equipment = text.split("Structure:", 1)[1].split("Equipment:", 1)
    items = lambda s, sep: sum(bool(x.strip()) for x in end(s).split(sep))
    return not p["missing"] and items(structure, ",") == len(p["struct"]) and items(equipment, ";") == len(p["comps"])


def _uav(G: dict, z_ratio: float):
    u = uav_from_perceived(G, z_ratio)
    if G.get("tail_height_given"):            # the text gave the tail height: keep it instead of the assumed one
        from dataclasses import replace
        u = replace(u, htail=replace(u.htail, z=G["htail"].z))
    return u


def _model_reads_list(reader, text: str, seen: dict | None, rules: dict | None) -> dict:
    """The parts list as the two-tower model reads it (decision 58), in the fields the assistant uses. The rule-based
    reading keeps three jobs: it names the parts; it is a second reader whose disagreement is reported; and in a list of the
    documented form, which it reads exactly, its numbers replace what the model did not read as written."""
    items = reader.read(text, seen)
    names = {} if rules is None else {(round(m, 4), round(x, 3)): k for k, (m, x) in rules["comps"].items()}
    comps = {}
    for k, (m, x) in items["comps"].items():
        name = names.get((round(m, 4), round(x, 3)), k) if k.startswith("other") else k
        comps[name if name not in comps else k] = (m, x)
    items["comps"] = comps
    from iha.text import NAMES, STRUCT_NAMES
    items["missing"] = ([] if items["span"] else ["the wingspan"])
    if items["cg_x"] is None:
        items["missing"] += [f"the mass of the {v}" for k, v in STRUCT_NAMES.items() if k not in items["struct"]]
        items["missing"] += [f"the position of the {NAMES.get(k, 'part')}" for k in items["unplaced"]]
        if not comps and not items["unplaced"]:
            items["missing"].append("the equipment (each part's mass and distance from the nose)")
    items["planform"] = None if rules is None else rules.get("planform")
    items["corrected"] = _corrected(items, rules)
    if items["corrected"]:                      # e.g. a part whose name the model does not know, in a list that the rules read exactly
        items.update({k: rules[k] for k in ("span", "struct", "struct_x", "comps")}, missing=[], unplaced=[])
    items["differs"] = [] if rules is None else _differences(items, rules)
    return items


def _corrected(items: dict, rules: dict | None) -> list[str]:
    """What the model did not read as it is written, in a list of the documented form, which the rules read exactly (_listed).
    Real teams' lists name parts the model has never met: "winglets", "tail boom" (iha.eval_real_aircraft)."""
    if rules is None or not rules.get("listed") or items["cg_x"] is not None:
        return []
    from iha.text import STRUCT_NAMES
    key = lambda c: (round(c[0], 4), round(c[1], 3))
    mine = [key(c) for c in items["comps"].values()]
    out = _differences({**items, "comps": {}}, {**rules, "comps": {}})
    out += [f"the position of the {STRUCT_NAMES[k]}" for k, x in rules["struct_x"].items() if abs(items["struct_x"].get(k, -1.0) - x) > 1e-3]
    for k, c in rules["comps"].items():
        if key(c) in mine:
            mine.remove(key(c))
        else:
            out.append(f"{k} ({1000 * c[0]:.0f} g at {100 * c[1]:.0f} cm)")
    return out + (["a number that belongs to no part"] if mine else [])


def _differences(a: dict, b: dict) -> list[str]:
    """Where the model's reading of a list and the rule-based one disagree, in words."""
    far = lambda x, y: x is None or y is None or abs(x - y) > 1e-6 + 2e-3 * abs(y)
    out = ["the wingspan"] if (a["span"] or b["span"]) and far(a["span"], b["span"]) else []
    out += [f"the mass of the {k}" for k in sorted(set(a["struct"]) | set(b["struct"])) if far(a["struct"].get(k), b["struct"].get(k))]
    key = lambda c: sorted((round(m, 4), round(x, 3)) for m, x in c.values())
    return out + (["the equipment's masses or positions"] if key(a["comps"]) != key(b["comps"]) else [])


def assess(image: Path | Image.Image | None, text: str | None, unet=None, solver: str = "vlm", z_ratio: float = Z_RATIO,
           gate: dict | None = None, reader=None) -> dict:
    """Image and text, image only, or text only (decision 40).

    The planform comes from the text when the text gives it, else from the drawing (U-Net with the reading-quality
    gate, the fine-tuned CLIP reader, or the classical method). With a planform but without the wingspan or the parts
    list, the answer is partial: where the centre of gravity should be (the balance range), and what is missing for
    the full check.
    gate: thresholds from iha.gate (None: no reading-quality check; the gate needs a class map: the U-Net's or the
    dense CLIP reader's).
    reader: an object whose read(path) gives the planform with the wingspan set to 1 (iha.clip_ft_hybrid.ClipReader);
    it reads the drawing instead of the U-Net, without a reading-quality gate. A reader with classes(path) instead
    (iha.clip_dense.DenseReader, decision 54) gives a class map, which goes through the U-Net's measurement and gate.
    A reader with check() is the two-tower model (iha.multimodal.MultimodalReader, decision 58): it reads the drawing
    and the parts list together and checks the written wingspan against the one that the masses and the drawing's
    proportions imply."""
    t0 = time.perf_counter()
    multi = reader is not None and hasattr(reader, "check")
    dense = reader is not None and hasattr(reader, "classes") and not multi
    parsed, seen = _read_text(text), None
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
        image = sheet(image)
        if multi:                               # the drawing first, then the list in its light
            seen = reader.look(image)
            if gate is not None:
                from iha.gate import check, message, scores
                gs = scores(image, seen["classes"])
                failed = check(gs, gate)
                if failed:
                    return {"ok": False, "abstained": True, "gate_scores": gs, "gate_failed": failed,
                            "message": message(failed) + " " + ASK_PLANFORM, "seconds": time.perf_counter() - t0}
            if text is not None and text.strip():
                parsed = _model_reads_list(reader, text, seen, parsed)
                span = parsed["span"]
            from iha.clip_hybrid import from_vector
            g = from_vector(seen["v"]) if seen["ok"] else None
            full = parsed is not None and not parsed["missing"]
            z_ratio = reader.height(seen, parsed if full else None) if seen["ok"] else z_ratio
        elif reader is not None and not dense:    # the fine-tuned CLIP reads the planform (decision 47); no gate
            g = reader.read(image)
            notes.append("the drawing was read by the fine-tuned CLIP, which has no reading-quality gate")
        elif dense or unet is not None:         # a class map: the dense CLIP reader's (decision 54) or the U-Net's
            from iha.segment import geometry_from_classes, predict_classes
            cls = reader.classes(image) if dense else predict_classes(unet, image)
            if dense:
                notes.append("the drawing was read by the dense CLIP reader")
            if gate is not None:
                from iha.gate import check, message, scores
                s = scores(image, cls)
                failed = check(s, gate)
                if failed:
                    return {"ok": False, "abstained": True, "gate_scores": s, "gate_failed": failed,
                            "message": message(failed) + " " + ASK_PLANFORM, "seconds": time.perf_counter() - t0}
            g = geometry_from_classes(cls)
        else:
            g = extract_geometry(image if isinstance(image, Image.Image) else Image.open(image))
        if g is None:
            return {"ok": False, "message": "Could not read the wing and tail from the drawing. " + ASK_PLANFORM}
        G, source = scale_geometry(g, span if span else 1.0), "drawing"
    if source == "drawing" and solver == "vlm":     # what the drawing hides, the text may tell: the tail's height (the
        # classical formula does not use it)
        kind = tail_type(text)
        if kind:
            z_ratio = Z_BY_TYPE[kind]
            notes.append(f"the tail's height follows the text ({'T-tail' if kind == 't_tail' else 'low tail'})")
        else:
            notes.append("the tail's height is not visible from above, so a typical one was assumed; write 'T-tail' or 'low tail' "
                         "in the list for a better answer")
    # who read the planform: "none" when the text gave it
    perception = "none" if source == "text" else ("clip_multimodal" if multi else "clip_dense" if dense else
                                                  "clip" if reader is not None else "unet" if unet is not None
                                                  else "classical")
    # the wingspan that the masses and the drawing's proportions imply together (the two-tower model)
    size = reader.check(seen, parsed) if multi and seen is not None and source == "drawing" and parsed is not None else None
    scaled = span is not None
    wing, L = G["wing"], G["fus_len"]
    if multi and source == "drawing" and ((G["htail"].x_le_root - wing.x_le_root) / (2 * wing.semi_span) < TAIL_BEHIND
                                          or G["htail"].area() / wing.area() < TAIL_AREA
                                          or size is not None and np.log(size["high_m"] / size["low_m"]) / 4 > SIZE_UNSURE):
        return {"ok": False, "abstained": True, "seconds": time.perf_counter() - t0,
                "message": "The shape read from the drawing is not that of an aircraft with its tail behind the wing, so no stability "
                           "answer is given. Is the nose up, and is the whole aircraft in the picture? " + ASK_PLANFORM}
    if solver == "vlm":
        x_np = neutral_point(_uav(G, z_ratio))
    else:
        x_np = analytic_neutral_point(wing, G["htail"])
    mac = wing.mac()
    np_frac = (x_np - wing.x_le_mac()) / mac
    if size is not None and [m for m in parsed["missing"] if m != "the wingspan"] == [] and parsed.get("cg_x") is None:
        def margin_at(b: float) -> float:
            """The static margin if the wingspan were b metres: drawn lengths grow with it, masses and written positions
            do not."""
            k = b / (span if span else 1.0)
            return (k * x_np - _cg(parsed, {q: k * x for q, x in perceived_positions(G).items()})) / (k * mac)
        size["margin_with_implied_span"] = margin_at(size["implied_span_m"])
        size["margin_range"] = sorted((margin_at(size["low_m"]), margin_at(size["high_m"])))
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
        msg = balance_summary(balance, missing, scaled, source, no_text=parsed is None)
        if size is not None and not scaled:
            msg += f" From the masses and the drawing's proportions together the wingspan is probably about {_size_words(size)}. Write the measured one."
        return {"ok": False, "partial": True, "geometry_source": source, "perception": perception, "missing": missing,
                "balance": balance, "message": msg, **({"size_check": size} if size else {}),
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
    if not PLAUSIBLE_SM[0] <= sm <= PLAUSIBLE_SM[1]:
        out["conflicts"].append(f"a static margin of {100 * sm:.0f} % is far outside any sensible design; check that the whole "
                                "aircraft, nose included, is visible in the drawing, and the positions in the list")
    if size is not None:
        out["size_check"], out["tail_height_ratio"] = size, z_ratio
        if not size["agrees"]:
            out["conflicts"].append(
                f"the wingspan in the text is {100 * span:.0f} cm, but the masses and the drawing's proportions together fit "
                f"about {_size_words(size)}. Check the wingspan, or whether the list belongs to this drawing")
    if parsed.get("corrected"):
        notes.append("the model did not read " + ", ".join(parsed["corrected"]) + " as written; the rule-based reader, which is exact for a list in "
                     "this form, was used instead")
    if parsed.get("differs"):
        out["conflicts"].append("a second, rule-based reader of the text reads " + ", ".join(parsed["differs"]) +
                                " differently: check how the list is written")
    band = _wing_loading_band() if size is None else None      # the older rule, for the readers without a check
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


def _size_words(size: dict) -> str:
    """The implied wingspan with its two-standard-deviation range, and the static margin it would give."""
    s = f"{100 * size['implied_span_m']:.0f} cm ({100 * size['low_m']:.0f}-{100 * size['high_m']:.0f} cm)"
    if "margin_with_implied_span" in size:
        lo, hi = (100 * m for m in size["margin_range"])
        s += f", which would give a margin of about {100 * size['margin_with_implied_span']:.0f} % ({lo:.0f} to {hi:.0f} %)"
    return s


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
    ap.add_argument("--text-file", nargs="+", default=None, metavar="TXT",
                    help="read the text from these UTF-8 files instead (safe for Turkish letters in every terminal), e.g. the "
                         "parts list and the typed planform")
    ap.add_argument("--model", default="auto", metavar="WEIGHTS",
                    help="the two-tower model's weights (default: weights/multimodal_final_seed0.pt, used whenever that "
                         "file or its parts exist; README, 'The model's weights')")
    ap.add_argument("--unet", default=None,
                    help="read the drawing with these U-Net weights and the list with rules (results/seg_v3/unet.pt is "
                         "the pinned U-Net, also the fallback without the model's weights); 'none' for the classical "
                         "silhouette reader, which has no reading-quality gate")
    ap.add_argument("--solver", default="vlm", choices=("vlm", "analytic"),
                    help="neutral point from the vortex-lattice solver (default) or the analytic formula")
    ap.add_argument("--gate", default=None,
                    help="gate thresholds (iha.gate; default: the ones calibrated for the reader in use); 'none' to "
                         "switch it off")
    ap.add_argument("--clip-reader", default=None, metavar="WEIGHTS",
                    help="read the drawing with the fine-tuned CLIP instead of the U-Net (the weights written by "
                         "iha.clip_ft_hybrid --select-only --model-out; this reader has no reading-quality gate)")
    ap.add_argument("--dense-reader", nargs="?", const=str(DENSE_FILE), default=None, metavar="WEIGHTS",
                    help="read the drawing with the earlier dense CLIP reader (default weights: "
                         "weights/clip_dense_blocks8_final_seed0.pt; not in the repository) and the list with rules")
    ap.add_argument("--plot", default=None, metavar="PNG",
                    help="also draw the planform with the CG, the neutral point and the allowed CG range")
    ap.add_argument("--brief", action="store_true", help="print only the answer in words, without the full result as JSON")
    a = ap.parse_args()
    if a.text_file:
        if a.text:
            ap.error("give --text or --text-file, not both")
        for f in a.text_file:
            if not Path(f).is_file():
                ap.error(f"text file not found: {f}")
        a.text = "\n".join(Path(f).read_text(encoding="utf-8-sig").strip() for f in a.text_file)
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
    unet, gate, reader, gate_file = None, None, None, None
    chosen = [n for n, v in (("--unet", a.unet), ("--clip-reader", a.clip_reader), ("--dense-reader", a.dense_reader),
                             ("--model", None if a.model == "auto" else a.model)) if v]
    if len(chosen) > 1:
        ap.error("give one reader: " + " or ".join(chosen))
    from iha.weights import ensure              # joins the stored parts into the weights file on first use
    if a.image and a.dense_reader:
        dense = Path(a.dense_reader)
        if not (ensure(dense) if dense.resolve() == DENSE_FILE else dense.is_file()):
            ap.error(f"dense CLIP reader weights not found: {dense} (python -m iha.clip_dense --final trains them)")
        from iha.clip_dense import DenseReader
        reader, gate_file = DenseReader(dense), DENSE_GATE_FILE
    elif a.image and a.clip_reader:             # the scalar CLIP reader, without a gate
        if not Path(a.clip_reader).is_file():
            ap.error(f"CLIP reader weights not found: {a.clip_reader} (python -m iha.clip_ft_hybrid --select-only --model-out trains them)")
        from iha.clip_ft_hybrid import ClipReader
        reader = ClipReader(Path(a.clip_reader))
    elif a.image and a.unet is None:            # the two-tower model
        model = MODEL_FILE if a.model == "auto" else Path(a.model)
        if ensure(model) if model.resolve() == MODEL_FILE else model.is_file():
            from iha.multimodal import MultimodalReader
            reader, gate_file = MultimodalReader(model), MODEL_GATE_FILE
        elif a.model != "auto":
            ap.error(f"model weights not found: {model} (README: 'The model's weights')")
        else:
            print(f"Note: the model's weights are not in {MODEL_FILE.parent.name}/ (README: 'The model's weights'), so the "
                  "U-Net reads the drawing and rules read the list.", file=sys.stderr)
    if a.image and reader is None and a.unet != "none":          # text only needs no reader
        weights = Path(a.unet) if a.unet is not None else UNET_FILE
        if not weights.exists():
            ap.error(f"U-Net weights not found: {weights}; give --unet none for the classical reader")
        from iha.segment import load_unet
        unet, gate_file = load_unet(weights), GATE_FILE
    if gate_file is not None and a.gate != "none":   # a missing threshold file is an error, never a silent "no gate"
        gate_file = Path(a.gate) if a.gate else gate_file
        if not gate_file.is_file():
            ap.error(f"gate thresholds not found: {gate_file}; give --gate none to switch the gate off")
        from iha.gate import load_thresholds
        gate = load_thresholds(gate_file)
    r = assess(Path(a.image) if a.image else None, a.text, unet, a.solver, gate=gate, reader=reader)
    print(r["message"])
    if a.plot:
        print(f"Drawing: {draw_answer(r, Path(a.plot))}" if r.get("ok") else
              "No drawing: only a full answer (planform, wingspan and parts list) can be drawn.")
    if not a.brief:
        print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
