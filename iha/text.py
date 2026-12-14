"""Text side of the stability assistant: what a student team writes about its aircraft, and a parser for it.

Content: one real length for scale (the wing span), the masses of the structural parts WITHOUT
their positions (those come from the image), and the payload parts with mass and distance from the nose.
"""
from __future__ import annotations

import re

NAMES = {"motor": "motor", "battery": "battery", "avionics": "flight controller and receiver", "camera": "camera"}
STRUCT_NAMES = {"wing": "wing", "htail": "horizontal tail", "vtail": "fin", "fuselage": "fuselage"}


def describe(span_m: float, struct_m: dict, comps: dict) -> str:
    parts = [f"Wingspan {span_m * 100:.0f} cm."]
    parts.append("Structure: " + ", ".join(f"{STRUCT_NAMES[k]} {struct_m[k] * 1000:.0f} g" for k in STRUCT_NAMES) + ".")
    parts.append("Equipment: " + "; ".join(
        f"{NAMES[k]} {m * 1000:.0f} g at {x * 100:.0f} cm from the nose" for k, (m, x) in comps.items()) + ".")
    return " ".join(parts)


_SPAN = re.compile(r"Wingspan (\d+(?:\.\d+)?) cm")
_STRUCT = re.compile(r"(wing|horizontal tail|fin|fuselage) (\d+(?:\.\d+)?) g(?: at (\d+(?:\.\d+)?) cm from the nose)?")
_EQUIP = re.compile(r"(motor|battery|flight controller and receiver|camera) (\d+(?:\.\d+)?) g at (\d+(?:\.\d+)?) cm")


_ITEM = re.compile(r"([A-Za-z][A-Za-z0-9 \-]*?) (\d+(?:\.\d+)?) g at (\d+(?:\.\d+)?) cm from the nose")
_MENTION = re.compile(r"(motor|battery|flight controller and receiver|camera) (\d+(?:\.\d+)?) g")


def parse(text: str) -> dict:
    """Exact parser for the generated template (the text side does not need learning for this template).
    Equipment lines with other part names ("main landing gear 254 g at 67 cm from the nose") are kept too, so a
    real parts list can be used; the end-to-end model's 21 fixed features ignore them, the physics does not.

    A structural part may carry its own centre of mass ("fuselage 1052 g at 56 cm from the nose", a project decision);
    "struct_x" holds those positions, and the physics uses them instead of the shape-based estimate.

    "missing" lists what the text leaves out that the physics needs: the wingspan (the scale), a structural mass,
    or the position of a payload part whose mass is given. A part without a position is not silently dropped."""
    m = _SPAN.search(text)
    span = float(m.group(1)) / 100 if m else None
    struct_section = text.split("Equipment:")[0]
    inv_s = {v: k for k, v in STRUCT_NAMES.items()}
    found = _STRUCT.findall(struct_section)
    struct = {inv_s[n]: float(g) / 1000 for n, g, _ in found}
    struct_x = {inv_s[n]: float(x) / 100 for n, _, x in found if x}
    inv_c = {v: k for k, v in NAMES.items()}
    comps = {}
    equipment = text.split("Equipment:", 1)[1] if "Equipment:" in text else ""
    for item in equipment.split(";"):
        m = _ITEM.search(item)
        if m:      # any named part with mass and position; the template's names map to their keys
            name = m.group(1).strip().lower()
            comps[inv_c.get(name, name)] = (float(m.group(2)) / 1000, float(m.group(3)) / 100)
    mentioned = {inv_c[n] for n, _ in _MENTION.findall(text)}
    missing = ([] if span else ["the wingspan"]) + \
        [f"the mass of the {STRUCT_NAMES[k]}" for k in STRUCT_NAMES if k not in struct] + \
        [f"the position of the {NAMES[k]}" for k in sorted(mentioned - set(comps))]
    return {"span": span, "struct": struct, "struct_x": struct_x, "comps": comps, "missing": missing}
