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
_STRUCT = re.compile(r"(wing|horizontal tail|fin|fuselage) (\d+(?:\.\d+)?) g")
_EQUIP = re.compile(r"(motor|battery|flight controller and receiver|camera) (\d+(?:\.\d+)?) g at (\d+(?:\.\d+)?) cm")


_MENTION = re.compile(r"(motor|battery|flight controller and receiver|camera) (\d+(?:\.\d+)?) g")


def parse(text: str) -> dict:
    """Exact parser for the generated template (the text side does not need learning for this template).

    "missing" lists what the text leaves out that the physics needs: the wingspan (the scale), a structural mass,
    or the position of a payload part whose mass is given. A part without a position is not silently dropped."""
    m = _SPAN.search(text)
    span = float(m.group(1)) / 100 if m else None
    struct_section = text.split("Equipment:")[0]
    inv_s = {v: k for k, v in STRUCT_NAMES.items()}
    struct = {inv_s[n]: float(g) / 1000 for n, g in _STRUCT.findall(struct_section)}
    inv_c = {v: k for k, v in NAMES.items()}
    comps = {inv_c[n]: (float(g) / 1000, float(cm) / 100) for n, g, cm in _EQUIP.findall(text)}
    mentioned = {inv_c[n] for n, _ in _MENTION.findall(text)}
    missing = ([] if span else ["the wingspan"]) + \
        [f"the mass of the {STRUCT_NAMES[k]}" for k in STRUCT_NAMES if k not in struct] + \
        [f"the position of the {NAMES[k]}" for k in sorted(mentioned - set(comps))]
    return {"span": span, "struct": struct, "comps": comps, "missing": missing}
