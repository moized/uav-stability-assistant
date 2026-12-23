"""Your drawing and your parts list in, the corrected aircraft out.

The assistant says where the battery has to go for a 10 % static margin. Sometimes that place is ahead of the nose: then the drawing itself
is wrong. This module changes the drawing as little as possible: the battery goes to the end of the fuselage that helps, and the wing slides
until the margin is met. Image tower and text tower read the two inputs; physics finds the change; the corrected aircraft is drawn.

  python -m iha.draw.correct --image drawing.png --text-file parts.txt --out DIR
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from iha.draw.design import BAND, TARGET, balance, box, margin
from iha.geometry import UAV, Trapezoid
from iha.physics import BATTERY_X_LIMITS, neutral_point

ENDS = (0.06, 0.70)                              # where the battery goes when the exact place lies outside the fuselage, share of its length


def shifted(u: UAV, dx: float) -> UAV:
    """The same aircraft with its wing dx metres further aft."""
    return replace(u, wing=replace(u.wing, x_le_root=u.wing.x_le_root + dx, x_le_tip=u.wing.x_le_tip + dx))


def places_of(u: UAV, given: dict, dx: float = 0.0) -> dict:
    """Centres of mass of the structural parts: written ones first (the wing's moves with the wing), else by shape."""
    x = {"wing": u.wing.x_frac_mac(0.42), "htail": u.htail.x_frac_mac(0.42), "vtail": u.htail.x_frac_mac(0.42), "fuselage": 0.45 * u.fus_len}
    return {k: given[k] + (dx if k == "wing" else 0.0) if k in given else x[k] for k in x}


def smallest_change(u: UAV, st: dict, given: dict, comps: dict, target: float = TARGET) -> dict:
    """Battery place and wing slide that give the target margin; the wing moves only when the battery alone cannot do it."""
    L = u.fus_len

    def at(dx: float, xb: float | None):
        w = shifted(u, dx)
        x_np, sx, c = neutral_point(w), places_of(w, given, dx), dict(comps)
        c["battery"] = (c["battery"][0], balance(w, x_np, st, sx, c, target) if xb is None else xb)
        x_cg, sm = margin(w, x_np, st, sx, c)
        return dict(uav=w, x_np=x_np, x_cg=x_cg, margin=sm, struct=st, struct_x=sx, comps=c, wing_by=dx, battery_by=c["battery"][1] - comps["battery"][1])
    d = at(0.0, None)
    xb = d["comps"]["battery"][1] / L
    if BATTERY_X_LIMITS[0] <= xb <= BATTERY_X_LIMITS[1]:
        return {**d, "reached": True}
    behind = max([ENDS[0] * L] + [max(x, 0.03 * L) + 0.05 + box(comps["battery"][0], u) / 2 for k, (_, x) in comps.items() if k.startswith("motor") and x < 0.1 * L])
    end = behind if xb < BATTERY_X_LIMITS[0] else ENDS[1] * L                    # the battery cannot sit in the motor
    lo, hi = 0.08 * L - u.wing.x_le_root, u.htail.x_le_root - 0.02 * L - max(u.wing.x_le_root + u.wing.chord_root, u.wing.x_le_tip + u.wing.chord_tip)
    a, da = 0.0, at(0.0, end)
    b = float(np.clip(0.08 * L * np.sign(target - da["margin"]), lo, hi))
    db = at(b, end)
    for _ in range(10):                                                        # secant steps: the margin is nearly straight in the slide
        if abs(db["margin"] - target) < 0.0005 or abs(b - a) < 1e-5:
            break
        slope = (db["margin"] - da["margin"]) / (b - a)
        a, da, b = b, db, float(np.clip(b - (db["margin"] - target) / slope, lo, hi)) if slope else b
        db = at(b, end)
    return {**db, "reached": abs(db["margin"] - target) < 0.005}


def seen_uav(seen: dict, G: dict, z_ratio: float, t_tail: bool) -> UAV:
    """The aircraft the model read from the drawing. Its planform is measured; the fin's height cannot be seen from above and is a usual one."""
    w, h, L = G["wing"], G["htail"], G["fus_len"]
    b = 2 * w.semi_span
    s = b / float(seen["span_px"])
    rows = (seen["classes"] == 1).sum(1)
    width = float(np.median(rows[rows > 0])) * s if (rows > 0).any() else 0.08 * L
    arm = max(h.x_frac_mac(0.25) - w.x_frac_mac(0.25), 0.05 * b)
    c = float(np.clip(seen["fin"] * b if np.isfinite(seen["fin"]) and seen["fin"] > 0.02 else 1.2 * h.chord_root, 0.04 * b, 0.3 * L))
    height = 2 * 0.0375 * w.area() * b / arm / (c * 1.7)
    fin = Trapezoid(max(L, h.x_le_root + h.chord_root) - c, c, max(L, h.x_le_root + h.chord_root) - 0.7 * c, 0.7 * c, float(np.clip(height, 0.5 * c, 2.2 * c)))
    return UAV("t_tail" if t_tail else "classic", b, L, float(np.clip(width, 0.03 * L, 0.2 * L)), w, replace(h, z=z_ratio * arm), fin, {})


def correct(image, text: str, reader, gate: dict | None, target: float = TARGET) -> dict:
    """image: a path or a PIL picture (top view, nose up); text: the parts list. The answer's fields are those of design.settle, with the
    aircraft before the change under "before"."""
    from iha.assistant import PLAUSIBLE_SM, _model_reads_list, _read_text, assess, sheet
    from iha.freetext import tail_type
    from iha.classical import scale_geometry
    from iha.planform import from_vector
    r = assess(image, text, reader=reader, gate=gate)
    if not r.get("ok") or "battery" not in r or r["geometry_source"] != "drawing" or not PLAUSIBLE_SM[0] <= r["static_margin"] <= PLAUSIBLE_SM[1]:
        return {"ok": False, "message": r["message"], "answer": r}
    seen = reader.look(sheet(image))
    items = _model_reads_list(reader, text, seen, _read_text(text))
    kind = tail_type(text)
    u = seen_uav(seen, scale_geometry(from_vector(seen["v"]), items["span"]), r["tail_height_ratio"], kind == "t_tail")
    d = smallest_change(u, items["struct"], items["struct_x"], items["comps"], target)
    now = {"uav": u, "comps": items["comps"], "x_cg": r["x_cg_m"], "x_np": r["x_np_m"], "margin": r["static_margin"]}
    return {"ok": True, **d, "before": now, "answer": r, "request": text, "tail_known": kind is not None}


def advice(d: dict, now: bool = True) -> str:
    """The change in words. now: begin with the margin before the change."""
    c, u = 100.0, d["uav"]
    way = lambda x: f"{abs(c * x):.0f} cm {'aft' if x > 0 else 'forward'}"
    s = f"Static margin now {c * d['before']['margin']:.0f} %. " if now else ""
    if abs(d["wing_by"]) > 0.002:
        s += f"Move the wing {way(d['wing_by'])} (leading edge at the root {c * u.wing.x_le_root:.0f} cm from the nose) and the battery"
    else:
        s += "Move the battery"
    s += f" {way(d['battery_by'])} (to {c * d['comps']['battery'][1]:.0f} cm from the nose). Then the margin is {c * d['margin']:.0f} %."
    return s if d["reached"] else s + " The target cannot be reached by moving these two."


def save(d: dict, out: Path) -> Path:
    from iha.draw.sheet import sheet
    out.mkdir(parents=True, exist_ok=True)
    mac = d["uav"].wing.mac()
    return sheet(dict(uav=d["uav"], request=d["request"], places=d["comps"], struct=d["struct"], x_cg=d["x_cg"], x_np=d["x_np"], margin=d["margin"], before=d["before"], tail_known=d["tail_known"],
                      cg_range=(d["x_np"] - BAND[1] * mac, d["x_np"] - BAND[0] * mac), notes=[*d.get("notes", []), advice(d)],
                      title="Your aircraft, changed and balanced" if d.get("changed") else None), out / "corrected.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--text-file", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")                                 # a terminal without Turkish letters prints ? instead of failing
    from iha.assistant import MODEL_FILE, MODEL_GATE_FILE
    from iha.gate import load_thresholds
    from iha.multimodal import MultimodalReader
    d = correct(a.image, a.text or a.text_file.read_text(encoding="utf-8-sig"), MultimodalReader(MODEL_FILE), load_thresholds(MODEL_GATE_FILE))
    print(advice(d) if d["ok"] else d["message"])
    if d["ok"]:
        print(save(d, a.out))
