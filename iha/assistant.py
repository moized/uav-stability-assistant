"""The stability assistant (hybrid path): one top-view drawing + one short text ->
centre of gravity, neutral point, static margin, stable?, inside the 5-25 % band?, the allowed centre-of-gravity
range for the band with its ideal point (10 % margin), the battery position for that margin (and whether it fits
in the fuselage), and conflicts between the text and the drawing.

Perception: the U-Net (if given) or the classical silhouette method. With the U-Net, a reading-quality gate
(iha.gate, a project decision) makes the assistant abstain when the drawing cannot be read reliably (noise, scattered
parts, asymmetric planform). Physics: VLM (default) or the analytic formula. The tail height is not visible from above; the VLM uses the median of the training geometries.

Run: python -m iha.assistant --image drawing.png --text "Wingspan 180 cm. Structure: ..." [--unet unet.pt]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from iha.baselines import _cg, perceived_positions, uav_from_perceived
from iha.classical import analytic_neutral_point, extract_geometry, scale_geometry
from iha.dataset import SM_BAND, TARGET_SM
from iha.physics import BATTERY_X_LIMITS, neutral_point
from iha.text import parse

Z_RATIO = 0.157   # median tail height / tail arm of the v1 training geometries (iha.baselines.tail_height_ratio)
GATE_FILE = Path(__file__).resolve().parent.parent / "results" / "gate_v1" / "thresholds.json"
WL_FILE = Path(__file__).resolve().parent.parent / "results" / "conflict_v2" / "wing_loading_band.json"


def _wing_loading_band() -> list | None:
    try:
        return json.loads(WL_FILE.read_text(encoding="utf-8"))["wing_loading_band_kg_m2"]
    except (OSError, ValueError, KeyError):
        return None


def assess(image: Path, text: str, unet=None, solver: str = "vlm", z_ratio: float = Z_RATIO,
           gate: dict | None = None) -> dict:
    """gate: thresholds from iha.gate (None: no reading-quality check)."""
    t0 = time.perf_counter()
    parsed = parse(text)
    if parsed["missing"]:
        return {"ok": False, "missing": parsed["missing"],
                "message": "Cannot assess the stability: the text does not give " + ", ".join(parsed["missing"]) + "."}
    if unet is not None:
        from iha.segment import geometry_from_classes, predict_classes
        cls = predict_classes(unet, Path(image))
        if gate is not None:
            from iha.gate import check, message, scores
            s = scores(Path(image), cls)
            failed = check(s, gate)
            if failed:
                return {"ok": False, "abstained": True, "gate_scores": s, "gate_failed": failed,
                        "message": message(failed), "seconds": time.perf_counter() - t0}
        g = geometry_from_classes(cls)
    else:
        g = extract_geometry(Image.open(image))
    if g is None:
        return {"ok": False, "message": "Could not read the wing and tail from the drawing."}
    G = scale_geometry(g, parsed["span"])
    wing, L = G["wing"], G["fus_len"]
    if solver == "vlm":
        x_np = neutral_point(uav_from_perceived(G, z_ratio))
    else:
        x_np = analytic_neutral_point(wing, G["htail"])
    st, comps = parsed["struct"], parsed["comps"]
    m_tot = sum(st.values()) + sum(c[0] for c in comps.values())
    x_cg = _cg(parsed, perceived_positions(G))
    mac = wing.mac()
    sm = (x_np - x_cg) / mac
    out = {"ok": True, "solver": solver, "perception": "unet" if unet is not None else "classical",
           "mass_kg": m_tot, "x_cg_m": x_cg, "x_np_m": x_np, "mac_m": mac, "static_margin": sm,
           "stable": sm > 0, "in_band": SM_BAND[0] <= sm <= SM_BAND[1], "fuselage_length_m": L,
           # where the centre of gravity may sit for a 5-25 % margin, and the ideal point for the 10 % target
           "cg_range": {"forward_limit_m": x_np - SM_BAND[1] * mac, "aft_limit_m": x_np - SM_BAND[0] * mac,
                        "ideal_m": x_np - TARGET_SM * mac, "now_m": x_cg}}
    if "battery" in comps:
        m_b, x_b = comps["battery"]
        x_new = (m_tot * (x_np - TARGET_SM * mac) - (m_tot * x_cg - m_b * x_b)) / m_b
        out["battery"] = {"x_now_m": x_b, "x_for_target_m": x_new, "move_m": x_new - x_b,
                          "fits_in_fuselage": BATTERY_X_LIMITS[0] * L <= x_new <= BATTERY_X_LIMITS[1] * L}
    out["conflicts"] = [f"{k} at {100 * x:.0f} cm from the nose is outside the fuselage read from the drawing "
                        f"({100 * L:.0f} cm)" for k, (_, x) in comps.items() if x > 1.02 * L or x < -0.02 * L]
    band = _wing_loading_band()
    if band is not None:
        wl = m_tot / wing.area()
        if not band[0] <= wl <= band[1]:
            out["conflicts"].append(f"the wing loading {wl:.1f} kg/m2 (total mass / wing area from the drawing and "
                                    f"the wingspan) is outside the training range {band[0]:.1f}-{band[1]:.1f}; "
                                    "check the wingspan")
    # a project decision: on real pod-and-boom aircraft the shape-based fuselage position was 10-46 % MAC off.
    out["notes"] = []
    if st.get("fuselage", 0.0) > 0 and "fuselage" not in parsed.get("struct_x", {}):
        out["notes"].append(f"the fuselage's centre of mass was taken at 45 % of its length ({100 * 0.45 * L:.0f} cm "
                            "from the nose); for a short pod with a tail boom, write its position, e.g. 'fuselage "
                            "950 g at 43 cm from the nose'")
    out["seconds"] = time.perf_counter() - t0
    out["message"] = summary(out)
    return out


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
              f"from the nose.")
    b = r.get("battery")
    if b is not None:
        d = 100 * b["move_m"]
        where = "forward" if d < 0 else "aft"
        fit = "inside the fuselage" if b["fits_in_fuselage"] else "NOT inside the fuselage: change another mass"
        s += (f" For a {100 * TARGET_SM:.0f} % margin, move the battery {abs(d):.0f} cm {where} "
              f"(to {100 * b['x_for_target_m']:.0f} cm from the nose; {fit}).")
    if r["conflicts"]:
        s += " Check the input: " + "; ".join(r["conflicts"]) + "."
    if r.get("notes"):
        s += " Note: " + "; ".join(r["notes"]) + "."
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--unet", default=None)
    ap.add_argument("--solver", default="vlm", choices=("vlm", "analytic"))
    ap.add_argument("--gate", default=str(GATE_FILE), help="gate thresholds (iha.gate); 'none' to switch it off")
    a = ap.parse_args()
    unet, gate = None, None
    if a.unet:
        from iha.segment import load_unet
        unet = load_unet(Path(a.unet))
        if a.gate != "none" and Path(a.gate).exists():
            from iha.gate import load_thresholds
            gate = load_thresholds(Path(a.gate))
    r = assess(Path(a.image), a.text, unet, a.solver, gate=gate)
    print(r["message"])
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
