"""Physics labels for the stability assistant: neutral point (AeroSandbox VLM), centre of gravity, static margin.

The VLM was verified against analytic results (aero/verify.py; results/aero_verification.json). It models the
lifting surfaces only; the fuselage's (destabilising) contribution is not included - a stated limitation.
"""
from __future__ import annotations

import aerosandbox as asb
import numpy as np

from iha.geometry import UAV, Trapezoid, structural_cg_positions

V_REF, ALPHA_REF = 15.0, 2.0          # operating point for the stability derivatives
VLM_RES = dict(spanwise_resolution=12, chordwise_resolution=6)
_AF_WING, _AF_TAIL = None, None


def _airfoils():
    global _AF_WING, _AF_TAIL
    if _AF_WING is None:
        _AF_WING, _AF_TAIL = asb.Airfoil("naca2412"), asb.Airfoil("naca0010")
    return _AF_WING, _AF_TAIL


def _surface(t: Trapezoid, name: str, airfoil, symmetric: bool = True, vertical: bool = False) -> asb.Wing:
    if vertical:
        tip = [t.x_le_tip, 0.0, t.z + t.semi_span]
    else:
        tip = [t.x_le_tip, t.semi_span, t.z]
    return asb.Wing(name=name, symmetric=symmetric, xsecs=[
        asb.WingXSec(xyz_le=[t.x_le_root, 0.0, t.z], chord=t.chord_root, airfoil=airfoil),
        asb.WingXSec(xyz_le=tip, chord=t.chord_tip, airfoil=airfoil)])


def build_airplane(uav: UAV, x_ref: float = 0.0, with_fin: bool = False) -> asb.Airplane:
    """Lifting surfaces for the VLM. The fin does not change the longitudinal neutral point, so it is left
    out by default (faster); `with_fin=True` keeps it (used in a test)."""
    af_w, af_t = _airfoils()
    wings = [_surface(uav.wing, "wing", af_w), _surface(uav.htail, "htail", af_t)]
    if with_fin:
        wings.append(_surface(uav.vtail, "vtail", af_t, symmetric=False, vertical=True))
    return asb.Airplane(name=uav.family, xyz_ref=[x_ref, 0, 0], wings=wings)


def neutral_point(uav: UAV, with_fin: bool = False, res: dict | None = None) -> float:
    """res: panel resolution (default VLM_RES, the labels' 12 x 6; a finer one only for convergence checks)."""
    ap = build_airplane(uav, with_fin=with_fin)
    # only the angle-of-attack derivatives give x_np; without the other four the result is identical (difference 0.0)
    # and three times faster
    r = asb.VortexLatticeMethod(airplane=ap, op_point=asb.OperatingPoint(velocity=V_REF, alpha=ALPHA_REF),
                                **(res or VLM_RES)).run_with_stability_derivatives(alpha=True, beta=False, p=False,
                                                                                   q=False, r=False)
    return float(np.ravel(r["x_np"])[0])


def structural_masses(uav: UAV, rng: np.random.Generator) -> dict:
    """Masses [kg] of the structural parts, scaled by area or length (small foam/composite UAV)."""
    return {"wing": uav.wing.area() * float(rng.uniform(0.8, 1.6)),
            "htail": uav.htail.area() * float(rng.uniform(0.5, 1.0)),
            "vtail": uav.vtail.area(symmetric=False) * float(rng.uniform(0.5, 1.0)),
            "fuselage": uav.fus_len * float(rng.uniform(0.3, 0.8))}


def payload(uav: UAV, rng: np.random.Generator, battery_x_range=(0.08, 0.55)) -> dict:
    """Payload components (mass [kg], x [m] from the nose). Tractor motor at the nose."""
    L = uav.fus_len
    comps = {
        "motor": (float(rng.uniform(0.06, 0.25)), float(rng.uniform(0.0, 0.04)) * L),
        "battery": (float(rng.uniform(0.15, 0.90)), float(rng.uniform(*battery_x_range)) * L),
        "avionics": (float(rng.uniform(0.04, 0.15)), float(rng.uniform(0.20, 0.60)) * L),
    }
    if rng.random() < 0.7:
        comps["camera"] = (float(rng.uniform(0.05, 0.60)), float(rng.uniform(0.05, 0.50)) * L)
    return comps


BATTERY_X_LIMITS = (0.04, 0.75)   # battery must sit inside the fuselage, as a fraction of its length


def realistic_layout(uav: UAV, x_np: float, rng: np.random.Generator, tries: int = 20):
    """Payload layout whose static margin follows a realistic mixture: most student designs near a
    comfortable margin, some with mistakes. Target margin ~ 0.7 N(0.15, 0.15) + 0.3 N(-0.10, 0.20), clipped
    to [-0.6, 0.8]; the battery is placed to hit it and must fit inside the fuselage (else redraw)."""
    struct_m = structural_masses(uav, rng)
    comps = payload(uav, rng)
    L = uav.fus_len
    for _ in range(tries):
        target = float(np.clip(rng.normal(0.15, 0.15) if rng.random() < 0.7 else rng.normal(-0.10, 0.20), -0.6, 0.8))
        x_b = battery_position_for_margin(uav, struct_m, comps, x_np, target)
        if BATTERY_X_LIMITS[0] * L <= x_b <= BATTERY_X_LIMITS[1] * L:
            comps["battery"] = (comps["battery"][0], x_b)
            return struct_m, comps, target
        comps = payload(uav, rng)  # redraw the other parts and try again
    comps["battery"] = (comps["battery"][0], float(np.clip(x_b, *(f * L for f in BATTERY_X_LIMITS))))
    return struct_m, comps, None


def centre_of_gravity(uav: UAV, struct_m: dict, comps: dict) -> tuple[float, float]:
    """Total mass [kg] and x of the centre of gravity [m]."""
    pos = structural_cg_positions(uav)
    m = sum(struct_m.values()) + sum(c[0] for c in comps.values())
    mx = sum(struct_m[k] * pos[k] for k in struct_m) + sum(c[0] * c[1] for c in comps.values())
    return m, mx / m


def static_margin(x_np: float, x_cg: float, mac: float) -> float:
    return (x_np - x_cg) / mac


def battery_position_for_margin(uav: UAV, struct_m: dict, comps: dict, x_np: float, target_sm: float) -> float:
    """Battery x [m] that gives the target static margin, with all other masses fixed."""
    m_b = comps["battery"][0]
    m_tot, x_cg = centre_of_gravity(uav, struct_m, comps)
    x_target = x_np - target_sm * uav.wing.mac()
    others = m_tot * x_cg - m_b * comps["battery"][1]
    return (m_tot * x_target - others) / m_b
