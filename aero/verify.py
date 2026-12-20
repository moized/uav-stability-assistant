"""Verification of AeroSandbox longitudinal-stability outputs (neutral point, lift slope, pitching moment).

Checks, in the spirit of the project's solver rule (analytic solution, convergence, a conservation-type identity,
comparison with a second method):
1. Analytic: for an unswept wing alone, the neutral point is close to the quarter chord of the mean aerodynamic
   chord (thin-wing theory); the VLM lift slope is close to Helmbold's formula a = 2*pi*AR / (2 + sqrt(AR^2 + 4)).
2. Convergence: VLM neutral point and lift slope under panel refinement.
3. Identity: moment transfer, Cm(x2) = Cm(x1) + CL * (x2 - x1) / c_ref at the same operating point
   (the code must move the moment reference consistently).
4. Second method: neutral point of a wing-tail aircraft from AeroBuildup vs VLM, and both against the classical
   analytic estimate x_np = (a_w x_w + a_t (S_t/S)(1 - de/da) x_t) / (a_w + a_t (S_t/S)(1 - de/da)),
   with a = 2 pi AR / (AR + 2) and downwash gradient de/da = 2 a_w / (pi AR_w).
   Finding (10 Dec 2026): VLM matches the analytic estimate with downwash; AeroBuildup places the neutral point
   aft of even the no-downwash estimate, so VLM is used for stability labels.

Usage: python -m aero.verify   (writes results/aero_verification.json)
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import aerosandbox as asb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OP = dict(velocity=15.0, alpha=2.0)


def _s(x) -> float:
    return float(np.ravel(x)[0])


def rect_wing(AR: float, chord: float = 0.25, airfoil: str = "naca0012") -> asb.Wing:
    b = AR * chord
    af = asb.Airfoil(airfoil)
    return asb.Wing(name="wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=chord, airfoil=af),
        asb.WingXSec(xyz_le=[0, b / 2, 0], chord=chord, airfoil=af)])


def vlm(airplane: asb.Airplane, ns: int = 16, nc: int = 8, **op) -> dict:
    o = {**OP, **op}
    return asb.VortexLatticeMethod(airplane=airplane, op_point=asb.OperatingPoint(**o),
                                   spanwise_resolution=ns, chordwise_resolution=nc).run_with_stability_derivatives()


def wing_alone(AR: float) -> dict:
    w = rect_wing(AR)
    ap = asb.Airplane(wings=[w], xyz_ref=[0, 0, 0])
    mac = w.mean_aerodynamic_chord()
    quarter = float(w.aerodynamic_center()[0])  # x of the quarter-MAC point
    v = vlm(ap)
    ab = asb.AeroBuildup(airplane=ap, op_point=asb.OperatingPoint(**OP)).run_with_stability_derivatives()
    helmbold = 2 * np.pi * AR / (2 + np.sqrt(AR * AR + 4))
    return {
        "AR": AR,
        "np_minus_quarter_mac_vlm_pct_mac": 100 * (_s(v["x_np"]) - quarter) / mac,
        "np_minus_quarter_mac_aerobuildup_pct_mac": 100 * (_s(ab["x_np"]) - quarter) / mac,
        "cla_vlm": _s(v["CLa"]), "cla_helmbold": float(helmbold),
        "cla_vlm_rel_err_vs_helmbold": float(abs(_s(v["CLa"]) - helmbold) / helmbold),
    }


def convergence(AR: float = 8.0) -> dict:
    w = rect_wing(AR)
    ap = asb.Airplane(wings=[w], xyz_ref=[0, 0, 0])
    mac = w.mean_aerodynamic_chord()
    grids = [(8, 4), (16, 8), (32, 12)]
    xs, cl = [], []
    for ns, nc in grids:
        v = vlm(ap, ns, nc)
        xs.append(_s(v["x_np"]))
        cl.append(_s(v["CLa"]))
    return {"grids": grids, "x_np_m": xs, "cla": cl,
            "x_np_change_last_pct_mac": 100 * abs(xs[-1] - xs[-2]) / mac,
            "cla_change_last_rel": abs(cl[-1] - cl[-2]) / cl[-1]}


def wing_tail(x_ref: float = 0.0) -> asb.Airplane:
    af, aft = asb.Airfoil("naca2412"), asb.Airfoil("naca0010")
    wing = asb.Wing(name="wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.25, airfoil=af),
        asb.WingXSec(xyz_le=[0, 1.0, 0], chord=0.175, airfoil=af)])
    htail = asb.Wing(name="htail", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0.9, 0, 0], chord=0.15, airfoil=aft),
        asb.WingXSec(xyz_le=[0.93, 0.35, 0], chord=0.10, airfoil=aft)])
    return asb.Airplane(wings=[wing, htail], xyz_ref=[x_ref, 0, 0])


def moment_transfer() -> dict:
    """Cm about x2 from a run about x1, compared with a direct run about x2 (same operating point)."""
    x1, x2 = 0.0, 0.15
    r1 = vlm(wing_tail(x1))
    r2 = vlm(wing_tail(x2))
    c_ref = wing_tail().c_ref
    predicted = _s(r1["Cm"]) + _s(r1["CL"]) * (x2 - x1) / c_ref
    return {"cm_x2_direct": _s(r2["Cm"]), "cm_x2_transferred": float(predicted),
            "abs_err": float(abs(_s(r2["Cm"]) - predicted))}


def second_method() -> dict:
    ap = wing_tail()
    mac = ap.c_ref
    v = vlm(ap)
    ab = asb.AeroBuildup(airplane=ap, op_point=asb.OperatingPoint(**OP)).run_with_stability_derivatives()
    return {"x_np_vlm": _s(v["x_np"]), "x_np_aerobuildup": _s(ab["x_np"]), "mac": float(mac),
            "diff_pct_mac": 100 * abs(_s(v["x_np"]) - _s(ab["x_np"])) / mac}


def wing_tail_scaled(tail_scale: float, z_t: float = 0.08) -> asb.Airplane:
    af, aft = asb.Airfoil("naca2412"), asb.Airfoil("naca0010")
    wing = asb.Wing(name="wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.25, airfoil=af),
        asb.WingXSec(xyz_le=[0, 1.0, 0], chord=0.175, airfoil=af)])
    k = tail_scale
    htail = asb.Wing(name="htail", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0.9, 0, z_t], chord=0.15 * k, airfoil=aft),
        asb.WingXSec(xyz_le=[0.93, 0.35 * k, z_t], chord=0.10 * k, airfoil=aft)])
    return asb.Airplane(wings=[wing, htail], xyz_ref=[0, 0, 0])


def analytic_np(ap: asb.Airplane, downwash: bool = True) -> float:
    w, t = ap.wings[0], ap.wings[1]
    aw = 2 * np.pi * w.aspect_ratio() / (w.aspect_ratio() + 2)
    at = 2 * np.pi * t.aspect_ratio() / (t.aspect_ratio() + 2)
    de = 2 * aw / (np.pi * w.aspect_ratio()) if downwash else 0.0
    tail = at * t.area() / w.area() * (1 - de)
    return float((aw * w.aerodynamic_center()[0] + tail * t.aerodynamic_center()[0]) / (aw + tail))


def tail_sweep() -> list:
    out = []
    for k in (0.6, 0.8, 1.0):
        ap = wing_tail_scaled(k)
        mac = ap.wings[0].mean_aerodynamic_chord()
        v = vlm(ap)
        ab = asb.AeroBuildup(airplane=ap, op_point=asb.OperatingPoint(**OP)).run_with_stability_derivatives()
        a_dw = analytic_np(ap, True)
        out.append({"tail_scale": k, "x_np_vlm": _s(v["x_np"]), "x_np_aerobuildup": _s(ab["x_np"]),
                    "x_np_analytic_downwash": a_dw, "x_np_analytic_no_downwash": analytic_np(ap, False),
                    "vlm_minus_analytic_pct_mac": 100 * (_s(v["x_np"]) - a_dw) / mac,
                    "aerobuildup_minus_analytic_pct_mac": 100 * (_s(ab["x_np"]) - a_dw) / mac})
    return out


def main() -> dict:
    res = {
        "environment": {"python": platform.python_version(), "aerosandbox": asb.__version__, "numpy": np.__version__},
        "operating_point": OP,
        "wing_alone": [wing_alone(a) for a in (4.0, 8.0, 16.0)],
        "vlm_convergence_AR8": convergence(),
        "moment_transfer": moment_transfer(),
        "aerobuildup_vs_vlm_wing_tail": second_method(),
        "tail_size_sweep_vs_analytic": tail_sweep(),
    }
    out = ROOT / "results" / "aero_verification.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
