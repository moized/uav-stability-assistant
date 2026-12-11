"""Parametric fixed-wing UAV geometry for the stability assistant.

Families: "classic" (horizontal tail on the fuselage) and "t_tail" (horizontal tail on top of the fin).
All lengths in metres; x runs from the nose (x = 0) to the tail, y spans to the right, z up.

The sampler draws a design from ranges typical of small student UAVs; the builder turns it into an
AeroSandbox airplane for the physics, and `planform()` returns the top-view polygons used for rendering
and for the segmentation masks.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

FAMILIES = ("classic", "t_tail")

# Sampling ranges (in-distribution). The OOD test set widens some of them (see iha/dataset.py).
RANGES = {
    "span": (1.2, 3.0),            # wing span b [m]
    "aspect_ratio": (5.0, 12.0),   # wing AR = b^2 / S
    "taper": (0.5, 1.0),           # tip chord / root chord
    "sweep_deg": (0.0, 10.0),      # leading-edge sweep
    "fus_len_ratio": (0.55, 0.85), # fuselage length / span
    "fus_width_ratio": (0.06, 0.10),  # fuselage max width / fuselage length
    "wing_x_ratio": (0.20, 0.38),  # wing root leading edge / fuselage length
    "vh": (0.35, 0.75),            # horizontal-tail volume coefficient
    "ar_h": (3.0, 5.5),
    "taper_h": (0.6, 1.0),
    "vv": (0.025, 0.05),           # vertical-tail volume coefficient
    "ar_v": (1.2, 2.0),
    "taper_v": (0.5, 0.9),
    "tail_z_ratio": (0.03, 0.12),  # classic tail height above the wing plane / tail arm (avoids a coplanar tail)
}


@dataclass
class Trapezoid:
    """One symmetric (or single, for the fin) lifting surface, described by its root and tip."""
    x_le_root: float
    chord_root: float
    x_le_tip: float
    chord_tip: float
    semi_span: float      # y of the tip (for the fin: height)
    z: float = 0.0

    @property
    def taper(self) -> float:
        return self.chord_tip / self.chord_root

    def area(self, symmetric: bool = True) -> float:
        a = 0.5 * (self.chord_root + self.chord_tip) * self.semi_span
        return 2 * a if symmetric else a

    def mac(self) -> float:
        lam = self.taper
        return 2.0 / 3.0 * self.chord_root * (1 + lam + lam * lam) / (1 + lam)

    def x_le_mac(self) -> float:
        lam = self.taper
        y_mac = self.semi_span / 3.0 * (1 + 2 * lam) / (1 + lam)
        return self.x_le_root + (self.x_le_tip - self.x_le_root) * y_mac / self.semi_span

    def x_frac_mac(self, frac: float) -> float:
        """x of the point at `frac` of the mean aerodynamic chord (0.25 = quarter chord)."""
        return self.x_le_mac() + frac * self.mac()


@dataclass
class UAV:
    family: str
    span: float
    fus_len: float
    fus_width: float
    wing: Trapezoid
    htail: Trapezoid
    vtail: Trapezoid
    params: dict

    def to_dict(self) -> dict:
        return {"family": self.family, "span": self.span, "fus_len": self.fus_len, "fus_width": self.fus_width,
                "wing": asdict(self.wing), "htail": asdict(self.htail), "vtail": asdict(self.vtail),
                "params": self.params}

    @staticmethod
    def from_dict(d: dict) -> "UAV":
        return UAV(d["family"], d["span"], d["fus_len"], d["fus_width"], Trapezoid(**d["wing"]),
                   Trapezoid(**d["htail"]), Trapezoid(**d["vtail"]), d["params"])


def _u(rng: np.random.Generator, key: str, ranges: dict) -> float:
    lo, hi = ranges[key]
    return float(rng.uniform(lo, hi))


def sample_uav(rng: np.random.Generator, family: str | None = None, ranges: dict | None = None) -> UAV:
    """Draw one design. `ranges` overrides RANGES (used for the out-of-distribution test set)."""
    R = {**RANGES, **(ranges or {})}
    family = family or FAMILIES[int(rng.integers(len(FAMILIES)))]
    p = {k: _u(rng, k, R) for k in R}
    b, AR, lam = p["span"], p["aspect_ratio"], p["taper"]
    S = b * b / AR
    c_root = 2 * S / (b * (1 + lam))
    fus_len = p["fus_len_ratio"] * b
    fus_width = p["fus_width_ratio"] * fus_len
    x_w = p["wing_x_ratio"] * fus_len
    sweep = math.radians(p["sweep_deg"])
    wing = Trapezoid(x_w, c_root, x_w + math.tan(sweep) * b / 2, c_root * lam, b / 2)

    # Fin first (the T-tail sits on it), then the horizontal tail sized by its volume coefficient.
    # Tail arm l_t is measured between quarter-MAC points; two fixed-point passes are enough.
    l_t = 0.6 * fus_len
    for _ in range(3):
        S_h = p["vh"] * S * wing.mac() / l_t
        b_h = math.sqrt(p["ar_h"] * S_h)
        c_h = 2 * S_h / (b_h * (1 + p["taper_h"]))
        S_v = p["vv"] * S * b / l_t
        h_v = math.sqrt(p["ar_v"] * S_v)
        c_v = 2 * S_v / (h_v * (1 + p["taper_v"]))
        x_v = fus_len - c_v
        if family == "t_tail":
            x_h = x_v + (c_v - c_v * p["taper_v"]) * 0.8  # tail mounted near the fin tip, set back by the fin sweep
            z_h = h_v
        else:
            x_h = fus_len - c_h
            z_h = p["tail_z_ratio"] * l_t
        htail = Trapezoid(x_h, c_h, x_h + 0.15 * c_h * (1 - p["taper_h"]), c_h * p["taper_h"], b_h / 2, z=z_h)
        l_t = htail.x_frac_mac(0.25) - wing.x_frac_mac(0.25)
    vtail = Trapezoid(x_v, c_v, x_v + c_v * (1 - p["taper_v"]), c_v * p["taper_v"], h_v)
    p.update({"S": S, "S_h": htail.area(), "S_v": vtail.area(symmetric=False), "l_t": l_t})
    return UAV(family, b, fus_len, fus_width, wing, htail, vtail, p)


def planform(uav: UAV) -> dict:
    """Top-view polygons (lists of (x, y) points) of each part, for rendering and masks."""
    def trap(t: Trapezoid, sign: float):
        return [(t.x_le_root, 0.0), (t.x_le_tip, sign * t.semi_span),
                (t.x_le_tip + t.chord_tip, sign * t.semi_span), (t.x_le_root + t.chord_root, 0.0)]

    L, w = uav.fus_len, uav.fus_width / 2
    nose = 0.12 * L
    tail_w = 0.25 * w
    fus = [(0.0, 0.0), (nose * 0.35, 0.75 * w), (nose, w), (0.55 * L, w), (L, tail_w),
           (L, -tail_w), (0.55 * L, -w), (nose, -w), (nose * 0.35, -0.75 * w)]
    v = uav.vtail
    fin_half = max(0.12 * w, 0.004)
    fin = [(v.x_le_root, -fin_half), (v.x_le_root + v.chord_root, -fin_half),
           (v.x_le_root + v.chord_root, fin_half), (v.x_le_root, fin_half)]
    return {"wing": [trap(uav.wing, +1), trap(uav.wing, -1)],
            "htail": [trap(uav.htail, +1), trap(uav.htail, -1)],
            "fuselage": [fus], "vtail": [fin]}


def structural_cg_positions(uav: UAV) -> dict:
    """x of the centre of mass of each structural part, from its geometry (used for labels).

    Wing and tail structures: about 42 % of their mean aerodynamic chord (spar and skin);
    fuselage: 45 % of its length. These are modelling assumptions, stated in the report.
    """
    return {"wing": uav.wing.x_frac_mac(0.42), "htail": uav.htail.x_frac_mac(0.42),
            "vtail": uav.vtail.x_frac_mac(0.42), "fuselage": 0.45 * uav.fus_len}
