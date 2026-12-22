"""Real aircraft for the external test: geometry and masses extracted by hand from published design reports, and an
independent check of our physics against the stability values the teams report.

VIPER (Embry-Riddle Aeronautical University, AIAA DBF 2024-2025, "Top 3 design reports" PDF):
  wing  Table 4-4 (p. 143 of the PDF): span 72.0 in, root chord 17.0 in, taper 0.70, zero quarter-chord sweep,
        MAC 14.6 in; leading edge at the root 18.9 in behind the nose (three-view, p. 165)
  tails Table 4-8 (p. 145): horizontal tail 24.0 in span x 10.0 in chord; fin 14.0 in, chords 12.0 / 8.4 in;
        tail trailing edge at the overall length 69.2 in (three-view)
  tail height: CGz of the tail minus CGz of the wing, Table 5-4 (p. 163)
  reported: neutral point 42.8 % MAC (DATCOM) and 43.4 % MAC (SURFACES, a vortex-lattice code), static margin
        17.8 % and 18.4 % at the mission-2 centre of gravity, 23.30 in behind the nose (Tables 4-11, 5-4)
Only our extracted numbers are kept here; the report itself is not redistributed.

Run: python -m iha.real_examples --out results/real_v1     (AVL is added when AVL_BIN is set)
     python -m iha.real_examples --out results/real_v1 --pdf top3_2025.pdf --unet results/seg_v2/unet.pt
     (the second form also runs the assistant on the three-view; the PDF is downloaded by the user from AIAA DBF and
      is not part of the repository; pdftoppm from poppler-utils is needed)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from iha.geometry import UAV, Trapezoid
from iha.physics import neutral_point

IN = 0.0254

VIPER = {
    "name": "VIPER", "source": "AIAA DBF 2024-2025 top-3 design reports, Embry-Riddle Aeronautical University",
    "wing": {"x_le_root_in": 18.9, "root_chord_in": 17.0, "taper": 0.70, "semi_span_in": 36.0},
    "htail": {"x_le_in": 59.2, "chord_in": 10.0, "semi_span_in": 12.0, "z_above_wing_in": 0.02 - (-2.80)},
    "fin": {"x_le_in": 57.2, "root_chord_in": 12.0, "tip_chord_in": 8.4, "height_in": 14.0},
    "length_in": 69.2, "fuselage_width_in": 6.0,
    "reported": {"np_pct_mac": {"DATCOM": 42.8, "SURFACES": 43.4}, "static_margin_pct": {"DATCOM": 17.8, "SURFACES": 18.4},
                 "x_cg_m2_in": 23.30},
}


# Cornell XE-23 (Cornell University Design Build Fly, AIAA DBF 2022-23 design report, team-hosted PDF):
#   wing Table 5.1.1: span 63.5 in, MAC 9.78 in, taper 1, no sweep; tail Table 5.1.2: horizontal tail span 17.78 in,
#   chord 6.39 in; fin span 7.09 in, chords 5.34 / 3.66 in. Positions measured on the three-view (p. 44) with the
#   overall length 60.49 in as the scale: wing leading edge 13.0 in and horizontal-tail leading edge 53.85 in behind
#   the nose (the measured chords, 9.9 and 6.3 in, match the tables). The tail height is not dimensioned: 2.0 in is
#   assumed and 0.5-4.0 in is reported as a range.
#   reported (XFLR5, pp. 26-27 and 42): neutral point 5.16 in behind the wing leading edge, CG 3.57 in, static margin
#   15.6-16.4 % (missions 1-3).
CORNELL_XE23 = {
    "name": "Cornell XE-23", "source": "Cornell University DBF, AIAA DBF 2022-23 design report",
    "wing": {"x_le_root_in": 13.0, "root_chord_in": 9.78, "taper": 1.0, "semi_span_in": 31.75},
    "htail": {"x_le_in": 53.85, "chord_in": 6.39, "semi_span_in": 8.89, "z_above_wing_in": 2.0},
    "fin": {"x_le_in": 54.96, "root_chord_in": 5.34, "tip_chord_in": 3.66, "height_in": 7.09},
    "length_in": 60.49, "fuselage_width_in": 5.0,
    "reported": {"np_pct_mac": {"XFLR5": 100 * 5.16 / 9.78}, "static_margin_pct": {"XFLR5 (M1-M3)": 16.0},
                 "x_cg_m2_in": 13.0 + 3.57},
    "tail_height_range_in": [0.5, 4.0],
}


# FAMU-FSU "AirHERCULES" (AIAA DBF 2010-11 design report, team-hosted PDF): rectangular wing, chord 6.96 in, span
# 48 in in Table 5.1 (43 in elsewhere in the text: both are run); horizontal tail 14.29 x 4.53 in (Table 4.7); the
# tail arm is not given, it follows from the report's tail volume coefficient 0.7 (22.5 in). Reported (p. 32,
# Tornado vortex-lattice code, fuselage neglected): static margin 18 % with the CG at 33 % of the chord, so the
# neutral point is at about 51 % MAC. Inputs are uncertain; the result is a range.
FAMU_FSU_2011 = {
    "name": "FAMU-FSU AirHERCULES", "source": "FAMU-FSU College of Engineering, AIAA DBF 2010-11 design report",
    "wing": {"x_le_root_in": 4.0, "root_chord_in": 6.96, "taper": 1.0, "semi_span_in": 24.0},
    "htail": {"x_le_in": 4.0 + 0.25 * 6.96 + 0.7 * 299.28 * 6.96 / 64.73 - 0.25 * 4.53, "chord_in": 4.53,
              "semi_span_in": 7.145, "z_above_wing_in": 0.5},
    "fin": {"x_le_in": 24.0, "root_chord_in": 4.6, "tip_chord_in": 4.6, "height_in": 7.41},
    "length_in": 23.83, "fuselage_width_in": 5.02,
    "reported": {"np_pct_mac": {"Tornado (CG 33 % + SM 18 %)": 51.0}, "static_margin_pct": {"Tornado": 18.0},
                 "x_cg_m2_in": 4.0 + 0.33 * 6.96},
    "variants": {"span 43 in": {"semi_span_in": 21.5}, "tail 2 in above the wing": {"z_above_wing_in": 2.0}},
}


# --- Physics stage, more aircraft (decision 26; candidates from the second AI, every number re-read by Claude from the
# team-hosted PDFs on 14 December 2026; drawings measured on the PDF page with the stated dimensions as the scale).
# "x" positions are from the nose (or the stated datum); only differences matter for the neutral point.

# Ursa Major, Cornell University DBF 2023-24 (dbf.engineering.cornell.edu, 2024 design report).
#   wing Table 5.1.1 p. 27: span 58.00 in, root 14.60, tip 11.67 in (three-view p. 39: 14.68 / 11.77), taper 0.80.
#   Three-view p. 39 (scale from the 21.56-in tail span and the 58.00-in wing span, about 20 px/in at 300 dpi): the
#   leading edge is straight, the 6.31-degree angle is on the trailing edge; wing leading edge 9.8 in and tail
#   leading edge 44.35 in behind the nose (tail trailing edge 53.05 in against the 53.16-in overall length).
#   Horizontal tail 21.56 x 8.70 in (Table 5.1.2 p. 29), T-tail on a 10.37-in fin (left view), so about 10 in above
#   the wing. Table 5.1.2 gives a 38.00-in tail lever arm; the drawing gives 33.4 in between quarter chords: both run.
#   Reported (XFLR5, fuselage not modelled, pp. 24 and 26): neutral point 7.68 in behind the wing leading edge, CG
#   5.51 in for a static margin of about 15 %.
URSA_MAJOR = {
    "name": "Ursa Major", "source": "Cornell University DBF, AIAA DBF 2023-24 design report (team site)",
    "wing": {"x_le_root_in": 9.8, "root_chord_in": 14.68, "taper": 11.77 / 14.68, "semi_span_in": 29.0,
             "x_le_tip_offset_in": 0.0},
    "htail": {"x_le_in": 44.35, "chord_in": 8.70, "semi_span_in": 10.78, "z_above_wing_in": 10.0},
    "fin": {"x_le_in": 47.06, "root_chord_in": 5.99, "tip_chord_in": 5.99, "height_in": 10.37},
    "length_in": 53.16, "fuselage_width_in": 6.0,
    "reported": {"np_in_behind_wing_le": {"XFLR5": 7.68}, "x_cg_m2_in": 9.8 + 5.51},
    "variants": {"tail arm from Table 5.1.2 (38.0 in)": {"htail": {"x_le_in": 44.35 + 38.0 - 33.4}},
                 "tail 9 in above the wing": {"htail": {"z_above_wing_in": 9.0}},
                 "tail 11 in above the wing": {"htail": {"z_above_wing_in": 11.0}}},
}

# Prototype 1, UC San Diego DBF 2016-17 (dbfucsd.com technical report).
#   Table 5.1 p. 30: wing 30 x 6 in (rectangular), horizontal tail 6.5 in span x 6 in chord, fin 6 / 5 in x 3 in.
#   Three-view p. 37, dimensions from the motor-mount line: wing mid-chord 12.47 in with the leading edge 3.00 in
#   ahead (9.47 in); tail leading edge 31.25 in. The tail sits at the boom, about 0.5 in below the wing (side view).
#   Reported (XFLR5, p. 28): neutral point 2.385 in behind the leading edge (39.75 % MAC), CG 1.5 in.
UCSD_2017 = {
    "name": "UCSD Prototype 1", "source": "UC San Diego DBF, AIAA DBF 2016-17 design report (team site)",
    "wing": {"x_le_root_in": 9.47, "root_chord_in": 6.0, "taper": 1.0, "semi_span_in": 15.0},
    "htail": {"x_le_in": 31.25, "chord_in": 6.0, "semi_span_in": 3.25, "z_above_wing_in": -0.5},
    "fin": {"x_le_in": 31.25, "root_chord_in": 6.0, "tip_chord_in": 5.0, "height_in": 3.0},
    "length_in": 38.05, "fuselage_width_in": 3.25,
    "reported": {"np_in_behind_wing_le": {"XFLR5": 2.385}, "x_cg_m2_in": 9.47 + 1.5},
    "variants": {"tail 1.5 in below the wing": {"htail": {"z_above_wing_in": -1.5}},
                 "tail 0.5 in above the wing": {"htail": {"z_above_wing_in": 0.5}}},
}

# Duck Force One, Cornell University DBF 2025-26 (dbf.engineering.cornell.edu, 2026 design report).
#   Table 5.1.1 p. 29: wing 46.51 x 12.09 in (three-view p. 42: 12.03), horizontal tail 17.17 x 5.75 in (5.78),
#   fin 10.24 in high; three-view p. 42: tail leading edge 33.27 in behind the wing leading edge (also text p. 18),
#   wing leading edge 7.46 in behind the nose. High wing on the fuselage, tail at the boom (about 0.5 in above).
#   Reported (XFLR5, Table 4.4.2 p. 23): neutral point 4.92 / 4.96 / 5.51 in behind the wing leading edge for
#   missions 1-3; static margin 21.8 / 20.0 / 9.7 %; CG of mission 1 2.32 in behind the leading edge (Table 5.3.1).
DUCK_FORCE_ONE = {
    "name": "Duck Force One", "source": "Cornell University DBF, AIAA DBF 2025-26 design report (team site)",
    "wing": {"x_le_root_in": 7.46, "root_chord_in": 12.09, "taper": 1.0, "semi_span_in": 23.255},
    "htail": {"x_le_in": 7.46 + 33.27, "chord_in": 5.75, "semi_span_in": 8.585, "z_above_wing_in": 0.5},
    "fin": {"x_le_in": 7.46 + 33.27, "root_chord_in": 5.74, "tip_chord_in": 4.00, "height_in": 10.24},
    "length_in": 7.46 + 33.27 + 5.78, "fuselage_width_in": 4.10,
    "reported": {"np_in_behind_wing_le": {"XFLR5 M1": 4.92, "XFLR5 M2": 4.96, "XFLR5 M3": 5.51},
                 "x_cg_m2_in": 7.46 + 2.32},
    "variants": {"tail 2 in above the wing": {"htail": {"z_above_wing_in": 2.0}},
                 "tail level with the wing": {"htail": {"z_above_wing_in": 0.0}}},
}


def uav_from_report(d: dict) -> UAV:
    w, h, f = d["wing"], d["htail"], d["fin"]
    c_t = w["root_chord_in"] * w["taper"]
    # tip leading edge: given offset, else zero quarter-chord sweep
    x_le_tip = w["x_le_root_in"] + w.get("x_le_tip_offset_in", 0.25 * (w["root_chord_in"] - c_t))
    wing = Trapezoid(w["x_le_root_in"] * IN, w["root_chord_in"] * IN, x_le_tip * IN, c_t * IN, w["semi_span_in"] * IN)
    h_tip = h.get("tip_chord_in", h["chord_in"])
    h_le_tip = h["x_le_in"] + h.get("x_le_tip_offset_in", 0.25 * (h["chord_in"] - h_tip))
    htail = Trapezoid(h["x_le_in"] * IN, h["chord_in"] * IN, h_le_tip * IN, h_tip * IN,
                      h["semi_span_in"] * IN, z=h["z_above_wing_in"] * IN)
    fin = Trapezoid(f["x_le_in"] * IN, f["root_chord_in"] * IN, (f["x_le_in"] + f["root_chord_in"] - f["tip_chord_in"]) * IN,
                    f["tip_chord_in"] * IN, f["height_in"] * IN)
    l_t = htail.x_frac_mac(0.25) - wing.x_frac_mac(0.25)
    return UAV("classic", 2 * w["semi_span_in"] * IN, d["length_in"] * IN, d["fuselage_width_in"] * IN, wing, htail,
               fin, {"l_t": l_t})


def physics_check(d: dict, avl_bin: str | None = None) -> dict:
    u = uav_from_report(d)
    mac, xle = u.wing.mac() / IN, u.wing.x_le_mac() / IN
    x_cg = d["reported"]["x_cg_m2_in"]
    out = {"name": d["name"], "source": d["source"], "mac_in": mac, "x_le_mac_in": xle,
           "tail_arm_in": u.params["l_t"] / IN, "reported": d["reported"], "ours": {}}
    solvers = [("VLM (AeroSandbox)", neutral_point)]
    if avl_bin:
        from aero.avl import neutral_point as avl_np
        solvers.append(("AVL 3.52", lambda uav: avl_np(uav, avl_bin=avl_bin)))
    for name, f in solvers:
        x = f(u) / IN
        out["ours"][name] = {"x_np_in": x, "np_pct_mac": 100 * (x - xle) / mac,
                             "static_margin_pct_at_reported_cg": 100 * (x - x_cg) / mac}
    return out


# Tritonado, UC San Diego DBF 2017-18 (dbfucsd.com technical report).
#   Table p. 30: wing span 30 in, average chord 7 in; horizontal tail 11.67 in span x 4.5 in chord (area 52.2 in2);
#   fin 4.5 / 2.5 in, 6 in high. Three-view p. 39: root chord 8.00 in, tip 6.00 in, the tip leading edge about
#   1 in behind the root leading edge (measured); wing leading edge 6.91 in and tail leading edge 27.68 in from the
#   front reference; tail at the boom, level with the wing within about 0.5 in (side view).
#   Reported (XFLR5, p. 28): neutral point 4.3 in, CG 2 in (behind the root leading edge), MAC 7.05 in, SM 0.326.
TRITONADO = {
    "name": "Tritonado", "source": "UC San Diego DBF, AIAA DBF 2017-18 design report (team site)",
    "wing": {"x_le_root_in": 6.91, "root_chord_in": 8.0, "taper": 0.75, "semi_span_in": 15.0,
             "x_le_tip_offset_in": 1.0},
    "htail": {"x_le_in": 27.68, "chord_in": 4.5, "semi_span_in": 5.835, "z_above_wing_in": 0.0},
    "fin": {"x_le_in": 27.69, "root_chord_in": 4.49, "tip_chord_in": 2.49, "height_in": 5.91},
    "length_in": 32.2, "fuselage_width_in": 4.2,
    "reported": {"np_in_behind_wing_le": {"XFLR5": 4.3}, "x_cg_m2_in": 6.91 + 2.0},
    "variants": {"tail 0.5 in below the wing": {"htail": {"z_above_wing_in": -0.5}},
                 "tail 1 in above the wing": {"htail": {"z_above_wing_in": 1.0}},
                 "tail span 12.00 in (three-view)": {"htail": {"semi_span_in": 6.0}}},
}

# 2.0 m foamboard glider, IJSRED vol. 9 no. 6 (2026), paper V9I6P35 (ijsred.com). Tables V-VII, pp. 3-4 of the PDF:
#   wing span 2.000 m, root 0.180 m, tip 0.110 m, tip leading edge 0.018 m behind the root, dihedral 3 degrees (not
#   modelled); horizontal tail 0.50 m span, 0.08 / 0.06 m chords, tail arm 0.60 m (taken between quarter-MAC
#   points, which reproduces the paper's volume coefficient 0.49); fin 0.15 m, 0.10 / 0.07 m. The tail height is
#   not given: level with the wing, with variants. Reported (XFLR5 v6.62, VLM1, no fuselage, Table X p. 6): neutral
#   point 0.096 m behind the root leading edge, CG 0.040 m, static margin about 38 % MAC. Aspect ratio 13.8: inside
#   our out-of-distribution range (12-15).
_M = 1 / 0.0254
IJSRED_GLIDER = {
    "name": "IJSRED glider", "source": "IJSRED 9(6) 2026, paper V9I6P35, 2.0 m foamboard glider UAV",
    "wing": {"x_le_root_in": 0.0, "root_chord_in": 0.180 * _M, "taper": 0.110 / 0.180, "semi_span_in": 1.0 * _M,
             "x_le_tip_offset_in": 0.018 * _M},
    "htail": {"x_le_in": 0.6252 * _M, "chord_in": 0.08 * _M, "tip_chord_in": 0.06 * _M, "semi_span_in": 0.25 * _M,
              "z_above_wing_in": 0.0},
    "fin": {"x_le_in": 0.6252 * _M, "root_chord_in": 0.10 * _M, "tip_chord_in": 0.07 * _M, "height_in": 0.15 * _M},
    "length_in": 0.72 * _M, "fuselage_width_in": 1.0,
    "reported": {"np_in_behind_wing_le": {"XFLR5": 0.096 * _M}, "x_cg_m2_in": 0.040 * _M},
    "variants": {"tail 3 cm above the wing": {"htail": {"z_above_wing_in": 0.03 * _M}},
                 "tail 3 cm below the wing": {"htail": {"z_above_wing_in": -0.03 * _M}}},
}

# TLAR, UC San Diego DBF 2020-21 (dbfucsd.com technical report), AS DRAWN on the three-view p. 39 (the page is
#   landscape on a portrait sheet): wing 60.00 in span; leading edge 16.75 in and trailing edge 31.74 in behind the
#   nose (chord 14.99 in with the control surfaces; Table 5.1.1 p. 28 says 12.00 in); tail leading edge 53.50 in,
#   tail trailing edge 61.50 in (chord 8.0 in; the table gives 8.5 / 6.5 in), tail span 24.00 in; T-tail about
#   12.9 in above the wing (front view). Reported (XFLR5, p. 26): neutral point 10.5 in behind the leading edge.
TLAR = {
    "name": "TLAR", "source": "UC San Diego DBF, AIAA DBF 2020-21 design report (team site), as drawn",
    "wing": {"x_le_root_in": 16.75, "root_chord_in": 14.99, "taper": 1.0, "semi_span_in": 30.0},
    "htail": {"x_le_in": 53.50, "chord_in": 8.0, "semi_span_in": 12.0, "z_above_wing_in": 12.9},
    "fin": {"x_le_in": 52.50, "root_chord_in": 7.5, "tip_chord_in": 7.5, "height_in": 12.0},
    "length_in": 61.50, "fuselage_width_in": 7.5,
    "reported": {"np_in_behind_wing_le": {"XFLR5": 10.5}, "x_cg_m2_in": 16.75 + 3.0},
    "variants": {"wing chord 12.00 in (Table 5.1.1)": {"wing": {"root_chord_in": 12.0}}},
}

NEW_PHYSICS = (URSA_MAJOR, UCSD_2017, DUCK_FORCE_ONE, TRITONADO, IJSRED_GLIDER, TLAR)


def mesh_refinement(out: Path, fine: tuple[int, int] = (40, 14)) -> dict:
    """The VLM neutral point of each real aircraft with the labels' 12 x 6 panels and with finer ones, % MAC."""
    from iha.physics import VLM_RES
    fine_res = {"spanwise_resolution": fine[0], "chordwise_resolution": fine[1]}
    res = {"coarse": VLM_RES, "fine": fine_res, "aircraft": {}}
    for d in (VIPER, CORNELL_XE23, FAMU_FSU_2011) + NEW_PHYSICS:
        u = uav_from_report(d)
        mac, xle = u.wing.mac(), u.wing.x_le_mac()
        c, f = [100 * (neutral_point(u, res=r) - xle) / mac for r in (VLM_RES, fine_res)]
        res["aircraft"][d["name"]] = {"np_pct_mac_coarse": c, "np_pct_mac_fine": f, "change": f - c}
    res["max_abs_change"] = max(abs(v["change"]) for v in res["aircraft"].values())
    out.mkdir(parents=True, exist_ok=True)
    (out / "mesh_refinement.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def _with(d: dict, change: dict) -> dict:
    return {**d, **{k: {**d[k], **v} for k, v in change.items()}}


def physics_stage(aircraft=NEW_PHYSICS, avl_bin: str | None = None) -> dict:
    """Neutral point from the published geometry (VLM and AVL) against the team's reported neutral point, in % of
    our MAC measured from our MAC leading edge; the team's value is taken in inches behind the wing (root) leading
    edge, as the reports state it. Variants cover the inputs a report leaves uncertain (tail height, tail arm)."""
    out = {}
    for d in aircraft:
        base = physics_check(d, avl_bin)
        u = uav_from_report(d)
        mac, off = u.wing.mac() / IN, (u.wing.x_le_mac() / IN) - d["wing"]["x_le_root_in"]
        rep = {k: 100 * (v - off) / mac for k, v in d["reported"]["np_in_behind_wing_le"].items()}
        r = {"source": d["source"], "mac_in": mac, "tail_arm_in": base["tail_arm_in"], "reported_np_pct_mac": rep,
             "ours_np_pct_mac": {k: v["np_pct_mac"] for k, v in base["ours"].items()}, "variants": {}}
        for name, change in d.get("variants", {}).items():
            r["variants"][name] = {k: v["np_pct_mac"] for k, v in physics_check(_with(d, change), avl_bin)["ours"].items()}
        mid = sum(rep.values()) / len(rep)
        r["vlm_minus_reported_pct_mac"] = r["ours_np_pct_mac"]["VLM (AeroSandbox)"] - mid
        out[d["name"]] = r
    return out


# Mission-2 parts list from Table 5-4 (lb -> g, in -> cm, rounded as a team would write it)
VIPER_TEXT_M2 = ("Wingspan 183 cm. Structure: wing 1869 g, horizontal tail 136 g, fin 163 g, fuselage 1052 g. "
                 "Equipment: motor 871 g at 5 cm from the nose; flight controller and receiver 844 g at 18 cm from the "
                 "nose; battery 708 g at 33 cm from the nose; main landing gear 254 g at 67 cm from the nose; nose "
                 "landing gear 64 g at 13 cm from the nose; tail boom 200 g at 118 cm from the nose; internal fuel tank "
                 "6804 g at 60 cm from the nose; external fuel tanks 4536 g at 68 cm from the nose; X-1 vehicle 73 g "
                 "at 67 cm from the nose.")

# The same list with the structural parts' own centres of mass from Table 5-4 (decision 21)
VIPER_TEXT_M2_STRUCT_X = VIPER_TEXT_M2.replace(
    "wing 1869 g, horizontal tail 136 g, fin 163 g, fuselage 1052 g",
    "wing 1869 g at 66 cm from the nose, horizontal tail 136 g at 160 cm from the nose, fin 163 g at 156 cm from "
    "the nose, fuselage 1052 g at 56 cm from the nose")


def cg_check(d: dict = VIPER) -> dict:
    """Centre-of-gravity stage on the real aircraft: our CG from the parts list against the team's reported CG,
    (a) with every position from the table, (b) with our shape-based structural positions on the true geometry."""
    from iha.baselines import _cg
    from iha.geometry import structural_cg_positions
    from iha.text import parse
    u = uav_from_report(d)
    full = _cg(parse(VIPER_TEXT_M2_STRUCT_X), structural_cg_positions(u)) / IN
    assumed = _cg(parse(VIPER_TEXT_M2), structural_cg_positions(u)) / IN
    mac = u.wing.mac() / IN
    rep = d["reported"]["x_cg_m2_in"]
    return {"reported_x_cg_in": rep, "ours_all_positions_from_table_in": full,
            "ours_shape_based_structural_positions_in": assumed,
            "error_all_positions_pct_mac": 100 * (full - rep) / mac,
            "error_shape_based_pct_mac": 100 * (assumed - rep) / mac,
            "note": "Table masses and positions rounded to g and cm, as a team would write them."}


# Three-view on PDF page 165 rendered at 200 dpi: crop of the top view, then white rectangles over the dimension
# lines (coordinates in an 800-px-wide preview of the crop). Text labels are removed by keeping the largest
# connected drawing component. This is our hand-made "OCR control": the numbers on the drawing are not used.
VIPER_PAGE, VIPER_DPI, VIPER_CROP_110DPI = 165, 200, (95, 125, 965, 795)
VIPER_MASKS_800 = [(0, 0, 190, 616), (0, 0, 380, 150), (380, 138, 466, 149), (760, 0, 800, 616), (0, 575, 430, 590)]


def prepare_viper_top_view(pdf: Path, out_png: Path) -> Path:
    import subprocess
    import tempfile

    import numpy as np
    from PIL import Image
    from scipy import ndimage
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["pdftoppm", "-f", str(VIPER_PAGE), "-l", str(VIPER_PAGE), "-r", str(VIPER_DPI), "-png",
                        str(pdf), f"{td}/p"], check=True)
        page = Image.open(next(Path(td).glob("p*.png"))).convert("L")
    k0 = VIPER_DPI / 110
    top = page.crop(tuple(int(v * k0) for v in VIPER_CROP_110DPI))
    a = np.asarray(top) < 128
    lab, n = ndimage.label(a, structure=np.ones((3, 3)))
    largest = int(np.argmax(ndimage.sum(a, lab, range(1, n + 1)))) + 1
    img = np.where(lab == largest, 0, 255).astype(np.uint8)
    k = img.shape[1] / 800.0
    for x0, y0, x1, y1 in VIPER_MASKS_800:
        img[int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)] = 255
    up = Image.fromarray(img).rotate(180)                                   # nose up, as in our drawings
    ys, xs = np.nonzero(np.asarray(up) < 128)
    up = up.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    side = int(max(up.size) * 1.08)
    canvas = Image.new("L", (side, side), 255)
    canvas.paste(up, ((side - up.size[0]) // 2, (side - up.size[1]) // 2))
    canvas.resize((256, 256), Image.LANCZOS).convert("RGB").save(out_png)
    return out_png


def prepare_top_view(pdf: Path, page: int, crop: tuple, out_png: Path, rotate: float = 180.0, dpi: int = 200,
                     masks: tuple = (), keep: int = 1, page_rotate: float = 0.0) -> Path:
    """A report's top view as one of our drawings: crop (fractions of the page), keep the largest connected
    drawing component(s) (text and most dimension lines go), white masks (fractions of the crop) over dimension
    lines that touch the aircraft, rotate nose up, pad to a square and resize to 256 px."""
    import subprocess
    import tempfile

    import numpy as np
    from PIL import Image
    from scipy import ndimage
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(dpi), "-png", str(pdf), f"{td}/p"],
                       check=True)
        im = Image.open(next(Path(td).glob("p*.png"))).convert("L")
    if page_rotate:
        im = im.rotate(page_rotate, expand=True, fillcolor=255)
    W, H = im.size
    top = np.asarray(im.crop((int(crop[0] * W), int(crop[1] * H), int(crop[2] * W), int(crop[3] * H)))).copy()
    h, w = top.shape
    for x0, y0, x1, y1 in masks:
        top[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 255
    a = top < 160
    lab, n = ndimage.label(a, structure=np.ones((3, 3)))
    sizes = ndimage.sum(a, lab, range(1, n + 1))
    keep_ids = 1 + np.argsort(sizes)[::-1][:keep]
    img = np.where(np.isin(lab, keep_ids), top, 255).astype(np.uint8)
    up = Image.fromarray(img).rotate(rotate, expand=True, fillcolor=255)
    ys, xs = np.nonzero(np.asarray(up) < 160)
    up = up.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    side = int(max(up.size) * 1.08)
    canvas = Image.new("L", (side, side), 255)
    canvas.paste(up, ((side - up.size[0]) // 2, (side - up.size[1]) // 2))
    canvas.resize((256, 256), Image.LANCZOS).convert("RGB").save(out_png)
    return out_png


def perception_check(image: Path, d: dict, unet=None, gate: dict | None = None,
                     classes=None, planform: dict | None = None) -> dict:
    """Perception stage on a real drawing: the planform read by the U-Net (or the classical method), scaled with
    the true span, against the drawing's own geometry. Neutral points from the VLM, both with the same assumed
    tail height ratio (so the difference is perception only), in % of each MAC from each MAC leading edge.
    classes: a class map from another reader (the dense CLIP reader, decision 54), scored in the "unet" slot.
    planform: with classes, the planform that reader measured itself (span 1; the two-tower model, decision 58)."""
    from dataclasses import replace

    from PIL import Image

    from iha.assistant import Z_RATIO
    from iha.baselines import uav_from_perceived
    from iha.classical import extract_geometry, scale_geometry
    from iha.gate import check, scores
    u = uav_from_report(d)
    l_t = u.htail.x_frac_mac(0.25) - u.wing.x_frac_mac(0.25)
    u_z = replace(u, htail=replace(u.htail, z=Z_RATIO * l_t))
    mac_t = u.wing.mac()
    truth = {"mac_in": mac_t / IN, "tail_arm_over_mac": l_t / mac_t,
             "np_pct_mac": 100 * (neutral_point(u_z) - u.wing.x_le_mac()) / mac_t,
             "tail_area_over_wing_area": u.htail.area() / u.wing.area()}
    out = {"truth": truth, "read": {}}
    span = 2 * u.wing.semi_span
    if unet is not None or classes is not None:
        from iha.segment import geometry_from_classes, predict_classes
        cls = classes if classes is not None else predict_classes(unet, image)
        g_u = geometry_from_classes(cls) if planform is None else planform
        if gate is not None:
            s = scores(image, cls)
            out["gate"] = {"scores": s, "failed": check(s, gate)}
    else:
        g_u = None
    for name, g in (("unet", g_u), ("classical", extract_geometry(Image.open(image)))):
        if g is None:
            out["read"][name] = None if name == "classical" or unet is not None or classes is not None else "not run"
            continue
        G = scale_geometry(g, span)
        w, h = G["wing"], G["htail"]
        lt = h.x_frac_mac(0.25) - w.x_frac_mac(0.25)
        x_np = neutral_point(uav_from_perceived(G, Z_RATIO))
        out["read"][name] = {"mac_in": w.mac() / IN, "mac_error_pct": 100 * (w.mac() / mac_t - 1),
                             "tail_arm_over_mac": lt / w.mac(),
                             "np_pct_mac": 100 * (x_np - w.x_le_mac()) / w.mac(),
                             "np_error_pct_mac": 100 * (x_np - w.x_le_mac()) / w.mac() - truth["np_pct_mac"],
                             "tail_area_over_wing_area": h.area() / w.area()}
    return out


def assistant_on_viper(image: Path, unet_path: Path | None) -> dict:
    from iha.assistant import assess
    unet = None
    if unet_path is not None:
        from iha.segment import load_unet
        unet = load_unet(unet_path)
    out = {"text": VIPER_TEXT_M2, "reported": VIPER["reported"], "runs": {}}
    for perc, u in (("unet", unet), ("classical", None)):
        if perc == "unet" and u is None:
            continue
        for solver, (tname, text) in ((s, t) for s in ("vlm", "analytic")
                                      for t in (("", VIPER_TEXT_M2), ("+struct_x", VIPER_TEXT_M2_STRUCT_X))):
            r = assess(image, text, u, solver)
            out["runs"][f"{perc}/{solver}{tname}"] = r if not r["ok"] else {
                "static_margin_pct": 100 * r["static_margin"], "x_np_in": r["x_np_m"] / IN, "x_cg_in": r["x_cg_m"] / IN,
                "mac_in": r["mac_m"] / IN, "fuselage_length_in": r["fuselage_length_m"] / IN, "message": r["message"]}
    return out


# --- Centre-of-gravity stage, more aircraft (decision 26). Tables re-read from the team PDFs on 14 December 2026.
# Each spec: the geometry (positions from the nose), the frame shift that turns the table's datum into "from the
# nose", the structural parts and the other items in the table's own units, and the team's total for the mission.
LBF_G, OZ_G = 453.592, 28.3495

# Cornell University DBF 2021-22 (team site), geometry from the three-view p. 40 (scale from the 95.76-in span):
# wing leading edge about 15.8 in behind the nose tip; tail leading edge 38.55 + 31.99 = 70.54 in (pod length plus
# the pod-to-tail dimension); wing 95.76 in, chords 14.14 / 10.45 in, leading edge swept about 1 in; tail
# 28.19 x 8.65 in; fin 16.53 in, 9.85 / 6.21 in. The table's datum is the front face of the nose-cone rib (p. 36),
# taken as the nose tip (unknown offset of the cone; a limitation).
CORNELL_2122 = {
    "name": "Cornell 2021-22", "source": "Cornell University DBF, AIAA DBF 2021-22 design report (team site)",
    "wing": {"x_le_root_in": 15.8, "root_chord_in": 14.14, "taper": 10.45 / 14.14, "semi_span_in": 47.88,
             "x_le_tip_offset_in": 0.98},
    "htail": {"x_le_in": 70.54, "chord_in": 8.65, "semi_span_in": 14.095, "z_above_wing_in": 0.0},
    "fin": {"x_le_in": 70.54, "root_chord_in": 9.85, "tip_chord_in": 6.21, "height_in": 16.53},
    "length_in": 80.88, "fuselage_width_in": 6.0,
}

CG_SPECS = [
    {"aircraft": DUCK_FORCE_ONE, "mission": "M1", "datum_in": 7.46, "mass_unit": "lbf", "x_unit": "in",
     "structure": {"wing": [(0.74, 3.50), (0.88, 5.43)], "htail": [(0.20, 32.68)], "vtail": [(0.11, 32.68)],
                   "fuselage": [(0.85, 5.00)]},
     "items": [("motor and propeller", 0.86, -8.74), ("nose cone", 0.34, -6.34), ("front gear", 0.23, -4.21),
               ("battery", 1.52, -2.44), ("receiver", 0.05, -0.28), ("servo battery", 0.10, -0.28),
               ("gyroscope", 0.05, -0.28), ("main gear", 0.28, 4.72), ("tail boom", 0.36, 16.34)],
     "reported_total": (6.55, 2.32), "source": "Table 5.3.1 p. 40, datum: wing leading edge"},
    {"aircraft": DUCK_FORCE_ONE, "mission": "M2", "datum_in": 7.46, "mass_unit": "lbf", "x_unit": "in",
     "structure": {"wing": [(0.74, 3.50), (0.88, 5.43)], "htail": [(0.20, 32.68)], "vtail": [(0.11, 32.68)],
                   "fuselage": [(0.85, 5.00)]},
     "items": [("motor and propeller", 0.86, -8.74), ("nose cone", 0.34, -6.34), ("front gear", 0.23, -4.21),
               ("battery", 1.52, -3.58), ("receiver", 0.05, -0.28), ("servo battery", 0.10, -0.28),
               ("gyroscope", 0.05, -0.28), ("main gear", 0.28, 4.72), ("tail boom", 0.36, 16.34),
               ("passenger", 0.26, 7.52), ("cargo", 0.42, 3.31)],
     "reported_total": (7.23, 2.43), "source": "Table 5.3.1 p. 40, datum: wing leading edge"},
    {"aircraft": CORNELL_2122, "mission": "M1", "datum_in": 0.0, "mass_unit": "g", "x_unit": "m",
     "structure": {"wing": [(765.67, 0.47)], "htail": [(95.88, 1.85)], "vtail": [(45.28, 1.88)],
                   "fuselage": [(951.9, 0.43)]},
     "items": [("batteries", 634, 0.05), ("receiver", 9.4, 0.33), ("speed controllers", 35.8, 0.26),
               ("motors", 280, 0.26), ("propellers", 139.2, 0.25), ("nose gear", 105.57, 0.24),
               ("rear gear", 423.49, 0.60), ("control servos", 38.25, 1.00), ("gear servos", 15.3, 0.63),
               ("front gear servo", 9, 0.22), ("dropping mechanism", 160.75, 0.54)],
     "reported_total": (3709.49, 0.43), "source": "Table 5.2.1 p. 37, datum: nose-cone rib"},
    {"aircraft": CORNELL_2122, "mission": "M2", "datum_in": 0.0, "mass_unit": "g", "x_unit": "m",
     "structure": {"wing": [(765.67, 0.47)], "htail": [(95.88, 1.85)], "vtail": [(45.28, 1.88)],
                   "fuselage": [(951.9, 0.43)]},
     "items": [("batteries", 634, 0.05), ("receiver", 9.4, 0.33), ("speed controllers", 35.8, 0.26),
               ("motors", 280, 0.26), ("propellers", 139.2, 0.25), ("nose gear", 105.57, 0.24),
               ("rear gear", 423.49, 0.60), ("control servos", 38.25, 1.00), ("gear servos", 15.3, 0.63),
               ("front gear servo", 9, 0.22), ("dropping mechanism", 160.75, 0.54), ("racks and syringes", 749.22, 0.49)],
     "reported_total": (4458.71, 0.44), "source": "Table 5.2.1 p. 37, datum: nose-cone rib"},
]


def _shifted(d: dict, s: float) -> dict:
    """The same aircraft with every x moved s inches aft (so that no table position is ahead of the nose)."""
    out = {**d, "wing": {**d["wing"], "x_le_root_in": d["wing"]["x_le_root_in"] + s},
           "htail": {**d["htail"], "x_le_in": d["htail"]["x_le_in"] + s},
           "fin": {**d["fin"], "x_le_in": d["fin"]["x_le_in"] + s}, "length_in": d["length_in"] + s}
    return out


def cg_stage(specs=CG_SPECS) -> dict:
    """Our CG from a parts list written as a team would (g, cm, rounded) against the CG of the team's table:
    (a) every position from the table, (b) the four structural parts without positions (shape-based estimate)."""
    from iha.baselines import _cg
    from iha.geometry import structural_cg_positions
    from iha.text import parse
    res = {}
    for sp in specs:
        g = {"lbf": LBF_G, "oz": OZ_G, "g": 1.0}[sp["mass_unit"]]
        xin = {"in": 1.0, "m": 1 / IN}[sp["x_unit"]]
        rows = [(k, m, x) for k, lst in sp["structure"].items() for m, x in lst] + list(sp["items"])
        xs = [sp["datum_in"] + x * xin for _, _, x in rows]
        shift = max(0.0, 1.0 - min(xs))
        d = _shifted(sp["aircraft"], shift)
        u = uav_from_report(d)
        mac = u.wing.mac() / IN
        cm = lambda x_tab: (sp["datum_in"] + x_tab * xin + shift) * 2.54
        st = {}
        for k, lst in sp["structure"].items():
            m = sum(a for a, _ in lst)
            st[k] = (m * g, sum(a * cm(x) for a, x in lst) / m)
        names = {"wing": "wing", "htail": "horizontal tail", "vtail": "fin", "fuselage": "fuselage"}
        span_cm = 2 * d["wing"]["semi_span_in"] * 2.54
        eq = "; ".join(f"{n} {round(m * g)} g at {round(cm(x))} cm from the nose" for n, m, x in sp["items"])
        with_x = ", ".join(f"{names[k]} {round(v[0])} g at {round(v[1])} cm from the nose" for k, v in st.items())
        without = ", ".join(f"{names[k]} {round(v[0])} g" for k, v in st.items())
        text_x = f"Wingspan {round(span_cm)} cm. Structure: {with_x}. Equipment: {eq}."
        text_s = f"Wingspan {round(span_cm)} cm. Structure: {without}. Equipment: {eq}."
        ref = sum(m * (sp["datum_in"] + x * xin + shift) for _, m, x in rows) / sum(m for _, m, _ in rows)
        pos = structural_cg_positions(u)
        a = _cg(parse(text_x), pos) / IN
        b = _cg(parse(text_s), pos) / IN
        rep_x = sp["datum_in"] + sp["reported_total"][1] * xin + shift
        res[f"{d['name']} {sp['mission']}"] = {
            "source": sp["source"], "mac_in": mac, "cg_from_table_rows_in": ref, "team_total_cg_in": rep_x,
            "team_total_minus_rows_pct_mac": 100 * (rep_x - ref) / mac,
            "ours_positions_from_table_pct_mac_error": 100 * (a - ref) / mac,
            "ours_shape_based_pct_mac_error": 100 * (b - ref) / mac,
            "structural_positions_in": {k: {"table": st[k][1] / 2.54, "ours_shape_based": pos[k] / IN}
                                        for k in st},
            "text_with_positions": text_x}
    return res


# --- Text only (decision 40, draft awaiting the user's approval): the assistant with no drawing, from the planform as
# the team would type it from its own report (inches) and, where the report has one, its parts list (g, cm, as in the
# CG stage). Reported static margins: VIPER Table/text as above; Duck Force One XFLR5 Table 4.4.2 p. 23 (21.8 % M1,
# 20.0 % M2); XE-23 15.6-16.4 % (M1-M3); Ursa Major about 15 %; AirHERCULES 18 % (Tornado), as recorded above.
TEXT_ONLY_REPORTED_SM = {"VIPER M2": (17.8, 18.4), "Duck Force One M1": (21.8, 21.8), "Duck Force One M2": (20.0, 20.0),
                         "Cornell XE-23": (15.6, 16.4), "Ursa Major": (15.0, 15.0), "FAMU-FSU AirHERCULES": (18.0, 18.0)}


def planform_sentence(d: dict) -> str:
    """The planform as a team would type it from its report, in inches (iha.freetext reads it)."""
    import math
    w, h = d["wing"], d["htail"]
    c_t = w["root_chord_in"] * w["taper"]
    s = (f"Wingspan {2 * w['semi_span_in']:.2f} in. Wing: root chord {w['root_chord_in']:.2f} in, tip chord "
         f"{c_t:.2f} in, leading edge {w['x_le_root_in']:.2f} in from the nose")
    if "x_le_tip_offset_in" in w:
        s += f", sweep {math.degrees(math.atan2(w['x_le_tip_offset_in'], w['semi_span_in'])):.2f} degrees"
    s += (f". Horizontal tail: span {2 * h['semi_span_in']:.2f} in, root chord {h['chord_in']:.2f} in, tip chord "
          f"{h.get('tip_chord_in', h['chord_in']):.2f} in, leading edge {h['x_le_in']:.2f} in from the nose, "
          f"{h['z_above_wing_in']:.2f} in above the wing. Fuselage length {d['length_in']:.2f} in.")
    return s


def text_only_stage() -> dict:
    """Our static margin from text alone against the team's: parts lists for VIPER (mission 2) and Duck Force One
    (missions 1 and 2); the centre of gravity stated directly for XE-23, Ursa Major and AirHERCULES (there the check
    reduces to the neutral point)."""
    from iha.assistant import assess
    runs = {"VIPER M2": planform_sentence(VIPER) + " " + VIPER_TEXT_M2_STRUCT_X.split(". ", 1)[1]}
    stage = cg_stage([sp for sp in CG_SPECS if sp["aircraft"] is DUCK_FORCE_ONE])
    for sp in CG_SPECS:
        if sp["aircraft"] is not DUCK_FORCE_ONE:
            continue
        rows = [(k, m, x) for k, lst in sp["structure"].items() for m, x in lst] + list(sp["items"])
        shift = max(0.0, 1.0 - min(sp["datum_in"] + x for _, _, x in rows))
        key = f"Duck Force One {sp['mission']}"
        text_x = stage[key]["text_with_positions"]
        runs[key] = planform_sentence(_shifted(sp["aircraft"], shift)) + " " + text_x.split(". ", 1)[1]
    for d in (CORNELL_XE23, URSA_MAJOR, FAMU_FSU_2011):
        runs[d["name"]] = planform_sentence(d) + f" Centre of gravity {d['reported']['x_cg_m2_in']:.2f} in from the nose."
    res = {}
    for name, text in runs.items():
        a = assess(None, text)
        lo, hi = TEXT_ONLY_REPORTED_SM[name]
        sm = 100 * a["static_margin"] if a.get("ok") else None
        own = None
        if name.startswith("Duck Force One"):      # the team's own neutral point and CG of that mission, same MAC
            mission = name.split()[-1]
            sp = next(s for s in CG_SPECS if s["aircraft"] is DUCK_FORCE_ONE and s["mission"] == mission)
            np_in = DUCK_FORCE_ONE["reported"]["np_in_behind_wing_le"][f"XFLR5 {mission}"]
            own = 100 * (np_in - sp["reported_total"][1]) / DUCK_FORCE_ONE["wing"]["root_chord_in"]
        res[name] = {"text": text, "ours_sm_pct": sm, "team_sm_pct": [lo, hi], "team_sm_from_own_np_and_cg_pct": own,
                     "difference_pct_points": None if sm is None else (sm - hi if sm > hi else sm - lo if sm < lo else 0.0),
                     "cg_source": "stated in the text" if "Centre of gravity" in text else "parts list",
                     "message": a["message"]}
    return res


# --- Perception on real drawings after domain randomisation (decision 36). The three drawings below were cut from
# their reports (same steps as the six earlier ones) before the retrained U-Net was evaluated, and none of them was
# looked at while the technical style was designed; their geometry was extracted earlier for the physics and CG
# stages. The six earlier drawings (Section 6 of the report) are a secondary set: they were seen during the design.
# PDF file names are local names for the downloaded reports, which are not redistributed.
HELDOUT_DRAWINGS = {
    "XE-23": {"spec": "CORNELL_XE23", "pdf": "cornell_2022_23.pdf", "page": 44, "crop": (0.035, 0.42, 0.49, 0.935),
              "source": "Cornell DBF 2022-23 report p. 44"},
    "AirHERCULES": {"spec": "FAMU_FSU_2011", "pdf": "famu_fsu_2010_11.pdf", "page": 46,
                    "crop": (0.03, 0.225, 0.57, 0.465), "source": "FAMU-FSU DBF 2010-11 report p. 46"},
    "Cornell 2021-22": {"spec": "CORNELL_2122", "pdf": "cornell_2021_22.pdf", "page": 40,
                        "crop": (0.03, 0.09, 0.485, 0.56), "source": "Cornell DBF 2021-22 report p. 40"},
}
EARLIER_DRAWINGS = {"UCSD Prototype 1": ("UCSD_2017", "ucsd2017.png"), "Tritonado": ("TRITONADO", "tritonado.png"),
                    "TLAR": ("TLAR", "tlar.png"), "Duck Force One": ("DUCK_FORCE_ONE", "duck.png"),
                    "Ursa Major": ("URSA_MAJOR", "ursa.png"), "VIPER": ("VIPER", "viper.png")}
GOOD_MAC = 15.0       # a reading counts as right when the MAC is within 15 % (the prediction question's criterion)


def perception_dr(pdf_dir: Path, drawings_dir: Path, earlier_dir: Path, unets: dict, gates: dict) -> dict:
    """Old and retrained U-Net (each with its own gate) and the classical reader on the held-out and earlier
    drawings: MAC and NP errors against each drawing's published geometry."""
    import hashlib

    import numpy as np

    from iha.gate import load_thresholds
    from iha.segment import load_unet
    models = {k: (load_unet(Path(p)), load_thresholds(Path(gates[k]))) for k, p in unets.items()}
    out = {"_about": {"unets": {k: str(v) for k, v in unets.items()}, "gates": {k: str(v) for k, v in gates.items()},
                      "good_reading": f"|MAC error| < {GOOD_MAC} %"}, "heldout": {}, "earlier": {}}
    sets = {"heldout": [(k, v["spec"], drawings_dir / f"{k.lower().replace(' ', '_')}.png", v) for k, v in
                        HELDOUT_DRAWINGS.items()],
            "earlier": [(k, spec, earlier_dir / f, None) for k, (spec, f) in EARLIER_DRAWINGS.items()]}
    for name, items in sets.items():
        for key, spec_name, img, v in items:
            if v is not None and not img.exists():
                prepare_top_view(pdf_dir / v["pdf"], v["page"], v["crop"], img, rotate=180.0, dpi=200)
            d = globals()[spec_name]
            rec = {"image_sha256": hashlib.sha256(img.read_bytes()).hexdigest(), "source": v["source"] if v else None}
            for k, (unet, gate) in models.items():
                r = perception_check(img, d, unet, gate)
                rec[k] = {"unet": r["read"]["unet"], "gate_failed": r.get("gate", {}).get("failed")}
                rec["classical"], rec["truth"] = r["read"]["classical"], r["truth"]
            out[name][key] = rec
        summ = {}
        for k in list(models) + ["classical"]:
            reads = [(r[k]["unet"] if k in models else r["classical"]) for r in out[name].values()]
            ok = [x for x in reads if x is not None]
            summ[k] = {"good": sum(abs(x["mac_error_pct"]) < GOOD_MAC for x in ok), "read": len(ok), "of": len(reads),
                       "mac_error_abs_median": float(np.median([abs(x["mac_error_pct"]) for x in ok])) if ok else None,
                       "np_error_abs_median": float(np.median([abs(x["np_error_pct_mac"]) for x in ok])) if ok else None}
            if k in models:
                summ[k]["gate_accepted"] = sum(not r[k]["gate_failed"] for r in out[name].values())
        out[name]["_summary"] = summ
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real_v1")
    ap.add_argument("--pdf", default=None)
    ap.add_argument("--unet", default=None)
    ap.add_argument("--stage-a", action="store_true", help="only the physics stage on the newer aircraft")
    ap.add_argument("--mesh-refinement", action="store_true",
                    help="only the neutral point with 12x6 and 40x14 panels on every real aircraft")
    ap.add_argument("--stage-b", action="store_true", help="only the centre-of-gravity stage on the newer aircraft")
    ap.add_argument("--stage-c-dr", nargs=3, metavar=("PDF_DIR", "DRAWINGS_DIR", "EARLIER_DIR"),
                    help="only perception on real drawings with the old and the retrained U-Net (decision 36)")
    ap.add_argument("--unet-new", default=None)
    ap.add_argument("--gate-old", default="results/gate_v1/thresholds.json")
    ap.add_argument("--gate-new", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mesh_refinement:
        print(json.dumps(mesh_refinement(Path(a.out)), indent=1))
        return
    if a.stage_c_dr:
        pdf_dir, drawings_dir, earlier_dir = (Path(x) for x in a.stage_c_dr)
        r = perception_dr(pdf_dir, drawings_dir, earlier_dir, {"unet_old": a.unet, "unet_new": a.unet_new},
                          {"unet_old": a.gate_old, "unet_new": a.gate_new})
        (out / "perception_dr.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({s: r[s]["_summary"] for s in ("heldout", "earlier")}, indent=1))
        return
    if a.stage_b:
        r = cg_stage()
        (out / "cg_stage.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
        for k, v in r.items():
            print(k, "team total vs rows", round(v["team_total_minus_rows_pct_mac"], 2), "| table positions",
                  round(v["ours_positions_from_table_pct_mac_error"], 2), "| shape-based",
                  round(v["ours_shape_based_pct_mac_error"], 2))
            print("   ", {q: (round(w["table"], 1), round(w["ours_shape_based"], 1))
                          for q, w in v["structural_positions_in"].items()})
        return
    if a.stage_a:
        r = physics_stage(avl_bin=os.environ.get("AVL_BIN"))
        (out / "physics_stage.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
        for k, v in r.items():
            print(k, {q: round(x, 1) for q, x in v["reported_np_pct_mac"].items()},
                  {q: round(x, 1) for q, x in v["ours_np_pct_mac"].items()}, "tail arm", round(v["tail_arm_in"], 1))
            for n, vv in v["variants"].items():
                print("   ", n, {q: round(x, 1) for q, x in vv.items()})
        return
    r = physics_check(VIPER, os.environ.get("AVL_BIN"))
    r["cg_check"] = cg_check(VIPER)
    rc = physics_check(CORNELL_XE23, os.environ.get("AVL_BIN"))
    rc["tail_height_sensitivity"] = {}
    for z in CORNELL_XE23["tail_height_range_in"]:
        d = {**CORNELL_XE23, "htail": {**CORNELL_XE23["htail"], "z_above_wing_in": z}}
        rc["tail_height_sensitivity"][f"{z} in"] = physics_check(d, os.environ.get("AVL_BIN"))["ours"]
    (out / "cornell_xe23_physics_check.json").write_text(json.dumps(rc, indent=2) + "\n", encoding="utf-8")
    rf = physics_check(FAMU_FSU_2011, os.environ.get("AVL_BIN"))
    rf["variants"] = {}
    for name, change in FAMU_FSU_2011["variants"].items():
        part = "wing" if "semi_span_in" in change else "htail"
        d = {**FAMU_FSU_2011, part: {**FAMU_FSU_2011[part], **change}}
        rf["variants"][name] = physics_check(d, os.environ.get("AVL_BIN"))["ours"]
    (out / "famu_fsu_2011_physics_check.json").write_text(json.dumps(rf, indent=2) + "\n", encoding="utf-8")
    (out / "viper_physics_check.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(r, indent=2))
    if a.pdf:
        import hashlib
        img = prepare_viper_top_view(Path(a.pdf), out / "viper_top_256.png")
        res = assistant_on_viper(img, Path(a.unet) if a.unet else None)
        res["image_sha256"] = hashlib.sha256(img.read_bytes()).hexdigest()
        img.unlink()          # derived from the report's drawing: kept out of the repository
        (out / "viper_assistant.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v.get("static_margin_pct", v) if isinstance(v, dict) else v for k, v in res["runs"].items()}, indent=2))


if __name__ == "__main__":
    main()
