"""The whole assistant on real aircraft: their published shapes and parts lists, against the margin each team reports.

Aircraft: every one we have with one fuselage and an aft tail, published dimensions, and a parts list with positions.
VIPER, Duck Force One and Cornell 2021-22 come from iha.real_examples; the numbers of BRICK and Bell-Air were taken from their
reports on 22 December 2026, after the assistant's models were finished, and are used nowhere else. No model was trained or tuned on any of them.
Drawing: ours. The teams' drawings may not be redistributed, so the published dimensions are drawn once by the test set's
own renderer (sketch style, seed 0). This tests real shapes and real lists, not the style of real drawings; for that, see
results/multimodal_v1/real_drawings.json.
List: the team's table, converted to grams and centimetres from the nose, every listed position included.
Compared with: the static margin the team reports, and our physics on the published dimensions with the same list (what a
perfect reading of the drawing and the list would give).
The rule was written before any result: one drawing each, one run per model, every result kept. The first run answered 5 of the
11 lists (results/real_aircraft_v1/results_first_run.json): in the others the model left out a part whose name it does not know
and asked for it, or the gate refused the sketch. Since then iha.assistant uses the rule-based reader's numbers wherever the model
misreads a list of the documented form, which the rules read exactly, and says so; results.json is the run after that change.

Run: python -m iha.eval_real_aircraft --inputs        (only writes the drawings and lists)
     python -m iha.eval_real_aircraft                 (the assistant's model, weights/multimodal_final_seed0.pt)
     python -m iha.eval_real_aircraft --models A.pt B.pt C.pt
     python -m iha.eval_real_aircraft --lists         (what the text tower reads in each list)
     python -m iha.eval_real_aircraft --example       (the demo's aircraft, chosen by the saved results, into examples/real/)
"""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from iha.real_examples import (CG_SPECS, CORNELL_2122, DUCK_FORCE_ONE, IN, VIPER, VIPER_TEXT_M2_STRUCT_X, _shifted,
                               cg_stage, uav_from_report)

# BRICK, University of New South Wales (AIAA DBF 2024-25, "Top 3 design reports" PDF, pages of the PDF).
#   Three-view p. 48 (all stated there unless noted): wing span 72.00 in, leading edge 17.86 in behind the nose; chord 18.9
#   in from the area 9.45 ft2 of Table 5.1 (p. 36; the drawing's side plate is 18.59 in); horizontal tail 31.73 x 12.02 in,
#   leading edge 66.84 in; overall length 78.86 in; fuselage 4.72 in wide; fin 9.62 / 8.03 in, 13.70 in high. The tail is
#   about 1.9 in below the wing's chord line (measured on the front view; Table 5.6 says 5.8 in: a variant). Two motors on the
#   wing; plates at the wing tips, not modelled.
#   Table 5.6 (pp. 46-47): x in inches behind the wing's leading edge; our sums give the team's own CG within 0.02 in.
#   Table 5.1: static margin 17.4 / 22.4 / 17.0 % (missions 1-3), so a neutral point 8.81 in behind the leading edge.
BRICK = {
    "name": "UNSW BRICK", "source": "University of New South Wales, AIAA DBF 2024-25 top-3 design reports",
    "wing": {"x_le_root_in": 17.86, "root_chord_in": 18.9, "taper": 1.0, "semi_span_in": 36.0},
    "htail": {"x_le_in": 66.84, "chord_in": 12.02, "semi_span_in": 15.865, "z_above_wing_in": -1.9},
    "fin": {"x_le_in": 67.1, "root_chord_in": 9.62, "tip_chord_in": 8.03, "height_in": 13.70},
    "length_in": 78.86, "fuselage_width_in": 4.72,
    "team_np_in_behind_root_le": {"M1": 8.81, "M2": 8.81, "M3": 8.81},
}
_BRICK_STRUCTURE = {"wing": [(2.86, 1.97), (2.86, 1.97)], "htail": [(0.44, 47.52), (0.44, 47.52)], "vtail": [(0.28, 47.36)],
                    "fuselage": [(2.31, 6.89)]}
_BRICK_ITEMS = [("propellers", 0.38, -5.71), ("winglets", 0.90, 7.20), ("battery", 2.11, -8.07)]

# Bell-Air, University of California, Los Angeles (the same PDF).
#   Three-view p. 103: wing span 72.00 in, chords 11.41 / 9.73 in, tip leading edge 0.46 in behind the root's (measured);
#   horizontal tail 18.82 in, chords 6.86 / 5.22 in, tip leading edge 1.03 in behind the root's (measured); quarter-chord
#   points 33.12 in apart (ours: 33.1); length 48.13 in from the front of the fuselage; fuselage about 3.6 in wide. The wing's
#   leading edge is 7.1 in behind that front (side view; Tables 15 and 21 give 7.14), the tail's 41.0 in. The tail is about
#   1.6 in below the wing (side view). Fin 7.00 / 5.35 in, 8.67 in high.
#   Table 21 (p. 101): x in inches behind the nose. Wires, electronics, fasteners and glue (2.05 lb of 9.21) are "distributed
#   throughout the aircraft" without a position: they are left out here, which moves the CG 0.5 in forward of the team's.
#   Reported: neutral point 11.95 / 11.79 / 11.79 in behind the nose, static margin 15.0 % in every mission.
BELL_AIR = {
    "name": "UCLA Bell-Air", "source": "University of California, Los Angeles, AIAA DBF 2024-25 top-3 design reports",
    "wing": {"x_le_root_in": 7.1, "root_chord_in": 11.41, "taper": 9.73 / 11.41, "semi_span_in": 36.0, "x_le_tip_offset_in": 0.46},
    "htail": {"x_le_in": 41.04, "chord_in": 6.86, "tip_chord_in": 5.22, "semi_span_in": 9.41, "x_le_tip_offset_in": 1.03,
              "z_above_wing_in": -1.6},
    "fin": {"x_le_in": 41.13, "root_chord_in": 7.00, "tip_chord_in": 5.35, "height_in": 8.67},
    "length_in": 48.13, "fuselage_width_in": 3.6,
    "team_np_in_behind_root_le": {"M1": 11.95 - 7.1, "M2": 11.79 - 7.1, "M3": 11.79 - 7.1},
}
_BELL_STRUCTURE = {"wing": [(1.50, 8.64)], "htail": [(0.25, 42.26)], "vtail": [(0.14, 42.18)], "fuselage": [(0.65, 25.07)]}


def _bell_items(payload: float, x1: float) -> list:
    return ([("landing gear", 1.13, 10.29)] + ([("pylons and bottles", payload, 11.29)] if payload else []) +
            [("X-1 and release mechanism", x1, 11.29), ("motor and propeller", 1.50, -2.00), ("battery", 1.50, 5.75),
             ("speed controller", 0.26, 5.75), ("avionics battery", 0.13, 38.64)])


def _spec(aircraft, mission, datum, structure, items, total, source):
    return {"aircraft": aircraft, "mission": mission, "datum_in": datum, "mass_unit": "lbf", "x_unit": "in",
            "structure": structure, "items": items, "reported_total": total, "source": source}


NEW_SPECS = [
    _spec(BRICK, "M1", 17.86, _BRICK_STRUCTURE, _BRICK_ITEMS, (12.58, 5.53), "Table 5.6, datum: wing leading edge"),
    _spec(BRICK, "M2", 17.86, _BRICK_STRUCTURE, _BRICK_ITEMS + [("external tanks", 13.22, 3.48), ("X-1 glider", 0.12, 15.55),
          ("internal fuel tank", 22.96, 4.65)], (48.89, 4.59), "Table 5.6, datum: wing leading edge"),
    _spec(BRICK, "M3", 17.86, _BRICK_STRUCTURE, _BRICK_ITEMS + [("external tanks", 0.10, 3.48), ("X-1 glider", 0.12, 15.55)],
          (12.81, 5.61), "Table 5.6, datum: wing leading edge"),
    _spec(BELL_AIR, "M1", 0.0, _BELL_STRUCTURE, _bell_items(0.0, 0.10), (9.21, 10.36), "Table 21, datum: nose"),
    _spec(BELL_AIR, "M2", 0.0, _BELL_STRUCTURE, _bell_items(9.33, 0.29), (18.73, 10.20), "Table 21, datum: nose"),
    _spec(BELL_AIR, "M3", 0.0, _BELL_STRUCTURE, _bell_items(0.07, 0.29), (9.48, 10.20), "Table 21, datum: nose"),
]
# the static margin each team reports, % of the mean chord (two methods for VIPER); Cornell 2021-22 reports none
TEAM_MARGIN = {"VIPER M2": (17.8, 18.4), "Duck Force One M1": (21.8, 21.8), "Duck Force One M2": (20.0, 20.0),
               "UNSW BRICK M1": (17.4, 17.4), "UNSW BRICK M2": (22.4, 22.4), "UNSW BRICK M3": (17.0, 17.0),
               "UCLA Bell-Air M1": (15.0, 15.0), "UCLA Bell-Air M2": (15.0, 15.0), "UCLA Bell-Air M3": (15.0, 15.0)}
# the demo's aircraft is the one with the middle error of these three, whose lists place every part (rule of 22 December; one
# without an answer counts as the largest error)
DEMO_CANDIDATES = ("VIPER M2", "Duck Force One M1", "UNSW BRICK M1")
LOW_TAIL = " Low tail."          # all five aircraft have one; the assistant asks for this word in its answer


def cases() -> list[dict]:
    """Each aircraft and mission: the geometry in the list's frame (from the nose) and the list as the team would write it."""
    specs = CG_SPECS + NEW_SPECS
    out = [{"name": "VIPER M2", "aircraft": VIPER, "text": VIPER_TEXT_M2_STRUCT_X}]
    texts = cg_stage(specs)
    for sp in specs:
        d, xin = sp["aircraft"], {"in": 1.0, "m": 1 / IN}[sp["x_unit"]]
        rows = [x for lst in sp["structure"].values() for _, x in lst] + [x for _, _, x in sp["items"]]
        shift = max(0.0, 1.0 - min(sp["datum_in"] + x * xin for x in rows))      # as in cg_stage: no part ahead of the nose
        name = f"{d['name']} {sp['mission']}"
        out.append({"name": name, "aircraft": _shifted(d, shift), "text": texts[name]["text_with_positions"],
                    "team_cg_minus_list_pct_mac": texts[name]["team_total_minus_rows_pct_mac"]})
    return out


def slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def write_inputs(out: Path) -> list[dict]:
    """One drawing per aircraft and one text per mission, in out/inputs."""
    from iha.render import render
    d = out / "inputs"
    d.mkdir(parents=True, exist_ok=True)
    rows = cases()
    for r in rows:
        r["image"] = d / f"{slug(r['aircraft']['name'])}.png"
        render(uav_from_report(r["aircraft"]), "sketch", rng=np.random.default_rng(0))[0].save(r["image"])
        (d / f"{slug(r['name'])}.txt").write_text(r["text"] + "\n", encoding="utf-8")
    return rows


def physics(r: dict) -> dict:
    """Our margin on the published dimensions with the same list (nothing read from the drawing); the same with the typical
    tail height the assistant assumes and with a low tail's; and the neutral point next to the team's."""
    from iha.assistant import Z_BY_TYPE, Z_RATIO
    from iha.baselines import _cg
    from iha.geometry import structural_cg_positions
    from iha.physics import neutral_point
    from iha.text import parse
    d = r["aircraft"]
    u = uav_from_report(d)
    st = parse(r["text"])["struct"]
    cg, mac, arm = _cg(parse(r["text"]), structural_cg_positions(u)), u.wing.mac(), u.params["l_t"]
    at = lambda z: 100 * (neutral_point(replace(u, htail=replace(u.htail, z=z))) - cg) / mac
    out = {"margin_pct": at(u.htail.z), "margin_typical_height_pct": at(Z_RATIO * arm), "margin_low_tail_pct": at(Z_BY_TYPE["low"] * arm),
           "np_pct_mac": 100 * (neutral_point(u) - u.wing.x_le_mac()) / mac, "tail_height_over_arm": u.htail.z / arm,
           "aspect_ratio": u.span ** 2 / u.wing.area(),
           # next to the generator's 0.8-1.6 (wing) and 0.5-1.0 (tail): iha.physics.structural_masses
           "wing_kg_per_m2": st["wing"] / u.wing.area(), "tail_kg_per_m2": st["htail"] / u.htail.area()}
    team_np = d.get("team_np_in_behind_root_le", {}).get(r["name"].split()[-1])
    if team_np is not None:
        out["team_np_pct_mac"] = 100 * (team_np * IN + u.wing.x_le_root - u.wing.x_le_mac()) / mac
    return out


def read_lists(reader, rows: list[dict]) -> dict:
    """What the text tower alone reads in each list (with its drawing), against the exact rule-based reading."""
    from iha.text import parse
    key = lambda c: (round(1000 * c[0]), round(100 * c[1]))
    out, seen = {}, {}
    for r in rows:
        if r["image"] not in seen:
            seen[r["image"]] = reader.look(r["image"])
        a, b = reader.read(r["text"], seen[r["image"]]), parse(r["text"])
        mine, parts = [key(c) for c in a["comps"].values()], {k: key(c) for k, c in b["comps"].items()}
        near = lambda x, y, d: x is not None and abs(x - y) < d
        left = []
        for k, c in parts.items():
            if c in mine:
                mine.remove(c)
            else:
                left.append(k)
        out[r["name"]] = {"wingspan_right": near(a["span"], b["span"], 1e-3), "left_out": left, "parts": len(parts), "numbers_added": len(mine),
                          "structural_masses_right": all(near(a["struct"].get(k), v, 1e-4) for k, v in b["struct"].items()),
                          "structural_positions_right": all(near(a.get("struct_x", {}).get(k), v, 1e-3) for k, v in b["struct_x"].items())}
    return out


def off(margin: float | None, team: tuple | None) -> float | None:
    """How far a margin is from the team's (0 between its two values), in points of % MAC."""
    if margin is None or team is None:
        return None
    return margin - team[1] if margin > team[1] else margin - team[0] if margin < team[0] else 0.0


def answer(reader, gate, r: dict, extra: str = "") -> dict:
    from iha.assistant import assess
    a = assess(r["image"], r["text"] + extra, gate=gate, reader=reader)
    sm = 100 * a["static_margin"] if a.get("ok") else None
    return {"margin_pct": sm, "stable": a.get("stable"), "minus_team": off(sm, TEAM_MARGIN.get(r["name"])),
            "minus_physics": None if sm is None else sm - r["physics"]["margin_pct"], "warnings": a.get("conflicts"),
            "missing": a.get("missing"), "gate_failed": a.get("gate_failed"), "battery": a.get("battery"),
            "size_check": a.get("size_check"), "mac_m": a.get("mac_m"), "x_cg_m": a.get("x_cg_m"), "message": a["message"]}


def summary(rows: dict) -> dict:
    """Median absolute differences over every run, and per model the demo's aircraft by the rule."""
    out = {}
    for key in ("as_written", "low_tail"):
        for model in next(iter(rows.values()))[key]:
            got = {n: r[key][model] for n, r in rows.items()}
            med = lambda f: float(np.median([abs(g[f]) for g in got.values() if g[f] is not None])) if any(
                g[f] is not None for g in got.values()) else None
            out.setdefault(key, {})[model] = {
                "answered": sum(g["margin_pct"] is not None for g in got.values()), "of": len(got),
                "called_stable": sum(bool(g["stable"]) for g in got.values()),
                "median_abs_minus_team": med("minus_team"), "with_team_margin": sum(g["minus_team"] is not None for g in got.values()),
                "median_abs_minus_physics": med("minus_physics"), "with_a_warning": sum(bool(g["warnings"]) for g in got.values())}
    first = next(iter(rows["VIPER M2"]["as_written"]))
    # an unanswered aircraft counts as the largest error, as everywhere in this project
    d = {n: rows[n]["as_written"][first]["minus_team"] for n in DEMO_CANDIDATES}
    out["demo_aircraft"] = {"errors": d, "chosen": sorted(d, key=lambda n: float("inf") if d[n] is None else abs(d[n]))[len(d) // 2]}
    return out


# why the wingspan check disagrees with a right wingspan, where a report says so
WINGSPAN_NOTE = {"UNSW BRICK": "The team weighs the wing together with its two motors (Table 5.6), so it looks like a much larger wing."}


def write_example(results: Path, out: Path = Path("examples/real")) -> dict:
    """The demo's aircraft: its drawing, its list, and what its team reports."""
    saved = json.loads(results.read_text(encoding="utf-8"))
    name = saved["summary"]["demo_aircraft"]["chosen"]
    r = saved["aircraft"][name]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(r["drawing"], out / "uav_sketch.png")
    (out / "uav_text.txt").write_text(r["text"] + "\n", encoding="utf-8")
    truth = {"name": name, "source": r["source"], "team_static_margin_pct": r["team_margin_pct"],
             "our_physics_on_the_published_dimensions_pct": r["physics"]["margin_pct"],
             "drawing": "made by us from the published dimensions (sketch style, seed 0); the team's own drawing is not redistributed",
             "list": "the team's weight table, converted to grams and centimetres from the nose",
             "wingspan_check": WINGSPAN_NOTE.get(name.rsplit(" ", 1)[0], ""),
             "selection": {"rule": "of the three aircraft whose lists place every part, the one with the middle error against the team's margin; "
                                   "written before any result; one without an answer counts as the largest error", "errors_points": saved["summary"]["demo_aircraft"]["errors"]}}
    (out / "uav_truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    return truth


def main():
    from iha.assistant import MODEL_FILE, MODEL_GATE_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/real_aircraft_v1"))
    ap.add_argument("--models", type=Path, nargs="+", default=[MODEL_FILE])
    ap.add_argument("--inputs", action="store_true", help="only write the drawings and the lists")
    ap.add_argument("--lists", action="store_true", help="only what the text tower reads in the lists: list_reading.json")
    ap.add_argument("--example", action="store_true", help="only write the demo's aircraft to examples/real/, from the saved results")
    a = ap.parse_args()
    if a.example:
        print(json.dumps(write_example(a.out / "results.json"), indent=1))
        return
    rows = write_inputs(a.out)
    if a.inputs:
        print("\n".join(f"{r['name']}: {r['text']}" for r in rows))
        return
    from iha.gate import load_thresholds
    from iha.multimodal import MultimodalReader
    if a.lists:
        got = {m.stem: read_lists(MultimodalReader(m), rows) for m in a.models}
        (a.out / "list_reading.json").write_text(json.dumps(got, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(got, indent=1))
        return
    gate = load_thresholds(Path(MODEL_GATE_FILE))
    res = {r["name"]: {"source": r["aircraft"]["source"], "text": r["text"], "drawing": str(r["image"]), "team_margin_pct": TEAM_MARGIN.get(r["name"]),
                       "team_cg_minus_list_pct_mac": r.get("team_cg_minus_list_pct_mac"), "physics": r.setdefault("physics", physics(r)),
                       "as_written": {}, "low_tail": {}} for r in rows}
    for m in a.models:
        reader = MultimodalReader(m)
        for r in rows:
            res[r["name"]]["as_written"][m.stem] = answer(reader, gate, r)
            res[r["name"]]["low_tail"][m.stem] = answer(reader, gate, r, LOW_TAIL)
        del reader
    s = summary(res)
    (a.out / "results.json").write_text(json.dumps({"summary": s, "aircraft": res}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
