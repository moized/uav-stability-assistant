"""The numeric tables of report/report.md, rebuilt from the saved result files (no number is typed by hand). `--check` compares
each one, cell by cell, with the report's table of the same header. Row labels and the teams' tool names are presentation.

Run: python report/make_tables.py --check report/report.md
     python report/make_tables.py                             # print the tables
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MM = "results/multimodal_v1"                        # the assistant's model
ONLY = "results/clip_path_v1"                       # the image-only CLIP in its place
SIMPLE = {0: "results/baselines_v3", 1: "results/baselines_v3_seed1", 2: "results/baselines_v3_seed2"}


def _load(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _ci(v: list | None, scale: float = 1.0, nd: int = 1) -> str:
    return f"[{v[0] * scale:.{nd}f}, {v[1] * scale:.{nd}f}]" if v else ""


def _share(x: float) -> str:
    return "100 %" if x == 1.0 else f"{100 * x:.1f} %"


def _base_rate(split: str) -> float:
    """Share of stable aircraft (true static margin > 0) among the records of the saved per-item predictions."""
    with open(ROOT / f"{SIMPLE[0]}/predictions_{split}_sketch.csv", newline="") as fh:
        sm = [float(r["static_margin"]) for r in csv.DictReader(fh)]
    return sum(s > 0 for s in sm) / len(sm)


def _mm(split: str, key: str = "vlm", field: str = "median") -> list[float]:
    return [_load(f"{MM}/final_seed{s}.json")["splits"][split]["errors"][key][field] for s in range(3)]


def _nd(v: list[float]) -> int:
    """Decimals of a row of errors: two below 10 % MAC, one above."""
    return 1 if sum(v) / len(v) >= 10 else 2


def _pm(v: list[float]) -> str:
    """Mean ± standard deviation over the seeds; a value that no seed changes (at the printed decimals) stands alone."""
    nd = _nd(v)
    spread = f"{st.stdev(v):.{nd}f}"
    return f"{st.mean(v):.{nd}f}" + (f" ± {spread}" if float(spread) else "")


def _mean_pct(v: list[float]) -> str:
    return f"{100 * sum(v) / len(v):.1f} %"


def _fresh(model: str, split: str) -> list[float]:
    """Medians by seed on the newly generated aircraft (iha.eval_fresh)."""
    return [e["median"] for e in _load("results/fresh_v1/summary.json")["splits"][split]["errors"][model]]


def t_methods():
    """The assistant's model against existing methods on the same records: three seeds each (a value that no seed changes stands
    alone), and the newly generated aircraft for the three that read a planform with a learned reader."""
    dense = [_load(f"results/clip_dense_final_v1/summary_sketch_seed{s}.json")["splits"] for s in range(3)]
    tuned = [_load(f"results/clip_ft_v2/summary_sketch_seed{s}.json")["splits"] for s in range(3)]
    simple = [{sp: _load(f"{SIMPLE[s]}/summary_{sp}_sketch.json")["methods"] for sp in ("test", "ood")} for s in range(3)]
    both = lambda f: " / ".join(f"{100 * st.mean(f(sp)):.1f}" for sp in ("test", "ood"))
    new = lambda m: " / ".join(f"{st.mean(_fresh(m, sp)):.2f}" for sp in ("test", "ood"))
    fine = _load("results/finer_clip_v1/final_summary.json")
    finer = lambda test, sp, k="finer_clip_and_rules": [r[k] for r in fine[test][sp]["runs"]]

    def row(label, runs, col, acc="stable_acc", fresh="-"):
        err = {sp: [r[sp][col]["sm_medae_pct_mac"] for r in runs] for sp in ("test", "ood")}
        return [label, _pm(err["test"]), _pm(err["ood"]), both(lambda sp: [r[sp][col][acc] for r in runs]), fresh]
    rows = [["**Our model: drawing and list**", _pm(_mm("test")), _pm(_mm("ood")),
             both(lambda sp: _mm(sp, field="stable_acc")), new("two_tower")],
            row("CLIP + rules, same physics", dense, "clip_dense_vlm", "stable_acc_readable", new("dense_clip")),
            ["Finer CLIP + rules, same physics", _pm(finer("final", "test")), _pm(finer("final", "ood")), both(lambda sp: finer("final", sp, "stable_acc")),
             " / ".join(f"{st.mean(finer('fresh', sp)):.2f}" for sp in ("test", "ood"))],
            row("U-Net + rules, same physics", simple, "hybrid_unet_vlm", fresh=new("unet")),
            row("Classical image processing + rules (reads {:.0f} / {:.0f} %)".format(*(100 * simple[0][sp]["classical"]["coverage"] for sp in ("test", "ood"))),
                simple, "classical"),
            row("CLIP end to end, fine-tuned", tuned, "clip_finetuned"),
            row("CLIP end to end, frozen", simple, "end2end"),
            row("Trained on the drawing only (CLIP, regression)", simple, "image_only"),
            row("Trained on the list only (boosted trees)", simple, "text_only"),
            row("Trained on shuffled labels (blind control)", simple, "shuffled"),
            ["Always \"stable\"", "-", "-", f"{100 * _base_rate('test'):.1f} / {100 * _base_rate('ood'):.1f}", "-"]]
    return "| Method | Familiar shapes | Unseen shapes | \"Stable?\" right, familiar / unseen (%) | Fresh aircraft, familiar / unseen |", rows


def _mm_exam(tag: str, key: str = "vlm") -> list[float]:
    out = []
    for s in range(3):
        f = f"{MM}/range_seed{s}{tag}.json"
        if (ROOT / f).is_file():
            out.append(_load(f)["splits"]["outer"]["errors"][key]["median"])
    return out


def t_mm_exam():
    """The exam of claim 2 (trained up to aspect ratio 10, scored on 10-12, 840 records of training aircraft): the model, the
    same trained differently, the same with a part of its image side taken out at use time, and the value to beat."""
    part = _load(f"{MM}/image_parts.json")["errors"]

    def row(label, v):
        return [label, " / ".join(f"{x:.2f}" for x in v), f"{st.mean(v):.2f}" if len(v) == 3 else "-"]
    only = [_load(f"results/clip_dense_v1/clip_dense_blocks8_seed{s}.json")["outer"]["sm_medae_pct_mac_vlm"] for s in range(3)]
    rows = [row("**Our model: drawing and list, trained together**", _mm_exam("_redraw")),
            row("CLIP + rules (the one to beat)", only),
            row("Finer CLIP + rules (the drawing read as finely as in our model)", [r["finer_clip_and_rules"] for r in _load("results/finer_clip_v1/summary.json")["runs"]]),
            row("Our model, trained without the margin's error", _mm_exam("_redraw_nomargin")),
            row("Our model, measuring each drawing only once", part["one_look"]),
            row("... only once, and without the network that sharpens the edges", part["no_edges"]),
            row("... only once, and counting whole pixels", part["earlier_measurement"]),
            row("... only once, and without both", part["neither"])]
    return "| Exam: trained on shorter wings, tested on longer ones | Error in the three runs | Mean |", [r for r in rows if r[1]]


def t_mm_ablation():
    """The same trained model with one input withheld or replaced (means of three seeds)."""
    rows = [[label, _pm(_mm("test", k)), _pm(_mm("ood", k)), _mean_pct(_mm("ood", k, "stable_acc"))] for k, label in (
        ("vlm", "**Drawing and list**"), ("no_text", "The list taken away"), ("no_drawing", "The drawing taken away"),
        ("shuffled_text", "Another aircraft's list instead of its own"), ("median_margin", "Nothing (constant guess)"),
        ("no_span", "The wingspan taken out of the list"))]
    named = _load(f"{MM}/error_sources.json")["splits"]
    rows.append(["The type of the tail added to the list", _pm(named["test"]["tail_named"]["median"]), _pm(named["ood"]["tail_named"]["median"]),
                 _mean_pct(named["ood"]["tail_named"]["stable_acc"])])
    return "| What the model gets | Familiar shapes | Unseen shapes | \"Stable?\" right, unseen shapes |", rows


def t_one_input():
    """One input with a perfect reading (iha.eval_one_input), against both inputs read by the model."""
    d = _load("results/one_input_v1/summary.json")
    one = lambda k: [f"{d['one_input'][k]['median_error'][sp]:.1f}" for sp in ("test", "ood")]
    rows = [["Only the drawing, read perfectly", *one("only the drawing, read perfectly")], ["Only the list, read perfectly", *one("only the list, read perfectly")],
            ["Nothing (constant guess)", *(f"{d['constant'][sp]:.1f}" for sp in ("test", "ood"))], ["**Both, as our model reads them**", _pm(_mm("test")), _pm(_mm("ood"))]]
    return "| What a method is given | Familiar shapes | Unseen shapes |", rows


def t_mm_check():
    """Lists that contradict the drawing (means of three seeds), beside a simple rule: is the wing loading inside the
    range of the training aircraft? (seed 0)."""
    chk = {sp: [_load(f"{MM}/final_seed{s}.json")["splits"][sp]["check"] for s in range(3)] for sp in ("test", "ood")}
    rules = _load("results/clip_path_v1/conflict_test_sketch.json")["sources"]["clip_dense"]["either"]
    get = lambda kind, k: [_mean_pct([c[kind][k] for c in chk[sp]]) for sp in ("test", "ood")]
    med = lambda k: [f"{sum(c['span_mismatch'][k] for c in chk[sp]) / 3:.1f}" for sp in ("test", "ood")]
    rows = [["Wrong wingspan (0.6 or 1.6 times the true one) found", *get("span_mismatch", "caught_by_either"), f"{100 * rules['recall_span_mismatch']:.1f} %"],
            ["Battery outside the fuselage found", *get("battery_outside", "caught_by_either"), f"{100 * rules['recall_battery_outside']:.1f} %"],
            ["False alarms on correct lists", *[_mean_pct([c["false_alarm_either"] for c in chk[sp]]) for sp in ("test", "ood")],
             f"{100 * rules['false_alarm_rate']:.1f} %"],
            ["Error of the margin if the wrong wingspan is believed", *med("median_error_as_written"), "-"],
            ["Error of the margin with the estimated wingspan instead", *med("median_error_with_implied_span"), "-"]]
    return "| Lists with a mistake | Our model, familiar shapes | Our model, unseen shapes | A simple rule (wing loading), familiar shapes |", rows


def t_mm_text():
    """Reading parts lists: CLIP's text tower (seed 0) and the rule-based readers, neither trained on these texts."""
    r = _load(f"{MM}/text_test_multimodal_final_seed0.json")
    cell = lambda d: f"{100 * d['values_right']:.1f} % / {100 * d['lists_all_right']:.1f} %"
    return ("| Parts lists (number) | Our model: values right / whole lists right | Rules: values right / whole lists right |",
            [[f"{label} ({r[k]['lists']})", cell(r[k]["clip"]), cell(r[k]["rules"])] for k, label in (
                ("template", "The template of the test data"), ("new names", "Part names never used in training, English and Turkish"),
                ("one sentence with commas", "Everything in one sentence, with commas"),
                ("frozen free texts", "Free texts, English and Turkish"))])


CONDITIONS = [("clean", "Clean"), ("lowres", "Low resolution (96 px)"), ("rotate", "Turned by 15 degrees"), ("blur", "Blurred (2 px)"),
              ("noise", "Noise (sigma 25)"), ("saltpepper", "Salt and pepper (5 %)"), ("occlude", "15 % hidden")]


def t_mm_drawings():
    """Clean and damaged test drawings read by the assistant's model (seed 0): median static-margin error with every drawing
    answered (an unreadable one counts as the largest error), and the share left without an answer (refused by the gate, or a
    planform that cannot be measured). JPEG compression and two more noise levels are in the result file, the image-only CLIP
    and the U-Net on the same drawings in results/clip_path_v1/ and results/gate_v1/."""
    kinds = _load(f"{MM}/robustness_test_sketch.json")["kinds"]
    return ("| Test drawings | " + " | ".join(label for _, label in CONDITIONS) + " |",
            [["Error", *(f"{kinds[k]['sm_medae_pct_mac']:.1f}" for k, _ in CONDITIONS)],
             ["No answer", *(_share(kinds[k]["no_answer_share"]) for k, _ in CONDITIONS)]])


def t_mm_real():
    """The nine real top views read by the assistant's model: chord and neutral-point errors and the gate's decision (the
    image-only CLIP and the U-Net on the same drawings: results/clip_path_v1/real_drawings_gate.json, results/real_v4/)."""
    two, rows = _load(f"{MM}/real_drawings.json"), []
    for group, note in (("earlier", ""), ("heldout", "*")):                    # *: played no part in designing the technical style
        for name, r in two[group].items():
            if not name.startswith("_"):
                e = r["clip_multimodal"]
                rows.append([name.replace("UCSD ", "") + note, f"{e['mac_error_pct']:+.0f} %", f"{e['np_error_pct_mac']:+.1f}",
                             "refused" if r["gate_failed"] else "passed"])
    return "| Real drawing | Error of the chord | Error of the neutral point, points | Quality gate |", rows


def t_mm_items():
    """The other evaluation items of the assistant with its model (test split, seed 0)."""
    s = _load(f"{MM}/system_test_sketch_clip_multimodal_vlm.json")
    u = _load(f"{MM}/resources_sketch.json")["paths"]["clip_multimodal"]
    with open(ROOT / f"{MM}/system_test_sketch_clip_multimodal_vlm.csv", newline="") as fh:
        cases = list(csv.DictReader(fh))
    usable = sum(c["in_band_after"] == c["fits_true"] == "True" for c in cases)
    rows = [["The battery fits at the advised place, and the true margin is then 5-25 points", f"{usable} of {len(cases)} ({100 * usable / len(cases):.1f} %)"],
            ["The computed place, inside or outside the fuselage, gives 5-25 points", f"{100 * s['success_in_band']:.1f} % {_ci(s['success_in_band_95ci'], 100)}"],
            ["Distance from the wanted 10 points, median / 90th percentile", f"{s['target_error_median_pct_mac']:.1f} / {s['target_error_p90_pct_mac']:.1f} points"],
            ["\"Does the battery fit in the fuselage?\" answered right", f"{100 * s['fits_agreement']:.1f} %"],
            ["Clean validation drawings refused by the quality gate", _share(_load(f"{MM}/gate_thresholds.json")["clean_rejected_fraction"])],
            ["Time per answer on a CPU, P50 / P95", f"{u['query_ms']['p50']:.0f} / {u['query_ms']['p95']:.0f} ms"],
            ["Peak memory of the whole assistant", f"{u['peak_mib_after_queries']:.0f} MiB"],
            ["Model parameters (weights file)", f"{u['models']['params'] / 1e6:.1f} M ({u['models']['file_mib']:.0f} MiB)"]]
    return "| The assistant on the test data | Value |", rows


def t_mm_sources():
    """The final test's readings with one thing at a time put right (iha.eval_multimodal --what sources)."""
    d = _load(f"{MM}/error_sources.json")["splits"]
    cell = lambda sp, k: f"{sum(d[sp][k]['median']) / 3:.2f}"
    return ("| One thing replaced by the truth | Familiar shapes | Unseen shapes |",
            [[label, cell("test", k), cell("ood", k)] for k, label in (
                ("as_read", "Nothing (the assistant's answer)"), ("tail_named", "The type of the tail, named in the list"),
                ("true_height", "The height of the tail"), ("true_wing", "The wing"),
                ("true_tailplane", "The horizontal tail"), ("true_planform", "The whole shape seen from above"))])


# (label, the team's tool as the report names it, result file, entry in a multi-aircraft file, reported values in
# order, suffix, VLM variant shown in brackets)
PHYSICS_ROWS = [
    ("VIPER (Embry-Riddle, 2024-25)", "SURFACES / DATCOM", "results/real_v2/viper_physics_check.json", None,
     ("SURFACES", "DATCOM"), "", None),
    ("AirHERCULES (FAMU-FSU, 2010-11)", "Tornado (no fuselage)", "results/real_v2/famu_fsu_2011_physics_check.json",
     None, None, "", None),
    ("Duck Force One (Cornell, 2025-26)", "XFLR5", "results/real_v3/physics_stage.json", "Duck Force One",
     ("XFLR5 M1", "XFLR5 M2", "XFLR5 M3"), " (M1 / M2 / M3)", None),
    ("Prototype 1 (UC San Diego, 2016-17)", "XFLR5", "results/real_v3/physics_stage.json", "UCSD Prototype 1",
     None, "", None),
    ("XE-23 (Cornell, 2022-23)", "XFLR5", "results/real_v2/cornell_xe23_physics_check.json", None, None, "", None),
    ("Tritonado (UC San Diego, 2017-18)", "XFLR5", "results/real_v3/physics_stage.json", "Tritonado", None, "", None),
    ("IJSRED glider (2026 paper)", "XFLR5 (no fuselage)", "results/real_v3/physics_stage.json", "IJSRED glider",
     None, "", None),
    ("Ursa Major (Cornell, 2023-24)", "XFLR5 (no fuselage)", "results/real_v3/physics_stage.json", "Ursa Major",
     None, "", ("tail arm from Table 5.1.2 (38.0 in)", "with the table's tail arm")),
]
VLM, AVL = "VLM (AeroSandbox)", "AVL 3.52"


def _num(v: float) -> str:
    """A team value as the team gave it: whole percentages stay whole (AirHERCULES: 33 % + 18 %)."""
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}"


def t_physics():
    rows = []
    for label, tool, path, entry, keys, suffix, variant in PHYSICS_ROWS:
        d = _load(path)
        if entry is None:                       # one aircraft per file (results/real_v2)
            reported, ours = d["reported"]["np_pct_mac"], {k: v["np_pct_mac"] for k, v in d["ours"].items()}
            variants = {k: {s: x["np_pct_mac"] for s, x in v.items()} for k, v in d.get("variants", {}).items()}
        else:                                   # several aircraft per file (results/real_v3)
            d = d[entry]
            reported, ours, variants = d["reported_np_pct_mac"], d["ours_np_pct_mac"], d.get("variants", {})
        team = " / ".join(_num(reported[k]) for k in (keys or list(reported)))
        vlm = f"{ours[VLM]:.1f}" + (f" ({variants[variant[0]][VLM]:.1f} {variant[1]})" if variant else "")
        rows.append([label, tool, team + suffix, vlm, f"{ours[AVL]:.1f}"])
    return "| Aircraft (team, year) | Team's tool | Team's value | Ours (VLM) | Ours (AVL) |", rows


def t_real_aircraft():
    """The whole assistant (seed 0) on five real aircraft: the published sizes drawn by us, their teams' eleven parts lists."""
    rows, groups = [], {}
    for name, r in _load("results/real_aircraft_v1/results.json")["aircraft"].items():
        groups.setdefault(name.rsplit(" ", 1)[0], []).append((name.rsplit(" ", 1)[1], r))
    first = lambda r, key: next(iter(r[key].values()))
    def cells(rs, f):
        v = [f(r) for _, r in rs]
        return v[0] if len(set(v)) == 1 else " / ".join(v)
    answer = lambda key: lambda r: "refused by the gate" if first(r, key)["gate_failed"] else (
        "asks" if first(r, key)["margin_pct"] is None else f"{first(r, key)['margin_pct']:.1f}")
    def span(r):
        c = first(r, "as_written")["size_check"]
        return "-" if c is None else "agrees" if c["agrees"] else f"false alarm ({100 * c['implied_span_m']:.0f} cm)"
    for name, rs in groups.items():
        team = lambda r: "-" if r["team_margin_pct"] is None else f"{r['team_margin_pct'][0]:.1f}" + (
            "" if r["team_margin_pct"][0] == r["team_margin_pct"][1] else f"-{r['team_margin_pct'][1]:.1f}")
        rows.append([f"{name} ({' / '.join(m for m, _ in rs)})", cells(rs, team), cells(rs, lambda r: f"{r['physics']['margin_pct']:.1f}"),
                     cells(rs, answer("as_written")), cells(rs, answer("low_tail")), cells(rs, span)])
    return ("| Real aircraft (missions) | Team's margin | Our physics, published sizes | The assistant | The same, \"low tail\" "
            "in the list | Wingspan check |"), rows


DRAW = "results/drawer_v1"                          # drawing a UAV from a request, and correcting one


def t_drawn():
    """UAVs drawn from 300 test lists: the drawer and three simple alternatives behind the same selection by physics. A drawing counts when the
    margin is 10 ± 1 %, the battery lies inside the fuselage and every written mass is usual for the drawn size."""
    a, b, c = (_load(f"{DRAW}/{n}.json")["table"] for n in ("a1_test", "a2_test", "a2_ood"))
    rows = [[label, f"{a[k]['best']['ok']:.1f} %", f"{a[k]['first']['ok']:.1f} %", f"{b[k]['best']['overlap']:.0f} %", f"{c[k]['best']['overlap']:.0f} %"] for k, label in (
        ("drawer", "**The drawer**"), ("nearest training list", "The most similar training aircraft"), ("random training aircraft", "Random training aircraft"),
        ("drawer, another request", "The drawer, given another request"))]
    return ("| Where the drafts come from | Right, chosen from 48 drafts | Right, first draft | Overlap with the true aircraft, familiar shapes | Overlap, unseen shapes |", rows)


REPORT_TABLES = (t_mm_exam, t_methods, t_one_input, t_mm_ablation, t_mm_check, t_mm_text, t_mm_drawings, t_mm_real, t_mm_items, t_mm_sources, t_physics,
                 t_real_aircraft, t_drawn)


def report_tables() -> list[tuple[str, list[list[str]]]]:
    return [f() for f in REPORT_TABLES]


def _md(head: str, rows: list[list[str]]) -> str:
    return (head + "\n|" + "---|" * (head.count("|") - 1) + "\n"
            + "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n")


def tables_in(path) -> dict[str, list[list[str]]]:
    """Every Markdown table of a file: header line -> rows of stripped cells."""
    lines, out, i = Path(path).read_text(encoding="utf-8").split("\n"), {}, 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|-"):
            head, i, rows = lines[i].strip(), i + 2, []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            out[head] = rows
        else:
            i += 1
    return out


def check(report) -> list[str]:
    """Differences between the report's numeric tables and the tables rebuilt from the results (empty: all match)."""
    found, problems = tables_in(report), []
    for head, rows in report_tables():
        if head not in found:
            problems.append(f"not in the report: {head}")
            continue
        if len(found[head]) != len(rows):
            problems.append(f"{head}: {len(found[head])} rows in the report, {len(rows)} from the results")
        for want, have in zip(rows, found[head]):
            if want != have:
                problems.append(f"{head}\n  report:  | {' | '.join(have)} |\n  results: | {' | '.join(want)} |")
    return problems


def main():
    ap = argparse.ArgumentParser(description="The report's numeric tables, from the saved results.")
    ap.add_argument("--check", metavar="REPORT", default=None,
                    help="compare the numeric tables of REPORT with the results; exit 1 on any difference")
    a = ap.parse_args()
    if a.check is None:
        print("\n".join(_md(head, rows) for head, rows in report_tables()))
        return
    problems = check(a.check)
    print("\n".join(problems))
    print(f"{len(REPORT_TABLES)} numeric tables of {a.check} checked against the results: {len(problems)} difference(s)")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
