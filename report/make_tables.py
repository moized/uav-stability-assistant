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

    def row(label, runs, col, acc="stable_acc", fresh="-"):
        err = {sp: [r[sp][col]["sm_medae_pct_mac"] for r in runs] for sp in ("test", "ood")}
        return [label, _pm(err["test"]), _pm(err["ood"]), both(lambda sp: [r[sp][col][acc] for r in runs]), fresh]
    rows = [["**Two-tower CLIP (ours)**", _pm(_mm("test")), _pm(_mm("ood")),
             both(lambda sp: _mm(sp, field="stable_acc")), new("two_tower")],
            row("Image-only CLIP, same physics", dense, "clip_dense_vlm", "stable_acc_readable", new("dense_clip")),
            row("U-Net, same physics", simple, "hybrid_unet_vlm", fresh=new("unet")),
            row("Classical method (reads {:.0f} / {:.0f} %)".format(*(100 * simple[0][sp]["classical"]["coverage"] for sp in ("test", "ood"))),
                simple, "classical"),
            row("CLIP end to end, fine-tuned", tuned, "clip_finetuned"),
            row("CLIP end to end, frozen", simple, "end2end"),
            row("Drawing alone (CLIP, regression)", simple, "image_only"),
            row("List alone (boosted trees)", simple, "text_only"),
            row("Shuffled labels (blind control)", simple, "shuffled"),
            ["Always \"stable\" (base rate)", "-", "-", f"{100 * _base_rate('test'):.1f} / {100 * _base_rate('ood'):.1f}", "-"],
            row("True planform (upper bound)", simple, "oracle_geom")]
    return "| Method | Familiar shapes | Unseen shapes | \"Stable?\" right (%) | New aircraft |", rows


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
    rows = [row("**Two-tower CLIP: drawing and list, trained together**", _mm_exam("_redraw")),
            row("Trained without the margin's error", _mm_exam("_redraw_nomargin")),
            row("Trained on the dataset's own drawings only (seed 0; not chosen)", _mm_exam("")),
            row("One look at the drawing", part["one_look"]),
            row("One look, without the edge branch", part["no_edges"]),
            row("One look, measured in whole pixels", part["earlier_measurement"]),
            row("One look, without either", part["neither"]),
            row("Image-only CLIP; rules read the list (to beat)",
                [_load(f"results/clip_dense_v1/clip_dense_blocks8_seed{s}.json")["outer"]["sm_medae_pct_mac_vlm"] for s in range(3)])]
    return "| Trained on aspect ratio up to 10 | Median error on 10-12, by seed | Mean |", [r for r in rows if r[1]]


def t_mm_ablation():
    """The same trained model with one input withheld or replaced (means of three seeds)."""
    rows = [[label, _pm(_mm("test", k)), _pm(_mm("ood", k)), _mean_pct(_mm("ood", k, "stable_acc"))] for k, label in (
        ("vlm", "Drawing and list"), ("no_span", "Both, the wingspan missing (inferred from both)"),
        ("height_inferred", "Both, the tail height inferred, not assumed"),
        ("shuffled_text", "The drawing with another aircraft's list"),
        ("no_text", "The drawing alone (a typical centre of gravity)"),
        ("no_drawing", "The list alone (a typical planform)"),
        ("median_margin", "Neither: always the training median margin"))]
    named = _load(f"{MM}/error_sources.json")["splits"]
    rows[1:1] = [[label, _pm(named["test"][k]["median"]), _pm(named["ood"][k]["median"]), _mean_pct(named["ood"][k]["stable_acc"])] for k, label in (
        ("tail_named", "Both, the list naming the tail's type (added after the final test)"),)]
    return "| What the two-tower model is given | Familiar shapes (test) | Unseen shapes | \"Stable?\" right, unseen shapes |", rows


def t_mm_check():
    """Lists that contradict the drawing (means of three seeds), beside a simple rule: is the wing loading inside the
    range of the training aircraft? (seed 0)."""
    chk = {sp: [_load(f"{MM}/final_seed{s}.json")["splits"][sp]["check"] for s in range(3)] for sp in ("test", "ood")}
    rules = _load("results/clip_path_v1/conflict_test_sketch.json")["sources"]["clip_dense"]["either"]
    get = lambda kind, k: [_mean_pct([c[kind][k] for c in chk[sp]]) for sp in ("test", "ood")]
    med = lambda k: [f"{sum(c['span_mismatch'][k] for c in chk[sp]) / 3:.1f}" for sp in ("test", "ood")]
    rows = [["Wrong wingspan (x0.6 or x1.6) caught", *get("span_mismatch", "caught_by_either"), f"{100 * rules['recall_span_mismatch']:.1f} %"],
            ["Battery outside the fuselage caught", *get("battery_outside", "caught_by_either"), f"{100 * rules['recall_battery_outside']:.1f} %"],
            ["False alarms on correct lists", *[_mean_pct([c["false_alarm_either"] for c in chk[sp]]) for sp in ("test", "ood")],
             f"{100 * rules['false_alarm_rate']:.1f} %"],
            ["Median error if the wrong wingspan is believed (% MAC)", *med("median_error_as_written"), "-"],
            ["Median error with the wingspan inferred instead (% MAC)", *med("median_error_with_implied_span"), "-"]]
    return "| Lists that contradict the drawing | Two-tower CLIP, familiar shapes | Two-tower CLIP, unseen shapes | A wing-loading rule, familiar shapes |", rows


def t_mm_text():
    """Reading parts lists: CLIP's text tower (seed 0) and the rule-based readers, neither trained on these texts."""
    r = _load(f"{MM}/text_test_multimodal_final_seed0.json")
    cell = lambda d: f"{100 * d['values_right']:.1f} % / {100 * d['lists_all_right']:.1f} %"
    return ("| Parts lists (number) | CLIP's text tower: values right / whole lists right | Rules: values right / whole lists right |",
            [[f"{label} ({r[k]['lists']})", cell(r[k]["clip"]), cell(r[k]["rules"])] for k, label in (
                ("template", "The test split's template"), ("new names", "Part names never used in training, English and Turkish"),
                ("frozen free texts", "Free texts written for the rules, English and Turkish"))])


CONDITIONS = [("clean", "Clean"), ("lowres", "Down to 96 px and back"), ("rotate", "Rotation 15 degrees"), ("blur", "Blur, radius 2 px"),
              ("occlude", "15 % occluded"), ("noise", "Gaussian noise, sigma 25"), ("saltpepper", "Salt-and-pepper, 5 % of pixels")]


def t_mm_drawings():
    """Clean and corrupted test drawings (seed 0): the assistant's model, the image-only CLIP and the U-Net, each with its own gate
    calibrated by the same rule: median static-margin error with every drawing answered (an unreadable one counts as the largest
    error), and the share left without an answer (refused by the gate, or a planform that cannot be measured). JPEG compression
    and two more noise levels are in the result files."""
    two = _load(f"{MM}/robustness_test_sketch.json")["kinds"]
    clip = _load(f"{ONLY}/robustness_test_sketch.json")["kinds"]
    unet = _load("results/gate_v1/gate_eval_test_sketch.json")["conditions"]
    cell = lambda c: f"{c['sm_medae_pct_mac']:.1f}; {_share(c['no_answer_share'])}"
    rows = []
    for k, label in CONDITIONS:
        u = unet[k]
        none = u["rejected"] + u["accepted"]["n_no_answer"] / u["all"]["n"]
        rows.append([label, cell(two[k]), cell(clip[k]), f"{u['all']['sm_medae_pct_mac']:.1f}; {_share(none)}"])
    return "| Test drawings, seed 0: median error; no answer | Two-tower CLIP | Image-only CLIP | U-Net |", rows


def t_mm_real():
    """The nine real top views: chord and neutral-point errors of the assistant's model, the image-only CLIP and the
    U-Net, with the decision of the first two readers' own gates (the U-Net's gate refuses all nine)."""
    two = _load(f"{MM}/real_drawings.json")
    dense = _load(f"{ONLY}/real_drawings_gate.json")
    unet = _load("results/real_v4/perception_dr.json")
    err = lambda r: "not read" if r is None else f"{r['mac_error_pct']:+.0f} %, {r['np_error_pct_mac']:+.1f}"
    gate = lambda r: "refused" if r["gate_failed"] else "passed"
    rows = []
    for group, note in (("earlier", ""), ("heldout", "*")):                    # *: played no part in designing the technical style
        for name, r in two[group].items():
            if name.startswith("_"):
                continue
            d = dense[group][name]
            rows.append([name.replace("UCSD ", "") + note, err(r["clip_multimodal"]), gate(r), err(d["clip_dense"]), gate(d),
                         err(unet[group][name]["unet_old"]["unet"])])
    return ("| Real drawing | Two-tower CLIP: MAC, NP error | Its gate | Image-only CLIP: MAC, NP error | Its gate | "
            "U-Net: MAC, NP error |"), rows


def t_mm_items():
    """The other evaluation items (test split, seed 0) with each reader in the assistant's place."""
    gates = [_load(f"{MM}/gate_thresholds.json"), _load(f"{ONLY}/gate_thresholds.json"), _load("results/gate_v1/thresholds.json")]
    advice = [_load(f"{MM}/system_test_sketch_clip_multimodal_vlm.json"), _load(f"{ONLY}/system_test_sketch_clip_dense_vlm.json"),
              _load("results/system_v2/system_test_sketch_unet_vlm.json")]
    use = [_load(f"{MM}/resources_sketch.json")["paths"]["clip_multimodal"], _load(f"{ONLY}/resources_sketch.json")["paths"]["clip_dense"],
           _load("results/resources_v1/resources_sketch.json")["paths"]["hybrid"]]
    a, b, c = (u["models"] for u in use)
    rows = [["Clean validation drawings refused by the gate (its calibration)", *(_share(g["clean_rejected_fraction"]) for g in gates)],
            ["True margin in the 5-25 % band after the battery advice",
             *(f"{100 * s['success_in_band']:.1f} % {_ci(s['success_in_band_95ci'], 100)}" for s in advice)],
            ["Distance to the 10 % target, median / P90 (% MAC)",
             *(f"{s['target_error_median_pct_mac']:.1f} / {s['target_error_p90_pct_mac']:.1f}" for s in advice)],
            ["\"Fits in the fuselage\" answer right", *(f"{100 * s['fits_agreement']:.1f} %" for s in advice)],
            ["Reader parameters (weights file)", f"{a['params'] / 1e6:.1f} M ({a['file_mib']:.0f} MiB)",
             f"{b['dense_params'] / 1e6:.1f} M ({b['dense_file_mib']:.0f} MiB)", f"{c['unet_params'] / 1e6:.2f} M ({c['unet_file_mib']:.1f} MiB)"],
            ["Peak memory of the whole assistant (MiB)", *(f"{u['peak_mib_after_queries']:.0f}" for u in use)],
            ["Time per query, P50 / P95 (ms)", *(f"{u['query_ms']['p50']:.0f} / {u['query_ms']['p95']:.0f}" for u in use)]]
    return "| Item (test split, seed 0) | Two-tower CLIP | Image-only CLIP | U-Net |", rows


def t_mm_sources():
    """The final test's readings with one thing at a time put right (iha.eval_multimodal --what sources)."""
    d = _load(f"{MM}/error_sources.json")["splits"]
    cell = lambda sp, k: f"{sum(d[sp][k]['median']) / 3:.2f} ({sum(d[sp][k]['low']) / 3:.2f} / {sum(d[sp][k]['t_tail']) / 3:.2f})"
    return ("| The final test's readings, one thing put right | Familiar shapes: all (low tails / T-tails) | Unseen shapes: all (low tails / T-tails) |",
            [[label, cell("test", k), cell("ood", k)] for k, label in (
                ("as_read", "As answered (a typical tail height)"), ("tail_named", "The list names the type of the tail"),
                ("true_height", "The tail's true height"), ("true_wing", "The wing's true numbers"),
                ("true_tailplane", "The horizontal tail's true numbers"), ("true_planform", "The whole planform true, the typical tail height"))])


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
    return "| Aircraft (team, DBF year) | Team's tool | Team | Ours, VLM | Ours, AVL |", rows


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
    return ("| Real aircraft (missions) | Static margin, the team's | Our physics on the published sizes | The assistant | With \"low tail\" "
            "in the list | Wingspan check |"), rows


REPORT_TABLES = (t_mm_exam, t_methods, t_mm_ablation, t_mm_check, t_mm_text, t_mm_drawings, t_mm_real, t_mm_items, t_mm_sources, t_physics,
                 t_real_aircraft)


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
