"""Report tables from saved result files only (no numbers typed by hand).

Reads the summaries written by iha.baselines, iha.eval_system, iha.eval_perception and iha.eval_conflict and
writes Markdown tables to report/tables.md (or --out).

Run: python report/make_tables.py --baselines results/baselines_v3/summary_test_sketch.json \
        results/baselines_v3/summary_ood_sketch.json --system results/system_v2/system_test_sketch_unet_vlm.json \
        --clip-ft results/clip_ft_v2/summary_sketch_seed0.json --out report/tables.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = [("shuffled", "Shuffled control (text model, permuted labels)"),
         ("text_only", "Text only (gradient boosting)"),
         ("image_only", "Image only (CLIP + ridge)"),
         ("end2end_no_image", "End-to-end MLP without the image (ablation)"),
         ("end2end_no_text", "End-to-end MLP without the text (ablation)"),
         ("end2end", "End-to-end (CLIP + text -> MLP)"),
         ("classical", "Classical image processing + formula"),
         ("hybrid_unet", "Hybrid: U-Net + formula"),
         ("hybrid_unet_vlm", "Hybrid: U-Net + VLM"),
         ("oracle_geom", "Oracle geometry + VLM (upper bound)")]


def _ci(v: list | None, scale: float = 1.0, nd: int = 1) -> str:
    return f"[{v[0] * scale:.{nd}f}, {v[1] * scale:.{nd}f}]" if v else ""


def _ft_row(ft: dict, split: str) -> str | None:
    """The fine-tuned end-to-end model of iha.clip_finetune (same records; no intervals or timing saved)."""
    r = (ft.get("splits", {}).get(split) or {}).get("clip_finetuned")
    if r is None:
        return None
    return (f"| End-to-end, fine-tuned encoder (seed {ft['seed']}) | 100.0 | {r['sm_mae_pct_mac']:.1f} | "
            f"{r['sm_medae_pct_mac']:.1f} | {100 * r['stable_acc']:.1f} | | |")


def baselines_table(summary: dict, ft: dict | None = None) -> str:
    m = summary["methods"]
    head = (f"Split `{summary['split']}`, style `{summary['style']}`, n = {summary['n']}, seed {summary['seed']}. "
            "Errors in % of the mean aerodynamic chord; accuracies in %; 95 % bootstrap confidence intervals over whole geometries (cluster bootstrap).\n\n"
            "| Method | Coverage | SM error, mean [95 % CI] | SM error, median | Stable? acc. [95 % CI] | "
            "Band acc. [95 % CI] | Latency P50 / P95 (ms) |\n|---|---|---|---|---|---|---|\n")
    rows = []
    for key, name in ORDER:
        if key not in m:
            continue
        r = m[key]
        lat = (f"{r['latency_ms_p50']:.1f} / {r['latency_ms_p95']:.1f}" if r.get("latency_ms_p50") is not None
               else "")
        rows.append(f"| {name} | {100 * r['coverage']:.1f} | {r['sm_mae_pct_mac']:.1f} {_ci(r['sm_mae_95ci'])} | "
                    f"{r['sm_medae_pct_mac']:.1f} | {100 * r['stable_acc']:.1f} {_ci(r['stable_acc_95ci'], 100)} | "
                    f"{100 * r['band_acc']:.1f} {_ci(r['band_acc_95ci'], 100)} | {lat} |")
        if key == "end2end" and ft is not None:
            row = _ft_row(ft, summary["split"])
            if row:
                rows.append(row)
    return head + "\n".join(rows) + "\n"


def system_table(s: dict) -> str:
    return ("| Perception / solver | n | Advice computed | True margin in 5-25 % after the advice [95 % CI] | "
            "Already in band before | Error to the 10 % target, median / P90 (% MAC) | Fits-in-fuselage agreement |"
            " Latency P50 / P95 (ms) |\n|---|---|---|---|---|---|---|---|\n"
            f"| {s['perception']} / {s['solver']} | {s['n']} | {100 * s['coverage']:.1f} % | "
            f"{100 * s['success_in_band']:.1f} % {_ci(s['success_in_band_95ci'], 100)} | "
            f"{100 * s['already_in_band_before']:.1f} % | {s['target_error_median_pct_mac']:.1f} / "
            f"{s['target_error_p90_pct_mac']:.1f} | {100 * s['fits_agreement']:.1f} % | "
            f"{s['latency_ms_p50']:.0f} / {s['latency_ms_p95']:.0f} |\n")


# ----------------------------------------------------------------------------------------------------------------
# The numeric tables of report/report.md, rebuilt from the saved results. `--check report/report.md` compares each
# one, cell by cell, with the report's table of the same header. Row labels and the teams' tool names are
# presentation; every number is read from a result file in the repository.
# ----------------------------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]


def _load(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _base_rate(split: str) -> float:
    """Share of stable aircraft (true static margin > 0) among the records of the saved per-item predictions."""
    import csv
    with open(ROOT / f"results/baselines_v3/predictions_{split}_sketch.csv", newline="") as fh:
        sm = [float(r["static_margin"]) for r in csv.DictReader(fh)]
    return sum(s > 0 for s in sm) / len(sm)


def _acc(r: dict, ci: bool = False) -> str:
    return f"{100 * r['stable_acc']:.1f} %" + (f" {_ci(r['stable_acc_95ci'], 100)}" if ci else "")


def t_test_split():
    m = _load("results/baselines_v3/summary_test_sketch.json")["methods"]
    ft = _load("results/clip_ft_v2/summary_sketch_seed0.json")["splits"]["test"]["clip_finetuned"]

    def row(label, r, ci=False, lat=True):
        mean = f"{r['sm_mae_pct_mac']:.1f}" + (f" {_ci(r['sm_mae_95ci'])}" if ci else "")
        return [label, mean, f"{r['sm_medae_pct_mac']:.1f}", _acc(r, ci),
                f"{r['latency_ms_p50']:.0f} ms" if lat else "-"]
    return ('| Method | SM error, mean | SM error, median | "Stable?" accuracy | Latency P50 |',
            [row("Shuffled control", m["shuffled"], lat=False), row("Text only", m["text_only"], lat=False),
             row("Image only", m["image_only"]), row("End-to-end (image + text)", m["end2end"], ci=True),
             row("End-to-end, fine-tuned encoder", ft, lat=False),
             row(f"Classical + formula (coverage {100 * m['classical']['coverage']:.1f} %)", m["classical"]),
             row("Hybrid U-Net + formula", m["hybrid_unet"], ci=True),
             row("Hybrid U-Net + VLM", m["hybrid_unet_vlm"], ci=True), row("Oracle geometry + VLM", m["oracle_geom"])])


def t_ood_split():
    m = _load("results/baselines_v3/summary_ood_sketch.json")["methods"]
    ft = _load("results/clip_ft_v2/summary_sketch_seed0.json")["splits"]["ood"]["clip_finetuned"]

    def row(label, r, ci=False):
        return [label, f"{r['sm_medae_pct_mac']:.1f}", _acc(r, ci)]
    return ('| Method | SM error, median | "Stable?" accuracy |',
            [['Base rate (always "stable")', "-", f"{100 * _base_rate('ood'):.1f} %"],
             row("Text only", m["text_only"]), row("Image only", m["image_only"]),
             row("End-to-end", m["end2end"], ci=True), row("End-to-end, fine-tuned encoder", ft),
             row("Hybrid U-Net + VLM", m["hybrid_unet_vlm"], ci=True),
             row("Hybrid U-Net + formula", m["hybrid_unet"], ci=True), row("Oracle geometry + VLM", m["oracle_geom"])])


def t_claim():
    """The comparison behind the design (claim I2): every method on the same records, seed 0, familiar and unseen shapes."""
    m = {sp: _load(f"results/baselines_v3/summary_{sp}_sketch.json")["methods"] for sp in ("test", "ood")}
    ft = _load("results/clip_ft_v2/summary_sketch_seed0.json")["splits"]
    r = {sp: {**m[sp], "ft": ft[sp]["clip_finetuned"]} for sp in m}
    cell = lambda q: [f"{q['sm_medae_pct_mac']:.1f}", _acc(q)]
    rows = [["Always \"stable\" (base rate)", "-", f"{100 * _base_rate('test'):.1f} %", "-", f"{100 * _base_rate('ood'):.1f} %"]]
    for k, label in (("shuffled", "Shuffled labels (blind control)"), ("text_only", "Text only (boosted trees)"), ("image_only", "Drawing only (CLIP and ridge regression)"),
                     ("end2end", "CLIP end to end, frozen"), ("ft", "CLIP end to end, fine-tuned"), ("classical", "Classical image processing and formula"),
                     ("hybrid_unet_vlm", "Explicit planform (U-Net) and VLM"), ("oracle_geom", "True planform and VLM (upper bound)")):
        note = f" (reads {100 * m['test'][k]['coverage']:.0f} / {100 * m['ood'][k]['coverage']:.0f} %)" if k == "classical" else ""
        rows.append([label + note, *cell(r["test"][k]), *(cell(r["ood"][k]) if k in r["ood"] else ["-", "-"])])
    return ("| Seed 0; the list read by rules | Familiar shapes: median error | \"Stable?\" right | Unseen shapes: median error | \"Stable?\" right |"), rows


def t_mapping():
    s = _load("results/mapping_v2/mapping_sketch.json")["splits"]
    rows = []
    for perc, plabel in (("true", "True"), ("unet", "U-Net")):
        for split, slabel in (("test", "test"), ("ood", "out of distribution")):
            d = s[split][perc]
            rows.append([f"{plabel} planform, {slabel}", f"{d['vlm']['sm_medae_pct_mac']:.2f}",
                         f"{d['formula']['sm_medae_pct_mac']:.2f}",
                         f"{d['learned_np']['sm_medae_pct_mac']:.2f} ± {d['learned_np']['sm_medae_sd']:.2f}",
                         f"{d['learned_sm']['sm_medae_pct_mac']:.2f} ± {d['learned_sm']['sm_medae_sd']:.2f}"])
    return "| Perception, split | VLM | Formula | Learned NP | Learned margin |", rows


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


def t_cg():
    v = _load("results/real_v2/viper_physics_check.json")["cg_check"]
    cg = _load("results/real_v3/cg_stage.json")

    def pair(name, key, nd):
        return f"{cg[name + ' M1'][key]:+.{nd}f} / {cg[name + ' M2'][key]:+.{nd}f}"
    rows = [["VIPER, M2", f"{v['error_all_positions_pct_mac']:+.2f}", f"{v['error_shape_based_pct_mac']:+.1f}"]]
    for name in ("Duck Force One", "Cornell 2021-22"):
        rows.append([f"{name}, M1 / M2", pair(name, "ours_positions_from_table_pct_mac_error", 2),
                     pair(name, "ours_shape_based_pct_mac_error", 1)])
    return "| Aircraft, mission | Positions from the table | Structural positions estimated from the shape |", rows


PERCEPTION_ROWS = [("Prototype 1 (grey fill, no ribs)", "UCSD Prototype 1"), ("Tritonado (grey fill, no ribs)", "Tritonado"),
                   ("TLAR (outline, no ribs)", "TLAR"), ("Duck Force One (ribs)", "Duck Force One"),
                   ("Ursa Major (ribs, dimension lines left)", "Ursa Major"), ("VIPER (ribs)", "VIPER")]


def _reading(r: dict | None) -> str:
    # "failed": no planform found (Ursa Major), or a degenerate one whose neutral point lies more than one mean
    # chord away (TLAR, classical: MAC 94 % too small, neutral point off by about 1200 % MAC)
    if r is None or abs(r["np_error_pct_mac"]) > 100:
        return "failed"
    return f"{r['mac_error_pct']:+.0f} %, {r['np_error_pct_mac']:+.1f}"


def t_perception():
    p = _load("results/real_v3/perception_stage.json")
    rows = [[label, _reading(p[k]["read"]["unet"]), _reading(p[k]["read"].get("classical")),
             "rejected" if p[k]["gate"]["failed"] else "accepted"] for label, k in PERCEPTION_ROWS]
    return "| Drawing | U-Net: MAC error, NP error | Classical: MAC error, NP error | Gate on the U-Net reading |", rows


ROBUSTNESS_ROWS = [("noise", "Gaussian noise, sigma 25/255"), ("blur", "Blur, radius 2 px"),
                   ("lowres", "Down to 96 px and back"), ("rotate", "Rotation 15 degrees"),
                   ("occlude", "15 % of the image occluded"), ("jpeg", "JPEG quality 10")]


def t_robustness():
    clean = _load("results/baselines_v3/summary_test_sketch.json")["methods"]
    kinds = _load("results/robustness_v2/robustness_test_sketch.json")["kinds"]

    def cell(r, coverage=False):
        return (f"{r['sm_medae_pct_mac']:.1f} ({100 * r['stable_acc']:.1f} %"
                + (f", {100 * r['coverage']:.0f} %)" if coverage else ")"))

    def row(label, m):
        return [label, cell(m["image_only"]), cell(m["end2end"]), cell(m["classical"], True),
                cell(m["hybrid_unet"]), cell(m["hybrid_unet_vlm"])]
    return ("| Corruption | Image only | End-to-end | Classical (coverage) | Hybrid U-Net + formula | Hybrid U-Net + VLM |",
            [row("None", clean)] + [row(label, kinds[k]) for k, label in ROBUSTNESS_ROWS])


GATE_ROWS = [("clean", "Clean"), ("jpeg", "JPEG quality 10"), ("lowres", "Down to 96 px and back"),
             ("rotate", "Rotation 15 degrees"), ("blur", "Blur, radius 2 px"), ("occlude", "15 % occluded")]


def t_gate():
    c = _load("results/gate_v1/gate_eval_test_sketch.json")["conditions"]

    def refused(d, ci=False):
        txt = "100 %" if d["rejected"] == 1.0 else f"{100 * d['rejected']:.1f} %"
        return txt + (f" {_ci(d['rejected_95ci'], 100)}" if ci else "")

    def err(d, nd=2):
        return "-" if not d["n"] else f"{d['sm_medae_pct_mac']:.{nd}f}"
    rows = [[label, refused(c[k], ci=k == "clean"), err(c[k]["accepted"]), err(c[k]["rejected_records"])]
            for k, label in GATE_ROWS]
    noise = [c[k] for k in ("noise15", "noise", "noise40")]
    rows.append(["Gaussian noise, sigma 15 / 25 / 40",
                 "100 %" if all(d["rejected"] == 1.0 for d in noise) else " / ".join(refused(d) for d in noise),
                 " / ".join(err(d["accepted"], 1) for d in noise) if any(d["accepted"]["n"] for d in noise) else "-",
                 " / ".join(err(d["rejected_records"], 1) for d in noise)])
    sp = c["saltpepper"]
    rows.append(["Salt-and-pepper, 5 % of pixels (not seen in design)", refused(sp), err(sp["accepted"], 1),
                 err(sp["rejected_records"], 1)])
    return "| Drawing | Refused | Error, answered | Error, refused |", rows


def t_clip_reader():
    """CLIP as the hybrid path's planform reader, every design tried (decisions 35, 47-49) and the chosen one with
    twice the training aircraft (decision 50), against the U-Net."""
    import statistics as st
    ft = "results/clip_ft_hybrid_v1/summary_sketch_seed{s}{tag}.json"

    def cells(values: dict) -> list[str]:
        out = []
        for split in ("test", "ood"):
            v = values[split]
            txt = f"{st.mean(v):.2f} ± {st.stdev(v):.2f}"
            out.append(txt if split == "test" else txt + " (" + " / ".join(f"{x:.2f}" for x in v) + ")")
        return out

    def outer(name: str) -> str:
        return f"{_load(f'results/range_split_v1/{name}_seed0.json')['outer']['sm_medae_pct_mac_vlm']:.2f}"

    fz = _load("results/clip_hybrid_v2/summary_sketch.json")["splits"]
    frozen = {sp: [fz[sp]["per_seed"][s]["clip_hybrid_vlm"]["sm_medae_pct_mac"] for s in ("0", "1", "2")]
              for sp in ("test", "ood")}
    runs = {tag: {sp: [_load(ft.format(s=s, tag=tag))["splits"][sp][col]["sm_medae_pct_mac"] for s in range(3)]
                  for sp in ("test", "ood")}
            for tag, col in (("", "clip_ft_hybrid_vlm"), ("_pooled_blocks8_epochs30", "clip_ft_hybrid_vlm"))}
    unet = {sp: [_load(ft.format(s=s, tag=""))["splits"][sp]["hybrid_unet_vlm"]["sm_medae_pct_mac"] for s in range(3)]
            for sp in ("test", "ood")}
    # Decision 50, final step: the same reader trained on the training records of both datasets (2800 aircraft; the
    # U-Net is not retrained). Its range check is the data-amount curve's run with twice the aircraft (1960).
    x2 = "results/clip_ft_hybrid_x2_v1/summary_sketch_seed{s}_pooled_blocks8_epochs30.json"
    twice = {sp: [_load(x2.format(s=s))["splits"][sp]["clip_ft_hybrid_vlm"]["sm_medae_pct_mac"] for s in range(3)]
             for sp in ("test", "ood")}
    curve = _load("results/data_curve_v1/clip_pooled_blocks8_n1960_seed0.json")
    assert curve["n_inner"] == 1960
    # Decision 51: three techniques from the literature, measured on the real splits after the selection at the
    # student's request (a description, not a selection); the last column is their range check, seed 0
    m51 = "results/clip_methods_v1/summary_sketch_seed{s}_{tag}.json"
    lit = {tag: {sp: [_load(m51.format(s=s, tag=tag))["splits"][sp]["clip_ft_hybrid_vlm"]["sm_medae_pct_mac"]
                      for s in range(3)] for sp in ("test", "ood")}
           for tag in ("pooled_blocks8_epochs30_lpft", "pooled_blocks8_epochs30_lpft_wise0.5", "attn_blocks8_epochs30")}
    rs0 = {"lpft": _load("results/clip_methods_v1/clip_pooled_blocks8_lpft_seed0.json"),
           "attn": _load("results/clip_methods_v1/clip_attn_blocks8_seed0.json")}
    rows = [["Frozen CLIP and an MLP", *cells(frozen), "-"],
            ["CLIP, last 4 blocks fine-tuned", *cells(runs[""]), outer("clip_pooled_blocks4")],
            ["CLIP, head on the patch tokens", "-", "-", outer("clip_tokens_blocks4")],
            ["CLIP, last 8 blocks fine-tuned (chosen)", *cells(runs["_pooled_blocks8_epochs30"]),
             outer("clip_pooled_blocks8")],
            ["The same, twice the training aircraft", *cells(twice),
             f"{curve['outer']['sm_medae_pct_mac_vlm']:.2f}"],
            ["LP-FT (measured after the selection)", *cells(lit["pooled_blocks8_epochs30_lpft"]),
             f"{rs0['lpft']['outer']['sm_medae_pct_mac_vlm']:.2f}"],
            ["WiSE-FT, alpha 0.5 (measured after the selection)",
             *cells(lit["pooled_blocks8_epochs30_lpft_wise0.5"]),
             f"{rs0['lpft']['wise']['0.5']['sm_medae_pct_mac_vlm']:.2f}"],
            ["Attention pooling head (measured after the selection)", *cells(lit["attn_blocks8_epochs30"]),
             f"{rs0['attn']['outer']['sm_medae_pct_mac_vlm']:.2f}"],
            ["Dense CLIP reader (after the experiment freeze)", *cells(_dense_final()), f"{_dense_range()[0]:.2f}"],
            ["U-Net (reference reader without CLIP)", *cells(unet), outer("unet")]]
    return ("| Planform reader of the hybrid path | Familiar shapes (test), 3 seeds | Unseen shapes, 3 seeds (by seed) | "
            "Aspect ratio 10-12, seed 0 |"), rows


def _dense_final(col: str = "clip_dense_vlm") -> dict:
    """Decision 54: the dense CLIP reader's final test (all training geometries, scored once), median static-margin
    error per seed on the test and out-of-distribution splits; col picks a reader paired on the same records."""
    f = "results/clip_dense_final_v1/summary_sketch_seed{s}.json"
    return {sp: [_load(f.format(s=s))["splits"][sp][col]["sm_medae_pct_mac"] for s in range(3)]
            for sp in ("test", "ood")}


def _dense_range(name: str = "results/clip_dense_v1/clip_dense_blocks8_seed{s}.json",
                 key: str = "sm_medae_pct_mac_vlm") -> list[float]:
    """Median static-margin error on the range split's outer part (aspect ratio 10-12), seeds 0-2."""
    out = []
    for s in range(3):
        r = _load(name.format(s=s))
        out.append(r["outer"][key] if "outer" in r and isinstance(r["outer"], dict) else r[key])
    return out


def t_dense_final():
    """The dense reader's final test by seed, paired with the scalar reader and the U-Net path on the
    same records (each seed's three readers trained with that seed)."""
    rows = []
    for label, col in (("Scalar CLIP reader (last 8 blocks)", "clip_scalar_reader_vlm"),
                       ("Dense CLIP reader", "clip_dense_vlm"), ("U-Net", "hybrid_unet_vlm")):
        v = _dense_final(col)
        rows.append([label, " / ".join(f"{x:.2f}" for x in v["test"]), " / ".join(f"{x:.2f}" for x in v["ood"])])
    return "| Reader, final synthetic test | Familiar shapes (test), by seed | Unseen shapes, by seed |", rows


def t_dense_range():
    """The readers tried after the experiment freeze on the range split (trained on aspect ratio up to 10,
    scored on the 840 records with aspect ratio 10-12), with the scalar reader and the U-Net for reference."""
    import statistics as st

    def row(label, v):
        return [label, " / ".join(f"{x:.2f}" for x in v), f"{st.mean(v):.2f}"]
    scalar = [_load(f"results/range_split_v1/clip_pooled_blocks8_seed{s}.json" if s == 0 else
                    f"results/data_curve_v1/clip_pooled_blocks8_n980_seed{s}.json")["outer"]["sm_medae_pct_mac_vlm"]
              for s in range(3)]
    rows = [row("Scalar CLIP reader, last 8 blocks (chosen before the freeze)", scalar),
            row("Dense CLIP reader (selected)", _dense_range()),
            row("Dense, nose-to-tail compression of half the drawings",
                _dense_range("results/clip_dense_v2/clip_dense_blocks8_compress0.75_seed{s}.json")),
            row("Landmark reader (14 corner points)",
                _dense_range("results/clip_landmarks_v1/clip_landmarks_blocks8_seed{s}.json")),
            row("Dense and landmark readers combined, no training",
                _dense_range("results/clip_two_readers_v1/clip_two_readers_seed{s}.json", "sm_medae_pct_mac_vlm"))]
    unet = _load("results/range_split_v1/unet_seed0.json")["outer"]["sm_medae_pct_mac_vlm"]
    rows.append(["U-Net (reference, seed 0 only)", f"{unet:.2f}", "-"])
    return "| Reader, trained on aspect ratio up to 10 | Error on aspect ratio 10-12, by seed | Mean |", rows


def t_data_curve():
    """Decision 50: the 8-block CLIP reader trained on more aircraft, the range fixed (aspect ratio up to 10); the
    exam is always the 420 held-out training geometries with aspect ratio 10-12."""
    import statistics as st
    rows = []
    for n in (245, 490, 980, 1960):
        rs = [_load(f"results/data_curve_v1/clip_pooled_blocks8_n{n}_seed{s}.json") for s in range(3)]
        assert all(r["n_inner"] == n for r in rs), n
        err = [r["outer"]["sm_medae_pct_mac_vlm"] for r in rs]
        mac = [r["outer"]["mac_rel_error_median_pct"] for r in rs]
        extra = rs[0]["n_extra_used"]
        assert all(r["n_extra_used"] == extra for r in rs), n      # the same nested set for every seed
        label = f"{n}" + (f" ({extra} of them new, same range)" if extra else "")
        rows.append([label, " / ".join(f"{x:.2f}" for x in err), f"{st.mean(err):.2f} ± {st.stdev(err):.2f}",
                     f"{st.mean(mac):.1f} %"])
    return ("| Training aircraft, aspect ratio up to 10 | Error on aspect ratio 10-12, by seed | Mean ± SD | "
            "Chord (MAC) error, mean of seeds |"), rows


def t_methods():
    """Decision 51: techniques from the literature on the CLIP reader, chosen on the range split of decision 49 only
    (trained on aspect ratio up to 10, scored on 10-12); a final test only for one lower in every seed."""
    import statistics as st
    base = [_load(f"results/data_curve_v1/clip_pooled_blocks8_n980_seed{s}.json")["outer"]["sm_medae_pct_mac_vlm"]
            for s in range(3)]
    lpft = [_load(f"results/clip_methods_v1/clip_pooled_blocks8_lpft_seed{s}.json") for s in range(3)]
    attn = [_load(f"results/clip_methods_v1/clip_attn_blocks8_seed{s}.json") for s in range(3)]
    rows = []
    for label, v, compare in (
            ("CLIP, last 8 blocks fine-tuned (chosen)", base, False),
            ("LP-FT: the head trained on the frozen tower first", [r["outer"]["sm_medae_pct_mac_vlm"] for r in lpft], True),
            ("WiSE-FT: halfway between that start and the end (alpha 0.5)",
             [r["wise"]["0.5"]["sm_medae_pct_mac_vlm"] for r in lpft], True),
            ("Attention pooling over the patch tokens (as in AstroCLIP)",
             [r["outer"]["sm_medae_pct_mac_vlm"] for r in attn], True),
            ("For reference: the head alone on the frozen tower (alpha 0)",
             [r["wise"]["0.0"]["sm_medae_pct_mac_vlm"] for r in lpft], False)):
        better = ("yes" if all(x < b for x, b in zip(v, base)) else
                  f"no ({sum(x < b for x, b in zip(v, base))} of 3)") if compare else "-"
        rows.append([label, " / ".join(f"{x:.2f}" for x in v), f"{st.mean(v):.2f} ± {st.stdev(v):.2f}", better])
    return ("| CLIP reader, trained on aspect ratio up to 10 | Error on aspect ratio 10-12, by seed | Mean ± SD | "
            "Lower than the chosen reader in every seed? |"), rows


CLIP_PATH = "results/clip_path_v1"
CLIP_PATH_ROWS = [("clean", "Clean"), ("jpeg", "JPEG quality 10"), ("lowres", "Down to 96 px and back"),
                  ("rotate", "Rotation 15 degrees"), ("blur", "Blur, radius 2 px"), ("occlude", "15 % occluded"),
                  ("noise15", "Gaussian noise, sigma 15"), ("noise", "Gaussian noise, sigma 25"),
                  ("noise40", "Gaussian noise, sigma 40"), ("saltpepper", "Salt-and-pepper, 5 % of pixels")]


def _share(x: float) -> str:
    return "100 %" if x == 1.0 else f"{100 * x:.1f} %"


def t_clip_path_items():
    """Decision 56: the course's other evaluation items with the dense CLIP reader as the assistant's perception,
    beside the U-Net's (test split, seed 0; the advice and the conflict rules without the gate, as for the U-Net).
    The report shows them beside the two-tower model's in t_mm_items."""
    cg, ug = _load(f"{CLIP_PATH}/gate_thresholds.json"), _load("results/gate_v1/thresholds.json")
    cs, us = (_load(f"{CLIP_PATH}/system_test_sketch_clip_dense_vlm.json"),
              _load("results/system_v2/system_test_sketch_unet_vlm.json"))
    cc = _load(f"{CLIP_PATH}/conflict_test_sketch.json")["sources"]["clip_dense"]["either"]
    uc = _load("results/conflict_v2/conflict_test_sketch.json")["sources"]["unet"]["either"]
    cr = _load(f"{CLIP_PATH}/resources_sketch.json")["paths"]["clip_dense"]
    ur = _load("results/resources_v1/resources_sketch.json")["paths"]["hybrid"]

    def both(f):
        return [f(cs), f(us)]
    rows = [["Clean validation drawings refused by the gate (its calibration)", _share(cg["clean_rejected_fraction"]),
             _share(ug["clean_rejected_fraction"])],
            ["True margin in the 5-25 % band after the battery advice",
             *both(lambda s: f"{100 * s['success_in_band']:.1f} % {_ci(s['success_in_band_95ci'], 100)}")],
            ["Distance to the 10 % target, median / P90 (% MAC)",
             *both(lambda s: f"{s['target_error_median_pct_mac']:.1f} / {s['target_error_p90_pct_mac']:.1f}")],
            ["\"Fits in the fuselage\" answer right", *both(lambda s: f"{100 * s['fits_agreement']:.1f} %")],
            ["Battery outside the fuselage caught", f"{100 * cc['recall_battery_outside']:.1f} %",
             f"{100 * uc['recall_battery_outside']:.1f} %"],
            ["Wrong wingspan caught", f"{100 * cc['recall_span_mismatch']:.1f} %",
             f"{100 * uc['recall_span_mismatch']:.1f} %"],
            ["False alarms on clean records", f"{100 * cc['false_alarm_rate']:.1f} %",
             f"{100 * uc['false_alarm_rate']:.1f} %"],
            ["Reader parameters (weights file)",
             f"{cr['models']['dense_params'] / 1e6:.1f} M ({cr['models']['dense_file_mib']:.0f} MiB)",
             f"{ur['models']['unet_params'] / 1e6:.2f} M ({ur['models']['unet_file_mib']:.1f} MiB)"],
            ["Peak memory of the whole assistant (MiB)", f"{cr['peak_mib_after_queries']:.0f}",
             f"{ur['peak_mib_after_queries']:.0f}"],
            ["Time per query, P50 / P95 (ms)", f"{cr['query_ms']['p50']:.0f} / {cr['query_ms']['p95']:.0f}",
             f"{ur['query_ms']['p50']:.0f} / {ur['query_ms']['p95']:.0f}"]]
    return "| Item (test split, seed 0) | Dense CLIP reader | U-Net |", rows


MM = "results/multimodal_v1"                        # decision 58: the two-tower model


def _mm(split: str, key: str = "vlm", field: str = "median") -> list[float]:
    return [_load(f"{MM}/final_seed{s}.json")["splits"][split]["errors"][key][field] for s in range(3)]


def _nd(v: list[float]) -> int:
    """Decimals of a row of errors: two below 10 % MAC, one above."""
    return 1 if sum(v) / len(v) >= 10 else 2


def _pm(v: list[float]) -> str:
    """Mean ± standard deviation over the seeds; a value that no seed changes (at the printed decimals) stands alone."""
    import statistics as st
    nd = _nd(v)
    spread = f"{st.stdev(v):.{nd}f}"
    return f"{st.mean(v):.{nd}f}" + (f" ± {spread}" if float(spread) else "")


def _by_seed(v: list[float]) -> str:
    return _pm(v) + " (" + " / ".join(f"{x:.{_nd(v)}f}" for x in v) + ")"


def _mean_pct(v: list[float]) -> str:
    return f"{100 * sum(v) / len(v):.1f} %"


def _fresh(model: str, split: str) -> list[float]:
    """Medians by seed on the newly generated aircraft (iha.eval_fresh)."""
    return [e["median"] for e in _load("results/fresh_v1/summary.json")["splits"][split]["errors"][model]]


def t_mm_main():
    """The assistant's model against the earlier readers and paths: the same records, three seeds each (final test), and the
    newly generated aircraft for the three that read a planform."""
    dense = [_load(f"results/clip_dense_final_v1/summary_sketch_seed{s}.json")["splits"] for s in range(3)]

    def old(col, acc):
        err = {sp: [d[sp][col]["sm_medae_pct_mac"] for d in dense] for sp in ("test", "ood")}
        return [_pm(err["test"]), _by_seed(err["ood"]), _mean_pct([d["ood"][col][acc] for d in dense])]
    new = lambda m: [_pm(_fresh(m, "test")), _pm(_fresh(m, "ood"))]
    rows = [["Two-tower CLIP: drawing and list, trained together (the assistant's model)", _pm(_mm("test")), _by_seed(_mm("ood")),
             _mean_pct(_mm("ood", field="stable_acc")), *new("two_tower")],
            ["Dense CLIP reader: drawing; list by rules", *old("clip_dense_vlm", "stable_acc_readable"), *new("dense_clip")],
            ["U-Net: drawing; list by rules", *old("hybrid_unet_vlm", "stable_acc"), *new("unet")],
            ["CLIP end to end, fine-tuned: drawing; numbers by rules; no physics", *old("end2end_finetuned", "stable_acc"), "-", "-"],
            ["CLIP end to end, frozen: drawing; numbers by rules; no physics", *old("end2end_frozen", "stable_acc"), "-", "-"]]
    return ("| Model and what reads the inputs | Familiar shapes (test) | Unseen shapes (by seed) | \"Stable?\" right, unseen shapes | "
            "New aircraft, familiar | New aircraft, unseen |"), rows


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
    """Lists that contradict the drawing (means of three seeds), beside the rules this check replaces (seed 0)."""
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
    return "| Lists that contradict the drawing | Two-tower CLIP, familiar shapes | Two-tower CLIP, unseen shapes | Earlier rules, familiar shapes |", rows


def t_mm_text():
    """Reading parts lists: CLIP's text tower (seed 0) and the rule-based readers, neither trained on these texts."""
    r = _load(f"{MM}/text_test_multimodal_final_seed0.json")
    cell = lambda d: f"{100 * d['values_right']:.1f} % / {100 * d['lists_all_right']:.1f} %"
    return ("| Parts lists (number) | CLIP's text tower: values right / whole lists right | Rules: values right / whole lists right |",
            [[f"{label} ({r[k]['lists']})", cell(r[k]["clip"]), cell(r[k]["rules"])] for k, label in (
                ("template", "The test split's template"), ("new names", "Part names never used in training, English and Turkish"),
                ("frozen free texts", "Free texts written earlier for the rules, English and Turkish"))])


MM_CHOSEN = "_redraw"                               # decision 58's rule on seed 0: the design with the lower exam error
MM_OTHER = {"_redraw": ("", "the dataset's own drawings only"), "": ("_redraw", "training aircraft redrawn")}[MM_CHOSEN]


def _mm_exam(tag: str, key: str = "vlm") -> list[float]:
    out = []
    for s in range(3):
        f = f"{MM}/range_seed{s}{tag}.json"
        if (ROOT / f).is_file():
            out.append(_load(f)["splits"]["outer"]["errors"][key]["median"])
    return out


def t_mm_exam():
    """The exam of criterion M (trained up to aspect ratio 10, scored on 10-12, 840 records of training aircraft): the model, the
    same trained differently, the same with a part of its image side taken out at use time, and the value to beat."""
    import statistics as st
    part = _load(f"{MM}/image_parts.json")["errors"]

    def row(label, v):
        return [label, " / ".join(f"{x:.2f}" for x in v), f"{st.mean(v):.2f}" if len(v) == 3 else "-"]
    rows = [row("**Two-tower CLIP: drawing and list, trained together**", _mm_exam(MM_CHOSEN)),
            row("Trained without the margin's error", _mm_exam(MM_CHOSEN + "_nomargin")),
            row(f"Trained on {MM_OTHER[1]} (seed 0; not chosen)", _mm_exam(MM_OTHER[0])),
            row("One look at the drawing", part["one_look"]),
            row("One look, without the edge branch", part["no_edges"]),
            row("One look, measured in whole pixels", part["earlier_measurement"]),
            row("One look, without either", part["neither"]),
            row("Dense CLIP reader: drawing only, list by rules (to beat)", _dense_range())]
    return "| Trained on aspect ratio up to 10 | Median error on 10-12, by seed | Mean |", [r for r in rows if r[1]]


def t_mm_sources():
    """The final test's readings with one thing at a time put right (iha.eval_multimodal --what sources)."""
    d = _load(f"{MM}/error_sources.json")["splits"]
    cell = lambda sp, k: f"{sum(d[sp][k]['median']) / 3:.2f} ({sum(d[sp][k]['low']) / 3:.2f} / {sum(d[sp][k]['t_tail']) / 3:.2f})"
    return ("| The final test's readings, one thing put right | Familiar shapes: all (low tails / T-tails) | Unseen shapes: all (low tails / T-tails) |",
            [[label, cell("test", k), cell("ood", k)] for k, label in (
                ("as_read", "As answered (a typical tail height)"), ("tail_named", "The list names the type of the tail"),
                ("true_height", "The tail's true height"), ("true_wing", "The wing's true numbers"),
                ("true_tailplane", "The horizontal tail's true numbers"), ("true_planform", "The whole planform true, the typical tail height"))])


def t_mm_drawings():
    """Clean and corrupted test drawings (seed 0): the assistant's model beside the two earlier readers, each with its
    own gate calibrated by the same rule: median static-margin error with every drawing answered (an unreadable one
    counts as the largest error), and the share left without an answer (refused by the gate, or a planform that cannot
    be measured). The U-Net's values are those of the gate table (results/gate_v1)."""
    two = _load(f"{MM}/robustness_test_sketch.json")["kinds"]
    clip = _load(f"{CLIP_PATH}/robustness_test_sketch.json")["kinds"]
    unet = _load("results/gate_v1/gate_eval_test_sketch.json")["conditions"]
    cell = lambda c: f"{c['sm_medae_pct_mac']:.1f}; {_share(c['no_answer_share'])}"
    rows = []
    for k, label in CLIP_PATH_ROWS:
        if k in ("jpeg", "noise15", "noise40"):                                # close to their neighbours; in the results file
            continue
        u = unet[k]
        none = u["rejected"] + u["accepted"]["n_no_answer"] / u["all"]["n"]
        rows.append([label, cell(two[k]), cell(clip[k]), f"{u['all']['sm_medae_pct_mac']:.1f}; {_share(none)}"])
    return "| Test drawings, seed 0: median error; no answer | Two-tower CLIP | Dense CLIP reader | U-Net |", rows


def t_mm_real():
    """The nine real top views: chord and neutral-point errors of the assistant's model, the dense CLIP reader and the
    U-Net, with the decision of the first two readers' own gates (the U-Net's gate refuses all nine)."""
    two = _load(f"{MM}/real_drawings.json")
    dense = _load(f"{CLIP_PATH}/real_drawings_gate.json")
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
    return ("| Real drawing | Two-tower CLIP: MAC, NP error | Its gate | Dense CLIP reader: MAC, NP error | Its gate | "
            "U-Net: MAC, NP error |"), rows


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


def t_mm_items():
    """The course's other evaluation items for the assistant's model beside the two earlier readers (test split, seed
    0); the conflict items are in t_mm_check."""
    g = _load(f"{MM}/gate_thresholds.json")
    s = _load(f"{MM}/system_test_sketch_clip_multimodal_vlm.json")
    r = _load(f"{MM}/resources_sketch.json")["paths"]["clip_multimodal"]
    m, (_, old) = r["models"], t_clip_path_items()
    old = {q[0]: q[1:] for q in old}
    rows = [["Clean validation drawings refused by the gate (its calibration)", _share(g["clean_rejected_fraction"])],
            ["True margin in the 5-25 % band after the battery advice",
             f"{100 * s['success_in_band']:.1f} % {_ci(s['success_in_band_95ci'], 100)}"],
            ["Distance to the 10 % target, median / P90 (% MAC)",
             f"{s['target_error_median_pct_mac']:.1f} / {s['target_error_p90_pct_mac']:.1f}"],
            ["\"Fits in the fuselage\" answer right", f"{100 * s['fits_agreement']:.1f} %"],
            ["Reader parameters (weights file)", f"{m['params'] / 1e6:.1f} M ({m['file_mib']:.0f} MiB)"],
            ["Peak memory of the whole assistant (MiB)", f"{r['peak_mib_after_queries']:.0f}"],
            ["Time per query, P50 / P95 (ms)", f"{r['query_ms']['p50']:.0f} / {r['query_ms']['p95']:.0f}"]]
    return ("| Item (test split, seed 0) | Two-tower CLIP | Dense CLIP reader | U-Net |",
            [[a, b, *old[a]] for a, b in rows])


# in the report, and only in report/tables.md (the earlier experiments in full)
REPORT_TABLES = (t_mm_exam, t_mm_main, t_mm_ablation, t_mm_check, t_mm_text, t_mm_drawings, t_mm_real, t_mm_items, t_mm_sources,
                 t_claim, t_physics, t_real_aircraft)
MORE_TABLES = ((t_test_split, "Every method of the claim on familiar shapes (test split), seed 0"),
               (t_ood_split, "Every method of the claim on unseen shapes (out-of-distribution split), seed 0"),
               (t_mapping, "Perception and last step swapped one at a time: median error, three seeds for the learned steps"),
               (t_robustness, "Corrupted test drawings, the earlier methods: median error (\"stable?\" right)"),
               (t_gate, "The U-Net's reading-quality gate on the test split"),
               (t_perception, "Six real drawings read by the U-Net and by classical image processing, with the U-Net's gate"),
               (t_cg, "Centre of gravity of real aircraft from their parts lists: error against the team's table, % MAC"),
               (t_clip_reader, "CLIP's image tower as the planform reader: every design tried, the same physics after each"),
               (t_data_curve, "The pooled CLIP reader with more training aircraft, the range fixed"),
               (t_methods, "The pooled CLIP reader with techniques from the literature, range exam"),
               (t_dense_final, "Planform readers on the final synthetic test, by seed"),
               (t_dense_range, "Planform readers on the range exam, by seed"))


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", nargs="*", default=[])
    ap.add_argument("--system", nargs="*", default=[])
    ap.add_argument("--clip-ft", default=None, help="iha.clip_finetune summary to add as a row (e.g. seed 0)")
    ap.add_argument("--report-tables", action="store_true",
                    help="also write the numeric tables of report.md, rebuilt from the saved results")
    ap.add_argument("--check", metavar="REPORT", default=None,
                    help="compare the numeric tables of REPORT with the results; exit 1 on any difference")
    ap.add_argument("--out", default="report/tables.md")
    a = ap.parse_args()
    if a.baselines or a.system or a.report_tables:
        parts = ["# Tables (generated by report/make_tables.py from saved results; do not edit by hand)\n"]
        for f in a.baselines:
            ft = json.loads(Path(a.clip_ft).read_text()) if a.clip_ft else None
            parts.append(f"\n## Methods on the same split (`{f}`)\n\n"
                         + baselines_table(json.loads(Path(f).read_text()), ft))
        for f in a.system:
            parts.append(f"\n## Following the battery advice on the true aircraft (`{f}`)\n\n"
                         + system_table(json.loads(Path(f).read_text())))
        if a.report_tables:
            parts.append("\n## The numeric tables of report.md, rebuilt from the saved results\n")
            parts += ["\n" + _md(head, rows) for head, rows in report_tables()]
            parts.append("\n## More tables of the earlier experiments (static-margin errors in % MAC)\n")
            parts += [f"\n{title}:\n\n" + _md(*f()) for f, title in MORE_TABLES]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("".join(parts), encoding="utf-8")
        print(f"wrote {a.out}")
    if a.check:
        problems = check(a.check)
        print("\n".join(problems))
        print(f"{len(REPORT_TABLES)} numeric tables of {a.check} checked against the results: "
              f"{len(problems)} difference(s)")
        raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
