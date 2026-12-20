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
            ["Dense CLIP reader (the assistant's; after the experiment freeze)", *cells(_dense_final()), f"{_dense_range()[0]:.2f}"],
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


def t_reader_focus():
    """Section 6: the readers that matter for the conclusion, the same rows as t_clip_reader without the range
    column (the full table is in Appendix A)."""
    head, rows = t_clip_reader()
    keep = ("Frozen CLIP and an MLP", "CLIP, last 8 blocks fine-tuned (chosen)", "The same, twice the training aircraft",
            "Dense CLIP reader (the assistant's; after the experiment freeze)", "U-Net (reference reader without CLIP)")
    picked = {r[0]: r[:3] for r in rows}
    return ("| Planform reader, the same physics after it | Familiar shapes (test), 3 seeds | "
            "Unseen shapes, 3 seeds (by seed) |"), [picked[k] for k in keep]


def t_dense_final():
    """Appendix A: the dense reader's final test by seed, paired with the scalar reader and the U-Net path on the
    same records (each seed's three readers trained with that seed)."""
    rows = []
    for label, col in (("Scalar CLIP reader (last 8 blocks)", "clip_scalar_reader_vlm"),
                       ("Dense CLIP reader", "clip_dense_vlm"), ("U-Net", "hybrid_unet_vlm")):
        v = _dense_final(col)
        rows.append([label, " / ".join(f"{x:.2f}" for x in v["test"]), " / ".join(f"{x:.2f}" for x in v["ood"])])
    return "| Reader, final synthetic test | Familiar shapes (test), by seed | Unseen shapes, by seed |", rows


def t_dense_range():
    """Appendix A: the readers tried after the experiment freeze on the range split (trained on aspect ratio up to 10,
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


def t_clip_path_drawings():
    """Decision 56: the assistant with the dense CLIP reader (the final test's seed-0 weights, after the experiment
    freeze) on clean and corrupted test drawings: median static-margin error and "stable?" accuracy without the gate
    (an unreadable drawing counts as the largest error), and the share left without an answer: refused by the gate
    (recalibrated on the reader's own class maps of clean validation drawings) or with a planform that cannot be
    measured. The U-Net's values are those of the gate table (results/gate_v1), where every record the gate accepted
    was answered."""
    clip = _load(f"{CLIP_PATH}/robustness_test_sketch.json")["kinds"]
    unet = _load("results/gate_v1/gate_eval_test_sketch.json")["conditions"]
    rows = []
    for k, label in CLIP_PATH_ROWS:
        c, u = clip[k], unet[k]
        read = "" if c["coverage"] == 1.0 else f", {100 * c['coverage']:.0f} % read"
        u_none = u["rejected"] + u["accepted"]["n_no_answer"] / u["all"]["n"]
        rows.append([label, f"{c['sm_medae_pct_mac']:.1f} ({100 * c['stable_acc_readable']:.1f} %{read})",
                     _share(c["no_answer_share"]),
                     f"{u['all']['sm_medae_pct_mac']:.1f} ({100 * u['all']['stable_acc']:.1f} %)", _share(u_none)])
    return ("| Test drawings, seed 0 | Dense CLIP reader: error (\"stable?\") | No answer | "
            "U-Net: error (\"stable?\") | No answer |"), rows


def t_clip_path_items():
    """Decision 56: the course's other evaluation items with the dense CLIP reader as the assistant's perception,
    beside the U-Net's (test split, seed 0; the advice and the conflict rules without the gate, as for the U-Net)."""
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


REPORT_TABLES = (t_test_split, t_ood_split, t_mapping, t_physics, t_cg, t_perception, t_robustness, t_gate,
                 t_reader_focus, t_clip_reader, t_data_curve, t_methods, t_dense_final, t_dense_range,
                 t_clip_path_drawings, t_clip_path_items)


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
