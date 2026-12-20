"""Evaluation of the free-text and typed-planform inputs (decision 40, draft awaiting the user's approval).

1. parse  Field accuracy of iha.freetext.parse_free on tests/freetext_cases.json (20 texts in English and Turkish,
          written and frozen before the parser). Tolerances: mass max(2 g, 1 %), length max(0.5 cm, 1 %), angle
          0.5 degree. The first run, before any change prompted by the test, is kept next to the final one.
2. typed  The assistant on the synthetic test split with the true planform typed in the text (centimetres rounded
          to 0.1 cm, as a team would measure it) instead of a drawing: static-margin error against the label.
3. real   The assistant from text only on the real aircraft that have a planform, a parts list and a reported static
          margin (VIPER mission 2, Duck Force One missions 1 and 2): our margin against the team's.

Run: python -m iha.eval_freetext --part parse --label first_run
     python -m iha.eval_freetext --part parse --cases tests/freetext_cases_gemini.json --label gemini_first_run
     python -m iha.eval_freetext --part typed --data data/iha_v1
     python -m iha.eval_freetext --part real
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

CASES = Path(__file__).resolve().parent.parent / "tests" / "freetext_cases.json"
OUT = Path("results/freetext_v1")


def _ok(kind: str, got, exp) -> bool:
    if exp is None:
        return got is None
    if got is None:
        return False
    if kind == "mass":
        return abs(got - exp) <= max(0.002, 0.01 * abs(exp))
    if kind == "angle":
        return abs(got - exp) <= 0.5
    return abs(got - exp) <= max(0.005, 0.01 * abs(exp))


def score_case(parsed: dict, exp: dict) -> list[dict]:
    """One row per expected field: name, expected, parsed, correct."""
    rows = []

    def add(name, kind, got, want):
        rows.append({"field": name, "expected": want, "parsed": got, "correct": _ok(kind, got, want)})

    if "span" in exp:
        add("span", "len", parsed["span"], exp["span"])
    for k, v in exp.get("struct", {}).items():
        add(f"struct.{k}", "mass", parsed["struct"].get(k), v)
    for k, v in exp.get("struct_x", {}).items():
        add(f"struct_x.{k}", "len", parsed["struct_x"].get(k), v)
    for k, (m, x) in exp.get("comps", {}).items():
        got = parsed["comps"].get(k)
        add(f"comps.{k}.mass", "mass", got[0] if got else None, m)
        add(f"comps.{k}.x", "len", got[1] if got else None, x)
    if "cg_x" in exp:
        add("cg_x", "len", parsed.get("cg_x"), exp["cg_x"])
    pf = parsed.get("planform") or {}
    for part, fields in exp.get("planform", {}).items():
        if part == "fus_len":
            add("planform.fus_len", "len", pf.get("fus_len"), fields)
            continue
        for f, v in fields.items():
            add(f"planform.{part}.{f}", "angle" if f == "sweep_deg" else "len", (pf.get(part) or {}).get(f), v)
    for word in exp.get("missing_contains", []):
        got = any(word in m for m in parsed["missing"])
        rows.append({"field": f"missing:{word}", "expected": True, "parsed": got, "correct": got})
    return rows


def run_parse(label: str, out: Path = OUT, cases_file: Path = CASES) -> dict:
    from iha.freetext import parse_free
    cases = json.loads(cases_file.read_text(encoding="utf-8"))["cases"]
    per_case, n_ok, n_all = [], 0, 0
    for c in cases:
        rows = score_case(parse_free(c["text"]), c["expected"])
        good = sum(r["correct"] for r in rows)
        n_ok, n_all = n_ok + good, n_all + len(rows)
        per_case.append({"id": c["id"], "lang": c["lang"], "fields": len(rows), "correct": good,
                         "all_correct": good == len(rows), "errors": [r for r in rows if not r["correct"]]})
    res = {"label": label, "cases": len(cases), "fields": n_all, "field_accuracy": n_ok / n_all,
           "cases_all_correct": sum(c["all_correct"] for c in per_case),
           "by_language": {lang: {"cases": sum(1 for c in per_case if c["lang"] == lang),
                                  "all_correct": sum(1 for c in per_case if c["lang"] == lang and c["all_correct"])}
                           for lang in ("en", "tr")},
           "per_case": per_case, "test_set": str(cases_file.resolve().relative_to(CASES.parent.parent))}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"parse_{label}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def planform_text(wing, htail, fus_len: float, span: float, digits: int = 1) -> str:
    """The planform a team would type, in centimetres rounded to `digits` decimals (leading-edge sweep stated)."""
    cm = lambda v: f"{100 * v:.{digits}f}"
    sweep = math.degrees(math.atan2(wing.x_le_tip - wing.x_le_root, wing.semi_span))
    t_sweep = math.degrees(math.atan2(htail.x_le_tip - htail.x_le_root, htail.semi_span))
    return (f"Wingspan {cm(span)} cm. Wing: root chord {cm(wing.chord_root)} cm, tip chord {cm(wing.chord_tip)} cm, "
            f"sweep {sweep:.1f} degrees, leading edge {cm(wing.x_le_root)} cm from the nose. Horizontal tail: span "
            f"{cm(2 * htail.semi_span)} cm, root chord {cm(htail.chord_root)} cm, tip chord {cm(htail.chord_tip)} cm, "
            f"sweep {t_sweep:.1f} degrees, leading edge {cm(htail.x_le_root)} cm from the nose, "
            f"{cm(htail.z)} cm above the wing. Fuselage length {cm(fus_len)} cm.")


def run_typed(data: Path, split: str = "test", out: Path = OUT, limit: int | None = None) -> dict:
    """Typed true planform + the record's own text, no drawing: what is left is rounding and the solver."""
    from iha.assistant import assess
    from iha.geometry import Trapezoid
    recs = [json.loads(line) for line in (data / "records.jsonl").read_text().splitlines()]
    recs = [r for r in recs if r["split"] == split and r.get("conflict") is None][:limit]
    err, rows = [], []
    for r in recs:
        g = r["geometry"]
        tr = lambda d: Trapezoid(d["x_le_root"], d["chord_root"], d["x_le_tip"], d["chord_tip"], d["semi_span"],
                                 d.get("z", 0.0))
        wing, htail = tr(g["wing"]), tr(g["htail"])
        text = planform_text(wing, htail, g["fus_len"], 2 * wing.semi_span) + " " + r["text"].split(". ", 1)[1]
        a = assess(None, text)
        sm_true = r["static_margin"]
        e = 100 * abs(a["static_margin"] - sm_true) if a.get("ok") else float("nan")
        err.append(e)
        rows.append({"id": r["id"], "true": sm_true, "typed": a.get("static_margin"), "abs_err_pct_mac": e})
    e = np.asarray(err)
    res = {"split": split, "n": len(rows), "answered": int(np.isfinite(e).sum()),
           "sm_medae_pct_mac": float(np.nanmedian(e)), "sm_p90_pct_mac": float(np.nanpercentile(e, 90)),
           "stable_acc": float(np.mean([(row["typed"] or -1) > 0 and row["true"] > 0 or
                                        (row["typed"] is not None and row["typed"] <= 0 and row["true"] <= 0)
                                        for row in rows])),
           "note": "planform typed in cm with one decimal; the record's own masses and positions; tail height typed"}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"typed_{split}.json").write_text(json.dumps({**res, "rows": rows}, indent=2), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("parse", "typed", "real"), required=True)
    ap.add_argument("--label", default="final")
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cases", default=str(CASES), help="free-text test set (default: the frozen set written by Claude)")
    a = ap.parse_args()
    if a.part == "parse":
        r = run_parse(a.label, cases_file=Path(a.cases))
        print(json.dumps({k: v for k, v in r.items() if k != "per_case"}, indent=2))
        for c in r["per_case"]:
            if not c["all_correct"]:
                print(c["id"], [(e["field"], e["expected"], e["parsed"]) for e in c["errors"]])
    elif a.part == "typed":
        print(json.dumps(run_typed(Path(a.data), limit=a.limit), indent=2))
    else:
        from iha.real_examples import text_only_stage
        r = text_only_stage()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "real_text_only.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(json.dumps({k: {kk: v[kk] for kk in ("ours_sm_pct", "team_sm_pct", "difference_pct_points", "cg_source")}
                          for k, v in r.items()}, indent=2))


if __name__ == "__main__":
    main()
