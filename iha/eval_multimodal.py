"""The two-tower model (iha.multimodal) on the evaluation items beyond the static-margin error.

  text        how well the text tower reads parts lists, against the rule-based readers (iha.text.parse for the
              template, iha.freetext.parse_free for anything else), on lists it was not trained on:
                template   the split's own lists
                new names  lists of the split's aircraft written with part names never used in training
                           (iha.partslist.HELD_OUT)
                frozen     the 40 English and Turkish texts written for the rule-based reader before this model existed
                           (tests/freetext_cases*.json; the span and the parts list, not a typed planform)
              and what the assistant does with every list: it asks (a value it needs is missing), it warns (the rule-based
              second reader disagrees), or it answers without either
  tokens      how long the parts lists are against CLIP's 77 tokens
  gate        the reading-quality gate of iha.gate calibrated on this model's class maps of clean validation drawings;
              the noise threshold is then raised to the strongest noise that the model still reads (noise_rule)
  robustness  the test split, clean and with the corruptions of iha.eval_robustness, with and without the gate
  advice      does moving the battery as advised put the true margin inside the 5-25 % band?
  real        the nine real top views of the perception stage (not redistributed)
  parts       what the parts of the image side contribute, on the range exam's models: each taken out at use time
  sources     where the final test's remaining error comes from: its readings with one thing at a time put right (the tail's
              height, also as told by one word in the list, T-tail or low tail; the wing; the tailplane)
  compare     the final test over its three seeds: means, spreads, and the relative reduction of the median error against each
              earlier method on the same records; and the exam with and without the margin's error in training (the saved
              predictions are enough: no weights, no dataset)
  failures    where the final test's errors are: by stage (chord, neutral point, centre of gravity), by shape family and
              aspect ratio, and two cases with their drawings, chosen by rules fixed before the final test

Run: python -m iha.eval_multimodal --what text --weights weights/multimodal_final_seed0.pt --data data/iha_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from iha.baselines import load

OUT = Path("results/multimodal_v1")
WEIGHTS = Path("weights/multimodal_final_seed0.pt")
STYLE = "sketch"


def _close(a, b, kind: str) -> bool:
    """iha.eval_freetext's tolerances: mass max(2 g, 1 %), length max(0.5 cm, 1 %)."""
    if a is None or b is None:
        return False
    return abs(a - b) <= max(0.002 if kind == "mass" else 0.005, 0.01 * abs(b))


def fields(want: dict, got: dict) -> tuple[int, int]:
    """(right, all) over the values of a list: span, structural masses, and mass and position of every payload part
    (matched by value, because a part may carry any name)."""
    ok = [_close(got.get("span"), want["span"], "len")] if want.get("span") else []
    ok += [_close(got["struct"].get(k), m, "mass") for k, m in want.get("struct", {}).items()]
    left = list(got["comps"].values())
    for m, x in want.get("comps", {}).values():
        hit = next((c for c in left if _close(c[0], m, "mass") and _close(c[1], x, "len")), None)
        if hit is not None:
            left.remove(hit)
        ok += [hit is not None] * 2
    extra = len(left)                                       # a value that is not in the text counts as a wrong one
    return sum(ok), len(ok) + extra


def text(reader, data: Path, split: str = "test", seed: int = 0) -> dict:
    from iha.assistant import _model_reads_list, _read_text
    from iha.multimodal import reading
    from iha.partslist import write_list
    recs = [r for r in load(data, split) if r["id"].endswith("_l0")]
    rng = np.random.default_rng([seed, 5])
    sets = {"template": [(r["text"], {"span": r["span"], "struct": r["struct_m"], "comps": {k: tuple(v) for k, v in r["comps"].items()}})
                         for r in recs]}
    new = []
    for r in recs:
        comps = {k: tuple(v) for k, v in r["comps"].items()}
        w = write_list(rng, r["span"], r["struct_m"], comps, held_out=True)
        # the truth is what the text prints: the labels of its own numbers (rounding of ounces and pounds included)
        from iha.partslist import assemble, sentences
        cut = sentences(w["text"])
        piece = [next(k for k, (a, b) in enumerate(cut) if a <= n["start"] < b) for n in w["numbers"]]
        t = assemble(w["numbers"], w["classes"], piece)
        new.append((w["text"], {"span": t["span"], "struct": t["struct"], "comps": t["comps"]}))
    sets["new names"] = new
    g, commas = lambda m: f"{1000 * m:.0f} g", []             # everything in one sentence, as people also write: the generator never does
    for r in recs:
        st, comps = r["struct_m"], {k: tuple(v) for k, v in r["comps"].items()}
        t = (f"Wingspan {100 * r['span']:.0f} cm. Wing {g(st['wing'])}, fuselage {g(st['fuselage'])}, horizontal tail {g(st['htail'])}, fin {g(st['vtail'])}, "
             + ", ".join(f"{k} {g(m)} at {100 * x:.0f} cm from the nose" for k, (m, x) in comps.items()) + ".")
        commas.append((t, {"span": round(r["span"], 2), "struct": {k: round(v, 3) for k, v in st.items()}, "comps": {k: (round(m, 3), round(x, 2)) for k, (m, x) in comps.items()}}))
    sets["one sentence with commas"] = commas
    frozen = []
    for f in ("tests/freetext_cases.json", "tests/freetext_cases_gemini.json"):
        for c in json.loads(Path(f).read_text(encoding="utf-8"))["cases"]:
            e = c["expected"]
            if e.get("struct") or e.get("comps"):
                frozen.append((c["text"], {"span": e.get("span"), "struct": e.get("struct", {}),
                                           "comps": {k: tuple(v) for k, v in e.get("comps", {}).items()}}))
    sets["frozen free texts"] = frozen
    res = {}
    for name, items in sets.items():
        got = {"clip": reading(reader.model, reader.lists, [t for t, _ in items], None), "rules": [_read_text(t) for t, _ in items]}
        res[name] = {"lists": len(items)}
        for who, out in got.items():
            s = np.array([fields(w, g) for (_, w), g in zip(items, out)])
            res[name][who] = {"values_right": float(s[:, 0].sum() / s[:, 1].sum()), "lists_all_right": float((s[:, 0] == s[:, 1]).mean())}
            if name == "frozen free texts" or who == "clip":
                res[name][who]["wrong_examples"] = [items[i][0][:300] for i in np.flatnonzero(s[:, 0] != s[:, 1])[:6]]
            if who == "clip":
                right = s[:, 0] == s[:, 1]
        told = [_model_reads_list(reader, t, None, r) for (t, _), r in zip(items, got["rules"])]
        does = np.array(["asks" if d["missing"] else "warns" if d["differs"] else "corrects" if d["corrected"] else "answers" for d in told])
        res[name]["assistant"] = {f"{w}_and_{k}": int(((does == k) & (right == (w == "right"))).sum())
                                  for w in ("right", "wrong") for k in ("answers", "warns", "asks", "corrects")}
        final = np.array([(lambda q: q[0] == q[1])(fields(w, d)) for (_, w), d in zip(items, told)])               # what it then uses
        res[name]["assistant"]["corrected_and_then_right"] = int(((does == "corrects") & final).sum())
    return res


def _errors(path: Path, split: str | None = None, col: str = "vlm") -> dict:
    """{record: (absolute static-margin error in % MAC, geometry)} of a saved prediction file; an unanswered one counts as the
    largest error."""
    import csv

    from iha.multimodal import UNREADABLE
    out = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if split is None or r["split"] == split:
                e = abs(float(r[col]) - float(r["static_margin"])) if r[col] not in ("", "nan") else UNREADABLE
                out[r["id"]] = (e if np.isfinite(e) else UNREADABLE, r["geometry_id"])
    return out


def compare(out: Path, n: int = 5000) -> dict:
    """summary_final.json: the final test's medians over the seeds and, per seed, how much lower they are than each earlier
    method's on the same records. ablation_margin.json: the exam's median error with and without the margin's error in
    training, and their difference. 95 % intervals: whole geometries are resampled."""
    import csv
    import statistics as st

    from iha.clip_finetune import FT_E2E, _column
    from iha.eval_claim import reduction
    from iha.multimodal import UNREADABLE
    from iha.stats import resample_indices
    root = Path("results")
    f = lambda v: float(v) if v not in ("", "nan", None) else float("nan")

    def column(path: Path, col: str, split: str | None = None) -> dict:
        with path.open(encoding="utf-8") as h:
            return {r["id"]: f(r[col]) for r in csv.DictReader(h) if split is None or r["split"] == split}

    def other(base: str, split: str, seed: int) -> dict:
        if base == "dense":
            return column(root / f"clip_dense_final_v1/predictions_sketch_seed{seed}.csv", "clip_dense_vlm", split)
        if base == "e2e_ft":
            return {k: f(v) for k, v in _column(FT_E2E.format(seed=seed), "clip_finetuned", split).items()}
        d = {0: "baselines_v3", 1: "baselines_v3_seed1", 2: "baselines_v3_seed2"}[seed]
        return column(root / d / f"predictions_{split}_sketch.csv", {"e2e": "end2end", "unet": "hybrid_unet_vlm"}[base])

    def paired(split: str, base: str, seed: int) -> dict:
        with (out / f"predictions_final_seed{seed}_{split}.csv").open(encoding="utf-8") as h:
            rows = {r["id"]: r for r in csv.DictReader(h)}
        b_of = other(base, split, seed)
        ids = [i for i in rows if i in b_of]
        y = np.array([f(rows[i]["static_margin"]) for i in ids])
        a = np.abs(np.array([f(rows[i]["vlm"]) for i in ids]) - y)
        b = np.abs(100 * np.array([b_of[i] for i in ids]) - y)              # the earlier files keep fractions, not %
        a, b = np.where(np.isfinite(a), a, UNREADABLE), np.where(np.isfinite(b), b, UNREADABLE)
        return reduction(a, b, np.random.default_rng(0), n, np.array([rows[i]["geometry_id"] for i in ids]))

    res = {}
    runs = [json.loads((out / f"final_seed{s}.json").read_text(encoding="utf-8")) for s in range(3)]
    for sp in ("test", "ood"):
        for k in runs[0]["splits"][sp]["errors"]:
            v = [r["splits"][sp]["errors"][k]["median"] for r in runs]
            a = [100 * r["splits"][sp]["errors"][k]["stable_acc"] for r in runs]
            res[f"{sp}.{k}"] = dict(mean=st.mean(v), sd=st.stdev(v), seeds=v, stable=st.mean(a), stable_seeds=a)
        for base in ("dense", "unet", "e2e", "e2e_ft"):
            r = [paired(sp, base, s) for s in range(3)]
            res[f"{sp}.vs_{base}"] = [dict(red=100 * x["reduction"], lo=100 * x["ci95"][0], hi=100 * x["ci95"][1]) for x in r]
    (out / "summary_final.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    ablation = {}
    for s in range(3):
        with_, without = (out / f"predictions_range_seed{s}_redraw{t}_outer.csv" for t in ("", "_nomargin"))
        if not without.is_file():
            continue
        a, b = _errors(with_), _errors(without)
        if set(a) != set(b):
            raise ValueError(f"seed {s}: the two runs answered different records")
        ids = sorted(a)
        A, B, g = np.array([a[i][0] for i in ids]), np.array([b[i][0] for i in ids]), np.array([a[i][1] for i in ids])
        d = [np.median(A[i]) - np.median(B[i]) for i in resample_indices(len(ids), np.random.default_rng(0), n, g)]
        ablation[f"seed{s}"] = {"records": len(ids), "with_the_margins_error": float(np.median(A)), "without_it": float(np.median(B)),
                                "difference": float(np.median(A) - np.median(B)), "ci95": [float(np.percentile(d, q)) for q in (2.5, 97.5)]}
    if ablation:
        ablation["mean"] = {k: st.mean(v[k] for v in list(ablation.values())) for k in ("with_the_margins_error", "without_it", "difference")}
        (out / "ablation_margin.json").write_text(json.dumps(ablation, indent=1) + "\n", encoding="utf-8")
    return {**res, "ablation": ablation}


def tokens(lists, data: Path) -> dict:
    """How much of a parts list CLIP's text tower would see in one piece (77 tokens, two of them markers)."""
    out = {}
    for split in ("train", "test", "ood"):
        texts = [r["text"] for r in load(data, split)]
        n = np.array([len(lists.tok.encode(t)) for t in texts])
        cut = np.array([len(lists.tok.encode(t[:t.index("camera")])) >= 75 if "camera" in t else False for t in texts])
        cam = np.array(["camera" in t for t in texts])
        b = lists(texts)
        out[split] = {"lists": len(texts), "tokens_median": float(np.median(n)), "tokens_max": int(n.max()),
                      "share_longer_than_77_with_markers": float((n + 2 > 77).mean()),
                      "share_of_camera_lines_starting_after_the_cut": float(cut[cam].mean()),
                      "longest_piece_with_markers": int((b["tokens"] > 0).sum(1).max())}
    return out


NOISE_LEVELS = (0, 10, 20, 30, 40, 50, 60, 80)                             # standard deviation, grey levels of 255
NOISE_COST = 0.5                                                             # % MAC


def noise_rule(data: Path, reader, split: str = "val", drawings: int = 150) -> dict:
    """The gate's noise score measures the paper, not the reading, and its threshold on clean drawings refuses every noisy
    drawing, also those a reader copes with. For this model the threshold is set where the reading starts to suffer: the
    99.5th percentile of the score at the strongest noise up to which the median static-margin error on validation drawings
    (formula; the reading alone) stays within NOISE_COST of its value on clean ones."""
    from PIL import Image

    from iha.eval_robustness import corrupt
    from iha.gate import PERCENTILE, noise_level
    from iha.multimodal import UNREADABLE, exact_vector, formula_margin, look
    from iha.text import parse
    recs = [r for r in load(data, split) if r["id"].endswith("_l0")][:drawings]
    images = [Image.open(data / r["images"][STYLE]).convert("RGB") for r in recs]
    lists = [parse(r["text"]) for r in recs]
    truth = np.array([formula_margin(exact_vector(r), p) for r, p in zip(recs, lists)])
    levels, last, limit = [], None, None
    for sigma in NOISE_LEVELS:
        rng = np.random.default_rng([sigma, 6])
        noisy = [corrupt(im, f"noise{sigma}", rng) if sigma else im for im in images]
        seen = look(reader.model, reader.prep, noisy)
        e = np.array([abs(formula_margin(v, p) - t) if ok else UNREADABLE for v, ok, p, t in zip(seen["v"], seen["ok"], lists, truth)])
        levels.append({"sigma": sigma, "median_error": float(np.median(e)), "unreadable": int((~seen["ok"]).sum()),
                       "noise_score_p99.5": float(np.percentile([noise_level(im) for im in noisy], PERCENTILE))})
        if limit is None and levels[-1]["median_error"] > levels[0]["median_error"] + NOISE_COST:
            limit = sigma
        if limit is None:
            last = levels[-1]
    return {"rule": f"99.5th percentile of the score at the strongest noise read within {NOISE_COST} % MAC of clean {split} drawings",
            "drawings": len(recs), "levels": levels, "strongest_noise_read": last["sigma"], "threshold": last["noise_score_p99.5"]}


def gate(data: Path, reader, out: Path) -> dict:
    """iha.gate's rule on this model's class maps, then the noise threshold by noise_rule (never lower than before)."""
    from iha.eval_clip_path import gate as calibrate
    res = calibrate(data, reader, out, name="clip_multimodal", words="the two-tower CLIP model")
    res["noise_rule"] = noise_rule(data, reader)
    res["noise_threshold_of_clean_drawings"] = res["thresholds"]["noise"]
    res["thresholds"]["noise"] = max(res["thresholds"]["noise"], res["noise_rule"]["threshold"])
    (out / "gate_thresholds.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def robustness(data: Path, reader, out: Path, root: Path | None = None, split: str = "test", kinds=None) -> dict:
    """The protocol of iha.eval_clip_path.robustness with the two-tower model: every drawing of the split corrupted,
    median error with every drawing answered, and with the gate the share left without an answer. In addition, of the
    answered records, the share given with a warning (the wingspan check, a part outside the fuselage, a margin no
    sensible design has: the assistant's own warnings) and the error of those without one."""
    from iha.assistant import PLAUSIBLE_SM
    from iha.eval_robustness import GATE_KINDS, KINDS, make_view
    from iha.gate import check, load_thresholds, scores
    from iha.multimodal import evaluate, look, typical
    thr = load_thresholds(out / "gate_thresholds.json")
    root = Path(root) if root is not None else data.parent / f"{data.name}_corrupt"
    fallback, meta = typical(load(data, "train")), reader.meta
    res = {"split": split, "style": STYLE, "reader": "clip_multimodal", "gate": str(out / "gate_thresholds.json"), "kinds": {}}
    name = out / f"robustness_{split}_{STYLE}.json"
    for kind in kinds or ("clean",) + KINDS + GATE_KINDS:
        view = data if kind == "clean" else make_view(data, split, kind, root, 0)
        recs = load(view, split)
        r, rows, _ = evaluate(reader.model, reader.prep, reader.lists, view, recs, [], meta["tail_height_ratio"], fallback,
                              meta["z_threshold"], meta["looks"], ablations=False)
        paths = sorted({x["images"][STYLE] for x in recs})
        maps = look(reader.model, reader.prep, [view / p for p in paths])["classes"]
        refused = {p: bool(check(scores(view / p, c), thr)) for p, c in zip(paths, maps)}
        ref = np.array([refused[x["images"][STYLE]] for x in recs])
        pred, y = np.array([x["vlm"] for x in rows]), np.array([x["static_margin"] for x in rows])
        warned = np.array([bool(np.isfinite(x["z"]) and abs(x["z"]) > meta["z_threshold"]) or x["outside"] or
                           bool(np.isfinite(x["vlm"]) and not 100 * PLAUSIBLE_SM[0] <= x["vlm"] <= 100 * PLAUSIBLE_SM[1])
                           for x in rows])
        ok = np.isfinite(pred)
        e = np.where(ok, np.abs(pred - y), 1e6)
        med = lambda m: float(np.median(e[m])) if m.any() else None
        ans = ok & ~ref
        res["kinds"][kind] = {"n": len(rows), "sm_medae_pct_mac": float(np.median(e)),
                              "stable_acc_readable": float(np.mean((pred[ok] > 0) == (y[ok] > 0))) if ok.any() else None,
                              "coverage": float(ok.mean()), "refused_share": float(ref.mean()), "no_answer_share": float((~ans).mean()),
                              "sm_medae_answered": med(ans), "sm_medae_refused": med(ref & ok),
                              "answered_with_a_warning": float((ans & warned).mean()), "sm_medae_answered_with_a_warning": med(ans & warned),
                              "sm_medae_answered_without_a_warning": med(ans & ~warned),
                              "share_answered_wrong_by_over_20_without_a_warning": float((ans & ~warned & (e > 20)).mean()),
                              "lists_read_exactly": r["lists_read_exactly"]}
        print(kind, json.dumps(res["kinds"][kind]), flush=True)
        name.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def real(reader, earlier_dir: Path, heldout_dir: Path, out: Path) -> dict:
    """The nine real top views of the perception stage, scored as before (iha.real_examples.perception_check: the same
    assumed tail height on both sides, so the reading alone is judged), with this model's gate."""
    import hashlib

    from iha import real_examples as rx
    from iha.clip_dense import REAL_GOOD_MAC
    from iha.planform import from_vector
    from iha.gate import load_thresholds
    thr = load_thresholds(out / "gate_thresholds.json")
    saved = json.loads(Path("results/real_v4/perception_dr.json").read_text(encoding="utf-8"))
    sets = {"heldout": [(k, v["spec"], heldout_dir / f"{k.lower().replace(' ', '_')}.png") for k, v in rx.HELDOUT_DRAWINGS.items()],
            "earlier": [(k, spec, earlier_dir / f) for k, (spec, f) in rx.EARLIER_DRAWINGS.items()]}
    res = {"_about": {"reader": "clip_multimodal", "gate": str(out / "gate_thresholds.json"), "good_reading": f"|MAC error| < {REAL_GOOD_MAC} %",
                      "compare_with": "results/clip_path_v1/real_drawings_gate.json, results/real_v4/perception_dr.json"}}
    for name, items in sets.items():
        res[name] = {}
        for key, spec, img in items:
            if hashlib.sha256(img.read_bytes()).hexdigest() != saved[name][key]["image_sha256"]:
                raise ValueError(f"{img} is not the drawing scored in results/real_v4")
            seen = reader.look(img)
            r = rx.perception_check(img, getattr(rx, spec), gate=thr, classes=seen["classes"],
                                    planform=from_vector(seen["v"]) if seen["ok"] else None)
            res[name][key] = {"clip_multimodal": r["read"]["unet"] if seen["ok"] else None, "gate_failed": r["gate"]["failed"],
                              "gate_scores": r["gate"]["scores"]}
        rows = list(res[name].values())
        good = lambda v: v["clip_multimodal"] is not None and abs(v["clip_multimodal"]["mac_error_pct"]) < REAL_GOOD_MAC
        acc = [v for v in rows if not v["gate_failed"]]
        errs = [abs(v["clip_multimodal"]["mac_error_pct"]) for v in rows if v["clip_multimodal"]]
        res[name]["_summary"] = {"of": len(rows), "good": sum(map(good, rows)), "read": len(errs),
                                 "mac_error_abs_median": float(np.median(errs)) if errs else None,
                                 "gate_accepted": len(acc), "accepted_good": sum(map(good, acc))}
    (out / "real_drawings.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


RANGE_WEIGHTS = "weights/multimodal_range_seed{seed}_redraw.pt"


def parts(data: Path, out: Path, weights: str = RANGE_WEIGHTS, seeds=(0, 1, 2)) -> dict:
    """What the parts of the image side contribute, on the range exam (aspect ratio 10-12, not in training): the trained
    models with one part taken out at use time, without retraining. one_look: the drawing measured once; no_edges: the edge
    branch switched off (its last layer zero, as before training); earlier_measurement: the planform measured from the
    most likely class of every pixel (iha.segment.geometry_from_classes) instead of below one pixel; neither: both out.
    The last three also look once. The lists are read by rules here (the model reads them all right on this exam)."""
    import torch

    from iha.exam import _parts
    from iha.planform import to_vector
    from iha.multimodal import UNREADABLE, MultimodalReader, centre_of_gravity, look, neutral_point, vlm_neutral_points
    from iha.segment import geometry_from_classes
    from iha.text import parse
    recs = _parts(data, json.loads(Path("results/range_split_v1/split.json").read_text(encoding="utf-8")), None)[1]
    paths = sorted({r["images"][STYLE] for r in recs})
    at, items = {p: i for i, p in enumerate(paths)}, [parse(r["text"]) for r in recs]
    y = np.array([100 * r["static_margin"] for r in recs])
    res = {"what": parts.__doc__.replace("\n    ", " "), "records": len(recs), "drawings": len(paths), "seeds": list(seeds), "errors": {}}

    def soft(seen):
        return np.where(seen["ok"][:, None], seen["v"], np.nan)

    def hard(seen):
        g = [geometry_from_classes(c) for c in seen["classes"]]
        return np.stack([to_vector(q) if q is not None else np.full(11, np.nan) for q in g])
    for s in seeds:
        reader = MultimodalReader(Path(weights.format(seed=s)))
        m, files, last = reader.model, [data / p for p in paths], reader.model.detail.out
        one = look(m, reader.prep, files)
        V = {"whole": soft(look(m, reader.prep, files, looks=reader.meta["looks"])), "one_look": soft(one), "earlier_measurement": hard(one)}
        kept = {k: v.clone() for k, v in last.state_dict().items()}
        with torch.no_grad():
            last.weight.zero_()
            last.bias.zero_()
        plain = look(m, reader.prep, files)
        last.load_state_dict(kept)
        V.update(no_edges=soft(plain), neither=hard(plain))
        x = vlm_neutral_points(np.vstack(list(V.values())), np.full(len(V) * len(paths), reader.meta["tail_height_ratio"])).reshape(len(V), -1)
        for (name, v), x_np in zip(V.items(), x):
            mac = [float(neutral_point(torch.from_numpy(q)[None])[1][0]) for q in v]
            e = np.array([abs(100 * (x_np[at[r["images"][STYLE]]] - centre_of_gravity(v[at[r["images"][STYLE]]], it)) / mac[at[r["images"][STYLE]]] - t)
                          for r, it, t in zip(recs, items, y)])
            res["errors"].setdefault(name, []).append(float(np.median(np.where(np.isfinite(e), e, UNREADABLE))))
        print(s, {k: round(v[-1], 3) for k, v in res["errors"].items()}, flush=True)
    (out / "image_parts.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


SOURCES = ("as_read", "tail_named", "true_height", "true_wing", "true_tailplane", "true_planform")


def _with_truth(v: np.ndarray, t: np.ndarray, source: str) -> np.ndarray:
    """The 11 planform numbers as read (v), some of them replaced by the true ones (t)."""
    part = {"true_wing": slice(1, 6), "true_tailplane": slice(6, 11), "true_planform": slice(0, 11)}.get(source, slice(0, 0))
    w = np.array(v, dtype=float)
    w[..., part] = t[..., part]
    return w


def sources(data: Path, out: Path, seeds=(0, 1, 2)) -> dict:
    """Where the final test's remaining error comes from: its saved readings, with one thing at a time put right. as_read: the
    answer (the training median for the tail's height, which a top view does not show); tail_named: the list also says "T-tail"
    or "low tail", and the height is the median of the training aircraft of that type (iha.assistant.Z_BY_TYPE; added after
    the final test); true_height: the aircraft's true height; true_wing, true_tailplane, true_planform: the true numbers of
    the wing, of the horizontal tail, of the whole planform, with the assumed height. The centre of gravity follows."""
    import csv

    from iha.assistant import Z_BY_TYPE
    from iha.multimodal import centre_of_gravity, exact_vector, neutral_point, vlm_neutral_points
    from iha.text import parse
    import torch
    kind = {"classic": "low", "t_tail": "t_tail"}
    ratio = lambda r: r["geometry"]["htail"]["z"] / r["geometry"]["params"]["l_t"]
    train = {r["geometry_id"]: r for r in load(data, "train")}
    medians = {kind[f]: round(float(np.median([ratio(r) for r in train.values() if r["family"] == f])), 3) for f in kind}
    if medians != Z_BY_TYPE:
        raise ValueError(f"iha.assistant.Z_BY_TYPE {Z_BY_TYPE} is not the training median {medians}")
    res = {"what": sources.__doc__.replace("\n    ", " "), "training_medians": medians, "splits": {}}
    for sp in ("test", "ood"):
        recs = {r["id"]: r for r in load(data, sp)}
        first = {}
        for r in recs.values():
            first.setdefault(r["geometry_id"], r)
        gids = sorted(first)
        at, T = {g: i for i, g in enumerate(gids)}, np.stack([exact_vector(first[g]) for g in gids])
        height = {"tail_named": np.array([Z_BY_TYPE[kind[first[g]["family"]]] for g in gids]), "true_height": np.array([ratio(first[g]) for g in gids])}
        d = res["splits"][sp] = {k: {"median": [], "p90": [], "stable_acc": [], "low": [], "t_tail": []} for k in SOURCES}
        for s in seeds:
            ratio_all = json.loads((out / f"final_seed{s}.json").read_text(encoding="utf-8"))["tail_height_ratio"]
            rows = list(csv.DictReader(open(out / f"predictions_final_seed{s}_{sp}.csv", encoding="utf-8")))
            by = {q["geometry_id"]: [float(q[f"v{k}"]) for k in range(11)] for q in rows}
            V = np.array([by[g] for g in gids])
            W = {k: _with_truth(V, T, k) for k in SOURCES}
            x = vlm_neutral_points(np.vstack([W[k] for k in SOURCES]), np.concatenate([height.get(k, np.full(len(gids), ratio_all)) for k in SOURCES]))
            y = np.array([float(q["static_margin"]) for q in rows])
            is_t = np.array([recs[q["id"]]["family"] == "t_tail" for q in rows])
            lists = [parse(recs[q["id"]]["text"]) for q in rows]                   # the model read every one of them right
            for k, x_np in zip(SOURCES, np.split(x, len(SOURCES))):
                mac = [float(neutral_point(torch.from_numpy(w)[None])[1][0]) for w in W[k]]
                a = np.array([100 * (x_np[j] - centre_of_gravity(W[k][j], it)) / mac[j] for it, j in ((it, at[q["geometry_id"]]) for it, q in zip(lists, rows))])
                e = np.where(np.isfinite(a), np.abs(a - y), 1e6)
                for name, v in (("median", np.median(e)), ("p90", np.percentile(e, 90)), ("stable_acc", np.mean((a > 0) == (y > 0))),
                                ("low", np.median(e[~is_t])), ("t_tail", np.median(e[is_t]))):
                    d[k][name].append(float(v))
        print(sp, json.dumps({k: {n: [round(x, 3) for x in v] for n, v in q.items()} for k, q in d.items()}), flush=True)
    (out / "error_sources.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def panel(img: Path, cls: np.ndarray, true_mask: Path, title: str, out: Path, reading: str = "reading"):
    """The drawing, what was read from it, and the true parts, side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from PIL import Image
    cmap = ListedColormap(["white", "0.55", "tab:blue", "tab:orange", "tab:green"])
    true = np.array(Image.open(true_mask).resize(cls.shape[::-1], Image.NEAREST))
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.4))
    ax[0].imshow(Image.open(img).convert("L"), cmap="gray")
    ax[1].imshow(cls, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    ax[2].imshow(true, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    for a, t in zip(ax, ("drawing (input)", reading, "true parts")):
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


FAILURE_RULES = {
    "unseen_95th": "out-of-distribution split, seed 0: the record nearest the 95th percentile of the static-margin error",
    "familiar_wrong_call": "test split, seed 0: of the records whose \"stable?\" answer is wrong, the one with the largest error"}


def failures(data: Path, reader, out: Path, seeds=(0, 1, 2)) -> dict:
    """The final test's saved predictions (iha.multimodal --part final) taken apart, and two cases (seed 0) drawn."""
    import csv

    import torch

    from iha.assistant import Z_BY_TYPE
    from iha.multimodal import centre_of_gravity, exact_vector, neutral_point, vlm_neutral_points
    from iha.soft_measure import FIELDS_11
    from iha.text import parse
    recs = {r["id"]: r for s in ("test", "ood") for r in load(data, s)}
    res = {"rules": FAILURE_RULES, "splits": {}, "cases": {}}
    rows = {(sp, s): list(csv.DictReader(open(out / f"predictions_final_seed{s}_{sp}.csv", encoding="utf-8")))
            for sp in ("test", "ood") for s in seeds}

    def table(rs) -> dict:
        """Signed errors of every answered record: static margin, chord (%), neutral point and CG (% MAC)."""
        t = {k: [] for k in ("id", "margin", "chord", "np", "cg", "truth", "answer")}
        for q in rs:
            v, r = {k: float(q[k]) for k in ("static_margin", "vlm", "x_np", "x_cg", "mac")}, recs[q["id"]]
            if not np.isfinite(v["vlm"]):
                continue
            mac, b = r["mac"] / r["span"], r["span"]
            for k, x in (("id", q["id"]), ("margin", v["vlm"] - v["static_margin"]), ("chord", 100 * (v["mac"] / mac - 1)),
                         ("np", 100 * (v["x_np"] - r["x_np"] / b) / mac), ("cg", 100 * (v["x_cg"] - r["x_cg"] / b) / mac),
                         ("truth", v["static_margin"]), ("answer", v["vlm"])):
                t[k].append(x)
        return {k: np.array(x) for k, x in t.items()}
    for sp in ("test", "ood"):
        T = [table(rows[sp, s]) for s in seeds]
        ar = {i: r["span"] ** 2 / r["geometry"]["params"]["S"] for i, r in recs.items() if r["split"] == sp}
        cut = np.percentile(list(ar.values()), [100 / 3, 200 / 3])
        groups = {"classic tail": lambda i: recs[i]["family"] == "classic", "T-tail": lambda i: recs[i]["family"] == "t_tail",
                  f"aspect ratio below {cut[0]:.1f}": lambda i: ar[i] < cut[0],
                  f"aspect ratio above {cut[1]:.1f}": lambda i: ar[i] >= cut[1]}
        med = lambda f: float(np.mean([f(t) for t in T]))
        res["splits"][sp] = {
            "stages_mean_of_seed_medians": {k: {"abs": med(lambda t: np.median(np.abs(t[k]))), "signed": med(lambda t: np.median(t[k]))}
                                            for k in ("margin", "chord", "np", "cg")},
            "margin_p90": med(lambda t: np.percentile(np.abs(t["margin"]), 90)),
            "flips": med(lambda t: np.mean((t["truth"] > 0) != (t["answer"] > 0))),
            "groups": {g: {"records": int(sum(f(i) for i in T[0]["id"])),
                           "margin_abs_median": med(lambda t: np.median(np.abs(t["margin"][[f(i) for i in t["id"]]])))}
                       for g, f in groups.items()}}
    t, o = table(rows["test", 0]), table(rows["ood", 0])
    e = np.abs(o["margin"])
    wrong = np.flatnonzero((t["truth"] > 0) != (t["answer"] > 0))
    picks = {"unseen_95th": (o, int(np.argmin(np.abs(e - np.percentile(e, 95)))))}
    if len(wrong):
        picks["familiar_wrong_call"] = (t, int(wrong[np.argmax(np.abs(t["margin"][wrong]))]))
    for name, (q, i) in picks.items():
        r = recs[q["id"][i]]
        saved = next(w for w in rows[r["split"], 0] if w["id"] == r["id"])
        v, true_v = np.array([float(saved[f"v{k}"]) for k in range(11)]), exact_vector(r)
        z_true, named = r["geometry"]["htail"]["z"] / r["geometry"]["params"]["l_t"], Z_BY_TYPE["t_tail" if r["family"] == "t_tail" else "low"]
        W = [_with_truth(v, true_v, k) for k in SOURCES]
        x_np = vlm_neutral_points(np.array(W), np.array([{"tail_named": named, "true_height": z_true}.get(k, reader.meta["tail_height_ratio"]) for k in SOURCES]))
        answers = {k: float(100 * (x - centre_of_gravity(w, parse(r["text"]))) / float(neutral_point(torch.from_numpy(w)[None])[1][0]))
                   for k, x, w in zip(SOURCES, x_np, W)}
        img = data / r["images"][STYLE]
        seen = reader.look(img)
        px = float(seen["span_px"])                                                # wingspan in pixels of the drawing
        c = {"id": r["id"], "family": r["family"], "aspect_ratio": r["span"] ** 2 / r["geometry"]["params"]["S"], "text": r["text"],
             "true_margin": float(q["truth"][i]), "answer": float(q["answer"][i]), "chord_error_pct": float(q["chord"][i]),
             "np_error_pct_mac": float(q["np"][i]), "cg_error_pct_mac": float(q["cg"][i]), "png": f"failure_{name}.png",
             "true_height_ratio": z_true, "answers": answers, "mean_chord_px": round(r["mac"] / r["span"] * px, 1),
             "read_minus_true_px": {f: round(float(d), 2) for f, d in zip(FIELDS_11, (v - true_v) * px)}}
        panel(img, seen["classes"], data / r["masks"][STYLE],
              f"{name}: true margin {c['true_margin']:.1f} %, answer {c['answer']:.1f} %; chord {c['chord_error_pct']:+.0f} %, neutral "
              f"point {c['np_error_pct_mac']:+.1f}, centre of gravity {c['cg_error_pct_mac']:+.1f} % MAC", out / c["png"],
              reading="two-tower model's reading")
        res["cases"][name] = c
    (out / "failures.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--what", choices=("text", "tokens", "gate", "robustness", "advice", "real", "parts", "sources", "compare", "failures"), required=True)
    ap.add_argument("--real-drawings", nargs=2, type=Path, metavar=("EARLIER_DIR", "HELDOUT_DIR"))
    ap.add_argument("--corrupt-root", type=Path, default=None, help="where the corrupted copies of the data live")
    ap.add_argument("--kinds", nargs="*", default=None, help="robustness: only these conditions")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "tokens":                                  # needs no weights
        from iha.multimodal import Lists
        r = tokens(Lists(), a.data)
        (a.out / "text_tokens.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(r, indent=1))
        return
    if a.what == "sources":                                 # the saved predictions of the final test
        sources(a.data, a.out)
        return
    if a.what == "compare":                                 # the saved predictions of the final test and of the exam
        print(json.dumps(compare(a.out)["ablation"], indent=1))
        return
    if a.what == "parts":                                   # the exam's three models, not the delivered one
        print(json.dumps(parts(a.data, a.out)["errors"], indent=1))
        return
    from iha.multimodal import MultimodalReader
    reader = MultimodalReader(a.weights)
    if a.what == "gate":
        r = gate(a.data, reader, a.out)
    elif a.what == "robustness":
        r = robustness(a.data, reader, a.out, a.corrupt_root, a.split, a.kinds)
    elif a.what == "advice":
        from iha.eval_system import run as system_run
        r = system_run(a.data, None, a.split, a.out, STYLE, "vlm", reader=reader)
    elif a.what == "real":
        if not a.real_drawings:
            ap.error("--what real needs --real-drawings EARLIER_DIR HELDOUT_DIR")
        r = real(reader, *a.real_drawings, a.out)
    elif a.what == "failures":
        r = failures(a.data, reader, a.out)
    else:
        r = text(reader, a.data, a.split)
        (a.out / f"text_{a.split}_{a.weights.stem}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(r, indent=1, ensure_ascii=False)[:3500])


if __name__ == "__main__":
    main()
