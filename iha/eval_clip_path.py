"""The CLIP path of the assistant on the course's evaluation items that the reader comparison does not cover
(decision 56): the dense CLIP reader (iha.clip_dense.DenseReader, the final test's seed-0 weights) as the
assistant's perception. Measured after the experiment freeze, as a description: nothing here is selected or tuned on
the test split, and the reader is not retrained.

  gate        the reading-quality gate recalibrated on the dense reader's class maps of the clean validation
              drawings (both styles) with the U-Net's rule (iha.gate: 99.5th percentile, the same floors)
  robustness  the test split, clean and with each corruption of iha.eval_robustness (its six kinds and the gate's three
              noise levels): median static-margin error and "stable?" accuracy without the gate; with the gate, the
              share refused, the share left without an answer (refused, or a planform that cannot be measured), and
              the median error on the answered and on the refused records
  advice      the battery advice on the test split, the gate not applied (as iha.eval_system for the U-Net)
  conflicts   the two conflict rules of iha.eval_conflict with the dense reader's planform
  real        the gate on the dense reader's readings of the nine real top views (not redistributed)
Memory and time per query: python -m iha.eval_resources --paths clip_dense (its own process).

Run: python -m iha.eval_clip_path --data data/iha_v1 --what gate
     python -m iha.eval_clip_path --data data/iha_v1 --what robustness   (after gate)
     python -m iha.eval_clip_path --data data/iha_v1 --what advice
     python -m iha.eval_clip_path --data data/iha_v1 --what conflicts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from iha.baselines import load

OUT = Path("results/clip_path_v1")
WEIGHTS = Path("weights/clip_dense_blocks8_final_seed0.pt")
STYLE = "sketch"


def gate(data: Path, reader, out: Path = OUT, split: str = "val", styles=("sketch", "drawing"),
         name: str = "clip_dense", words: str = "the dense CLIP reader") -> dict:
    """iha.gate.calibrate with another reader's class maps instead of the U-Net's (the dense reader's by default)."""
    from iha.gate import FLOORS, PERCENTILE, SCORES, check, scores
    paths = sorted({r["images"][s] for r in load(data, split) for s in styles})
    rows = [{"image": rel, **scores(data / rel, reader.classes(data / rel))} for rel in paths]
    thr = {k: max(float(np.percentile([r[k] for r in rows], PERCENTILE)), FLOORS.get(k, 0.0)) for k in SCORES}
    res = {"calibration": f"{PERCENTILE}th percentile of each score on clean {split} drawings ({', '.join(styles)}), "
                          f"with floors {FLOORS}; class maps from {words}",
           "n_images": len(rows), "reader": name, "thresholds": thr,
           "clean_score_quantiles": {k: {q: float(np.percentile([r[k] for r in rows], q)) for q in (50, 90, 99, 100)}
                                     for k in SCORES},
           "clean_rejected_fraction": float(np.mean([bool(check(r, thr)) for r in rows]))}
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate_thresholds.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _condition(view: Path, recs: list, reader, thr: dict, z_ratio: float) -> dict:
    """One test condition: the dense reader on every drawing, with and without the gate."""
    from iha.clip_dense import UNREADABLE, _read
    from iha.clip_hybrid import margins
    from iha.gate import check, scores
    cache = {}
    for r in recs:
        rel = r["images"][STYLE]
        if rel not in cache:
            cls = reader.classes(view / rel)
            cache[rel] = (_read(cls), bool(check(scores(view / rel, cls), thr)))
    ok = [i for i, r in enumerate(recs) if cache[r["images"][STYLE]][0] is not None]
    e = np.full(len(recs), UNREADABLE)
    y = np.array([r["static_margin"] for r in recs])
    pred = np.full(len(recs), np.nan)
    if ok:
        m = margins([recs[i] for i in ok], np.stack([cache[recs[i]["images"][STYLE]][0] for i in ok]), z_ratio, STYLE)
        pred[ok] = m["vlm"]
        e[ok] = np.abs(m["vlm"] - y[ok]) * 100
    refused = np.array([cache[r["images"][STYLE]][1] for r in recs])
    readable = np.isfinite(pred)
    answered = readable & ~refused              # the assistant answers: the gate passes and the planform is read
    stable = float(np.mean((pred[readable] > 0) == (y[readable] > 0))) if readable.any() else None

    def med(mask):
        return float(np.median(e[mask])) if mask.any() else None
    return {"n": len(recs), "coverage": float(readable.mean()), "sm_medae_pct_mac": float(np.median(e)),
            "stable_acc_readable": stable, "refused_share": float(refused.mean()),
            "no_answer_share": float((~answered).mean()), "unreadable_share": float((~readable).mean()),
            "refused_drawings": int(sum(v[1] for v in cache.values())), "drawings": len(cache),
            "sm_medae_answered": med(answered),
            "stable_acc_answered": float(np.mean((pred[answered] > 0) == (y[answered] > 0))) if answered.any() else None,
            "sm_medae_refused": med(refused & readable),
            "unreadable": f"counts as {UNREADABLE:g} % MAC in sm_medae_pct_mac (every record); a drawing the gate "
                          "passes but whose planform cannot be measured gets no answer from the assistant, so the "
                          "answered and refused medians are over readable records only"}


def robustness(data: Path, reader, out: Path = OUT, split: str = "test", seed: int = 0,
               root: Path | None = None) -> dict:
    from iha.baselines import tail_height_ratio
    from iha.eval_robustness import GATE_KINDS, KINDS, make_view
    from iha.gate import load_thresholds
    thr = load_thresholds(out / "gate_thresholds.json")
    z_ratio = tail_height_ratio(load(data, "train"))
    root = Path(root) if root is not None else data.parent / f"{data.name}_corrupt"
    res = {"split": split, "style": STYLE, "seed": seed, "reader": "clip_dense", "tail_height_ratio": z_ratio,
           "gate": str(out / "gate_thresholds.json"), "kinds": {}}
    for kind in ("clean",) + KINDS + GATE_KINDS:
        view = data if kind == "clean" else make_view(data, split, kind, root, seed)
        res["kinds"][kind] = _condition(view, load(view, split), reader, thr, z_ratio)
        print(kind, json.dumps({k: v for k, v in res["kinds"][kind].items() if k != "unreadable"}), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"robustness_{split}_{STYLE}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def real(reader, earlier_dir: Path, heldout_dir: Path, out: Path = OUT) -> dict:
    """The gate on the dense reader's readings of the nine real top views of the perception stage (the U-Net's gate
    refused all nine U-Net readings): which ones the assistant would refuse, and how good the accepted readings are.
    The drawings (not redistributed) must be the ones scored before: their hashes are checked against
    results/real_v4/perception_dr.json; the readings are those of results/clip_dense_final_v1/real_drawings_seed0.json."""
    import hashlib

    from iha import real_examples as rx
    from iha.clip_dense import REAL_GOOD_MAC
    from iha.gate import load_thresholds
    thr = load_thresholds(out / "gate_thresholds.json")
    saved = json.loads(Path("results/real_v4/perception_dr.json").read_text(encoding="utf-8"))
    sets = {"heldout": [(k, v["spec"], heldout_dir / f"{k.lower().replace(' ', '_')}.png")
                        for k, v in rx.HELDOUT_DRAWINGS.items()],
            "earlier": [(k, spec, earlier_dir / f) for k, (spec, f) in rx.EARLIER_DRAWINGS.items()]}
    res = {"_about": {"reader": "clip_dense", "gate": str(out / "gate_thresholds.json"),
                      "good_reading": f"|MAC error| < {REAL_GOOD_MAC} %",
                      "compare_with": "results/real_v4/perception_dr.json (unet_old: the U-Net's readings and its "
                                      "gate)"}}
    for name, items in sets.items():
        res[name] = {}
        for key, spec, img in items:
            if hashlib.sha256(img.read_bytes()).hexdigest() != saved[name][key]["image_sha256"]:
                raise ValueError(f"{img} is not the drawing scored in results/real_v4")
            r = rx.perception_check(img, getattr(rx, spec), gate=thr, classes=reader.classes(img))
            res[name][key] = {"clip_dense": r["read"]["unet"], "gate_failed": r["gate"]["failed"],
                              "gate_scores": r["gate"]["scores"]}
        rows = [v for v in res[name].values()]
        acc = [v for v in rows if not v["gate_failed"]]
        good = [v for v in acc if v["clip_dense"] is not None and abs(v["clip_dense"]["mac_error_pct"]) < REAL_GOOD_MAC]
        res[name]["_summary"] = {"of": len(rows), "gate_accepted": len(acc), "accepted_good": len(good),
                                 "accepted_unreadable": sum(v["clip_dense"] is None for v in acc),
                                 "u_net_gate_accepted": saved[name]["_summary"]["unet_old"]["gate_accepted"]}
        print(name, json.dumps(res[name]["_summary"]), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "real_drawings_gate.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--what", choices=["gate", "robustness", "advice", "conflicts", "real"], required=True)
    ap.add_argument("--real-drawings", nargs=2, type=Path, metavar=("EARLIER_DIR", "DRAWINGS_DIR"),
                    help="with --what real: the six earlier and the three held-out real top views")
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--corrupt-root", type=Path, default=None, help="where the corrupted copies of the data live")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    from iha.clip_dense import DenseReader
    from iha.weights import DENSE, ensure      # the repository stores the seed-0 weights in parts
    if a.weights.resolve() == DENSE:
        ensure(DENSE)
    if not a.weights.is_file():
        ap.error(f"dense CLIP reader weights not found: {a.weights} (python -m iha.clip_dense --final --seed 0 "
                 "trains and saves them; it needs data/iha_v1)")
    reader = DenseReader(a.weights, threads=a.threads)
    if a.what == "gate":
        r = gate(a.data, reader, a.out)
    elif a.what == "robustness":
        r = robustness(a.data, reader, a.out, root=a.corrupt_root)
    elif a.what == "real":
        if not a.real_drawings:
            ap.error("--what real needs --real-drawings EARLIER_DIR DRAWINGS_DIR")
        r = real(reader, *a.real_drawings, a.out)
    elif a.what == "advice":
        from iha.eval_system import run as system_run
        r = system_run(a.data, None, "test", a.out, STYLE, "vlm", reader=reader)
    else:
        from iha.eval_conflict import run as conflict_run
        r = conflict_run(a.data, "test", a.out, STYLE, reader=reader)
    print(json.dumps(r, indent=1)[:3000])


if __name__ == "__main__":
    main()
