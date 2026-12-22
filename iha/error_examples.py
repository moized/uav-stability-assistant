"""Five failure cases for the error analysis (learning session Ö3, report Section 6), chosen by fixed rules from the
saved per-record predictions (seed 0, hand-drawn style):

  perception_ood     out-of-distribution; the physics on the true geometry is right (oracle error < 0.5 % MAC) but the
                     hybrid is far off: the record nearest the 95th percentile of the hybrid's error
  hybrid_wins_ood    out-of-distribution; the end-to-end model calls the stability wrong and the hybrid right; the
                     largest gap between their errors
  e2e_wins_test      test split; the hybrid calls the stability wrong and the end-to-end model right; the largest gap
  small_error_wrong  test split; the smallest hybrid error among its wrong "stable?" calls (a margin near 0)
  occlusion_passed   test split, occluded drawings that pass the reading-quality gate; the largest hybrid error

For each case: the drawing, the U-Net reading and the true mask side by side (PNG) and the numbers (JSON).

Run: python -m iha.error_examples --data data/iha_v1 --corrupt-root data/iha_v1_corrupt --unet results/seg_v3/unet.pt \
       --pred results/baselines_v2 --pred-corrupt results/robustness_v1 --out results/error_examples_v1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

H, E2E, ORACLE = "hybrid_unet_vlm", "end2end", "oracle_geom"


def _rows(f: Path) -> list:
    with open(f, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _v(r: dict, k: str) -> float:
    try:
        return float(r[k])
    except (KeyError, ValueError):
        return float("nan")


def err(r: dict, m: str) -> float:
    """Absolute static-margin error, % MAC."""
    return abs(_v(r, m) - _v(r, "static_margin")) * 100


def right(r: dict, m: str) -> bool:
    """The method's "stable?" answer agrees with the truth (False when it gave no answer)."""
    p = _v(r, m)
    return bool(np.isfinite(p) and (p > 0) == (_v(r, "static_margin") > 0))


def select(test_rows: list, ood_rows: list) -> dict:
    """Record ids of the first four cases (the occlusion case needs the gate, see run())."""
    out = {}
    cand = [r for r in ood_rows if err(r, ORACLE) < 0.5 and np.isfinite(err(r, H))]
    e = np.array([err(r, H) for r in cand])
    out["perception_ood"] = cand[int(np.argmin(np.abs(e - np.percentile(e, 95))))]["id"]
    c = [r for r in ood_rows if not right(r, E2E) and right(r, H)]
    out["hybrid_wins_ood"] = max(c, key=lambda r: err(r, E2E) - err(r, H))["id"]
    c = [r for r in test_rows if not right(r, H) and right(r, E2E)]
    out["e2e_wins_test"] = max(c, key=lambda r: err(r, H) - err(r, E2E))["id"]
    c = [r for r in test_rows if np.isfinite(err(r, H)) and not right(r, H)]
    out["small_error_wrong"] = min(c, key=lambda r: err(r, H))["id"]
    return out


def numbers(r: dict) -> dict:
    mac = _v(r, "mac")
    return {"id": r["id"], "family": r["family"], "true_static_margin_pct": 100 * _v(r, "static_margin"),
            "hybrid_pct": 100 * _v(r, H), "end2end_pct": 100 * _v(r, E2E), "oracle_pct": 100 * _v(r, ORACLE),
            "hybrid_mac_error_pct": 100 * (_v(r, f"{H}:mac") / mac - 1),
            "hybrid_np_error_pct_mac": 100 * (_v(r, f"{H}:x_np") - _v(r, "x_np")) / mac,
            "hybrid_cg_error_pct_mac": 100 * (_v(r, f"{H}:x_cg") - _v(r, "x_cg")) / mac}


def panel(img: Path, cls: np.ndarray, true_mask: Path, title: str, out: Path, reading: str = "U-Net reading"):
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


def run(data: Path, corrupt_root: Path, unet_path: Path, pred: Path, pred_corrupt: Path, out: Path,
        style: str = "sketch") -> dict:
    from iha.assistant import GATE_FILE
    from iha.gate import check, load_thresholds, scores
    from iha.segment import load_unet, predict_classes
    out.mkdir(parents=True, exist_ok=True)
    unet, thr = load_unet(unet_path), load_thresholds(GATE_FILE)
    test, ood = _rows(pred / f"predictions_test_{style}.csv"), _rows(pred / f"predictions_ood_{style}.csv")
    recs = {json.loads(l)["id"]: json.loads(l) for l in open(data / "records.jsonl", encoding="utf-8")}
    ids = select(test, ood)

    # Occlusion: run the gate on every occluded test drawing; keep the accepted one with the largest hybrid error.
    occ_dir = corrupt_root / "occlude"
    occ = [r for r in _rows(pred_corrupt / "occlude" / f"predictions_test_{style}.csv") if np.isfinite(err(r, H))]
    passed = {}
    for r in occ:
        img = occ_dir / recs[r["id"]]["images"][style]
        if img not in passed:
            passed[img] = not check(scores(img, predict_classes(unet, img)), thr)
    acc = [r for r in occ if passed[occ_dir / recs[r["id"]]["images"][style]]]
    ids["occlusion_passed"] = max(acc, key=lambda r: err(r, H))["id"]

    rows = {**{r["id"]: ("test", data, r) for r in test}, **{r["id"]: ("ood", data, r) for r in ood}}
    occ_rows = {r["id"]: r for r in occ}
    res = {"rules": __doc__.split("\n\n")[1], "style": style, "unet": str(unet_path),
           "occlusion_gate": {"drawings": len(passed), "passed": int(sum(passed.values()))}, "cases": {}}
    for case, rid in ids.items():
        split, root, r = ("test", occ_dir, occ_rows[rid]) if case == "occlusion_passed" else rows[rid]
        rec = recs[rid]
        img = root / rec["images"][style]
        cls = predict_classes(unet, img)
        failed = check(scores(img, cls), thr)
        n = {"case": case, "split": split, **numbers(r), "gate_failed_scores": failed, "image": str(img),
             "text": rec["text"], "png": f"{case}.png"}
        title = (f"{case}: true margin {n['true_static_margin_pct']:.1f} %, hybrid {n['hybrid_pct']:.1f} %, "
                 f"end-to-end {n['end2end_pct']:.1f} %; MAC read {n['hybrid_mac_error_pct']:+.0f} %")
        panel(img, cls, data / rec["masks"][style], title, out / n["png"])
        res["cases"][case] = n
    (out / f"error_examples_{style}.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--corrupt-root", default="data/iha_v1_corrupt")
    ap.add_argument("--unet", default="results/seg_v3/unet.pt")
    ap.add_argument("--pred", default="results/baselines_v2")
    ap.add_argument("--pred-corrupt", default="results/robustness_v1")
    ap.add_argument("--out", default="results/error_examples_v1")
    ap.add_argument("--style", default="sketch")
    a = ap.parse_args()
    r = run(Path(a.data), Path(a.corrupt_root), Path(a.unet), Path(a.pred), Path(a.pred_corrupt), Path(a.out), a.style)
    for k, v in r["cases"].items():
        print(k, v["id"], {q: round(v[q], 1) for q in ("true_static_margin_pct", "hybrid_pct", "end2end_pct",
                                                        "oracle_pct", "hybrid_mac_error_pct", "hybrid_np_error_pct_mac",
                                                        "hybrid_cg_error_pct_mac")}, v["gate_failed_scores"])
    print("occlusion gate:", r["occlusion_gate"])


if __name__ == "__main__":
    main()
