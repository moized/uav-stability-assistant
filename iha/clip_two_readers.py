"""Two CLIP readers together (decision 54, Astra round J, round d): the dense reader's nose and wing root, the
landmark reader's other points. No training.

Round A's oracle substitution showed that the landmark reader's eight tip points are good, and that nearly all of its
loss is in five points: the nose and the four roots hidden under the fuselage. The dense reader measures the nose and
the wing root from many pixels: the first body row, and straight-line fits of the leading edge and the chord over the
span. For the same drawing and seed, the hybrid takes from the dense reader's class map the longitudinal position of
the nose and of the wing root's leading and trailing edges. Their transverse position and the other eleven points
stay the landmark reader's. Then come the same analytic conversion (iha.clip_landmarks.vector_from_landmarks) and the
same physics. There is no fitted coefficient, no bias correction and no per-aircraft choice. The rules were written
before any result (decision 54, round d, in the project's decision log).

Pixel conventions. The masks are drawn by PIL, which fills the rows floor(top) .. floor(bottom) of the renderer's
continuous coordinates (tests/test_clip_two_readers.py checks this), so the first body row r0 puts the nose at
r0 + 0.5 on average. The wing root is placed from the nose with the dense reader's own numbers: its leading edge at
x_le_root behind the nose, its trailing edge chord_root behind that (on true masks the fitted root chord is about
0.2 px longer than the true one, so no pixel-count correction is applied; the alignment check before any result
showed that subtracting one pixel made it 0.8 px too short). The class map is deskewed as
iha.segment.deskew_classes does it (scipy.ndimage.rotate about the array centre), and the measured points are rotated
back with the inverse of that rotation.

Run: python -m iha.clip_two_readers --data DATA --seed 0 --dense-weights weights/clip_dense_range_seed0.pt
     python -m iha.clip_two_readers --data DATA --check-true-inputs   (the alignment check with true inputs)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from iha.clip_landmarks import LANDMARKS, landmarks_px, vector_from_landmarks
from iha.eval_range_split import STYLE, _parts

IDX = {n: k for k, n in enumerate(LANDMARKS)}
FROM_DENSE = ("nose", "wing_root_le", "wing_root_te")


def deskew_angle(cls: np.ndarray) -> float | None:
    """The rotation iha.segment.deskew_classes applies to this class map, in degrees, or None when it applies none."""
    ys, xs = np.nonzero(cls > 0)
    if len(xs) < 10:
        return None
    w, v = np.linalg.eigh(np.cov(np.stack([xs - xs.mean(), ys - ys.mean()])))
    major = v[:, int(np.argmax(w))]
    angle = float(np.degrees(np.arctan2(major[1], major[0])))
    angle = angle - 180 if angle > 90 else angle + 180 if angle < -90 else angle
    if abs(angle) > 20 or abs(angle) < 0.3:
        return None
    return angle


def rotate_back(points_cr: np.ndarray, angle: float | None, size: int) -> np.ndarray:
    """Points (column, row) of the deskewed map, in continuous coordinates, back in the drawing's frame: the inverse
    of scipy.ndimage.rotate(cls, angle, reshape=False) about the array centre."""
    p = np.asarray(points_cr, dtype=np.float64)
    if angle is None:
        return p.copy()
    t = np.deg2rad(angle)
    cs, sn = np.cos(t), np.sin(t)
    c0 = size / 2                     # (size - 1) / 2 in index coordinates is size / 2 in continuous ones
    dx, dy = p[..., 0] - c0, p[..., 1] - c0
    return np.stack([cs * dx - sn * dy + c0, sn * dx + cs * dy + c0], axis=-1)


def dense_points(cls: np.ndarray) -> dict | None:
    """The nose and the wing root's leading and trailing edges measured from a class map as
    iha.segment.geometry_from_classes measures them, as (column, row) points in the drawing's continuous frame;
    None where that measurement would fail."""
    from scipy import ndimage

    from iha.segment import _fit_trapezoid
    angle = deskew_angle(cls)
    c = cls if angle is None else ndimage.rotate(cls, angle, reshape=False, order=0, mode="constant", cval=0)
    body = c > 0
    rows = np.nonzero(body.any(axis=1))[0]
    if len(rows) < 5:
        return None
    r0 = int(rows.min())
    fus = c == 1
    center = float(np.median(np.nonzero(fus)[1])) if fus.any() else float(np.nonzero(body.any(axis=0))[0].mean())
    fus_w = float(np.median(fus.sum(axis=1)[fus.sum(axis=1) > 0])) if fus.any() else 2.0
    for k in (2, 3):                  # the same failure rule as geometry_from_classes: both surfaces readable
        if (c == k).sum() < 5:
            return None
    m = c == 2
    rr = np.nonzero(m.any(axis=1))[0]
    t, _ = _fit_trapezoid(m[rr.min():rr.max() + 1], int(rr.min()), center, fus_w / 2)
    if t is None:
        return None
    h = c == 3
    hr = np.nonzero(h.any(axis=1))[0]
    th, _ = _fit_trapezoid(h[hr.min():hr.max() + 1], int(hr.min()), center, fus_w / 2)
    if th is None:
        return None
    col, nose = center + 0.5, r0 + 0.5
    pts = np.array([[col, nose],                                      # nose
                    [col, nose + (t.x_le_root - r0)],                 # wing root LE: the dense reader's x_le_root
                    [col, nose + (t.x_le_root - r0) + t.chord_root]])  # wing root TE: its chord_root
    back = rotate_back(pts, angle, cls.shape[0])
    return dict(zip(FROM_DENSE, back))


def body_axes(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The landmark reader's span axis e_y and body axis e_x (nose to tail), as in vector_from_landmarks."""
    pairs = [("wing_tip_le_right", "wing_tip_le_left"), ("wing_tip_te_right", "wing_tip_te_left"),
             ("htail_tip_le_right", "htail_tip_le_left"), ("htail_tip_te_right", "htail_tip_te_left")]
    d = sum(p[IDX[r]] - p[IDX[left]] for r, left in pairs)
    e_y = d / np.linalg.norm(d)
    e_x = np.array([-e_y[1], e_y[0]])
    if np.dot(p[IDX["fuselage_end"]] - p[IDX["nose"]], e_x) < 0:
        e_x = -e_x
    return e_x, e_y


def hybrid_points(landmarks: np.ndarray, dense: dict) -> np.ndarray:
    """The 14 points with the longitudinal position of the nose and of the wing root's edges taken from the dense
    reader; their transverse position and the other 11 points stay the landmark reader's."""
    p = np.asarray(landmarks, dtype=np.float64).copy()
    e_x, _ = body_axes(p)
    for name in FROM_DENSE:
        k = IDX[name]
        p[k] = p[k] + np.dot(np.asarray(dense[name]) - p[k], e_x) * e_x
    return p


def _errors(recs: list, V: list, z_ratio: float) -> np.ndarray:
    """|static-margin error| in % MAC (VLM) per record; an unreadable drawing (None) counts as the largest error."""
    from iha.clip_dense import UNREADABLE
    from iha.clip_hybrid import margins
    ok = [i for i, v in enumerate(V) if v is not None]
    e = np.full(len(recs), UNREADABLE)
    if ok:
        m = margins([recs[i] for i in ok], np.stack([V[i] for i in ok]), z_ratio, STYLE)
        y = np.array([recs[i]["static_margin"] for i in ok])
        e[ok] = np.abs(m["vlm"] - y) * 100
        e_sign = (m["vlm"] > 0) == (y > 0)
        return e, ok, e_sign
    return e, ok, np.array([], dtype=bool)


def _paired(e_new: np.ndarray, e_old: np.ndarray, groups: np.ndarray, seed: int = 0, n: int = 2000) -> dict:
    """Median difference and relative reduction (1 - median new / median old) with geometry-clustered intervals."""
    from iha.stats import resample_indices
    rng = np.random.default_rng(seed)
    diffs, reds = [], []
    for ix in resample_indices(len(e_new), rng, n, groups):
        a, b = np.median(e_new[ix]), np.median(e_old[ix])
        diffs.append(a - b)
        reds.append(100 * (1 - a / b))
    a, b = float(np.median(e_new)), float(np.median(e_old))
    return {"median_new": a, "median_old": b, "difference": a - b,
            "difference_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "reduction_pct": 100 * (1 - a / b),
            "reduction_ci95": [float(np.percentile(reds, 2.5)), float(np.percentile(reds, 97.5))]}


def range_split(data: Path, sp: dict, seed: int, dense_weights: Path, landmark_result: Path, round1_result: Path,
                threads: int = 4) -> dict:
    """Round d on the outer part of the range split: the hybrid of the same seed's two readers (each trained on the
    inner part only), against round 1's recorded dense reader on the same records."""
    from iha.clip_dense import DenseReader, _read
    _, ev = _parts(data, sp, None)
    if set(sp["inner"]) & set(sp["outer"]):
        raise ValueError("Overlapping geometry IDs")
    lm = json.loads(landmark_result.read_text(encoding="utf-8"))
    r1 = json.loads(round1_result.read_text(encoding="utf-8"))
    if lm["seed"] != seed or r1["seed"] != seed:
        raise ValueError("The two readers' result files must be of this seed")
    lpts = {p["id"]: np.array(p["landmarks_px"]) for p in lm["outer_predictions"]}
    r1v = {p["id"]: p["planform"] for p in r1["outer_predictions"]}
    if {r["id"] for r in ev} != set(lpts) or set(lpts) != set(r1v):
        raise ValueError("The result files do not cover exactly the outer part's records")
    z_ratio = lm["tail_height_ratio_inner"]
    if abs(z_ratio - r1["tail_height_ratio_inner"]) > 1e-12:
        raise ValueError("The two readers were trained on different inner parts")
    reader = DenseReader(dense_weights, threads=threads)
    paths = sorted({r["images"][STYLE] for r in ev})
    maps = {p: reader.classes(data / p) for p in paths}
    dense = {p: dense_points(c) for p, c in maps.items()}
    # Inference-path check (no part of the criterion): these class maps, read as round 1 read them, should give
    # round 1's recorded planforms (same weights; one drawing at a time here, batches of 8 there).
    ref = {r["images"][STYLE]: r1v[r["id"]] for r in ev}
    gaps = []
    for p, c in maps.items():
        v = _read(c)
        gaps.append(0.0 if v is None and ref[p] is None else float("inf") if (v is None) != (ref[p] is None)
                    else float(np.max(np.abs(v - np.array(ref[p], dtype=float)))))
    consistency = {"n_drawings": len(paths), "identical": int(sum(g == 0.0 for g in gaps)),
                   "max_abs_difference": float(max(gaps))}
    V = [None if dense[r["images"][STYLE]] is None
         else vector_from_landmarks(hybrid_points(lpts[r["id"]], dense[r["images"][STYLE]])) for r in ev]
    e, ok, sign = _errors(ev, V, z_ratio)
    V1 = [None if r1v[r["id"]] is None else np.array(r1v[r["id"]], dtype=float) for r in ev]
    e1, _, _ = _errors(ev, V1, z_ratio)
    groups = np.array([r["geometry_id"] for r in ev])
    bar = float(r1["outer"]["sm_medae_pct_mac_vlm"])
    med = float(np.median(e))
    return {"design": "clip_two_readers", "seed": seed, "n": len(ev), "coverage": len(ok) / len(ev),
            "sm_medae_pct_mac_vlm": med, "sm_mae_pct_mac_vlm": float(np.mean(e[ok])) if ok else None,
            "stable_acc_vlm": float(sign.mean()) if len(sign) else None,
            "round1_recorded_median": bar, "round1_recomputed_median": float(np.median(e1)),
            "passes": bool(med < bar and len(ok) == len(ev)),
            "against_round1": _paired(e, e1, groups, seed),
            "landmark_alone_median": float(lm["outer"]["sm_medae_pct_mac_vlm"]),
            "dense_maps_match_round1": consistency,
            "inputs": {"dense_weights": str(dense_weights), "landmark_result": str(landmark_result),
                       "round1_result": str(round1_result)},
            "predictions": [{"id": r["id"], "geometry_id": r["geometry_id"], "abs_error_pct_mac": float(x),
                             "planform": None if v is None else [float(a) for a in v]}
                            for r, v, x in zip(ev, V, e)]}


def check_true_inputs(data: Path, sp: dict, part: str = "inner") -> dict:
    """The alignment check, before any result: the hybrid fed the true class maps and the true points of the part's
    drawings, with the two references (the true points alone; the true maps read by geometry_from_classes)."""
    from PIL import Image

    from iha.baselines import tail_height_ratio
    from iha.clip_hybrid import targets
    from iha.geometry import UAV
    fit, ev = _parts(data, sp, None)
    recs = fit if part == "inner" else ev
    ds_seed = json.loads((data / "summary.json").read_text(encoding="utf-8"))["seed"]
    z_ratio = tail_height_ratio(fit)
    true_pts, hyb, offsets = [], [], []
    seen = {}
    for r in recs:
        T = landmarks_px(UAV.from_dict(r["geometry"]), r["geometry_id"], ds_seed)
        m = r["masks"][STYLE]
        if m not in seen:
            seen[m] = dense_points(np.array(Image.open(data / m)))
        d = seen[m]
        true_pts.append(vector_from_landmarks(T))
        if d is None:
            hyb.append(None)
            continue
        H = hybrid_points(T, d)
        e_x, _ = body_axes(T)
        offsets.append([float(np.dot(H[IDX[n]] - T[IDX[n]], e_x)) for n in FROM_DENSE])
        hyb.append(vector_from_landmarks(H))
    Y = targets(data, recs, STYLE)
    masks = [None if not np.isfinite(y).all() else y for y in Y]
    out = {"part": part, "n": len(recs)}
    for name, V in (("true_points", true_pts), ("true_maps_measured", masks), ("hybrid_true_inputs", hyb)):
        e, ok, _ = _errors(recs, V, z_ratio)
        out[name] = {"sm_medae_pct_mac_vlm": float(np.median(e)), "coverage": len(ok) / len(recs)}
    o = np.array(offsets)
    out["offset_along_body_px"] = {n: {"median": float(np.median(o[:, k])), "mean": float(o[:, k].mean()),
                                       "p90_abs": float(np.percentile(np.abs(o[:, k]), 90))}
                                   for k, n in enumerate(FROM_DENSE)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--split", type=Path, default=Path("results/range_split_v1/split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/clip_two_readers_v1"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dense-weights", type=Path, default=None)
    ap.add_argument("--landmark-result", type=Path, default=None)
    ap.add_argument("--round1-result", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--check-true-inputs", choices=["inner", "outer"], default=None)
    a = ap.parse_args()
    sp = json.loads(a.split.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    if a.check_true_inputs:
        r = check_true_inputs(a.data, sp, a.check_true_inputs)
        (a.out / f"check_true_inputs_{a.check_true_inputs}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(json.dumps(r, indent=1))
        return
    s = a.seed
    r = range_split(a.data, sp, s, a.dense_weights or Path(f"weights/clip_dense_range_seed{s}.pt"),
                    a.landmark_result or Path(f"results/clip_landmarks_v1/clip_landmarks_blocks8_seed{s}.json"),
                    a.round1_result or Path(f"results/clip_dense_v1/clip_dense_blocks8_seed{s}.json"), a.threads)
    (a.out / f"clip_two_readers_seed{s}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items() if k != "predictions"}, indent=1))


if __name__ == "__main__":
    main()
