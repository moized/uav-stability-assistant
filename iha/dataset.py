"""Synthetic dataset for the stability assistant.

Each geometry gets one VLM neutral point and `layouts` payload layouts (cheap), two image styles and a mask.
Splits are by geometry (no leakage between layouts of the same aircraft). An out-of-distribution (OOD) test
set uses wider ranges for some parameters. Conflict variants (text contradicts image) are added to val/test.

Run: python -m iha.dataset --out data/iha_v0 --n 300 --n-ood 60 --layouts 2 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from iha.geometry import UAV, sample_uav, structural_cg_positions
from iha.physics import (BATTERY_X_LIMITS, battery_position_for_margin, centre_of_gravity, neutral_point,
                         realistic_layout, static_margin)
from iha.render import render
from iha.text import describe

OOD_RANGES = {"aspect_ratio": (12.0, 15.0), "sweep_deg": (10.0, 20.0), "vh": (0.75, 0.95)}
def _seed(*parts) -> int:
    """Deterministic seed from labels (Python's hash() is randomised between processes)."""
    return zlib.crc32(repr(parts).encode())


TARGET_SM = 0.10          # target static margin for the battery recommendation
SM_BAND = (0.05, 0.25)    # "comfortable" band reported alongside the stable / unstable label


def _geometry_job(args):
    gid, seed, ood = args
    rng = np.random.default_rng(seed)
    uav = sample_uav(rng, ranges=OOD_RANGES if ood else None)
    t0 = time.perf_counter()
    x_np = neutral_point(uav)
    dt = time.perf_counter() - t0
    x_np_avl = None
    if os.environ.get("AVL_BIN"):          # second method, stored as a label-uncertainty check
        from aero.avl import neutral_point as avl_neutral_point
        try:
            x_np_avl = avl_neutral_point(uav)
        except Exception:
            x_np_avl = None
    return gid, uav.to_dict(), x_np, x_np_avl, dt


def _conflict(rec: dict, rng: np.random.Generator) -> dict:
    """Make the text contradict the image: battery outside the fuselage, or a wrong wingspan."""
    r = json.loads(json.dumps(rec))
    kind = "battery_outside" if rng.random() < 0.5 else "span_mismatch"
    if kind == "battery_outside":
        m_b, _ = r["comps"]["battery"]
        r["comps"]["battery"] = [m_b, r["fus_len"] * float(rng.uniform(1.10, 1.40))]
    else:
        r["span_text"] = r["span"] * float(rng.choice([0.6, 1.6]))
    r["text"] = describe(r["span_text"], r["struct_m"], {k: tuple(v) for k, v in r["comps"].items()})
    r["conflict"] = kind
    return r


def build(out: Path, n: int, n_ood: int, layouts: int, seed: int, workers: int = 4) -> dict:
    (out / "img").mkdir(parents=True, exist_ok=True)
    jobs = [(f"g{i:05d}", seed * 100003 + i, False) for i in range(n)]
    jobs += [(f"o{i:05d}", seed * 100003 + 50000 + i, True) for i in range(n_ood)]
    t0 = time.perf_counter()
    # One BLAS thread per worker and fresh (spawned) workers: forked workers with multithreaded BLAS
    # spun at 100 % CPU without progress on 10 Dec 2026.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    with get_context("spawn").Pool(workers) as pool:
        geoms = pool.map(_geometry_job, jobs, chunksize=8)
    t_geom = time.perf_counter() - t0
    rng = np.random.default_rng(seed)
    gids = [g[0] for g in geoms if g[0].startswith("g")]
    perm = rng.permutation(len(gids))
    n_tr, n_va = int(0.7 * len(gids)), int(0.15 * len(gids))
    split_of = {gids[i]: ("train" if k < n_tr else "val" if k < n_tr + n_va else "test") for k, i in enumerate(perm)}
    records, vlm_times = [], []
    for gid, ud, x_np, x_np_avl, dt in geoms:
        vlm_times.append(dt)
        uav = UAV.from_dict(ud)
        split = split_of.get(gid, "ood")
        for style in ("drawing", "sketch"):
            img, mask = render(uav, style, rng=np.random.default_rng(_seed(seed, gid, style)))
            img.save(out / "img" / f"{gid}_{style}.png")
            mask.save(out / "img" / f"{gid}_{style}_mask.png")
        for k in range(layouts):
            lrng = np.random.default_rng(_seed(seed, gid, k))
            sm_, comps, _ = realistic_layout(uav, x_np, lrng)
            m, x_cg = centre_of_gravity(uav, sm_, comps)
            SM = static_margin(x_np, x_cg, uav.wing.mac())
            x_bat = battery_position_for_margin(uav, sm_, comps, x_np, TARGET_SM)
            rec = {"id": f"{gid}_l{k}", "geometry_id": gid, "split": split, "family": uav.family,
                   "span": uav.span, "span_text": uav.span, "fus_len": uav.fus_len, "mac": uav.wing.mac(),
                   "x_le_mac": uav.wing.x_le_mac(), "x_np": x_np, "x_np_avl": x_np_avl, "x_cg": x_cg, "mass": m,
                   "static_margin": SM, "stable": bool(SM > 0), "in_band": bool(SM_BAND[0] <= SM <= SM_BAND[1]),
                   "battery_x_for_target": x_bat,
                   "battery_target_inside": bool(BATTERY_X_LIMITS[0] * uav.fus_len <= x_bat <= BATTERY_X_LIMITS[1] * uav.fus_len),
                   "struct_m": sm_, "struct_x": structural_cg_positions(uav),
                   "comps": {c: list(v) for c, v in comps.items()},
                   "text": describe(uav.span, sm_, comps), "conflict": None,
                   "images": {s: f"img/{gid}_{s}.png" for s in ("drawing", "sketch")},
                   "masks": {s: f"img/{gid}_{s}_mask.png" for s in ("drawing", "sketch")},
                   "geometry": ud}
            records.append(rec)
            if split in ("val", "test", "ood") and k == 0:
                c = _conflict(rec, lrng)
                c["id"] = rec["id"] + "_conflict"
                records.append(c)
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    plain = [r for r in records if r["conflict"] is None]
    summary = {
        "seed": seed, "n_geometries": n, "n_ood_geometries": n_ood, "layouts_per_geometry": layouts,
        "n_records": len(records), "n_conflict_records": len(records) - len(plain),
        "splits": {s: sum(1 for r in plain if r["split"] == s) for s in ("train", "val", "test", "ood")},
        "stable_fraction": float(np.mean([r["stable"] for r in plain])),
        "in_band_fraction": float(np.mean([r["in_band"] for r in plain])),
        "static_margin_pct": {q: float(np.percentile([100 * r["static_margin"] for r in plain], q)) for q in (5, 50, 95)},
        "avl_minus_vlm_pct_mac": (lambda d: {"n": len(d), "median": float(np.median(d)) if d else None,
                                              "abs_median": float(np.median(np.abs(d))) if d else None,
                                              "abs_p95": float(np.percentile(np.abs(d), 95)) if d else None})(
            [100 * (r["x_np_avl"] - r["x_np"]) / r["mac"] for r in plain if r["x_np_avl"] is not None]),
        "vlm_seconds_per_geometry": {"p50": float(np.percentile(vlm_times, 50)), "p95": float(np.percentile(vlm_times, 95))},
        "wall_seconds_geometry_stage": t_geom, "workers": workers,
        "target_static_margin": TARGET_SM, "band": SM_BAND, "ood_ranges": OOD_RANGES,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def add_style(out: Path, style: str, seed: int) -> dict:
    """Render one more image style for every geometry of an existing dataset (decision 36: "technical") and add
    its image and mask to each record. The other styles, the labels and the splits do not change."""
    recs = [json.loads(line) for line in open(out / "records.jsonl", encoding="utf-8")]
    done = set()
    for r in recs:
        gid = r["geometry_id"]
        if gid not in done:
            img, mask = render(UAV.from_dict(r["geometry"]), style, rng=np.random.default_rng(_seed(seed, gid, style)))
            img.save(out / "img" / f"{gid}_{style}.png")
            mask.save(out / "img" / f"{gid}_{style}_mask.png")
            done.add(gid)
        r["images"][style] = f"img/{gid}_{style}.png"
        r["masks"][style] = f"img/{gid}_{style}_mask.png"
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return {"style": style, "geometries": len(done), "records": len(recs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/iha_v0")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n-ood", type=int, default=60)
    ap.add_argument("--layouts", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--add-style", default=None, help="only render this style for an existing dataset in --out")
    a = ap.parse_args()
    if a.add_style:
        print(json.dumps(add_style(Path(a.out), a.add_style, a.seed), indent=2))
        return
    print(json.dumps(build(Path(a.out), a.n, a.n_ood, a.layouts, a.seed, a.workers), indent=2))


if __name__ == "__main__":
    main()
