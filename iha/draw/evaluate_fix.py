"""Corrected drawings, by rules written before any result (23 December 2026).

For every aircraft for which the assistant says "the battery alone cannot do it" (its place for a 10 % margin lies outside the fuselage),
the drawing is changed as little as possible. The same change (wing slide and battery place, in centimetres) is then made to the true
aircraft: does its margin come into 5-25 %, with the battery inside its fuselage?

  python -m iha.draw.evaluate_fix --data iha_v1 --split val --out FILE
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from iha.geometry import UAV

BAND, INSIDE = (0.05, 0.25), (0.04, 0.75)


def truth(job) -> dict:
    """Physics on the true aircraft after the change; also with the battery alone at the end of the fuselage that helps."""
    from iha.draw.correct import shifted, smallest_change
    from iha.draw.design import margin
    from iha.geometry import structural_cg_positions
    from iha.physics import neutral_point
    r, dx, xb = job
    u, comps = UAV.from_dict(r["geometry"]), {k: tuple(v) for k, v in r["comps"].items()}

    def sm(w, x):
        c = {**comps, "battery": (comps["battery"][0], x)}
        return margin(w, neutral_point(w), r["struct_m"], structural_cg_positions(w), c)[1]
    end = (INSIDE[0] if r["battery_x_for_target"] < INSIDE[0] * u.fus_len else INSIDE[1]) * u.fus_len
    best = smallest_change(u, r["struct_m"], {}, comps)                          # what a perfect reader would have done
    return {"after": sm(shifted(u, dx), xb), "inside": bool(INSIDE[0] <= xb / u.fus_len <= INSIDE[1]), "battery_only": sm(u, end), "true_slide": best["wing_by"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--style", default="sketch")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    t = time.time()
    R = [json.loads(line) for line in open(a.data / "records.jsonl", encoding="utf-8")]
    everyone = [r for r in R if r["split"] == a.split and r["conflict"] is None]
    from iha.draw.correct import correct
    from iha.assistant import MODEL_FILE, MODEL_GATE_FILE, assess
    from iha.gate import load_thresholds
    from iha.multimodal import MultimodalReader
    reader, gate, rows, R = MultimodalReader(MODEL_FILE, a.threads), load_thresholds(MODEL_GATE_FILE), [], []
    for r in everyone:
        q = assess(a.data / r["images"][a.style], r["text"], reader=reader, gate=gate)
        if q.get("ok") and not q["battery"]["fits_in_fuselage"]:
            R.append(r)
    for r in R:
        d = correct(a.data / r["images"][a.style], r["text"], reader, gate)
        rows.append({"id": r["id"], "before": r["static_margin"], "answered": d["ok"]} | ({"wing_by": d["wing_by"], "battery_to": d["comps"]["battery"][1], "claimed": d["margin"]} if d["ok"] else {"message": d["message"][:120]}))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    jobs = [(r, x["wing_by"], x["battery_to"]) for r, x in zip(R, rows) if x["answered"]]
    with ProcessPoolExecutor(a.threads, mp_context=get_context("spawn")) as ex:
        for x, y in zip([x for x in rows if x["answered"]], ex.map(truth, jobs, chunksize=4)):
            x.update(y)
    ok = [x for x in rows if x["answered"]]
    good = [BAND[0] <= x["after"] <= BAND[1] and x["inside"] for x in ok]
    out = {"split": a.split, "style": a.style, "all_records": len(everyone), "records": len(rows), "answered": len(ok), "in_band_after": int(sum(good)), "in_band_before": int(sum(BAND[0] <= x["before"] <= BAND[1] for x in rows)),
           "in_band_with_the_battery_alone": int(sum(BAND[0] <= x["battery_only"] <= BAND[1] for x in ok)), "median_error_pct": 100 * float(np.median([abs(x["after"] - 0.10) for x in ok])),
           "wing_moved": int(sum(abs(x["wing_by"]) > 0.002 for x in ok)), "median_slide_cm": 100 * float(np.median([abs(x["wing_by"]) for x in ok])),
           "median_true_slide_cm": 100 * float(np.median([abs(x["true_slide"]) for x in ok])), "seconds": time.time() - t, "rows": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
