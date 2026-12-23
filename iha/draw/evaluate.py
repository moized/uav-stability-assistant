"""How good are the drawings? By rules written before any result (23 December 2026).

  A1  masses only and "static margin 10 %": margin met by physics, battery inside, every mass usual for the drawn size
  A2  the full list of an existing aircraft: overlap of the drawn and the true aircraft from above (the wing stays where it is drawn)
  A3  words: share of the drawings that are what the words say, for wordings met in training and never met, and without the words
  real  five aircraft of student teams, from the list and the static margin in the team's report: overlap with the published shape

  python -m iha.draw.evaluate a1 --data iha_v1 --split val --drawer weights/drawer.pt --reader weights/drawer_reader.pt --pool DIR --out FILE
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from iha.draw.design import DENSITY, GUIDANCE, SPAN, Designer, list_text, misfit, settle
from iha.draw.text import PHRASES, true_phrases, write_request
from iha.draw.data import KEYS, PARTS, PLACE, uav_of
from iha.draw.drawer import to_z
from iha.geometry import FAMILIES, UAV, planform
from iha.physics import BATTERY_X_LIMITS

LOW, HIGH = BATTERY_X_LIMITS
REAL = {"VIPER M2": 0.181, "Duck Force One M1": 0.218, "Cornell 2021-22 M1": 0.550, "UNSW BRICK M1": 0.174, "UCLA Bell-Air M1": 0.150}     # the margins their teams
# report; Cornell reports none, so the value of our physics stands in for it


def records(data: Path, split: str, n: int) -> list:
    """The first loading of the first n aircraft of a split."""
    out = [json.loads(line) for line in open(data / "records.jsonl", encoding="utf-8")]
    return [r for r in out if r["split"] == split and r["conflict"] is None and r["id"].endswith("_l0")][:n]


def source(r: dict, target: float | None = None) -> dict:
    u = UAV.from_dict(r["geometry"])
    return {"span": r["span"], "struct": r["struct_m"], "struct_x": r["struct_x"], "comps": {k: tuple(v) for k, v in r["comps"].items()},
            "margin": r["static_margin"] if target is None else target, "params": {**u.params, "t_tail": float(u.family == "t_tail")}}


def silhouette(u, res: float = 0.005, half: float = 1.7, length: float = 3.3) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.new("1", (round(2 * half / res), round(length / res)), 0)
    d = ImageDraw.Draw(im)
    for polys in planform(u).values():
        for q in polys:
            d.polygon([((y + half) / res, (x + 0.3) / res) for x, y in q], fill=1)
    return np.asarray(im)


def overlap(a, b) -> float:
    A, B = silhouette(a), silhouette(b)
    return float((A & B).sum() / (A | B).sum())


def grade(d: dict, req: dict, target: float) -> dict:
    """A1's three conditions, by physics on the drawn aircraft."""
    u, x = d["uav"], d["comps"]["battery"][1]
    bad = misfit(u, req)
    r = {"margin": d["margin"], "margin_ok": abs(d["margin"] - target) <= 0.01, "battery_ok": bool(LOW <= x / u.fus_len <= HIGH),
         "masses_ok": all(abs(v) < 1e-6 for v in bad.values()), "misfit": bad, "wing_moved": bool(d["wing_moved"])}
    r["ok"] = r["margin_ok"] and r["battery_ok"] and r["masses_ok"]
    return r


class Pool:
    """The training aircraft and the lists they were shown with: for the simple alternatives."""

    def __init__(self, folder: Path):
        P = np.load(folder / "pool.npz")
        self.values, self.t_tail, self.g, F = P["values"], P["t_tail"], [], []
        for f in sorted(folder.glob("text_[0-9]*.json")):
            for r in json.loads(f.read_text(encoding="utf-8")):
                self.g.append(r["g"])
                F.append(self.features(r["struct"], r["comps"], self.values[r["g"], SPAN]))
        self.g, self.F = np.array(self.g), np.array(F)
        self.mean, self.sd = np.nanmean(self.F, 0), np.nanstd(self.F, 0)
        self.Z = np.nan_to_num((self.F - self.mean) / self.sd)

    @staticmethod
    def features(struct: dict, comps: dict, span: float | None) -> list:
        at = lambda k: comps[k][1] / span if span and k in comps and comps[k][1] is not None else np.nan
        return [np.log(struct[k]) if k in struct else np.nan for k in DENSITY] + [np.log(span) if span else np.nan] + [at(k) for k in PARTS]

    def drafts(self, i) -> dict:
        i = np.asarray(i)
        places = np.tile([PLACE[k][0] for k in PARTS], (len(i), 1))
        return {"values": self.values[i], "t_tail": self.t_tail[i], "places": places, "z": to_z(self.values[i], self.t_tail[i], places)}

    def nearest(self, req: dict, k: int) -> dict:
        q = (np.array(self.features(req["struct"], req["comps"], req["span"])) - self.mean) / self.sd
        use = np.isfinite(q)
        d = ((self.Z[:, use] - q[use]) ** 2).sum(1)
        out = []
        for j in np.argsort(d)[:8 * k]:
            if self.g[j] not in out:
                out.append(int(self.g[j]))
        return self.drafts(out[:k])

    def random(self, k: int, rng) -> dict:
        return self.drafts(rng.choice(len(self.values), k, replace=False))


_D = None


def _choose(job):
    """One request with one set of drafts: the chosen design and the first draft as it is."""
    global _D
    if _D is None:
        _D = Designer.__new__(Designer)
    req, dr, target, truth = job
    out, slide = {}, truth is None or req["margin"] is not None
    one = dr.get("before", dr)                                                  # without any selection: the very first draft
    first = settle(one["values"][0], bool(one["t_tail"][0]), one["places"][0], req, slide)
    for name, d in (("best", _D.choose(req, dr, slide=slide)), ("first", first)):
        r = grade(d, req, target)
        r["values"], r["t_tail"], r["list"] = [d["uav"].params[k] for k in KEYS], d["uav"].family == "t_tail", list_text(d)
        if truth is not None:
            r["overlap"] = overlap(d["uav"], truth)
        out[name] = r
    return out


def light(req: dict) -> dict:
    return {k: v for k, v in req.items() if k != "states"}


def run(jobs: list, workers: int = 4) -> list:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    from multiprocessing import get_context
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        return list(ex.map(_choose, jobs, chunksize=4))


def read_back(des: Designer, rows: list) -> dict:
    """The assistant reads every finished drawing with its parts list, as it reads a student's: how far is its margin from the physics?"""
    from iha.assistant import assess
    from iha.render import render
    off, no = [], 0
    for r in rows:
        r = r["best"]
        u = uav_of(r["values"], FAMILIES[int(r["t_tail"])])
        a = assess(render(u, "drawing")[0], r["list"] + (" T-tail." if r["t_tail"] else " Low tail."), reader=des.eye, gate=des.gate)
        r["read_back"] = a.get("static_margin") if a.get("ok") else None
        if a.get("ok"):
            off.append(100 * abs(a["static_margin"] - r["margin"]))
        else:
            no += 1
    return {"median_error_pct": float(np.median(off)), "p90_error_pct": float(np.quantile(off, 0.9)), "in_band": 100 * float(np.mean([r["best"]["read_back"] is not None and 0.05 <= r["best"]["read_back"] <= 0.25 for r in rows])), "no_answer": no}


def share(rows: list, key: str, which: str = "best") -> float:
    return 100 * float(np.mean([r[which][key] for r in rows]))


def compare(des: Designer, pool: Pool, reqs: list, targets: list, truths: list, k: int, seed: int, also: bool = True, workers: int = 4) -> dict:
    """The drawer and the simple alternatives on the same requests."""
    rng, n = np.random.default_rng([seed, 5]), len(reqs)
    dr = []
    for a in range(0, n, 50):
        dr += des.propose(reqs[a:a + 50], k, seed + a)
    sets = {"drawer": dr}
    if also:
        shift = [(i + n // 2) % n for i in range(n)]
        sets |= {"drawer, another request": [{q: v for q, v in dr[i].items() if q not in ("tail_free", "before")} for i in shift], "nearest training list": [pool.nearest(r, k) for r in reqs], "random training aircraft": [pool.random(k, rng) for _ in reqs]}
    jobs = [(light(r), d, t, u) for ds in sets.values() for r, d, t, u in zip(reqs, ds, targets, truths)]
    out = run(jobs, workers)
    return {name: out[i * n:(i + 1) * n] for i, name in enumerate(sets)}


def table(res: dict, keys=("ok", "margin_ok", "battery_ok", "masses_ok")) -> dict:
    t = {}
    for name, rows in res.items():
        t[name] = {w: {k: share(rows, k, w) for k in keys} | ({"overlap": 100 * float(np.median([r[w]["overlap"] for r in rows]))} if "overlap" in rows[0][w] else {}) for w in ("best", "first")}
        print(f"{name:28s} " + " | ".join(f"{w}: " + ", ".join(f"{k} {v:.1f}" for k, v in t[name][w].items()) for w in ("best", "first")))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("a1", "a2", "a3", "real"))
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--k", type=int, default=48)
    ap.add_argument("--drawer", type=Path, required=True)
    ap.add_argument("--reader", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--guidance", type=float, default=GUIDANCE)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--read-back", action="store_true", help="A1: the assistant reads the finished drawings")
    ap.add_argument("--only", action="store_true", help="the drawer alone, without the alternatives")
    ap.add_argument("--with-margin", action="store_true", help="A2: the true margin is written as well")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    t0 = time.time()
    R = records(a.data, a.split, a.n) if a.what != "real" else []
    des = Designer(a.drawer, a.reader, a.workers, a.guidance, a.steps)
    rng = np.random.default_rng([a.seed, 60])
    pool = None if a.only or a.what == "a3" else Pool(a.pool)
    out = {"what": a.what, "split": a.split, "n": len(R), "k": a.k, "guidance": a.guidance, "steps": a.steps}
    if a.what in ("a1", "a2"):
        full = a.what == "a2"
        show = dict(span=full, struct=list(DENSITY), struct_x=False, margin=a.with_margin if full else True, words=[], whole_tail=False)
        texts = [write_request(rng, source(r, None if full else 0.10), {**show, "pos": list(r["comps"]) if full else []}) for r in R]
        reqs = des.read_all([t["text"] for t in texts])
        out["numbers_read_right"] = 100 * float(np.mean([n["meaning"] == m for q, t in zip(reqs, texts) for n, m in zip(q["numbers"], t["meaning"])]))
        res = compare(des, pool, reqs, [0.10 if q["margin"] is None else q["margin"] for q in reqs], [UAV.from_dict(r["geometry"]) if full else None for r in R], a.k, a.seed, not a.only, a.workers)
        out["table"] = table(res)
        if a.read_back:
            out["read_back"] = read_back(des, res["drawer"])
            print("read back:", out["read_back"])
        out["rows"] = {k: [{w: {q: v for q, v in x[w].items() if q != "misfit"} for w in x} for x in rows] for k, rows in res.items()}
    elif a.what == "real":
        from iha.eval_real_aircraft import cases
        from iha.real_examples import uav_from_report
        rows = {r["name"]: r for r in cases()}
        reqs = [des.read(f"{rows[n]['text']} Static margin {100 * m:.1f} %.") for n, m in REAL.items()]
        real = [uav_from_report(rows[n]["aircraft"]) for n in REAL]
        res = compare(des, pool, reqs, list(REAL.values()), real, a.k, a.seed, not a.only, a.workers)
        out["n"], out["rows"] = len(real), {k: [{w: {q: v for q, v in x[w].items() if q != "misfit"} for w in x} for x in rows_] for k, rows_ in res.items()}
        out["overlap"] = {k: {n: 100 * x["best"]["overlap"] for n, x in zip(REAL, rows_)} for k, rows_ in res.items()}
        out["read"] = [{k: q[k] for k in ("text", "struct", "struct_x", "tail", "comps", "span", "margin")} for q in reqs]
        for k, v in out["overlap"].items():
            print(f"{k:28s} " + ", ".join(f"{n} {x:.0f}" for n, x in v.items()))
    elif a.what == "a3":
        S = [source(r, 0.10) for r in R]
        has = [true_phrases(s["params"]) for s in S]
        base = dict(span=False, struct=list(DENSITY), struct_x=False, pos=[], margin=True, whole_tail=False)
        rows = {}
        for c, ((q, lo, hi), _) in PHRASES.items():
            mine = [s for s, h in zip(S, has) if c in h][:40]
            fits = lambda dr: np.mean([[lo <= (v[KEYS.index(q)] if q != "t_tail" else float(t)) <= hi for v, t in zip(d["values"], d["t_tail"])] for d in dr])
            rows[c] = {"lists": len(mine)}
            for name, words, unseen in (("no words", [], False), ("seen", [c], False), ("never seen", [c], True)):
                rr = np.random.default_rng([a.seed, 61])
                reqs = des.read_all([write_request(rr, s, {**base, "words": words}, unseen=unseen)["text"] for s in mine])
                rows[c][name] = 100 * float(fits(des.drafts(reqs, 16, a.seed)))
            print(f"{c:18s} lists {len(mine)}: " + ", ".join(f"{k} {v:.0f} %" for k, v in rows[c].items() if k != "lists"), flush=True)
        out["table"] = rows
        out["mean"] = {k: float(np.mean([r[k] for r in rows.values()])) for k in ("no words", "seen", "never seen")}
        print(out["mean"])
    out["seconds"] = time.time() - t0
    print(f"{out['seconds']:.0f} s", {k: v for k, v in out.items() if k in ("numbers_read_right",)})
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
