"""Training material for the drawer: new aircraft from the familiar ranges, their loadings, design requests, and what the frozen text
tower of our model makes of every number and sentence.

  python -m iha.draw.data pool --out DIR --n 24000 --seed 101          (geometries and their neutral points; 4 processes)
  python -m iha.draw.data text --out DIR --per 3           (requests and text features, in shards; can be resumed)
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from iha.draw.text import write_request
from iha.geometry import FAMILIES, RANGES, sample_uav, structural_cg_positions
from iha.physics import (BATTERY_X_LIMITS, battery_position_for_margin, centre_of_gravity, neutral_point, static_margin,
                         structural_masses)

ROOT = Path(__file__).resolve().parents[2]
KEYS = list(RANGES)                                                    # the 14 numbers a geometry is drawn from
SHAPE = [k for k in KEYS if k not in ("span", "tail_z_ratio")]         # 12 numbers of the shape
PARTS = ("battery", "motor", "avionics", "camera")                     # payload whose place the drawer may choose
PLACE = {"battery": (0.38, 0.20), "motor": (0.02, 0.012), "avionics": (0.40, 0.12), "camera": (0.275, 0.13)}     # mean, spread of x / length


class _Fixed:
    """Stands in for a random generator: hands sample_uav the given numbers in its own order."""

    def __init__(self, values):
        self.v = iter(values)

    def uniform(self, lo, hi):
        return next(self.v)


def uav_of(values, family: str):
    """The aircraft with these 14 numbers (order of RANGES)."""
    return sample_uav(_Fixed([float(x) for x in values]), family)


def _pool_job(a):
    seed, i = a
    rng = np.random.default_rng([seed, i])
    fam = FAMILIES[i % 2]
    u = sample_uav(rng, fam)
    return [u.params[k] for k in KEYS], i % 2, neutral_point(u)


def pool(out: Path, n: int, seed: int, workers: int = 4) -> None:
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_pool_job, [(seed, i) for i in range(n)], chunksize=50))
    np.savez(out / "pool.npz", values=np.array([r[0] for r in rows]), t_tail=np.array([r[1] for r in rows], bool), x_np=np.array([r[2] for r in rows]))
    print(f"{n} aircraft, {time.time() - t:.0f} s")


def loading(u, x_np: float, rng, margin=None, tries: int = 30) -> dict | None:
    """Masses and places for a designed aircraft: the battery is put where the static margin becomes a drawn target (3-32 %) and must fit
    inside the fuselage. None when no payload fits."""
    L, st, sx = u.fus_len, structural_masses(u, rng), structural_cg_positions(u)
    for _ in range(tries):
        c = {"battery": (float(rng.uniform(0.15, 0.90)), 0.0)}
        if rng.random() < 0.8:
            c["motor"] = (float(rng.uniform(0.06, 0.25)), float(rng.uniform(0.0, 0.04)) * L)
        if rng.random() < 0.7:
            c["avionics"] = (float(rng.uniform(0.04, 0.15)), float(rng.uniform(0.20, 0.60)) * L)
        if rng.random() < 0.4:
            c["camera"] = (float(rng.uniform(0.05, 0.60)), float(rng.uniform(0.05, 0.50)) * L)
        if rng.random() < 0.25:
            for k in range(int(rng.integers(1, 3))):
                c[f"other {k + 1}"] = (float(rng.uniform(0.02, 0.30)), float(rng.uniform(0.05, 0.70)) * L)
        target = margin if margin is not None else float(rng.uniform(0.03, 0.32))
        x = battery_position_for_margin(u, st, c, x_np, target)
        if BATTERY_X_LIMITS[0] * L <= x <= BATTERY_X_LIMITS[1] * L:
            c["battery"] = (c["battery"][0], x)
            return {"struct": st, "struct_x": sx, "comps": c, "margin": static_margin(x_np, centre_of_gravity(u, st, c)[1], u.wing.mac())}
    return None


def record(u, d: dict) -> dict:
    """What a request is written from (iha.draw.text.write_request)."""
    return {**d, "span": u.span, "params": {**u.params, "t_tail": float(u.family == "t_tail")}}


def _write_job(a):
    """Requests of one shard: deterministic from the seed, the shard and the row."""
    out, seed, shard, size, per = a
    P = np.load(Path(out) / "pool.npz")
    rows, n = [], len(P["values"])
    for j in range(size):
        i = (shard * size + j) % (n * per)
        rng = np.random.default_rng([seed, 7, i])
        g = i % n
        u = uav_of(P["values"][g], FAMILIES[int(P["t_tail"][g])])
        d = loading(u, float(P["x_np"][g]), rng)
        if d is None:
            continue
        q = write_request(rng, record(u, d))
        rows.append({"g": g, "text": q["text"], "numbers": q["numbers"], "meaning": q["meaning"], "given": {k: (v if not isinstance(v, np.bool_) else bool(v)) for k, v in q["given"].items()},
                     "struct": d["struct"], "comps": d["comps"], "margin": d["margin"], "fus_len": u.fus_len})
    return rows


class TextTower:
    """The frozen text side of our two-tower CLIP: for every number the state at its last digit, for every sentence the state at its end."""

    def __init__(self, reader):
        """reader: iha.multimodal.MultimodalReader, whose model is shared."""
        import torch
        self.torch, self.model, self.tok = torch, reader.model, reader.lists.tok
        for p in self.model.parameters():
            p.requires_grad_(False)

    def pieces(self, texts: list[str], numbers: list[list[dict]]):
        from iha.partslist import sentences
        seqs, own, at, piece, nown = [], [], [], [], []
        for i, (t, nums) in enumerate(zip(texts, numbers)):
            for a, b in sentences(t):
                ids, a0 = [self.tok.sot_token_id], a
                for n in (n for n in nums if a <= n["start"] < b):
                    new = self.tok.encode(t[a0:n["end"]])
                    if len(ids) + len(new) > 74:                       # a very long sentence goes on in a new sequence
                        seqs.append(ids + [self.tok.eot_token_id]); own.append(i)
                        ids, new = [self.tok.sot_token_id], new[-70:]
                    ids += new
                    a0 = n["end"]
                    at.append(len(ids) - 1); piece.append(len(seqs)); nown.append(i)
                ids += self.tok.encode(t[a0:b])[:76 - len(ids)]
                seqs.append(ids + [self.tok.eot_token_id]); own.append(i)
        return seqs, own, at, piece, nown

    def __call__(self, texts, numbers, batch: int = 64):
        """Returns (states of numbers (N, 512), piece of every number, owner of every number, states of pieces (P, 512), owner of every piece)."""
        torch, m = self.torch, self.model
        from iha.multimodal import BF16
        seqs, own, at, piece, nown = self.pieces(texts, numbers)
        order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]))
        H, E = torch.zeros(len(at), 512), torch.zeros(len(seqs), 512)
        by = {}
        for k, p in enumerate(piece):
            by.setdefault(p, []).append(k)
        with torch.inference_mode():
            for a in range(0, len(order), batch):
                idx = order[a:a + batch]
                n = max(len(seqs[k]) for k in idx)
                t = torch.zeros(len(idx), n, dtype=torch.long)
                for r, k in enumerate(idx):
                    t[r, :len(seqs[k])] = torch.tensor(seqs[k])
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=BF16):
                    h = m.token_embedding(t) + m.positional_embedding[:n]
                    h = m.ln_final(m.transformer(h, attn_mask=m.causal[:n, :n]))
                    h = m.context(h, src_key_padding_mask=t == 0).float()
                for r, k in enumerate(idx):
                    E[k] = h[r, len(seqs[k]) - 1]
                    for q in by.get(k, ()):
                        H[q] = h[r, at[q]]
        return H, np.array(piece, int), np.array(nown, int), E, np.array(own, int)


def text(out: Path, weights: Path, seed: int, per: int, size: int, shards: int | None, workers: int = 2) -> None:
    n = len(np.load(out / "pool.npz")["x_np"]) * per
    todo = [k for k in range(shards or -(-n // size)) if not (out / f"text_{k:03d}.npz").is_file()]
    from iha.multimodal import MultimodalReader
    tower = TextTower(MultimodalReader(weights))
    with ProcessPoolExecutor(workers) as ex:
        for k, rows in zip(todo, ex.map(_write_job, [(str(out), seed, k, size, per) for k in todo])):
            t = time.time()
            H, piece, nown, E, own = tower([r["text"] for r in rows], [r["numbers"] for r in rows])
            flat = [x for r in rows for x in r["numbers"]]
            tmp = out / f"text_{k:03d}.tmp.npz"
            np.savez(tmp, H=H.numpy().astype(np.float16), piece=piece, nown=nown, E=E.numpy().astype(np.float16), own=own,
                     value=np.array([x["value"] for x in flat]), kind=np.array([("mass", "length", "percent").index(x["kind"]) for x in flat], np.int8))
            (out / f"text_{k:03d}.json").write_text(json.dumps(rows), encoding="utf-8")
            tmp.replace(out / f"text_{k:03d}.npz")
            print(f"shard {k}: {len(rows)} requests, {len(flat)} numbers, {len(own)} sentences, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("pool", "text"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=24000)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--size", type=int, default=2000)
    ap.add_argument("--shards", type=int, default=None)
    ap.add_argument("--weights", type=Path, default=ROOT / "weights/multimodal_final_seed0.pt")
    a = ap.parse_args()
    pool(a.out, a.n, a.seed) if a.what == "pool" else text(a.out, a.weights, a.seed, a.per, a.size, a.shards)
