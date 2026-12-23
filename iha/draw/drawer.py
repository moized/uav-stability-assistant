"""The drawer: the third part of our CLIP. The image tower sees, the text tower reads, the drawer draws.

It takes what the frozen text tower makes of a request (one state per number, one per sentence, the digits copied; from iha/draw/reader.py what every
number means and which words about the shape there are) and turns noise into an
aircraft: 12 numbers of the shape, the wingspan, the kind of tail and the places of the payload that the request leaves open (18 numbers in
all). Conditional flow matching (Lipman et al., ICLR 2023): the network learns the straight way from noise to an aircraft that fits the
request; drawing means walking that way. The 18 numbers are then drawn as polygons, so every line is sharp.

  python -m iha.draw.drawer train --data DIR --reader weights/drawer_reader.pt --out weights/drawer.pt --steps 60000 --minutes 75 --threads 3
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from iha.draw.text import MEANINGS, PHRASES
from iha.draw.data import KEYS, PARTS, PLACE, SHAPE
from iha.geometry import RANGES

FIELDS = [*SHAPE, "span", "t_tail", *PARTS]                                    # the 18 numbers
N_FLAT = len(SHAPE) + 1                                                        # drawn evenly from their ranges
EDGE = 0.002                                                                   # keeps the ends of the ranges at 2.9 standard deviations
KINDS = ("mass", "length", "percent")
_norm = torch.distributions.Normal(0.0, 1.0)


def to_z(values: np.ndarray, t_tail: np.ndarray, places: np.ndarray) -> np.ndarray:
    """values (n, 14) in the order of RANGES, places (n, 4) as shares of the fuselage's length (nan: no such part) -> (n, 18)."""
    lo, hi = (np.array([RANGES[k][i] for k in FIELDS[:N_FLAT]]) for i in (0, 1))
    u = (values[:, [KEYS.index(k) for k in FIELDS[:N_FLAT]]] - lo) / (hi - lo)
    flat = _norm.icdf(torch.from_numpy(EDGE + (1 - 2 * EDGE) * u.clip(0, 1))).numpy()
    where = (places - np.array([PLACE[k][0] for k in PARTS])) / np.array([PLACE[k][1] for k in PARTS])
    return np.concatenate([flat, np.where(t_tail, 1.0, -1.0)[:, None], where], 1).astype(np.float32)


def from_z(z: np.ndarray) -> dict:
    """The aircraft's numbers: values (n, 14; a low tail's height at the middle of its range), t_tail (n,), places (n, 4)."""
    lo, hi = (np.array([RANGES[k][i] for k in FIELDS[:N_FLAT]]) for i in (0, 1))
    u = ((_norm.cdf(torch.from_numpy(z[:, :N_FLAT].astype(np.float64))).numpy() - EDGE) / (1 - 2 * EDGE)).clip(0, 1)
    vals = np.full((len(z), len(KEYS)), 0.5 * sum(RANGES["tail_z_ratio"]))
    vals[:, [KEYS.index(k) for k in FIELDS[:N_FLAT]]] = lo + u * (hi - lo)
    places = z[:, N_FLAT + 1:] * np.array([PLACE[k][1] for k in PARTS]) + np.array([PLACE[k][0] for k in PARTS])
    return {"values": vals, "t_tail": z[:, N_FLAT] > 0, "places": places.clip([0.04, 0.0, 0.02, 0.02], [0.75, 0.10, 0.90, 0.80])}


def value_features(v: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
    """What a copied number is worth to the network: its size and its logarithm, coarse and fine."""
    unit = torch.tensor([1.0, 1.0, 0.2])[kind]
    x = (v / unit).clamp_min(1e-3)
    base = torch.stack([x, x.log() / 2], -1)
    f = base[..., None] * (math.pi * 2.0 ** torch.arange(-1, 5))
    return torch.cat([base, f.sin().flatten(-2), f.cos().flatten(-2), F.one_hot(kind, 3).float()], -1)          # 2 + 12 + 12 + 3


class Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.nq, self.nm = heads, nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def forward(self, x, memory, mask):
        s = lambda a: a.unflatten(-1, (self.h, -1)).transpose(1, 2)
        k, v = self.kv(self.nm(memory)).chunk(2, -1)
        q, k, v = s(self.q(self.nq(x))).float(), s(k).float(), s(v).float()
        with torch.autocast("cpu", enabled=False):                             # written out: the built-in one's gradient is four times slower here
            w = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).masked_fill(~mask, float("-inf")).softmax(-1)
            y = (w @ v).transpose(1, 2).flatten(-2)
        return self.o(y)


def _ff(d: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))


class Step(nn.Module):
    """One residual step of the hand; the request and the time open, scale and shift it."""

    def __init__(self, w: int):
        super().__init__()
        self.norm, self.film = nn.LayerNorm(w, elementwise_affine=False), nn.Linear(w, 3 * w)
        self.f = nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, c):
        a, b, g = self.film(c).chunk(3, -1)
        return x + g * self.f(self.norm(x) * (1 + a) + b)


class Drawer(nn.Module):
    def __init__(self, d: int = 160, read: int = 2, width: int = 576, draw: int = 6, heads: int = 5, note: int = 40, drop: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(drop)                                           # training only: hides a share of what was read
        self.config = dict(d=d, read=read, width=width, draw=draw, heads=heads, note=note)
        self.number = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, d))    # the state at the number and at the end of its sentence
        self.digits = nn.Sequential(nn.Linear(29, d), nn.GELU(), nn.Linear(d, d))
        self.meaning = nn.Embedding(len(MEANINGS) + 1, d)                      # the last one: not known
        self.sentence = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, d))
        self.nothing = nn.Parameter(torch.randn(d) * 0.02)                     # stands for "no request"
        self.words = nn.Linear(len(PHRASES), d, bias=False)                    # the words about the shape
        self.att, self.ffn = nn.ModuleList(Attention(d, heads) for _ in range(read)), nn.ModuleList(_ff(d) for _ in range(read))
        self.field = nn.Parameter(torch.randn(len(FIELDS), d) * 0.02)          # every number of the aircraft asks the request for itself
        self.ask, self.askf, self.note = Attention(d, heads), _ff(d), nn.Linear(d, note)
        self.inp, self.cond = nn.Linear(len(FIELDS), width), nn.Linear(len(FIELDS) * note, width)
        self.clock = nn.Sequential(nn.Linear(64, width), nn.GELU(), nn.Linear(width, width))
        self.hand = nn.ModuleList(Step(width) for _ in range(draw))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(FIELDS)))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def read(self, b: dict) -> torch.Tensor:
        """The request as one vector (B, 18 * note): what it says about each of the 18 numbers."""
        num = self.number(b["H"]) + self.digits(value_features(b["value"], b["kind"])) + self.meaning(b["meaning"])
        words = b["words"] * ~b["drop"][:, None] if "drop" in b else b["words"]
        x = torch.cat([(self.nothing + self.words(words))[:, None], self.drop(num), self.drop(self.sentence(b["E"]))], 1)
        keep = torch.cat([torch.ones(len(num), 1, dtype=torch.bool), b["has_num"], b["has_sent"]], 1)
        if "drop" in b:
            keep = keep & ~(b["drop"][:, None] & (torch.arange(keep.shape[1]) > 0))
        m = keep[:, None, None, :]
        for a, f in zip(self.att, self.ffn):
            x = x + a(x, x, m)
            x = x + f(x)
        q = self.field.expand(len(x), -1, -1)
        q = q + self.ask(q, x, m)
        return self.drop(self.note(q + self.askf(q)).flatten(1))

    def forward(self, z: torch.Tensor, t: torch.Tensor, said: torch.Tensor) -> torch.Tensor:
        w = t[:, None] * 1000 * torch.exp(-math.log(1e4) * torch.arange(32) / 32)
        c = self.cond(said) + self.clock(torch.cat([w.sin(), w.cos()], -1))
        x = self.inp(z) + c
        for f in self.hand:
            x = f(x, F.silu(c))
        return self.out(x)

    @torch.inference_mode()
    def draw(self, b: dict, k: int = 16, steps: int = 24, seed: int = 0, guidance: float = 1.0, same_noise: bool = False) -> torch.Tensor:
        """k aircraft for every request: (B, k, 18). guidance > 1 leans harder on the request (classifier-free guidance, Ho and Salimans, 2022)."""
        from iha.multimodal import BF16
        said = self.read(b).repeat_interleave(k, 0)
        if guidance != 1.0:
            free = self.read({**b, "drop": torch.ones(len(b["H"]), dtype=torch.bool)}).repeat_interleave(k, 0)
        g = torch.Generator().manual_seed(seed)                               # same_noise: every request starts from the same k points
        z = torch.randn(k, len(FIELDS), generator=g).repeat(len(b["H"]), 1) if same_noise else torch.randn(len(said), len(FIELDS), generator=g)

        def v(z, t):
            tt = torch.full((len(z),), t)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=BF16):    # three times faster where the processor has it
                a = self(z, tt, said).float()
                return a if guidance == 1.0 else self(z, tt, free).float() * (1 - guidance) + guidance * a
        h = 1.0 / steps
        for i in range(steps):                                                # Heun's method: a step, a look, a corrected step
            a = v(z, i * h)
            z = z + h * a if i == steps - 1 else z + 0.5 * h * (a + v(z + h * a, (i + 1) * h))
        return z.unflatten(0, (-1, k))


def batch_of(H, piece, nown, E, own, value, kind, n: int, meaning=None, words=None) -> dict:
    """Pads the states of n requests (flat arrays with owners, as draw_data.TextTower returns them) into one batch. meaning: index in
    MEANINGS for every number (None: not known); words: (n, 12) of 0 and 1, the classes of PHRASES that a request speaks of."""
    H, E = (torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in (H, E))
    cn, cs = np.bincount(nown, minlength=n), np.bincount(own, minlength=n)
    N, S = max(int(cn.max()), 1), max(int(cs.max()), 1)
    b = {"H": torch.zeros(n, N, 1024), "value": torch.ones(n, N), "kind": torch.zeros(n, N, dtype=torch.long), "has_num": torch.zeros(n, N, dtype=torch.bool),
         "E": torch.zeros(n, S, 512), "has_sent": torch.zeros(n, S, dtype=torch.bool), "meaning": torch.full((n, N), len(MEANINGS)), "piece": torch.zeros(n, N, dtype=torch.long),
         "words": torch.zeros(n, len(PHRASES)) if words is None else torch.as_tensor(words, dtype=torch.float32)}
    if len(nown):
        r, c = torch.as_tensor(nown), torch.as_tensor(np.concatenate([np.arange(x) for x in cn]))
        b["H"][r, c] = torch.cat([H, E[torch.as_tensor(piece)]], -1)
        b["value"][r, c], b["kind"][r, c], b["has_num"][r, c] = torch.as_tensor(value, dtype=torch.float32), torch.as_tensor(kind, dtype=torch.long), True
        first = np.concatenate([[0], np.cumsum(cs)])[:-1]                      # the first piece of every request
        b["piece"][r, c] = torch.as_tensor(np.asarray(piece) - first[np.asarray(nown)], dtype=torch.long)
        if meaning is not None:
            b["meaning"][r, c] = torch.as_tensor(np.asarray(meaning), dtype=torch.long)
    r, c = torch.as_tensor(own), torch.as_tensor(np.concatenate([np.arange(x) for x in cs]))
    b["E"][r, c], b["has_sent"][r, c] = E, True
    return b


class Requests:
    """All shards of iha/draw/data.py in memory; batch(rows) pads the chosen requests."""

    def __init__(self, folder: Path, reader: Path | None = None):
        """reader: the heads of iha/draw/reader.py; they only say in which sentence of a request each of its words stands."""
        files = sorted(folder.glob("text_[0-9]*.npz"))
        files = [f for f in files if ".tmp" not in f.name]
        P, parts, rows, a, p = np.load(folder / "pool.npz"), [], [], 0, 0
        for f in files:
            d = dict(np.load(f))
            j = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
            d["piece"], d["nown"], d["own"] = d["piece"] + p, d["nown"] + a, d["own"] + a
            parts.append(d)
            rows += j
            a, p = a + len(j), p + len(d["E"])
        cat = lambda k: np.concatenate([d[k] for d in parts])
        self.H, self.E, self.piece, self.value, self.kind, nown, own = (cat(k) for k in ("H", "E", "piece", "value", "kind", "nown", "own"))
        self.n0, self.s0 = (np.concatenate([[0], np.cumsum(np.bincount(x, minlength=a))]) for x in (nown, own))
        self.rows, g = rows, np.array([r["g"] for r in rows])
        self.meaning = np.array([MEANINGS.index(m) for r in rows for m in r["meaning"]])
        places = np.array([[r["comps"][k][1] / r["fus_len"] if k in r["comps"] else np.nan for k in PARTS] for r in rows])
        z = to_z(P["values"][g], P["t_tail"][g], places)
        if reader is not None:
            from iha.draw.reader import load as load_reader
            with torch.inference_mode():
                score = load_reader(reader).words(torch.from_numpy(self.E)).numpy()
            self.said, names = np.zeros((len(self.E), len(PHRASES)), np.float32), list(PHRASES)
            for i, r in enumerate(rows):
                for c in (names.index(w) for w in r["given"]["words"]):
                    self.said[self.s0[i] + int(score[self.s0[i]:self.s0[i + 1], c].argmax()), c] = 1
        self.weight = torch.from_numpy((~np.isnan(z)).astype(np.float32))
        self.z, self.g = torch.from_numpy(np.nan_to_num(z)), g

    def batch(self, rows) -> dict:
        ni = [np.arange(self.n0[i], self.n0[i + 1]) for i in rows]
        si = [np.arange(self.s0[i], self.s0[i + 1]) for i in rows]
        n, s = np.concatenate(ni).astype(int), np.concatenate(si).astype(int)
        new = np.concatenate([[0], np.cumsum([len(x) for x in si])])
        nown, own = np.repeat(np.arange(len(rows)), [len(x) for x in ni]), np.repeat(np.arange(len(rows)), [len(x) for x in si])
        piece = self.piece[n] - np.array([self.s0[i] for i in rows])[nown] + new[nown]
        b = batch_of(self.H[n], piece, nown, self.E[s], own, self.value[n], self.kind[n], len(rows), self.meaning[n])
        if hasattr(self, "said"):
            r, c = torch.as_tensor(own), torch.as_tensor(np.concatenate([np.arange(len(x)) for x in si]))
            b["said"] = torch.zeros(*b["has_sent"].shape, len(PHRASES))
            b["said"][r, c] = torch.from_numpy(self.said[s])
            b["words"] = b["said"].amax(1)
        return b


def shorten(b: dict, rng: torch.Generator, some: float = 0.25, wrong: float = 0.01, silent: float = 0.1) -> dict:
    """Training only. A share of the requests loses half of its sentences with the numbers in them (a user may say little), a few numbers
    get a wrong meaning, and some requests come without meanings, so that the drawer does not lean on the reader alone."""
    n, S = b["has_sent"].shape
    keep = (torch.rand(n, S, generator=rng) < 0.5) | (torch.rand(n, 1, generator=rng) >= some)
    none = ~(keep & b["has_sent"]).any(1)
    keep[none] = True
    b["has_sent"] = b["has_sent"] & keep
    b["has_num"] = b["has_num"] & keep.gather(1, b["piece"])
    m = b["meaning"]
    m = torch.where(torch.rand(m.shape, generator=rng) < wrong, torch.randint(len(MEANINGS), m.shape, generator=rng), m)
    b["meaning"] = torch.where(torch.rand(n, 1, generator=rng) < silent, torch.full_like(m, len(MEANINGS)), m)
    b["words"] = (b["said"] * b["has_sent"][..., None]).amax(1) * (torch.rand(n, 1, generator=rng) >= silent)
    return b


def loss_of(model, data, rows, rng: torch.Generator, times: int, drop: float) -> torch.Tensor:
    b = data.batch(rows)
    if drop:
        b = shorten(b, rng)
        b["drop"] = torch.rand(len(rows), generator=rng) < drop
    said = model.read(b)
    z1, w = (x[torch.as_tensor(rows)].repeat_interleave(times, 0) for x in (data.z, data.weight))
    z0 = torch.randn(z1.shape, generator=rng)
    t = torch.rand(len(z1), generator=rng)
    v = model(z0 + t[:, None] * (z1 - z0), t, said.repeat_interleave(times, 0))
    return (((v - (z1 - z0)) ** 2) * w).sum() / w.sum()


def train(folder: Path, reader: Path, out: Path, steps: int, batch: int, times: int, lr: float, seed: int, threads: int, size: dict, minutes: float, start: Path | None = None,
          drop: float = 0.0) -> None:
    """start: weights to go on from (a second stage with a small learning rate). The weights with the lowest loss on the aircraft kept back are
    the ones that stay."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    data = Requests(folder, reader)
    seen = np.unique(data.g)
    hold = seen[-min(600, len(seen) // 10):]                                   # aircraft kept back to watch the loss
    is_hold = np.isin(data.g, hold)
    fit, val = np.flatnonzero(~is_hold), np.flatnonzero(is_hold)[:1024]
    model = Drawer(**size) if start is None else load(start).train()
    model.drop.p = drop
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98), fused=True)
    ck, k0, log, t0 = out.with_suffix(".resume.pt"), 0, [], time.time()
    if ck.is_file():
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); ema, k0, log = s["ema"], s["step"], s["log"]
    spent = log[-1]["minutes"] if log else 0.0
    print(f"{len(fit)} requests, {len(seen) - len(hold)} aircraft, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, from step {k0}", flush=True)
    rng_t, run = torch.Generator().manual_seed(seed + 1 + k0), []
    rng = np.random.default_rng([seed, k0])

    def held() -> float:
        now = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        with torch.inference_mode():
            g = torch.Generator().manual_seed(0)
            r = float(np.mean([float(loss_of(model.eval(), data, val[i:i + 256], g, 2, 0.0)) for i in range(0, len(val), 256)]))
        model.load_state_dict(now)
        model.train()
        return r
    for k in range(k0, steps):
        frac = max(k / steps, (time.time() - t0) / 60 / minutes + spent / minutes if minutes else 0)
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (k + 1) / (500 if start is None else 50)) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(frac, 1))))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = loss_of(model, data, rng.choice(fit, batch, replace=False), rng_t, times, 0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run.append(float(loss.detach()))
        d = min(0.999, (k + 1) / (k + 20))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()), list(model.state_dict().values()), 1 - d)
        last = k + 1 == steps or frac >= 1
        if (k + 1) % 500 == 0 or last:
            log.append({"step": k + 1, "loss": float(np.mean(run)), "held": held(), "minutes": spent + (time.time() - t0) / 60})
            run = []
            print(json.dumps({a: round(b, 4) for a, b in log[-1].items()}), flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ema": ema, "step": k + 1, "log": log}, ck.with_suffix(".tmp"))
            ck.with_suffix(".tmp").replace(ck)
            if log[-1]["held"] <= min(x["held"] for x in log):
                save(out, ema, model.config, {"log": log, "seed": seed, "data": str(folder.name), "requests": len(fit), "aircraft": len(seen) - len(hold), "parameters": sum(p.numel() for p in model.parameters())})
        if last:
            break


def save(path: Path, state: dict, config: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}, "config": config, "meta": meta}, path)


def load(path: Path) -> Drawer:
    d = torch.load(path, map_location="cpu", weights_only=False)
    m = Drawer(**d["config"])
    m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in d["state"].items()})
    return m.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("train",))
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--reader", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--times", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=0, help="stop after this many minutes of training (the learning rate falls to its end by then)")
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--read", type=int, default=2)
    ap.add_argument("--width", type=int, default=576)
    ap.add_argument("--draw", type=int, default=6)
    ap.add_argument("--start", type=Path, default=None, help="go on from these weights")
    ap.add_argument("--drop", type=float, default=0.0)
    a = ap.parse_args()
    train(a.data, a.reader, a.out, a.steps, a.batch, a.times, a.lr, a.seed, a.threads, dict(d=a.d, read=a.read, width=a.width, draw=a.draw), a.minutes, a.start, a.drop)
