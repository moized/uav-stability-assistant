"""What the numbers and the words of a design request mean: two small heads on the frozen text tower.

The tower was trained on parts lists and reads sentence by sentence. A request says more: a static margin, and often one mass for the whole
tail ("tail 60 g" is the whole tail when no fin is named anywhere). So the head looks at all numbers of a request together: for each, the
tower's state at the number and at the end of its sentence, the tower's embeddings of the words just before and just after it (up to the
next comma), its size and its place in the order. It names one of 12 meanings
(iha.draw.text.MEANINGS); the unit rules out the impossible ones. Digits are copied from the text, never written by the network.

The second head finds the words about the shape, 12 classes (long slender wing, T-tail, ...; design_text.PHRASES), in the state at the end of
a sentence. Its form was chosen on training wordings kept back; the "unseen" wordings were not looked at.

  python -m iha.draw.reader numbers --data DIR --out weights/drawer_reader.pt
  python -m iha.draw.reader words --data DIR --out weights/drawer_reader.pt          (adds the second head to the file)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from iha.draw.text import MEANINGS, PHRASES, numbers_in, word_sentence
from iha.draw.drawer import KINDS, Attention, _ff, batch_of, value_features

_NOT = {"mass": ("span", "margin"), "length": ("whole tail", "margin"), "percent": tuple(m for m in MEANINGS if m != "margin")}
ALLOWED = torch.tensor([[m not in _NOT[k] for m in MEANINGS] for k in KINDS])
STRUCT = ("wing", "htail", "vtail", "fuselage")
_SEPARATOR = re.compile(r"[;\n]|,(?!\d)|\.(?=\s|$)")


class NumberReader(nn.Module):
    def __init__(self, d: int = 160, layers: int = 2, heads: int = 5, most: int = 40):
        super().__init__()
        self.most = most
        self.near = nn.Sequential(nn.LayerNorm(1024), nn.Dropout(0.1), nn.Linear(1024, d))
        self.inp, self.digits = nn.Sequential(nn.LayerNorm(1024), nn.Dropout(0.1), nn.Linear(1024, d)), nn.Sequential(nn.Linear(29, d), nn.GELU(), nn.Linear(d, d))
        self.order = nn.Parameter(torch.randn(most, d) * 0.02)
        self.att, self.ffn = nn.ModuleList(Attention(d, heads) for _ in range(layers)), nn.ModuleList(_ff(d) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(MEANINGS)))

    def forward(self, b: dict) -> torch.Tensor:
        """b: drawer.batch_of with "near" (near_words). Scores (requests, numbers, 12)."""
        n = b["H"].shape[1]
        x = self.inp(b["H"]) + self.near(b["near"]) + self.digits(value_features(b["value"], b["kind"])) + self.order[torch.arange(n).clamp_max(self.most - 1)]
        m = (b["has_num"] | ~b["has_num"].any(1, keepdim=True))[:, None, None, :]
        for a, f in zip(self.att, self.ffn):
            x = x + a(x, x, m)
            x = x + f(x)
        return self.out(x).masked_fill(~ALLOWED[b["kind"]], -1e9)


class WordReader(nn.Module):
    """(sentences, 512) -> (sentences, 12): above 0, the sentence speaks of the class."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Dropout(0.1), nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, len(PHRASES)))

    def forward(self, E: torch.Tensor) -> torch.Tensor:
        return self.f(F.normalize(E.float(), dim=-1) * 22.6)

    @torch.inference_mode()
    def said(self, E: torch.Tensor, own, n: int) -> torch.Tensor:
        """(n, 12) of 0 and 1: the word classes in the sentences of every request."""
        out = torch.zeros(n, len(PHRASES))
        return out.scatter_reduce(0, torch.as_tensor(np.asarray(own))[:, None].expand(-1, len(PHRASES)), (self(E) > 0).float(), "amax")


def train_words(folder: Path, out: Path, threads: int, steps: int = 3000, sentences: int = 16000, decay: float = 0.05) -> None:
    from iha.draw.data import TextTower
    from iha.assistant import MODEL_FILE
    from iha.multimodal import MultimodalReader
    torch.manual_seed(0)
    t, rng, names = time.time(), np.random.default_rng(7), list(PHRASES)
    made = [word_sentence(rng) for _ in range(sentences)]
    tower = TextTower(MultimodalReader(MODEL_FILE, threads))
    E1, own = tower([x for x, _ in made], [[] for _ in made])[3:]
    first = np.unique(own, return_index=True)[1]
    E1, Y1 = E1[torch.as_tensor(first)], torch.zeros(len(made), 12)
    for i, (_, k) in enumerate(made):
        Y1[i, [names.index(c) for c in k]] = 1
    print(f"{len(made)} sentences, {time.time() - t:.0f} s", flush=True)
    from iha.draw.drawer import Requests
    data = Requests(folder)
    Y2 = torch.zeros(len(data.rows), 12)
    for i, r in enumerate(data.rows):
        Y2[i, [names.index(c) for c in r["given"]["words"]]] = 1
    seen = np.unique(data.g)
    is_val = np.isin(data.g, seen[-min(600, len(seen) // 10):])
    fit, val, m = np.flatnonzero(~is_val), np.flatnonzero(is_val), WordReader()

    def best(rows):                                                            # the strongest sentence of every request
        si = np.concatenate([np.arange(data.s0[i], data.s0[i + 1]) for i in rows])
        o = torch.as_tensor(np.repeat(np.arange(len(rows)), [data.s0[i + 1] - data.s0[i] for i in rows]))
        return torch.full((len(rows), 12), -30.0).scatter_reduce(0, o[:, None].expand(-1, 12), m(torch.from_numpy(data.E[si])), "amax")
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i, j = torch.as_tensor(rng.integers(len(made), size=512)), rng.choice(fit, 256, replace=False)
        loss = F.binary_cross_entropy_with_logits(m(E1[i]), Y1[i]) + F.binary_cross_entropy_with_logits(best(j), Y2[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    m.eval()
    with torch.inference_mode():
        p, y = best(val) > 0, Y2[val] > 0
    held = {"requests": len(val), "word_classes": int(y.sum()), "found": int((p & y).sum()), "false": int((p & ~y).sum()), "requests_right": int((p == y).all(1).sum())}
    d = torch.load(out, map_location="cpu", weights_only=False)
    d["words"], d["held_out_words"] = {k: v.half() for k, v in m.state_dict().items()}, held
    torch.save(d, out)
    print(f"{time.time() - t:.0f} s; held-out aircraft: {held}")


def neighbours(text: str, numbers: list[dict], tok) -> tuple[list, list]:
    """Token ids of the words before and after every number, up to the separators around it and to the numbers next to it."""
    cuts, before, after = [0] + [m.end() for m in _SEPARATOR.finditer(text)] + [len(text)], [], []
    for i, n in enumerate(numbers):
        a = max([c for c in cuts if c <= n["start"]] + ([numbers[i - 1]["stop"]] if i else []))
        b = min([c for c in cuts if c > n["start"]] + ([numbers[i + 1]["start"]] if i + 1 < len(numbers) else []))
        before.append(tok.encode(text[a:n["start"]])[-14:])
        after.append(tok.encode(text[n["stop"]:b])[:14] if b > n["stop"] else [])
    return before, after


def near_words(before: list, after: list, table: torch.Tensor) -> torch.Tensor:
    """(N, 1024): mean embedding of the words before and after every number. table: the text tower's token embedding."""
    out = []
    for lists in (before, after):
        at = torch.tensor([0, *np.cumsum([len(x) for x in lists])[:-1]])
        out.append(F.embedding_bag(torch.tensor([i for x in lists for i in x] or [0]), table, at, mode="mean"))
    return torch.cat(out, 1)


def with_near(b: dict, near: torch.Tensor) -> dict:
    b["near"] = torch.zeros(*b["H"].shape[:2], 1024)
    b["near"][b["has_num"]] = near.float()
    return b


def train(folder: Path, out: Path, steps: int, threads: int, batch: int = 192) -> None:
    from iha.draw.drawer import Requests
    from iha.assistant import MODEL_FILE
    from iha.multimodal import Lists, load_model
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    t0 = time.time()
    data = Requests(folder)
    Y = [torch.tensor([MEANINGS.index(m) for m in r["meaning"]]) for r in data.rows]
    table, tok = load_model(MODEL_FILE)[0].token_embedding.weight.detach().float(), Lists().tok
    words = [neighbours(r["text"], r["numbers"], tok) for r in data.rows]
    full = lambda rows: with_near(data.batch(rows), near_words([x for i in rows for x in words[i][0]], [x for i in rows for x in words[i][1]], table))
    print(f"{len(words)} requests ready, {time.time() - t0:.0f} s", flush=True)
    seen = np.unique(data.g)
    is_val = np.isin(data.g, seen[-min(600, len(seen) // 10):])                               # the aircraft the drawer keeps back as well
    fit, val, t, rng = np.flatnonzero(~is_val), np.flatnonzero(is_val), time.time(), np.random.default_rng(0)
    m = NumberReader()
    opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / 100) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * k / steps))))
    for k in range(steps):
        rows = rng.choice(fit, batch, replace=False)
        b = full(rows)
        loss = F.cross_entropy(m(b)[b["has_num"]], torch.cat([Y[i] for i in rows]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
    m.eval()
    right, whole, each = 0, 0, {c: [0, 0] for c in MEANINGS}
    with torch.inference_mode():
        for i in range(0, len(val), 256):
            b = full(val[i:i + 256])
            p = m(b).argmax(-1)
            for j, r in enumerate(val[i:i + 256]):
                ok = p[j][b["has_num"][j]] == Y[r]
                right, whole = right + int(ok.sum()), whole + bool(ok.all())
                for y, o in zip(Y[r].tolist(), ok.tolist()):
                    each[MEANINGS[y]][0] += o
                    each[MEANINGS[y]][1] += 1
    n = sum(v[1] for v in each.values())
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.half() for k, v in m.state_dict().items()}, "held_out": {"right": right, "numbers": n, "whole_requests": whole, "requests": len(val), "by_meaning": each}}, out)
    print(f"{steps} steps, {time.time() - t:.0f} s; held-out aircraft: {right / n:.3%} of {n} numbers, {whole / len(val):.2%} of {len(val)} requests without a mistake; {each}")


def load(path: Path) -> NumberReader:
    d = torch.load(path, map_location="cpu", weights_only=False)
    m = NumberReader()
    m.load_state_dict({k: v.float() for k, v in d["state"].items()})
    m.words = WordReader()                                                     # the second head travels with the first
    m.words.load_state_dict({k: v.float() for k, v in d["words"].items()})
    return m.eval()


def meanings(text: str, numbers: list[dict], states: tuple, tower, head) -> list[str]:
    H, piece, nown, E, own = states
    b = batch_of(H, piece, nown, E, own, np.array([n["value"] for n in numbers]), np.array([KINDS.index(n["kind"]) for n in numbers]), 1)
    with torch.inference_mode():
        b = with_near(b, near_words(*neighbours(text, numbers, tower.tok), tower.model.token_embedding.weight.detach().float()))
        return [MEANINGS[i] for i in head(b)[0].argmax(-1)]


def _clause(text: str, n: dict) -> tuple[int, int]:
    """The piece of the text between the separators around a number."""
    cuts = [0] + [m.end() for m in _SEPARATOR.finditer(text)] + [len(text)]
    a = max(c for c in cuts if c <= n["start"])
    return a, min(c for c in cuts if c > n["start"])


def _name(text: str, a: int, b: int, numbers: list[dict]) -> str:
    """What the text calls a part the model files under "other": the words of its piece without numbers, units and small words."""
    s = text[a:b]
    for n in sorted(numbers, key=lambda n: -n["start"]):
        if a <= n["start"] < b:
            s = s[:n["start"] - a] + " " + s[min(n["stop"], b) - a:]
    s = re.sub(r"\b(?:at|from|the|nose|weighs|is|and|sits|mounted|we|put|a|an|mass|position|behind|aft|of|on|burundan|burnun|ve|uzakta|gerisinde|mesafede|"
               r"ağırlığı|konumu|geliyor)\b", " ", s, flags=re.IGNORECASE)
    return " ".join(re.sub(r"[^\w\s-]", " ", s).split())[:20].strip(" -").lower()


def split(states: tuple, n: int) -> list[tuple]:
    """The tower's states of n texts read together, one tuple per text."""
    H, piece, nown, E, own = states
    a, b = np.searchsorted(nown, np.arange(n + 1)), np.searchsorted(own, np.arange(n + 1))
    return [(H[a[i]:a[i + 1]], piece[a[i]:a[i + 1]] - b[i], nown[a[i]:a[i + 1]] * 0, E[b[i]:b[i + 1]], own[b[i]:b[i + 1]] * 0) for i in range(n)]


def request(text: str, tower, head: NumberReader, states: tuple | None = None) -> dict:
    """A request in the fields the design needs: struct {part: kg}, struct_x {part: m}, tail (kg of the whole tail or None), comps
    {part: [kg, m or None]}, span, margin; words: the classes of design_text.PHRASES it speaks of; states: what the drawer reads."""
    nums = [n for n in numbers_in(text) if n["value"] > 0]
    states = tower([text], [nums]) if states is None else states
    out = {"text": text, "numbers": nums, "states": states, "struct": {}, "struct_x": {}, "tail": None, "comps": {}, "span": None, "margin": None}
    out["words"] = [c for c, w in zip(PHRASES, head.words.said(states[3], states[4], 1)[0]) if w]
    if not nums:
        return out
    for n, m in zip(nums, meanings(text, nums, states, tower, head)):
        n["meaning"] = m
    places = [n for n in nums if n["kind"] == "length" and n["meaning"] != "span"]
    for n in nums:
        m, v = n["meaning"], n["value"]
        if m in ("span", "margin"):
            out[m] = v if out[m] is None else out[m]
        elif n["kind"] == "mass":
            near = [p for p in places if p["meaning"] == m and "of" not in p]                    # the place written nearest to this mass
            p = min(near, key=lambda p: abs(p["start"] - n["start"]), default=None)
            if p is not None:
                p["of"] = True
            x = None if p is None else p["value"]
            if m == "whole tail":
                out["tail"] = (out["tail"] or 0.0) + v
            elif m in STRUCT:
                out["struct"][m] = out["struct"].get(m, 0.0) + v
                if x is not None:
                    out["struct_x"][m] = x
            else:
                name = m
                if m == "other":
                    name = _name(text, *_clause(text, n), nums) or "part"
                k = name
                j = 2
                while k in out["comps"]:
                    k, j = f"{name} {j}", j + 1
                out["comps"][k] = [v, x]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("numbers", "words"))
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    train(a.data, a.out, a.steps, a.threads) if a.what == "numbers" else train_words(a.data, a.out, a.threads)
