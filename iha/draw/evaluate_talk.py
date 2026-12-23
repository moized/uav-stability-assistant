"""Changing a drawn UAV by a message, by rules written before any result (23 December 2026).

For every aircraft a UAV is drawn from its masses and a margin of 10 %; then one message asks for a change: a mass, a difference, a margin, a camera, a
wingspan, two of these, or a word about the shape, in English or Turkish. Half of the sentence patterns (NEW) were never tried before the test.
Done right means: every value asked for is in the new design, no other mass and no other number of the shape changed, the margin is within 1 point
of the wanted one, and the battery is inside the fuselage. Readings are also compared without the second reader, and without the context.

  python -m iha.draw.evaluate_talk --data iha_v1 --split val --out FILE
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from iha.draw.design import DENSITY, Designer
from iha.draw.text import PHRASES, WISH, write_request
from iha.draw.data import KEYS
from iha.draw.edit import numbers_of
from iha.draw.evaluate import records, source
from iha.physics import BATTERY_X_LIMITS
from iha.draw.talk import read, revise

TRIED = {"battery": ["battery {m}", "Make the battery {m}.", "Use a {m} battery instead.", "pil {m} olsun", "Pili {m} yap"],
         "difference": ["make the battery {d} lighter", "reduce the battery by {d}", "pili {d} azalt"],
         "margin": ["margin {p} %", "I want a static margin of {p} %.", "Marj %{p} olsun."],
         "camera": ["Add a {m} camera.", "{m} kamera ekle"],
         "span": ["Make the wingspan {s}.", "Kanat açıklığı {s} olsun"],
         "wing": ["The wing weighs {m}.", "kanat ağırlığı {m} olsun"], "fuselage": ["fuselage {m}", "gövde {m}"],
         "two": ["battery {m} and margin {p} %", "Pil {m}, marj %{p}"]}
NEW = {"battery": ["Swap the battery for a {m} one.", "The battery should weigh {m}.", "What if the battery were {m}?", "Pil {m} olsa nasıl olur?", "Batarya olarak {m} kullan", "Pilin kütlesini {m} olarak değiştir"],
       "difference": ["We found a battery that is {d} lighter.", "Cut the battery by {d}.", "Pili {d} hafiflet", "Bataryadan {d} eksilt"],
       "margin": ["Can we have {p} % margin?", "Set the static margin to {p} percent.", "Go for a {p} % margin.", "Statik marjı %{p} yap", "Hedef marj %{p}", "Marjı yüzde {p} olarak ayarla"],
       "camera": ["Put a {m} camera in it.", "It also carries a camera of {m}.", "Bir de {m} kamera koy", "{m} ağırlığında bir kamera takıyoruz"],
       "span": ["I need a wingspan of {s}.", "Scale it to a {s} span.", "Açıklığı {s} yap", "{s} kanat açıklığı istiyorum"],
       "wing": ["Our wing came out at {m}.", "Kanat {m} çıktı"], "fuselage": ["The body is {m} now.", "Gövdemiz {m}"],
       "two": ["Use a {m} battery and a {p} % margin.", "With a battery of {m}, keep the margin at {p} %.", "Pili {m} yap, marj da %{p} olsun"]}
KINDS = ["battery", "difference", "margin", "camera", "span", "wing", "fuselage", "two", "shape", "shape"]


def message(kind: str, d: dict, rng, patterns: dict) -> tuple[str, dict]:
    """The sentence and what it asks for: {part or span or margin: value} or {"shape": phrase}."""
    r10 = lambda x: 10 * round(x / 10)
    if kind == "shape":
        have = numbers_of(d["uav"])
        ok = [c for c, ((q, lo, hi), _) in PHRASES.items() if not lo <= (have[KEYS.index(q)] if q != "t_tail" else float(d["uav"].family == "t_tail")) <= hi]
        c = ok[rng.integers(len(ok))]
        lang = ["en", "tr"][rng.integers(2)]
        form = [f for f in WISH[lang] if "{W}" in f]
        return form[rng.integers(len(form))].replace("{W}", str(rng.choice(PHRASES[c][1][lang]))), {"shape": c}
    say = patterns[kind][rng.integers(len(patterns[kind]))]
    now = {**d["struct"], **{k: v[0] for k, v in d["comps"].items()}}
    m = {"battery": now["battery"] * rng.uniform(0.7, 1.5), "two": now["battery"] * rng.uniform(0.7, 1.5), "camera": rng.uniform(0.1, 0.4), "wing": now["wing"] * rng.uniform(0.8, 1.25),
         "fuselage": now["fuselage"] * rng.uniform(0.8, 1.25)}.get(kind, 0.0)
    m, p, s, diff = r10(1000 * m), int(rng.integers(6, 21)), r10(100 * d["uav"].span * rng.uniform(0.87, 1.15)), r10(1000 * now["battery"] * rng.uniform(0.1, 0.3))
    unit = lambda g: f"{g} g" if rng.random() < 0.8 or g < 1000 else f"{g / 1000:.2f} kg"
    text = say.format(m=unit(m), p=p, s=f"{s} cm" if rng.random() < 0.6 else f"{s / 100:.1f} m" if s % 10 == 0 else f"{s} cm", d=f"{diff} g")
    want = {"battery": {"battery": m / 1000}, "difference": {"battery": now["battery"] - diff / 1000}, "margin": {"margin": p / 100}, "camera": {"camera": m / 1000}, "span": {"span": s / 100},
            "wing": {"wing": m / 1000}, "fuselage": {"fuselage": m / 1000}, "two": {"battery": m / 1000, "margin": p / 100}}[kind]
    return text, want


def said(r: dict) -> dict:
    out = {**r["struct"], **{k: v[0] for k, v in r["comps"].items() if v[0] is not None}}
    for k in ("tail", "span", "margin"):
        if r[k] is not None:
            out[k] = r[k]
    return out


def right(r: dict, want: dict) -> bool:
    if "shape" in want:
        return not said(r) and r["words"] == [want["shape"]]
    got = said(r)
    return set(got) == set(want) and all(abs(got[k] - v) < 0.011 * max(v, 0.05) for k, v in want.items()) and not r["words"]


def grade(d: dict, new: dict, want: dict) -> dict:
    a, b = {**d["struct"], **{k: v[0] for k, v in d["comps"].items()}}, {**new["struct"], **{k: v[0] for k, v in new["comps"].items()}}
    target = want.get("margin", d["target"])
    x, y = numbers_of(d["uav"]), numbers_of(new["uav"])
    asked = all(abs((new["uav"].span if k == "span" else new["target"] if k == "margin" else b.get(k, 0)) - v) < 0.011 * max(v, 0.05) for k, v in want.items() if k != "shape")
    keys = [i for i, k in enumerate(KEYS) if k not in ("wing_x_ratio", "vh", "vv", "tail_z_ratio", "span")]                            # these follow the wing's slide
    if "shape" in want:
        q, lo, hi = PHRASES[want["shape"]][0]
        v = float(new["uav"].family == "t_tail") if q == "t_tail" else y[KEYS.index(q)]
        asked = lo - 0.02 * abs(lo) <= v <= hi + 0.02 * abs(hi)
        keys = [i for i in keys if KEYS[i] != q]
    others = all(abs(b[k] - v) < 1e-6 for k, v in a.items() if k not in want) and set(b) - set(a) <= set(want) and all(abs(x[i] - y[i]) < 0.03 * max(abs(x[i]), 0.1) + (0.6 if KEYS[i] == "sweep_deg" else 0) for i in keys)
    place = new["comps"]["battery"][1] / new["uav"].fus_len
    r = {"asked": bool(asked), "others_kept": bool(others), "margin_ok": abs(new["margin"] - target) <= 0.01, "battery_inside": bool(BATTERY_X_LIMITS[0] <= place <= BATTERY_X_LIMITS[1])}
    return {**r, "ok": all(r.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--patterns", choices=("tried", "new"), default="tried")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    t0, des = time.time(), Designer(threads=a.threads)
    R = records(a.data, a.split, a.n + a.skip)[a.skip:]
    show = dict(span=None, struct=list(DENSITY), struct_x=False, margin=True, words=[], whole_tail=False, pos=[])
    rows = []
    for i, rec in enumerate(R, a.skip):
        rng = np.random.default_rng([a.seed, 77, i])
        req = write_request(rng, source(rec, 0.10), show)["text"]
        d = des(req, seed=i, check=False)
        d["target"] = 0.10
        kind = KINDS[i % len(KINDS)]
        text, want = message(kind, d, rng, TRIED if a.patterns == "tried" else NEW)
        ways = {"model, list as context, second reader": (True, True), "model, list as context": (True, False), "model, message alone": (False, False)}
        reads = {w: right(read(text, d, des, c, q), want) for w, (c, q) in ways.items()}
        rows.append({"id": rec["id"], "kind": kind, "message": text, "want": want, "read": reads, **grade(d, revise(d, text, des, seed=i), want)})
    mean = lambda f: 100 * float(np.mean([f(r) for r in rows]))
    out = {"split": a.split, "patterns": a.patterns, "messages": len(rows), "done_right_pct": mean(lambda r: r["ok"]), **{k + "_pct": mean(lambda r, k=k: r[k]) for k in ("asked", "others_kept", "margin_ok", "battery_inside")},
           "read_right_pct": {w: mean(lambda r, w=w: r["read"][w]) for w in rows[0]["read"]}, "by_kind": {k: mean(lambda r: 0) or 100 * float(np.mean([r["ok"] for r in rows if r["kind"] == k])) for k in dict.fromkeys(KINDS)}, "rows": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1, ensure_ascii=False), f"{time.time() - t0:.0f} s")
    for r in rows:
        if not r["ok"] or not r["read"]["model, list as context, second reader"]:
            print("-", r["kind"], "|", r["message"], "|", r["want"], {k: r[k] for k in ("asked", "others_kept", "margin_ok", "battery_inside")}, r["read"])
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
