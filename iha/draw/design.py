"""A sentence in, a UAV out.

  "Draw a UAV with a T-tail. Wing 400 g, fuselage 700 g, battery 500 g, tail 200 g. Static margin 10 %."

1. The text tower of our CLIP reads the sentence; a head names what every number means (iha/draw/reader.py).
2. The drawer turns the tower's states into aircraft (iha/draw/drawer.py): K drafts from K samples of noise.
3. Physics balances every draft: the battery goes where the wanted static margin needs it. Drafts whose parts would be too heavy or too
   light for their size, or whose battery does not fit, drop out; of the rest the most typical one is kept.
4. The assistant reads the finished drawing with its parts list, as it would read a student's, and says what margin it sees.

  python -m iha.draw.design --text "..." --out DIR          (DIR/sheet.png, DIR/drawing.png, DIR/design.json)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from iha.draw.text import MEANINGS, PHRASES
from iha.draw.data import KEYS, PARTS, TextTower, uav_of
from iha.geometry import FAMILIES, RANGES, structural_cg_positions
from iha.physics import BATTERY_X_LIMITS, neutral_point
from iha.text import STRUCT_NAMES

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "weights"
DENSITY = {"wing": (0.8, 1.6), "htail": (0.5, 1.0), "vtail": (0.5, 1.0), "fuselage": (0.3, 0.8)}      # kg/m2, the fuselage kg/m (iha.physics)
USUAL_BATTERY, TARGET, BAND = 0.5, 0.10, (0.05, 0.25)
TAIL_MOST, TAIL_BEHIND = 0.5, 0.25   # tail area as a share of the wing's, at most; its distance behind the wing in mean chords, at least (tidy)
TAIL_HEAVY = 0.45                   # a tail of more than this share of the wing's mass does not steer the drawing (98 % of the training lists are below)
OTHER_KINDS = {                     # kinds of aircraft that the drawer never saw: named in the request, the answer says so (key words, not the model)
    "a flying wing": r"flying[- ]?wing|tail-?less|(?:without|no) (?:a |any )?tail\b(?! (?:mass|weight))|\bdelta[- ](?:wing|kanat)|blended[- ]wing|uçan kanat|kuyruksuz|kuyru(?:k|ğu) (?:yok|olmasın|olmayan)",
    "a canard": r"\b[ck]anard|tail[- ]first|tail (?:\w+ ){0,2}(?:in front|at the front)|kuyruk (?:\w+ )?önde|kuyruk (?:\w+ )?önünde",
    "a V-tail": r"\bv[- ]?(?:tail|kuyruk)",
    "a biplane": r"\bbi-?plane|\btwo (?:main )?wings|tandem wing|çift kanat|iki kanat(?:lı|\b)(?! uc)",
    "a twin-boom aircraft": r"twin[- ]?boom|twin[- ]?tail|çift (?:bom|kuyruk)",
    "an aircraft with rotors": r"copter|helikopter|\bvtol\b|(?:multi|quad)-?rotor|(?:dört|döner) (?:pervane|kanat)"}
GUIDANCE = 2.0                      # how hard a draft leans on the request (chosen on validation lists among 1, 1.5, 2 and 3)
SPAN, WING_X = KEYS.index("span"), KEYS.index("wing_x_ratio")


def sizes(u) -> dict:
    return {"wing": u.wing.area(), "htail": u.htail.area(), "vtail": u.vtail.area(symmetric=False), "fuselage": u.fus_len}


def masses(u, req: dict) -> tuple[dict, list]:
    """Masses of the four structural parts: as written; the whole tail's mass shared by area; else the usual one for the drawn size."""
    s, st, assumed = sizes(u), {}, []
    for k in STRUCT_NAMES:
        if k in req["struct"]:
            st[k] = req["struct"][k]
        elif req["tail"] is not None and k in ("htail", "vtail"):
            other = "vtail" if k == "htail" else "htail"
            rest = req["tail"] - req["struct"].get(other, 0.0)
            st[k] = max(rest, 0.0) * (1.0 if other in req["struct"] else s[k] / (s["htail"] + s["vtail"]))
        else:
            st[k] = s[k] * sum(DENSITY[k]) / 2
            assumed.append(k)
    return st, assumed


def misfit(u, req: dict) -> dict:
    """How far the written masses are from what parts of the drawn size usually weigh: log of the factor, 0 inside the usual range."""
    s, out = sizes(u), {}
    said = dict(req["struct"])
    if req["tail"] is not None:
        said["tail"], s["tail"] = req["tail"], s["htail"] + s["vtail"]
    for k, m in said.items():
        lo, hi = DENSITY.get(k, DENSITY["htail"])
        out[k] = float(max(np.log(m / s[k] / hi), 0.0) - max(np.log(lo * s[k] / m), 0.0))
    return out


def tidy(u) -> bool:
    """Does it look like an aircraft: a tail clearly smaller than the wing and clearly behind it? Of the training aircraft 98 % do."""
    w, h, y = u.wing, u.htail, min(u.wing.semi_span, u.htail.semi_span)
    edge = lambda t, y: t.x_le_root + (t.x_le_tip - t.x_le_root) * y / t.semi_span
    gap = min(edge(h, q) - edge(w, q) - w.chord_root - (w.chord_tip - w.chord_root) * q / w.semi_span for q in (0.0, y))
    return h.area() <= TAIL_MOST * w.area() and gap >= TAIL_BEHIND * w.mac()


def heavy_tail(req: dict) -> bool:
    tail = req["struct"].get("htail", 0.0) + req["struct"].get("vtail", 0.0) if req["tail"] is None else req["tail"]
    return "wing" in req["struct"] and tail > TAIL_HEAVY * req["struct"]["wing"]


def without_tail_mass(req: dict) -> dict:
    """The request as the drawer reads it when the tail's mass is not written."""
    keep = [i for i, n in enumerate(req["numbers"]) if not (n["kind"] == "mass" and n["meaning"] in ("whole tail", "htail", "vtail"))]
    h, piece, nown, e, own = req["states"]
    return {**req, "numbers": [req["numbers"][i] for i in keep], "states": (h[keep], piece[keep], nown[keep], e, own)}


def box(m: float, u) -> float:
    """Length along the fuselage that a part of this mass takes in the picture."""
    v, w = m / 1900.0, u.fus_width
    side = min(0.62 * w, max(0.022, (v / 3.2) ** (1 / 3)))
    return float(np.clip(v / side ** 2, 1.1 * side, 0.17 * u.fus_len))


def balance(u, x_np: float, st: dict, sx: dict, comps: dict, target: float) -> float:
    """Where the battery has to be for the target margin."""
    m_b = comps["battery"][0]
    rest = sum(m * x for k, (m, x) in comps.items() if k != "battery") + sum(st[k] * sx[k] for k in st)
    total = sum(st.values()) + sum(m for m, _ in comps.values())
    return (total * (x_np - target * u.wing.mac()) - rest) / m_b


def margin(u, x_np: float, st: dict, sx: dict, comps: dict) -> tuple[float, float]:
    total = sum(st.values()) + sum(m for m, _ in comps.values())
    x = (sum(st[k] * sx[k] for k in st) + sum(m * x for m, x in comps.values())) / total
    return x, (x_np - x) / u.wing.mac()


def spread(u, x_np, st, sx, comps: dict, free: list, target: float, battery_free: bool) -> dict:
    """Parts whose place is ours to choose make room for each other; the battery follows the balance."""
    L, c = u.fus_len, dict(comps)
    for _ in range(12):
        if battery_free:
            c["battery"] = (c["battery"][0], balance(u, x_np, st, sx, c, target))
        span = {k: (0.0, 0.03 * L + 0.05) if k == "motor" else (x - box(m, u) / 2, x + box(m, u) / 2) for k, (m, x) in c.items()}
        hit = lambda k, a, b: any(a < q and p < b for j, (p, q) in span.items() if j != k)
        moved = False
        for k in sorted((k for k in free if k not in ("battery", "motor")), key=lambda k: -c[k][0]):
            m, x = c[k]
            if hit(k, *span[k]):
                w = box(m, u)
                spots = [s for s in np.linspace(0.10 * L, 0.80 * L, 141) if not hit(k, s - w / 2, s + w / 2)]
                if spots:
                    x = float(min(spots, key=lambda s: abs(s - x)))
                    c[k], span[k], moved = (m, x), (x - w / 2, x + w / 2), True
        if not moved:
            break
    return c


def settle(values: np.ndarray, t_tail: bool, places: np.ndarray, req: dict, slide: bool = True) -> dict:
    """One draft with its balance. Written numbers stay as written; the battery (or, when its place is written or it does not fit, the
    wing) goes where the margin needs it. slide=False: the wing stays where it was drawn."""
    v = np.array(values, float)
    if req["span"]:
        v[SPAN] = req["span"]
    target = TARGET if req["margin"] is None else req["margin"]

    def build(wing_x: float | None = None, battery_x: float | None = None) -> dict:
        w = v.copy()
        if wing_x is not None:
            w[WING_X] = wing_x
        u = uav_of(w, FAMILIES[int(t_tail)])
        L, x_np = u.fus_len, neutral_point(u)
        st, assumed = masses(u, req)
        sx = {**structural_cg_positions(u), **req["struct_x"]}
        comps, free = {}, []
        for k, (m, x) in req["comps"].items():
            if x is None:
                free.append(k)
                base = k.split(" ")[0]
                x = float(places[PARTS.index(base)] if base in PARTS else 0.42) * L
            comps[k] = (m, x)
        if "battery" not in comps:
            comps["battery"] = (USUAL_BATTERY, places[0] * L)
            free.append("battery")
            assumed.append("battery")
        if battery_x is not None:
            comps["battery"] = (comps["battery"][0], battery_x * L)
        comps = spread(u, x_np, st, sx, comps, free, target, "battery" in free and battery_x is None)
        x_cg, sm = margin(u, x_np, st, sx, comps)
        return dict(uav=u, x_np=x_np, x_cg=x_cg, margin=sm, struct=st, struct_x=sx, comps=comps, assumed=assumed, free=free, wing_moved=None if wing_x is None else wing_x - v[WING_X])

    lo, hi = BATTERY_X_LIMITS
    d = build()
    place = d["comps"]["battery"][1] / d["uav"].fus_len
    if "battery" in d["free"]:
        if lo <= place <= hi:
            return d
        fixed = float(np.clip(place, 0.06, 0.70))
    else:
        if abs(d["margin"] - target) < 0.002 or not slide:
            return d
        fixed = None
    a, b = RANGES["wing_x_ratio"]                                              # slide the wing until the margin is the wanted one
    da, db = build(a, fixed), build(b, fixed)
    for _ in range(12):
        fa, fb = da["margin"] - target, db["margin"] - target
        if fa * fb > 0:
            return da if abs(fa) < abs(fb) else db                             # out of reach: the nearest
        c = float(np.clip(a - fa * (b - a) / (fb - fa), min(a, b) + 0.02 * abs(b - a), max(a, b) - 0.02 * abs(b - a)))
        dc = build(c, fixed)
        if abs(dc["margin"] - target) < 0.0005:
            return dc
        a, b, da, db = (c, b, dc, db) if (dc["margin"] - target) * fa > 0 else (a, c, da, dc)
    return dc


def list_text(d: dict) -> str:
    """The parts list of a finished design, in the form the assistant reads."""
    from iha.text import NAMES
    cm = lambda x: f"{100 * x:.0f} cm"
    return (f"Wingspan {cm(d['uav'].span)}. Structure: " + ", ".join(f"{STRUCT_NAMES[k]} {1000 * m:.0f} g" for k, m in d["struct"].items()) + ". Equipment: "
            + "; ".join(f"{NAMES.get(k, k)} {1000 * m:.0f} g at {cm(x)} from the nose" for k, (m, x) in d["comps"].items()) + ".")


class Designer:
    """The three parts of the model together: text tower, drawer, image tower."""

    def __init__(self, drawer: Path = WEIGHTS / "drawer.pt", reader: Path = WEIGHTS / "drawer_reader.pt", threads: int = 4, guidance: float = GUIDANCE, steps: int = 24):
        from iha.draw.drawer import load
        from iha.assistant import MODEL_FILE, MODEL_GATE_FILE
        from iha.gate import load_thresholds
        from iha.multimodal import MultimodalReader
        from iha.weights import ensure
        from iha.draw.reader import load as load_reader
        ensure(MODEL_FILE)
        self.eye, self.gate = MultimodalReader(MODEL_FILE, threads), load_thresholds(MODEL_GATE_FILE)      # the assistant itself
        self.tower, self.drawer, self.head, self.guidance, self.steps = TextTower(self.eye), load(drawer), load_reader(reader), guidance, steps

    def read(self, text: str) -> dict:
        from iha.draw.reader import request
        return request(text, self.tower, self.head)

    def read_all(self, texts: list[str]) -> list[dict]:
        """The same for many requests at once."""
        from iha.draw.text import numbers_in
        from iha.draw.reader import request, split
        states = split(self.tower(texts, [[n for n in numbers_in(t) if n["value"] > 0] for t in texts]), len(texts))
        return [request(t, self.tower, self.head, s) for t, s in zip(texts, states)]

    def drafts(self, reqs: list[dict], k: int, seed: int = 0, guidance: float | None = None, same_noise: bool = False) -> list[dict]:
        """k drafts for every request: values (k, 14), t_tail (k,), places (k, 4), z (k, 18)."""
        from iha.draw.drawer import KINDS, batch_of, from_z
        H, piece, nown, E, own, val, kind, mean = [], [], [], [], [], [], [], []
        p = 0
        for i, r in enumerate(reqs):
            h, pc, no, e, ow = r["states"]
            H.append(h.numpy()); piece.append(pc + p); nown.append(no * 0 + i); E.append(e.numpy()); own.append(ow * 0 + i)
            val += [n["value"] for n in r["numbers"]]
            kind += [KINDS.index(n["kind"]) for n in r["numbers"]]
            mean += [MEANINGS.index(n["meaning"]) for n in r["numbers"]]
            p += len(e)
        b = batch_of(np.concatenate(H), np.concatenate(piece), np.concatenate(nown), np.concatenate(E), np.concatenate(own), np.array(val), np.array(kind, int), len(reqs), np.array(mean, int),
                     [[float(c in r["words"]) for c in PHRASES] for r in reqs])
        z = self.drawer.draw(b, k, self.steps, seed, self.guidance if guidance is None else guidance, same_noise).numpy()
        return [{**from_z(q), "z": q} for q in z]

    def propose(self, reqs: list[dict], k: int, seed: int = 0) -> list[dict]:
        """drafts(), and again without the tail's mass where that mass would make a tail of the wing's size: it is heavier than in nearly all
        lists of the training, or none of the drafts looks like an aircraft (tidy)."""
        out = self.drafts(reqs, k, seed)
        good = lambda d: any(tidy(uav_of(v, FAMILIES[int(t)])) for v, t in zip(d["values"], d["t_tail"]))
        again = [i for i, d in enumerate(out) if len(without_tail_mass(reqs[i])["numbers"]) < len(reqs[i]["numbers"]) and (heavy_tail(reqs[i]) or not good(d))]
        if again:
            for i, d in zip(again, self.drafts([without_tail_mass(reqs[i]) for i in again], k, seed)):
                if good(d):
                    out[i] = {**d, "tail_free": True, "before": out[i]}
        return out

    def choose(self, req: dict, dr: dict, keep: int = 6, slide: bool = True) -> dict:
        """The draft that is kept: it looks like an aircraft, written masses fit the drawn sizes, the margin is met with the battery inside, then the
        most typical."""
        v = dr["values"].copy()
        if req["span"]:
            v[:, SPAN] = req["span"]
        steers = lambda k: not (dr.get("tail_free") and k in ("tail", "htail", "vtail"))
        us = [uav_of(a, FAMILIES[int(t)]) for a, t in zip(v, dr["t_tail"])]
        bad = np.array([sum(x * x for k, x in misfit(u, req).items() if steers(k)) for u in us])
        odd = np.array([not tidy(u) for u in us])
        z = np.nan_to_num(dr["z"][:, :14])
        kind = z[:, 13] > 0
        same = kind == (kind.mean() >= 0.5)                                       # the kind of tail most drafts have
        far = ((z - z[same].mean(0)) ** 2)[:, :13].mean(1) + 9.0 * ~same
        order = np.argsort(np.where(bad < 1e-9, 0.0, 10 + bad) + 0.2 * far + 100.0 * odd, kind="stable")[:keep]
        target = TARGET if req["margin"] is None else req["margin"]
        best, score = None, np.inf
        for i in order:
            d = settle(dr["values"][i], bool(dr["t_tail"][i]), dr["places"][i], req, slide)
            x = d["comps"]["battery"][1] / d["uav"].fus_len
            s = 50 * slide * max(abs(d["margin"] - target) - 0.002, 0) + 5 * bad[i] + 5 * (not BATTERY_X_LIMITS[0] <= x <= BATTERY_X_LIMITS[1]) + 0.2 * far[i] + 0.5 * bool(d["wing_moved"]) + 20 * (not tidy(d["uav"]))
            if s < score:
                best, score = {**d, "draft": int(i)}, s
            if s < 0.5:
                break
        return best

    def read_back(self, d: dict):
        """The assistant reads the finished drawing with its parts list: (its answer, the drawing)."""
        from iha.assistant import assess
        from iha.render import render
        im = render(d["uav"], "drawing")[0]
        said = " T-tail." if d["uav"].family == "t_tail" else " Low tail."
        return assess(im, list_text(d) + said, reader=self.eye, gate=self.gate), im

    def __call__(self, text: str, k: int = 48, seed: int = 0, check: bool = True) -> dict:
        t = time.perf_counter()
        req = self.read(text)
        d = {**self.choose(req, self.propose([req], k, seed)[0]), "request": text, "read": req}
        if check:
            d["answer"], d["drawing"] = self.read_back(d)
        d["notes"] = notes(d)
        d["seconds"] = time.perf_counter() - t
        return d


def other_kind(text: str) -> str | None:
    """A kind of aircraft in the request that the drawer cannot draw."""
    return next((name for name, words in OTHER_KINDS.items() if re.search(f"(?i){words}", text)), None)


def notes(d: dict) -> list[str]:
    """What the reader of the sheet should know: what was assumed, what does not fit."""
    req, out = d["read"], []
    if other_kind(d["request"]):
        out.append(f"Not what was asked for: the request names {other_kind(d['request'])}, and this model draws only a wing with a tail behind it.")
    target = TARGET if req["margin"] is None else req["margin"]
    name = {**STRUCT_NAMES, "battery": "battery", "tail": "tail"}
    if req["margin"] is None:
        out.append(f"No margin in the request: {100 * TARGET:.0f} % was aimed at.")
    if abs(d["margin"] - target) > 0.01:
        out.append(f"The wanted margin of {100 * target:.0f} % cannot be reached with these masses and places; this is the nearest.")
    if target <= 0:
        out.append("A margin of zero or less means an unstable aircraft.")
    if d["wing_moved"]:
        out.append("The battery's place was written, so the wing was placed for the margin." if "battery" not in d["free"] else "The battery alone could not balance it, so the wing was moved.")
    for k, x in misfit(d["uav"], req).items():
        if abs(x) > 0.05:
            s = {**sizes(d["uav"]), "tail": d["uav"].htail.area() + d["uav"].vtail.area(symmetric=False)}
            lo, hi = DENSITY.get(k, DENSITY["htail"])
            m = req["tail"] if k == "tail" else req["struct"][k]
            out.append(f"{1000 * m:.0f} g is {'heavy' if x > 0 else 'light'} for this {name[k]}: {1000 * lo * s[k]:.0f}-{1000 * hi * s[k]:.0f} g is usual.")
    if d["assumed"]:
        out.append("Not in the request, so a usual mass was taken: " + ", ".join(name[k] for k in d["assumed"]) + ".")
    return out


def summary(d: dict) -> str:
    u, c = d["uav"], 100.0
    s = f"Drawn: wingspan {c * u.span:.0f} cm, length {c * u.fus_len:.0f} cm, wing area {100 * u.wing.area():.0f} dm2, {'T-tail' if u.family == 't_tail' else 'low tail'}."
    s += f" Static margin {c * d['margin']:.1f} % by physics"
    a = d.get("answer")
    s += "; the assistant reads " + (f"{c * a['static_margin']:.1f} % from the finished drawing." if a.get("ok") else "no margin: " + a["message"]) if a else "."
    s += f" Battery {1000 * d['comps']['battery'][0]:.0f} g at {c * d['comps']['battery'][1]:.0f} cm from the nose, centre of gravity at {c * d['x_cg']:.0f} cm."
    return " ".join([s, *d["notes"]])


def save(d: dict, out: Path) -> Path:
    from iha.draw.sheet import sheet
    out.mkdir(parents=True, exist_ok=True)
    u, mac = d["uav"], d["uav"].wing.mac()
    a = d.get("answer") or {}
    if "drawing" in d:
        d["drawing"].save(out / "drawing.png")
    (out / "design.json").write_text(json.dumps({"request": d["request"], "aircraft": u.to_dict(), "struct_kg": d["struct"], "equipment_kg_m": {k: list(v) for k, v in d["comps"].items()},
                                                 "x_cg_m": d["x_cg"], "x_np_m": d["x_np"], "static_margin": d["margin"], "read_back": a.get("static_margin"),
                                                 "parts_list": list_text(d), "notes": d["notes"]}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return sheet(dict(uav=u, request=d["request"], places=d["comps"], struct=d["struct"], x_cg=d["x_cg"], x_np=d["x_np"], margin=d["margin"], read_margin=a.get("static_margin"),
                      cg_range=(d["x_np"] - BAND[1] * mac, d["x_np"] - BAND[0] * mac), notes=d["notes"], assumed=d["assumed"]), out / "sheet.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drawer", type=Path, default=WEIGHTS / "drawer.pt")
    ap.add_argument("--reader", type=Path, default=WEIGHTS / "drawer_reader.pt")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")                                 # a terminal without Turkish letters prints ? instead of failing
    d = Designer(a.drawer, a.reader)(a.text, a.k, a.seed)
    print(summary(d))
    print(save(d, a.out))
