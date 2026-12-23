"""Changing a drawn UAV by talking about it: "battery 700 g", "make the margin 15 %", "add a 200 g camera", "kanadı uzat".

A message says little on its own, so its numbers are read by the text tower together with the parts list of the aircraft on the table; only the
message's own numbers count. As in the assistant, a rule-based second reader checks the model: where a clause names one part, that name wins. The words
about the shape are read alone, as a wish is (iha/draw/edit.py). What the message says changes, everything else stays, and physics balances again: the battery
first, the wing when the battery alone cannot do it or its place was written.

  python -m iha.draw.talk --text "Wing 400 g, fuselage 700 g, tail 60 g, battery 500 g. Margin 10 %." --then "battery 700 g" "add a 200 g camera" "make the wing longer" --out DIR
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from iha.draw.correct import box, margin, places_of, shifted, smallest_change
from iha.draw.design import TARGET, masses
from iha.draw.data import KEYS, PLACE, uav_of
from iha.draw.edit import SILENT, change, numbers_of
from iha.geometry import FAMILIES, UAV
from iha.physics import neutral_point

# the second reader: part names with the usual Turkish endings
WORDS = [("span", r"wing ?span|\bspan\b|(?:\bkanat\s+)?açıklı[kğ]\w*"), ("margin", r"\bmargin\b|\bmarj\w*"), ("htail", r"horizontal tail|tailplane|yatay kuyru\w*"), ("vtail", r"\bfin\b|vertical tail|dikey kuyru\w*"),
         ("whole tail", r"\btail\b|\bkuyru[kğ]\w*"), ("battery", r"\bbatter(?:y|ies)\b|\bli-?po\b|\bbatarya\w*|\bpil(?:i|in|ini|e|im|imi|imiz|ler)?\b|\bakü\w*"), ("motor", r"\bmotor\w*|\bengine\b"),
         ("camera", r"\bcamera\b|\bkamera\w*"), ("avionics", r"\bavionics\b|\bflight controller\b|\baviyonik\w*|\buçuş (?:kontrol\w*|kart\w*)"), ("fuselage", r"\bfuselage\b|\bbody\b|\bgövde\w*"),
         ("wing", r"\bwings?\b|\bkana[td]\w*")]
LESS = r"light\w*|less|reduc\w*|decreas\w*|lower\w*|cut\b|drop\b|trim\w*|shav\w*|azalt\w*|düşür\w*|hafiflet\w*|eksilt\w*|kıs\b"
MORE = r"heav\w*|more\b|increas\w*|rais\w*|artır\w*|arttır\w*|ağırlaştır\w*|yükselt\w*"
NAMES = {"wing": "wing", "htail": "horizontal tail", "vtail": "fin", "fuselage": "fuselage"}


def plain(text: str) -> str:
    """Units with a Turkish ending ("700 grama", "%15'e", "2 metreye") as plain units."""
    text = re.sub(r"(?i)\b(gram|kilogram|kilo|metre|santim)(?:a|ı|e|i|ya|ye|yı|lık|luk|lik|a kadar)\b", r"\1", text)
    return re.sub(r"(?i)(%\s*\d+(?:[.,]\d+)?|\d\s*(?:g|kg|cm|m|gr))['\u2019](?:a|e|ı|i|u|ü|ya|ye|yı|yi|lık|lik|luk)\b", r"\1", text)


def clause(text: str, n: dict) -> str:
    """The piece of the message around a number: up to the next comma, full stop, "and" or "ve"."""
    cut = [m.span() for m in re.finditer(r"(?i)[;,](?!\d)|\.(?!\d)|\band\b|\bve\b", text)]
    a = max([e for _, e in cut if e <= n["start"]], default=0)
    b = min([q for q, _ in cut if q >= n["end"]], default=len(text))
    return text[a:b]


def named(text: str, n: dict) -> str | None:
    """The one part that the clause of a number names, or None."""
    c, found = clause(text, n), []
    for name, w in WORDS:
        c, k = re.subn("(?i)" + w, " ", c)                                       # a found name is taken out: "horizontal tail" is not also "tail"
        found += [name] * bool(k)
    return found[0] if len(found) == 1 else None


def step(raw: str, n: dict, text: str) -> int | None:
    """+1 or -1 when the number is a difference ("100 g heavier", "by 100 g", "100 g azalt"), 0 when it is the new value ("to 600 g", "600 grama düşür"),
    None when it is a difference but the message does not say which way."""
    c = clause(text, n)
    number = re.escape(re.match(r"[%\d.,]+", text[n["start"]:]).group(0).strip("%,."))
    if re.search(rf"(?i){number}\s*(?:gram|kilogram|kilo|metre|santim)(?:a|e|ya|ye)\b|{number}\s*(?:%|g|gr|kg|cm|m)?['\u2019](?:a|e|ya|ye)\b|\bto\s+{number}|\bto\s+%?\s*{number}", raw):
        return 0
    by = re.search(rf"(?i)\bby\s+{number}|{number}\s*(?:g|gr|grams?|kg|cm|m|%|points?|puan)?\s*(?:daha\s+)?(?:{LESS}|{MORE})", c)
    return 0 if not by else -1 if re.search(rf"(?i)\b(?:{LESS})", c) else 1 if re.search(rf"(?i)\b(?:{MORE})", c) else None


def table_list(d: dict) -> str:
    """The aircraft on the table, as a list in few words: the context of the next message."""
    s = d["struct"]
    parts = [f"Wing {1000 * s['wing']:.0f} g, fuselage {1000 * s['fuselage']:.0f} g, tail {1000 * (s['htail'] + s['vtail']):.0f} g"]
    parts += [f"{k} {1000 * m:.0f} g" for k, (m, _) in d["comps"].items()]
    return ", ".join(parts) + "."


def read(text: str, d: dict, des, context: bool = True, check: bool = True) -> dict:
    """What the message says: struct, tail, comps {part: [kg, m or None]}, span, margin, words."""
    from iha.draw.design import other_kind
    from iha.draw.reader import request
    if other_kind(text):
        return {"struct": {}, "tail": None, "comps": {}, "span": None, "margin": None, "words": [], "wishes": [], "text": text,
                "unclear": f"This model knows only a wing with a tail behind it, so it cannot make {other_kind(text)}. Nothing changed."}
    raw, text = text, plain(text)
    before = table_list(d) + " " if context else ""
    r = request(before + text, des.tower, des.head)
    out = {"struct": {}, "tail": None, "comps": {}, "span": None, "margin": None, "words": des.read(text)["words"], "text": text}
    out["wishes"] = [text] if out["words"] else []
    thing = "(?i)" + "|".join(w for name, w in WORDS if name in ("htail", "vtail", "whole tail", "fuselage", "wing")) + r"|t-?tail"
    pieces = [q.strip() for q in re.split(r"(?i)[;,](?!\d)|\.(?!\d)|\band\b|\bve\b|\bbut\b|\bama\b", text) if re.search(thing, q)]
    if len(pieces) > 1:                                                        # "make the wing shorter and use a low tail": two wishes, each read alone
        each = [(q, des.read(q)["words"]) for q in pieces]
        every = list(dict.fromkeys(w for _, ws in each for w in ws))
        if len(every) > len(out["words"]) and set(out["words"]) <= set(every):
            out["words"], out["wishes"] = every, [q for q, ws in each if ws]
    mine = [{**n, "start": n["start"] - len(before), "end": n["end"] - len(before)} for n in r["numbers"] if n["start"] >= len(before)]
    now = {**d["struct"], "whole tail": d["struct"]["htail"] + d["struct"]["vtail"], **{k: v[0] for k, v in d["comps"].items()}, "span": d["uav"].span, "margin": d.get("target", d["margin"])}
    for n in mine:
        name = named(text, n) if check else None
        fits = {"mass": lambda q: q not in ("span", "margin"), "percent": lambda q: q == "margin", "length": lambda q: q not in ("margin", "whole tail")}.get(n["kind"], lambda q: True)
        if name and fits(name):
            n["meaning"] = name
        way = step(raw, n, text) if check else 0
        if way is None:
            out["unclear"] = "By that much more or less? Please write for example 'heavier' or 'lighter', or the new value."
            return out
        if way and n["meaning"] in now and not (n["kind"] == "length" and n["meaning"] != "span"):
            n["value"] = max(now[n["meaning"]] + way * n["value"], 0.1 * now[n["meaning"]])
    for n in mine:
        m, v = n["meaning"], n["value"]
        if m in ("span", "margin"):
            out[m] = v
        elif n["kind"] == "mass":
            if m == "whole tail":
                out["tail"] = v
            elif m in NAMES:
                out["struct"][m] = v
            else:
                out["comps"][m if m != "other" else "part"] = [v, None]
    for n in mine:                                                             # a place: of the mass beside it, or of a part already there
        m = n["meaning"]
        if n["kind"] == "length" and m not in ("span", *NAMES):
            out["comps"].setdefault(m if m != "other" else "part", [None, None])[1] = n["value"]
    return out


def held(u: UAV, struct: dict, comps: dict, target: float) -> dict:
    """The wing goes where the margin needs it; the battery stays at its written place."""
    lo, hi = 0.08 * u.fus_len - u.wing.x_le_root, u.htail.x_le_root - 0.02 * u.fus_len - max(u.wing.x_le_root + u.wing.chord_root, u.wing.x_le_tip + u.wing.chord_tip)

    def at(dx: float) -> dict:
        w = shifted(u, dx)
        x_np, sx = neutral_point(w), {**places_of(w, {}), "vtail": u.vtail.x_frac_mac(0.42)}
        x_cg, sm = margin(w, x_np, struct, sx, comps)
        return dict(uav=w, x_np=x_np, x_cg=x_cg, margin=sm, struct=struct, struct_x=sx, comps=comps, wing_by=dx, battery_by=0.0)
    a, b = at(lo), at(hi)
    if (a["margin"] - target) * (b["margin"] - target) > 0:
        d = min((a, b), key=lambda q: abs(q["margin"] - target))
        return {**d, "reached": abs(d["margin"] - target) < 0.005}
    for _ in range(20):
        c = at(float(np.clip(a["wing_by"] - (a["margin"] - target) * (b["wing_by"] - a["wing_by"]) / (b["margin"] - a["margin"]), min(a["wing_by"], b["wing_by"]), max(a["wing_by"], b["wing_by"]))))
        if abs(c["margin"] - target) < 0.0005:
            break
        a, b = (c, b) if (c["margin"] - target) * (b["margin"] - target) < 0 else (a, c)
    return {**c, "reached": abs(c["margin"] - target) < 0.005}


def revise(d: dict, text: str, des, k: int = 128, seed: int = 0, context: bool = True, check: bool = True) -> dict:
    """d: a design (iha.draw.design.Designer) or the result of revise(). The changed aircraft, with the one before it under "before"."""
    r, u, said = read(text, d, des, context, check), d["uav"], []
    struct, comps = dict(d["struct"]), {k_: tuple(v) for k_, v in d["comps"].items()}
    target = r["margin"] if r["margin"] is not None else d.get("target", TARGET if (d.get("read") or {}).get("margin") is None else d["read"]["margin"])
    held_battery = d.get("held_battery", bool(d.get("free") is not None and "battery" not in d["free"]))
    g = lambda m: f"{1000 * m:.0f} g"
    names = []
    for wish in r["wishes"]:
        plain_, asked = des.drafts([des.read(SILENT), des.read(wish)], k, seed, guidance=1.0, same_noise=True)
        u, more = change(u, asked["z"], plain_["z"])
        names += [q for q in more if q not in names]
    if r["span"]:
        said.append(f"wingspan {100 * u.span:.0f} -> {100 * r['span']:.0f} cm")
        v = numbers_of(u)
        f = r["span"] / u.span
        v[KEYS.index("span")] = r["span"]
        u = uav_of(v, FAMILIES[int(u.family == "t_tail")])
        comps = {q: (m, x * f) for q, (m, x) in comps.items()}
    if r["tail"] is not None:
        said.append(f"tail {g(struct['htail'] + struct['vtail'])} -> {g(r['tail'])}")
        a, b = u.htail.area(), u.vtail.area(symmetric=False)
        struct["htail"], struct["vtail"] = r["tail"] * a / (a + b), r["tail"] * b / (a + b)
    for q, m in r["struct"].items():
        said.append(f"{NAMES[q]} {g(struct[q])} -> {g(m)}")
        struct[q] = m
    for q, (m, x) in r["comps"].items():
        old = comps.get(q)
        if old is None and m is None:
            continue
        new = (old[0] if m is None else m, x if x is not None else old[1] if old else PLACE.get(q, (0.42,))[0] * u.fus_len)
        said.append((f"{q} {g(old[0])} -> {g(new[0])}" if m is not None else f"{q}") + (f" at {100 * x:.0f} cm" if x is not None else "") if old else f"{q} {g(new[0])} added")
        comps[q] = new
        held_battery = held_battery or (q == "battery" and x is not None)
    if r["margin"] is not None:
        said.append(f"margin wanted {100 * r['margin']:.0f} %")
    given = {"vtail": u.vtail.x_frac_mac(0.42)}
    new = held(u, struct, comps, target) if held_battery else smallest_change(u, struct, given, comps, target)
    old = {"uav": d["uav"], "comps": {q: tuple(v) for q, v in d["comps"].items()}, "x_cg": d["x_cg"], "x_np": d["x_np"], "margin": d["margin"]}
    out = {"ok": True, **new, "before": old, "target": target, "held_battery": held_battery, "changed": names, "said": said, "understood": bool(said or names or r["words"]), "message": r,
           "request": text, "tail_known": True, "assumed": d.get("assumed", []), "turns": d.get("turns", [d["request"]]) + [text]}
    return {**out, "notes": [answer(out)]}


def answer(d: dict) -> str:
    """What changed, in words."""
    from iha.draw.edit import words
    if d["message"].get("unclear"):
        return d["message"]["unclear"]
    if not d["understood"]:
        return "I did not find a mass, a place, a margin, a wingspan or a word about the shape in this message, so nothing changed."
    s = "; ".join(d["said"])
    s = (s[0].upper() + s[1:] + ". " if s else "") + (words(d) + " " if d["changed"] else "")
    way = lambda x: f"{abs(100 * x):.0f} cm {'aft' if x > 0 else 'forward'}"
    moved = [f"the battery {way(d['comps']['battery'][1] - d['before']['comps']['battery'][1])}"] if abs(d["comps"]["battery"][1] - d["before"]["comps"]["battery"][1]) > 0.005 else []
    moved += [f"the wing {way(d['wing_by'])}"] if abs(d["wing_by"]) > 0.005 else []
    s += (f"To balance it, {' and '.join(moved)}. " if moved else "") + f"The margin is {100 * d['margin']:.1f} %."
    return s if d["reached"] else s + f" The wanted {100 * d['target']:.0f} % cannot be reached by moving these two."


def save(d: dict, out: Path) -> Path:
    from iha.draw.design import BAND
    from iha.draw.sheet import sheet
    out.mkdir(parents=True, exist_ok=True)
    mac = d["uav"].wing.mac()
    return sheet(dict(uav=d["uav"], request=d["turns"][-1], places=d["comps"], struct=d["struct"], x_cg=d["x_cg"], x_np=d["x_np"], margin=d["margin"], before=d["before"], tail_known=True,
                      cg_range=(d["x_np"] - BAND[1] * mac, d["x_np"] - BAND[0] * mac), notes=d["notes"], title="Your UAV, changed"), out / "changed.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--then", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")                                 # a terminal without Turkish letters prints ? instead of failing
    from iha.draw.design import Designer, summary
    from iha.draw.design import save as save_design
    des = Designer()
    d = des(a.text)
    print(summary(d))
    print(save_design(d, a.out))
    for i, t in enumerate(a.then, 1):
        d = revise(d, t, des)
        print(f"\n> {t}\n{answer(d)}")
        print(save(d, a.out).replace(a.out / f"turn{i}.png"))
