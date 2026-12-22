"""Parts lists in many wordings, with a label for every number (decision 58): training text for the CLIP text tower.

A list is written for a training aircraft only. The masses and positions are drawn again by the same rules as the
dataset (iha.physics.realistic_layout), so one drawing meets many lists; no new shape is ever added. Each number
carries the class of the part it belongs to (CLASSES); whether it is a mass or a length follows from its unit, which
is copied from the text together with the digits. The model never writes a number, it only decides what each means.

Names marked HELD_OUT are never used for training: they test wording the model has not seen.
"""
from __future__ import annotations

import re

import numpy as np

STRUCT = ("wing", "htail", "vtail", "fuselage")
PAYLOAD = ("battery", "motor", "avionics", "camera", "other")
CLASSES = ("wing", "htail", "vtail", "fuselage", "battery", "motor", "avionics", "camera", "other", "span", "cg", "none")

NAMES = {
    "en": {
        "span": ["wingspan", "wing span", "span", "total span", "overall wingspan"],
        "wing": ["wing", "main wing", "wings", "wing panels", "wing set", "wing structure"],
        "htail": ["horizontal tail", "horizontal stabilizer", "horizontal stabiliser", "stabilizer", "tailplane", "stab",
                  "H-tail", "tail"],
        "vtail": ["fin", "vertical tail", "vertical stabilizer", "vertical fin", "fin and rudder", "V-stab"],
        "fuselage": ["fuselage", "body", "fuselage pod", "fuselage structure", "airframe body"],
        "battery": ["battery", "LiPo", "LiPo pack", "battery pack", "flight battery", "batteries", "4S battery"],
        "motor": ["motor", "engine", "motor and propeller", "brushless motor", "electric motor"],
        "avionics": ["flight controller and receiver", "flight controller", "avionics", "autopilot", "receiver",
                     "electronics"],
        "camera": ["camera", "payload camera", "FPV camera", "mapping camera", "gimbal camera"],
        "other": ["servo", "servos", "landing gear", "main landing gear", "nose gear", "GPS", "telemetry radio",
                  "ballast", "payload box", "speed controller", "wiring", "antenna"],
        "cg": ["CG", "centre of gravity", "center of gravity", "balance point"],
    },
    "tr": {
        "span": ["kanat açıklığı", "açıklık", "toplam kanat açıklığı", "kanat açıklığımız"],
        "wing": ["kanat", "ana kanat", "kanatlar", "kanat yapısı"],
        "htail": ["yatay kuyruk", "yatay stabilize", "yatay stabilizatör", "kuyruk"],
        "vtail": ["dikey kuyruk", "dikey stabilize", "dikey stabilizatör", "dümen"],
        "fuselage": ["gövde", "gövde yapısı", "gövdemiz"],
        "battery": ["pil", "batarya", "LiPo pil", "akü", "pilimiz"],
        "motor": ["motor", "elektrik motoru", "motor ve pervane"],
        "avionics": ["uçuş kontrolcüsü", "uçuş kontrol kartı", "alıcı", "aviyonik", "elektronikler"],
        "camera": ["kamera", "görev kamerası", "kameramız"],
        "other": ["servo", "servolar", "iniş takımı", "burun takımı", "GPS", "telemetri", "hız kontrolcüsü",
                  "denge ağırlığı", "faydalı yük kutusu"],
        "cg": ["ağırlık merkezi", "denge noktası"],
    },
}
HELD_OUT = {
    "en": {"span": ["tip-to-tip span"], "wing": ["mainplane", "wing halves"], "htail": ["horizontal tail surface", "elevator and stabilizer"],
           "vtail": ["rudder assembly", "upright tail"], "fuselage": ["hull", "main body"],
           "battery": ["power pack", "Li-ion pack"], "motor": ["powerplant", "outrunner motor"],
           "avionics": ["Pixhawk", "control electronics"], "camera": ["GoPro", "thermal camera"],
           "other": ["parachute", "fuel tank", "lead weight"]},
    "tr": {"span": ["uçtan uca açıklık"], "wing": ["taşıyıcı kanat"], "htail": ["yatay kuyruk yüzeyi"], "vtail": ["dikey kuyruk yüzeyi"],
           "fuselage": ["uçak gövdesi"], "battery": ["güç paketi", "bataryamız"], "motor": ["fırçasız motor"], "avionics": ["otopilot"],
           "camera": ["termal kamera"], "other": ["paraşüt", "yakıt deposu"]},
}

ITEM = {
    "en": ["{N} {M} at {X} from the nose", "{N}: {M}, {X} from the nose", "{N} ({M}) {X} behind the nose",
           "the {N} weighs {M} and sits {X} from the nose", "{M} {N} at {X} from the nose", "{N} {M} @ {X}",
           "{N}, {M}, {X} aft of the nose", "a {M} {N} is mounted {X} from the nose", "{N} - {M} - {X}",
           "{N} mass {M}, position {X}", "{N} at {X} from the nose, {M}", "we put the {N} ({M}) {X} from the nose",
           "{X} from the nose: {N}, {M}"],
    "tr": ["{N} {M}, burundan {X}", "{N}: {M}, burundan {X} uzakta", "{M} {N}, burnun {X} gerisinde",
           "{N} {M} ve burundan {X} mesafede", "burundan {X} uzakta {M} {N}", "{N} ağırlığı {M}, konumu {X}",
           "{N} ({M}) burundan {X}", "{N} {M} @ {X}"],
}
MASS_ONLY = {
    "en": ["{N} {M}", "{N}: {M}", "{M} {N}", "the {N} weighs {M}", "{N} is {M}", "{N} ({M})", "{N} mass {M}", "{N} = {M}"],
    "tr": ["{N} {M}", "{N}: {M}", "{N} ağırlığı {M}", "{M} {N}", "{N} {M} geliyor", "{N} ({M})"],
}
SPAN = {
    "en": ["{N} {X}", "{N}: {X}", "the {N} is {X}", "{N} of {X}", "our {N} is {X}", "{N} = {X}"],
    "tr": ["{N} {X}", "{N}: {X}", "{N} {X} kadar", "uçağın {N} {X}"],
}
CG = {"en": ["{N} {X} from the nose", "the {N} is {X} behind the nose", "{N} at {X}"], "tr": ["{N} burundan {X}", "{N} burnun {X} gerisinde"]}
NOISE = {
    "en": ["total weight {M}", "take-off mass {M}", "root chord {X}", "tip chord {X}", "the fuselage is {X} long",
           "propeller diameter {X}", "payload capacity {M}", "tail arm {X}", "fuselage width {X}", "wing chord {X}",
           "it flies at {X} altitude", "empty weight {M}"],
    "tr": ["toplam ağırlık {M}", "kalkış ağırlığı {M}", "kök veter {X}", "uç veter {X}", "gövde uzunluğu {X}",
           "pervane çapı {X}", "taşıma kapasitesi {M}", "gövde genişliği {X}", "boş ağırlık {M}"],
}
MASS_UNITS = {"kg": 1.0, "kilograms": 1.0, "kilo": 1.0, "g": 1e-3, "gr": 1e-3, "gram": 1e-3, "grams": 1e-3, "oz": 0.0283495,
              "ounces": 0.0283495, "lb": 0.453592, "lbs": 0.453592, "pounds": 0.453592}
LEN_UNITS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "metres": 1.0, "meters": 1.0, "metre": 1.0, "meter": 1.0, "in": 0.0254, "inch": 0.0254,
             "inches": 0.0254, '"': 0.0254, "ft": 0.3048, "feet": 0.3048}
UNITS = {**MASS_UNITS, **LEN_UNITS}
_U = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
# a number with its unit; Turkish case endings may follow the unit ("90 cm'de", "30 cm uzakta"); m/s, m2 and the like are not lengths
NUMBER = re.compile(rf"(?<![\w.,])(\d+(?:[.,]\d+)*)\s*({_U})(?![\w/²³])(?!\s*/\s*[a-z])", re.IGNORECASE)


def value(digits: str, unit: str) -> tuple[float, str]:
    """The literal in SI units and its kind ("mass" or "length"). A comma groups thousands only before exactly three
    digits of a gram or millimetre value ("1,234 g"); otherwise it is a decimal comma ("0,878 kg", "2,53 m")."""
    u = unit.lower()
    if "," in digits:
        thousands = re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?", digits) and u in ("g", "gr", "gram", "grams", "mm")
        digits = digits.replace(",", "") if thousands else digits.replace(",", ".")
    if digits.count(".") > 1:
        digits = digits.replace(".", "")
    return float(digits) * UNITS[u], "mass" if u in MASS_UNITS else "length"


def find_numbers(text: str) -> list[dict]:
    """Every number with a unit, in text order: start and end of the digits, the value in SI units and its kind."""
    out = []
    for m in NUMBER.finditer(text):
        v, kind = value(m.group(1), m.group(2))
        out.append({"start": m.start(1), "end": m.end(1), "stop": m.end(2), "value": v, "kind": kind})
    return out


def sentences(text: str) -> list[tuple[int, int]]:
    """Character ranges of the pieces the text tower reads one by one: cut at ';', new lines and at a full stop that
    is not inside a number. Every piece fits CLIP's 77 tokens, so nothing of a long list is dropped."""
    cuts = [m.end() for m in re.finditer(r";|\n|\.(?=\s|$)", text)]
    out, a = [], 0
    for c in [*cuts, len(text)]:
        if text[a:c].strip(" ;.\n"):
            out.append((a, c))
        a = c
    return out


def _fmt(rng: np.random.Generator, si: float, kind: str, lang: str) -> str:
    r = rng.random()
    if kind == "mass":
        g = si * 1000
        if r < 0.62:
            s, u = f"{g:.0f}", "g"
        elif r < 0.72:
            s, u = f"{g:.0f}", str(rng.choice(["gr", "gram", "grams"] if lang == "en" else ["gr", "gram"]))
        elif r < 0.92:
            s, u = f"{si:.3f}", "kg"
        elif r < 0.96:
            s, u = f"{si / 0.0283495:.1f}", "oz"
        else:
            s, u = f"{si / 0.453592:.2f}", "lb"
    else:
        if r < 0.62:
            s, u = f"{si * 100:.0f}", "cm"
        elif r < 0.74:
            s, u = f"{si * 100:.1f}", "cm"
        elif r < 0.85:
            s, u = f"{si * 1000:.0f}", "mm"
        elif r < 0.94:
            s, u = f"{si:.2f}", "m"
        else:
            s, u = f"{si / 0.0254:.1f}", str(rng.choice(["in", "inches"]))
    if lang == "tr":
        s = s.replace(".", ",")
    return s + ("" if rng.random() < 0.2 else " ") + u


class _Writer:
    """Collects pieces of text and remembers which class every number belongs to."""

    def __init__(self):
        self.text, self.labels = "", []

    def add(self, piece: str):
        self.text += piece

    def clause(self, pattern: str, cls: str, name: str, mass: str | None = None, length: str | None = None):
        for part in re.split(r"(\{[NMX]\})", pattern):
            if part == "{N}":
                self.text += name
            elif part in ("{M}", "{X}"):
                lit = mass if part == "{M}" else length
                self.labels.append((len(self.text), cls))
                self.text += lit
            else:
                self.text += part


def write_list(rng: np.random.Generator, span: float, struct: dict, comps: dict, held_out: bool = False,
               lang: str | None = None, template: float = 0.35) -> dict:
    """One parts list. struct: part -> mass [kg]; comps: part -> (mass [kg], x [m]). Returns the text and, for every
    number found by find_numbers, its class; the values are those printed in the text."""
    from iha.text import describe
    if not held_out and rng.random() < template:            # the project's own template
        text = describe(span, struct, comps)
        order = ["span"] + ["wing", "htail", "vtail", "fuselage"] + [k for k in comps for _ in (0, 1)]
        nums = find_numbers(text)
        assert len(nums) == len(order), text
        return {"text": text, "classes": [k if k in CLASSES else "other" for k in order], "numbers": nums, "lang": "en"}
    lang = lang or ("tr" if rng.random() < 0.35 else "en")
    names = HELD_OUT[lang] if held_out else NAMES[lang]
    pick = lambda c: str(rng.choice(names.get(c) or NAMES[lang][c]))
    cap = lambda s: s[:1].upper() + s[1:] if rng.random() < 0.5 else s
    w = _Writer()
    fm = lambda v: _fmt(rng, v, "mass", lang)
    fx = lambda v: _fmt(rng, v, "length", lang)
    blocks = []                                              # (kind, list of clause arguments)
    blocks.append([(str(rng.choice(SPAN[lang])), "span", pick("span"), None, fx(span))])
    st = []
    for k in STRUCT:
        if rng.random() < 0.08:                              # a structural part with its own centre of mass
            st.append((str(rng.choice(ITEM[lang])), k, pick(k), fm(struct[k]), fx(rng.uniform(0.2, 1.2) * span)))
        else:
            st.append((str(rng.choice(MASS_ONLY[lang])), k, pick(k), fm(struct[k]), None))
    blocks.append(st)
    items = [(str(rng.choice(ITEM[lang])), k if k in CLASSES else "other", pick(k if k in CLASSES else "other"), fm(m), fx(x))
             for k, (m, x) in comps.items()]
    for _ in range(int(rng.integers(0, 3)) if rng.random() < 0.4 else 0):       # further named parts
        items.append((str(rng.choice(ITEM[lang])), "other", pick("other"), fm(rng.uniform(0.01, 0.4)), fx(rng.uniform(0.02, 0.7) * span)))
    if rng.random() < 0.3:
        rng.shuffle(items)
    blocks.append(items)
    if rng.random() < 0.05:
        blocks.append([(str(rng.choice(CG[lang])), "cg", str(rng.choice(NAMES[lang]["cg"])), None, fx(rng.uniform(0.2, 0.4) * span))])
    for _ in range(int(rng.integers(1, 3)) if rng.random() < 0.35 else 0):      # numbers that do not matter
        p = str(rng.choice(NOISE[lang]))
        blocks.append([(p, "none", "", fm(rng.uniform(0.3, 5)) if "{M}" in p else None, fx(rng.uniform(0.05, 1.5)) if "{X}" in p else None)])
    if rng.random() < 0.4:
        rng.shuffle(blocks)
    sep_in = str(rng.choice([", ", "; ", ". ", "\n"], p=[0.45, 0.3, 0.15, 0.1]))
    head = rng.random() < 0.35
    for b in blocks:
        if head and len(b) > 2 and b[0][1] in STRUCT:
            w.add("Structure: " if lang == "en" else "Yapı: ")
        elif head and len(b) > 1 and b[0][1] not in STRUCT:
            w.add("Equipment: " if lang == "en" else "Ekipman: ")
        for j, (p, c, n, m, x) in enumerate(b):
            # a clause that contains a comma of its own is not chained with commas
            if j:
                w.add((" and " if lang == "en" else " ve ") if j == len(b) - 1 and sep_in == ", " and rng.random() < 0.5
                      else ("; " if sep_in == ", " and ("," in p or "," in b[j - 1][0]) and rng.random() < 0.7 else sep_in))
            start = len(w.text)
            w.clause(p, c, n, m, x)
            if sep_in in (". ", "\n") or j == 0:
                w.text = w.text[:start] + cap(w.text[start:])
        w.add(". " if rng.random() < 0.8 else ".\n")
    text = w.text.strip()
    nums = find_numbers(text)
    lab = dict(w.labels)
    classes = [lab.get(n["start"], "none") for n in nums]
    return {"text": text, "classes": classes, "numbers": nums, "lang": lang}


def group_items(numbers: list[dict], classes: list[str], pieces: list[int]) -> list[dict]:
    """Consecutive numbers of the same class form one item (text order) until a second mass or a second length
    arrives. Items hold the class and the indices of their mass and length: {"cls", "mass", "x"}."""
    items, cur = [], None
    for i, (n, c, s) in enumerate(zip(numbers, classes, pieces)):
        if c == "none":
            continue
        slot = "mass" if n["kind"] == "mass" else "x"
        if cur is None or cur["cls"] != c or slot in cur or cur["piece"] != s and (c == "other" or slot == "mass"):
            cur = {"cls": c, "piece": s}
            items.append(cur)
        cur[slot] = i
    return items


def assemble(numbers: list[dict], classes: list[str], pieces: list[int]) -> dict:
    """The fields of iha.text.parse (span, struct, struct_x, comps) plus cg_x and the parts whose position is missing,
    from the class of each number (text order) and the piece it stands in."""
    val = lambda it, slot: numbers[it[slot]]["value"] if slot in it else None
    out = {"span": None, "struct": {}, "struct_x": {}, "comps": {}, "cg_x": None, "unplaced": []}
    for it in group_items(numbers, classes, pieces):
        c, m, x = it["cls"], val(it, "mass"), val(it, "x")
        if c == "span":
            out["span"] = out["span"] or x
        elif c == "cg":
            out["cg_x"] = out["cg_x"] or x
        elif c in STRUCT:
            if m is not None and c not in out["struct"]:
                out["struct"][c] = m
                if x is not None:
                    out["struct_x"][c] = x
        elif m is not None and x is not None:
            key, k = c, 2
            while key in out["comps"]:
                key, k = f"{c} ({k})", k + 1
            out["comps"][key] = (m, x)
        elif m is not None:
            out["unplaced"].append(c)
    return out
