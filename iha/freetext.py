"""Free-form text for the assistant (decision 40, draft awaiting the user's approval).

A team may write its parts list, and optionally its planform or its centre of gravity, in ordinary English or Turkish
sentences, in any order, with g / kg / oz / lb and mm / cm / m / in / ft. `parse_free()` returns the fields of
`iha.text.parse` (span, struct, struct_x, comps, missing) plus:
  planform  wing and horizontal-tail numbers and the fuselage length, when the text gives them (`planform_trapezoids`
            turns them into the geometry the physics uses),
  cg_x      a centre of gravity stated directly ("CG 59 cm from the nose").

Rules, no learning (a stated limitation; the test set tests/freetext_cases.json was written before this parser):
1. Numbers: a decimal comma between digits is a decimal point ("2,88 m"); every quantity is converted to kg or m.
2. The text is cut into sentences (". ", ";", new line) and each sentence into chunks at commas and at " and " / " ve ".
3. A chunk that names a part (wing, battery, pil, kanadın, ...) starts an entry; a chunk without a part name adds its
   quantities to the last entry of the same sentence ("Motor 94 g, burundan 3 cm").
4. Inside an entry: the first mass is the part's mass; a length marked "root chord", "leading edge", "span",
   "length", "above the wing" ... is planform; an unmarked length is a position measured from the nose (for a
   structural part, its own centre of mass, decision 21).
5. A chunk with a mass and a position but no known part name is kept as a part with the words before the first number
   as its name ("internal fuel tank 6804 g at 60 cm from the nose").
Positions are taken as measured from the nose; a planform without a stated sweep has an unswept quarter-chord line
(as in iha.real_examples).
"""
from __future__ import annotations

import math
import re

from iha.text import NAMES, STRUCT_NAMES

_L = "a-zçğıöşü"                                   # letters, for word boundaries
_SUF = r"(?:'?(?:lık|lik|luk|lük|de|da|den|dan|te|ta|ten|tan|e|a|ye|ya))?"
MASS_UNITS = {"kg": 1.0, "kilogram": 1.0, "kilograms": 1.0, "kilo": 1.0, "g": 1e-3, "gr": 1e-3, "gram": 1e-3,
              "grams": 1e-3, "oz": 0.0283495, "ounce": 0.0283495, "ounces": 0.0283495, "lb": 0.453592,
              "lbs": 0.453592, "pound": 0.453592, "pounds": 0.453592}
LEN_UNITS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "metre": 1.0, "meter": 1.0, "metres": 1.0, "meters": 1.0,
             "in": 0.0254, "inch": 0.0254, "inches": 0.0254, '"': 0.0254, "ft": 0.3048, "feet": 0.3048, "foot": 0.3048}
_NUM = r"(\d+(?:\.\d+)?)"
_MASS = re.compile(_NUM + r"\s*(" + "|".join(sorted(MASS_UNITS, key=len, reverse=True)) + r")" + _SUF + rf"(?![{_L}])")
_LEN = re.compile(_NUM + r"\s*(" + "|".join(re.escape(u) for u in sorted(LEN_UNITS, key=len, reverse=True)) + r")"
                  + _SUF + rf"(?![{_L}])")
_ANGLE = re.compile(_NUM + rf"\s*(?:°|deg(?:rees?)?|derece)(?![{_L}])")

# Part names, longest first within the regex alternation. Turkish forms list the common suffixed forms.
PARTS = [
    ("span", r"wing\s?span|kanat açıklı(?:ğımız|ğım|ğı|k)"),
    ("cg", r"cent(?:re|er) of gravity|balance point|c\.?g\.?|ağırlık merkez(?:imiz|im|i)?|denge nokta(?:sı)?"),
    ("other", r"tail booms?|kuyruk boru(?:su)?|landing gears?|nose gears?|main gears?|nose cones?|iniş takım(?:ları|ı)?"),
    ("htail", r"horizontal (?:tail|stabili[sz]er)s?|tailplane|stabilator|elevator|yatay (?:kuyru(?:ğun|ğu|k)|"
              r"stabilize(?:rin|r|n)?)"),
    ("vtail", r"vertical (?:tail|stabili[sz]er)s?|fins?|rudder|dikey (?:kuyru(?:ğun|ğu|k)|stabilize(?:rin|r|n)?)"),
    ("htail", r"tail|kuyru(?:ğun|ğu|k)"),
    ("fuselage", r"fuselage|gövde(?:sinin|si|nin|miz|m)?"),
    ("wing", r"wings?|kanad(?:ımızın|ımız|ının|ın|ı)|kanat(?:ların|ları|lar|ın)?"),
    ("motor", r"motors?|engines?|motor(?:un|u)"),
    ("battery", r"batter(?:y|ies)|li-?po|batarya(?:nın|sı|m)?|pil(?:imiz|lerin|leri|ler|in|im|i)?|akü(?:nün|sü|ler)?"),
    ("avionics", r"flight controller and receiver|flight controller|autopilot|avionics|receiver|"
                 r"uçuş kontrol(?:cüsü| kartı)|uçuş kartı|aviyonik|alıcı(?:sı|nın)?"),
    ("camera", r"cameras?|kamera(?:nın|sı|m)?"),
]
_PART = re.compile("|".join(f"(?P<p{i}>(?<![{_L}])(?:{rx})(?![{_L}]))" for i, (_, rx) in enumerate(PARTS)))

# Planform qualifiers, checked in this order inside a chunk
QUALS = [
    ("root", r"root chord|kök veter(?:i)?"),
    ("tip", r"tip chord|uç veter(?:i)?"),
    ("le", r"leading edge|hücum kenar(?:ı)?"),
    ("height", r"above the wing|over the wing|kanad(?:ın|ı) üst(?:ünde)?|kanattan (?:yukarıda|yüksekte)|"
               r"height|yüksekli(?:ği|k)"),
    ("chord", rf"(?<![{_L}])(?:chord|veter(?:i)?)(?![{_L}])"),
    ("span", rf"(?<![{_L}])(?:span|açıklı(?:ğı|k))(?![{_L}])"),
    ("length", rf"(?<![{_L}])(?:length|long|boy(?:u)?|uzunlu(?:ğu|k))(?![{_L}])"),
    ("sweep", r"sweep|ok açı(?:sı)?"),
]
_QUALS = [(k, re.compile(rx)) for k, rx in QUALS]
_SPLIT_SENT = re.compile(r"(?<!\d)\.(?=\s|$)|\.\s|;|\n")
_SPLIT_CHUNK = re.compile(r",(?!\d)|\s(?:and|ve)\s|\(|\)")
_FILLER = re.compile(rf"(?<![{_L}])(?:the|a|an|my|our|its|is|are|has|have|weighs?|bizim|benim|bir|structure|"
                     rf"equipment|yapı|ekipman)(?![{_L}])|:")


def _normalise(text: str) -> str:
    t = text.lower().replace("’", "'").replace("´", "'").replace("i̇", "i")
    # A comma before three digits is ambiguous: English thousands (1,830 mm) or a Turkish decimal comma (1,830 m).
    # It is a decimal comma after a lone 0 (0,470 kg) and before metres or kilograms, since 1830 m or 1470 kg are
    # not small-UAV values; before mm, cm, g and the imperial units it groups thousands (review R3, 18 December).
    t = re.sub(r"(?<![\d.,])0,(\d{3})(?!\d)", r"0.\1", t)                                        # 0,470 kg
    t = re.sub(rf"(\d),(\d{{3}})(?=\s*(?:kg|kilograms?|kilo|m|metres?|meters?)(?![{_L}]))", r"\1.\2", t)  # 1,830 m
    t = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", t)        # 1,234 g (thousands)
    return re.sub(r"(\d),(\d{1,2})(?!\d)", r"\1.\2", t)  # 2,88 m (decimal comma)


def _part_key(m: re.Match) -> str:
    for i, (key, _) in enumerate(PARTS):
        if m.group(f"p{i}"):
            return key
    raise ValueError(m)


def _chunk_items(chunk: str):
    """Masses, lengths (with their qualifier) and angles in one chunk, in text order."""
    q = next((k for k, rx in _QUALS if rx.search(chunk)), None)
    masses = [float(v) * MASS_UNITS[u] for v, u in _MASS.findall(chunk)]
    # a mass unit "m" never occurs, but "2 m" must not be read inside "2 mm" etc.: _LEN handles the longest unit first
    lens = [(float(v) * LEN_UNITS[u], q) for v, u in _LEN.findall(chunk)]
    angles = [float(v) for v in _ANGLE.findall(chunk)]
    return masses, lens, angles, q


_NOT_PART = re.compile(r"above the wing|over the wing|kanad(?:ın|ı) üst(?:ünde)?|kanattan (?:yukarıda|yüksekte)")


def _name_before_mass(chunk: str) -> str:
    m = _MASS.search(chunk)
    head = chunk[:m.start()] if m else chunk
    return re.sub(r"\s+", " ", _FILLER.sub(" ", head)).strip(" -:")


def _entries(text: str) -> list[dict]:
    out = []
    for sent in _SPLIT_SENT.split(_normalise(text)):
        current = None
        for chunk in _SPLIT_CHUNK.split(sent):
            chunk = chunk.strip()
            if not chunk:
                continue
            m = _PART.search(_NOT_PART.sub(" ", chunk))
            masses, lens, angles, q = _chunk_items(chunk)
            if m is not None:
                key = _part_key(m)
                name = _name_before_mass(chunk) if key == "other" else key
                current = {"key": key, "name": name or m.group(0), "masses": [], "lens": [], "angles": []}
                out.append(current)
            elif masses and lens and (current is None or current["masses"]):
                # a part with mass and position but no known name ("internal fuel tank 6804 g at 60 cm from the nose")
                name = _name_before_mass(chunk)
                if not name:
                    continue
                current = {"key": "other", "name": name, "masses": [], "lens": [], "angles": []}
                out.append(current)
            elif current is None:
                if lens and q == "span":          # "Span: 288 cm" / "Açıklık 160 cm" with no part named before it
                    current = {"key": "span", "name": "span", "masses": [], "lens": [], "angles": []}
                    out.append(current)
                else:
                    continue
            current["masses"] += masses
            current["lens"] += lens
            current["angles"] += angles
    return out


def _first_number(s: str) -> int:
    m = re.search(r"\d", s)
    return m.start() if m else len(s)


def parse_free(text: str) -> dict:
    span, cg_x = None, None
    struct, struct_x, comps = {}, {}, {}
    mentioned = set()
    plan = {"wing": {}, "htail": {}}
    fus_len = None
    for e in _entries(text):
        k, masses, lens, angles = e["key"], e["masses"], e["lens"], e["angles"]
        if k == "span":
            if lens:
                span = lens[0][0]
            continue
        if k == "cg":
            if lens:
                cg_x = lens[0][0]
            continue
        if k in ("wing", "htail"):
            p = plan[k]
            for v, q in lens:
                if q == "root":
                    p["root_chord"] = v
                elif q == "tip":
                    p["tip_chord"] = v
                elif q == "chord":
                    p.setdefault("root_chord", v)
                    p.setdefault("tip_chord", v)
                elif q == "le":
                    p["x_le"] = v
                elif q == "span":
                    p["span"] = v
                    if k == "wing" and span is None:
                        span = v
                elif q == "height" and k == "htail":
                    p["z"] = v
                elif q is None and masses:
                    struct_x[k] = v
            if angles:
                p["sweep_deg"] = angles[0]
            if masses:
                struct[k] = masses[0]
            continue
        if k in ("vtail", "fuselage"):
            if masses:
                struct[k] = masses[0]
            for v, q in lens:
                if k == "fuselage" and q == "length":
                    fus_len = v
                elif q is None and masses:
                    struct_x[k] = v
            continue
        name = k if k != "other" else e["name"]
        while k == "other" and name in comps:
            name += " (2)"
        if masses:
            mentioned.add(name)
            pos = [v for v, q in lens if q is None]
            if pos:
                comps[name] = (masses[0], pos[0])
    missing = [] if span else ["the wingspan"]
    if cg_x is None:
        missing += [f"the mass of the {STRUCT_NAMES[k]}" for k in STRUCT_NAMES if k not in struct]
        missing += [f"the position of the {NAMES.get(k, k)}" for k in sorted(mentioned - set(comps))]
    planform = None
    if plan["wing"] or plan["htail"] or fus_len is not None:
        planform = {"wing": plan["wing"], "htail": plan["htail"], "fus_len": fus_len}
    return {"span": span, "struct": struct, "struct_x": struct_x, "comps": comps, "missing": missing,
            "planform": planform, "cg_x": cg_x}


# What a top view cannot show and a word can tell: whether the horizontal tail sits on top of the fin or low, on the fuselage
TAIL_TYPES = {"t_tail": r"\bT[- ]?tail|\bT[- ](?:tipi )?kuyru(?:k|ğ)",
              "low": r"\b(?:low|conventional|classic)[- ](?:set |mounted )?tail|\b(?:alçak|klasik|geleneksel|normal) kuyru(?:k|ğ)"}


def tail_type(text: str | None) -> str | None:
    """"t_tail" or "low" when the text says which tail the aircraft has; None when it says nothing or both."""
    said = [k for k, p in TAIL_TYPES.items() if re.search(p, text or "", re.I)]
    return said[0] if len(said) == 1 else None


PLANFORM_NEEDED = {"wing": ("root_chord", "x_le"), "htail": ("span", "root_chord", "x_le")}
PLANFORM_EXAMPLE = ("Wing: root chord 30 cm, tip chord 20 cm, leading edge 40 cm from the nose. Horizontal tail: span "
                    "60 cm, chord 15 cm, leading edge 140 cm from the nose. Fuselage length 160 cm.")


def planform_missing(planform: dict | None, span: float | None) -> list[str]:
    """What the text still has to give for the physics to run without a drawing."""
    need = [] if span else ["the wingspan"]
    for part, keys in PLANFORM_NEEDED.items():
        have = (planform or {}).get(part, {})
        need += [f"the {'wing' if part == 'wing' else 'horizontal tail'} {k.replace('_', ' ').replace('x le', 'leading edge position')}"
                 for k in keys if k not in have]
    return need


def planform_trapezoids(planform: dict, span: float) -> dict:
    """The planform from the text as the perceived-geometry dict the assistant uses (iha.classical.scale_geometry)."""
    from iha.geometry import Trapezoid

    def surface(p: dict, semi: float) -> Trapezoid:
        c_r = p["root_chord"]
        c_t = p.get("tip_chord", c_r)
        if "sweep_deg" in p:      # leading-edge sweep
            x_tip = p["x_le"] + math.tan(math.radians(p["sweep_deg"])) * semi
        else:                     # unswept quarter-chord line, as in iha.real_examples
            x_tip = p["x_le"] + 0.25 * (c_r - c_t)
        return Trapezoid(p["x_le"], c_r, x_tip, c_t, semi, z=p.get("z", 0.0))

    wing = surface(planform["wing"], span / 2)
    htail = surface(planform["htail"], planform["htail"]["span"] / 2)
    fus_len = planform.get("fus_len") or (htail.x_le_root + htail.chord_root)
    return {"wing": wing, "htail": htail, "fus_len": fus_len, "tail_height_given": "z" in planform["htail"]}
