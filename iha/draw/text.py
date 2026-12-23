"""Design requests in many wordings, English and Turkish: "Draw a UAV with a long slender wing and a T-tail. Wing 400 g, fuselage
700 g, battery 500 g, tail 200 g. Static margin 10 %."

A request may give masses, positions, the wingspan, the static margin and words about the shape, or leave any of them out. The
words come from rules on the aircraft's own numbers (PHRASES); the wordings under "unseen" are never used for training. Names and
number formats are those of iha.partslist.
"""
from __future__ import annotations

import re

import numpy as np

from iha.partslist import ITEM, MASS_ONLY, NAMES, SPAN, _fmt, find_numbers

# word class: (parameter, low, high) of the aircraft it describes, and its wordings
PHRASES = {
    "long wing": (("aspect_ratio", 9.5, 99), {
        "en": ["long slender wing", "long narrow wing", "slender wing", "high aspect ratio wing"], "tr": ["uzun ince kanat", "uzun dar kanat", "yüksek en-boy oranlı kanat"],
        "unseen": {"en": ["glider-like wing", "sailplane wing", "skinny wing"], "tr": ["planör gibi kanat", "narin uzun kanat"]}}),
    "short wing": (("aspect_ratio", 0, 6.5), {
        "en": ["short wide wing", "short broad wing", "low aspect ratio wing", "stubby wing"], "tr": ["kısa geniş kanat", "düşük en-boy oranlı kanat", "kısa ve geniş kanat"],
        "unseen": {"en": ["chunky wing", "compact wing with a wide chord"], "tr": ["tıknaz kanat", "geniş veterli kısa kanat"]}}),
    "tapered wing": (("taper", 0, 0.65), {
        "en": ["tapered wing", "strongly tapered wing", "wing with narrow tips"], "tr": ["uca doğru daralan kanat", "sivrilen kanat"],
        "unseen": {"en": ["trapezoidal wing", "wing that gets narrower towards the tips"], "tr": ["trapez kanat", "uçları dar kanat"]}}),
    "rectangular wing": (("taper", 0.9, 9), {
        "en": ["rectangular wing", "constant-chord wing", "untapered wing"], "tr": ["dikdörtgen kanat", "sabit veterli kanat"],
        "unseen": {"en": ["plank wing", "wing with equal root and tip chords"], "tr": ["düz tahta gibi kanat", "kökü ve ucu aynı genişlikte kanat"]}}),
    "swept wing": (("sweep_deg", 7, 99), {
        "en": ["swept-back wing", "swept wing"], "tr": ["geriye ok açılı kanat", "ok açılı kanat"],
        "unseen": {"en": ["wing raked backwards", "arrow-like wing"], "tr": ["geriye yatık kanat"]}}),
    "straight wing": (("sweep_deg", -9, 1.5), {
        "en": ["unswept wing", "straight unswept wing"], "tr": ["ok açısız kanat", "ok açısı olmayan kanat"],
        "unseen": {"en": ["wing with a straight leading edge"], "tr": ["hücum kenarı düz kanat"]}}),
    "T-tail": (("t_tail", 0.5, 2), {
        "en": ["T-tail"], "tr": ["T kuyruk"],
        "unseen": {"en": ["tailplane on top of the fin", "high-mounted tail"], "tr": ["dikey kuyruğun tepesinde yatay kuyruk"]}}),
    "low tail": (("t_tail", -1, 0.5), {
        "en": ["low tail", "conventional tail"], "tr": ["alçak kuyruk", "klasik kuyruk"],
        "unseen": {"en": ["tail on the fuselage", "ordinary tail"], "tr": ["gövdeye bağlı kuyruk"]}}),
    "large tail": (("vh", 0.65, 9), {
        "en": ["large tail", "big tail"], "tr": ["büyük kuyruk"], "unseen": {"en": ["oversized tail", "generous tail"], "tr": ["kocaman kuyruk", "geniş kuyruk"]}}),
    "small tail": (("vh", 0, 0.45), {
        "en": ["small tail"], "tr": ["küçük kuyruk"], "unseen": {"en": ["tiny tail", "little tail"], "tr": ["ufak kuyruk", "minik kuyruk"]}}),
    "long fuselage": (("fus_len_ratio", 0.77, 9), {
        "en": ["long fuselage", "long body"], "tr": ["uzun gövde"], "unseen": {"en": ["stretched fuselage", "elongated body"], "tr": ["uzatılmış gövde"]}}),
    "short fuselage": (("fus_len_ratio", 0, 0.62), {
        "en": ["short fuselage", "short body"], "tr": ["kısa gövde"], "unseen": {"en": ["compact fuselage", "stubby body"], "tr": ["kompakt gövde"]}}),
}
# more wordings, for the head that reads the words (iha/draw/reader.py). None contains a word that gives an "unseen" wording away (glider,
# skinny, trapezoidal, plank, tiny ...): those stay new
MORE = {
    "long wing": {"en": ["long thin wing", "very long wing", "long and narrow wing", "long and slim wing", "slim wing", "longer wing", "long wing", "wing with a high aspect ratio", "high-aspect-ratio wing"],
                  "tr": ["ince uzun kanat", "uzun kanat", "çok uzun kanat", "dar ve uzun kanat", "uzun ve ince kanat", "daha uzun kanat", "ince kanat"]},
    "short wing": {"en": ["short wing", "short and wide wing", "broad short wing", "short and broad wing", "shorter wing", "wide wing", "wing with a low aspect ratio", "low-aspect-ratio wing"],
                   "tr": ["kısa kanat", "kısa ve enli kanat", "enli kanat", "geniş kısa kanat", "daha kısa kanat", "kısa enli kanat"]},
    "tapered wing": {"en": ["tapering wing", "wing tapered to the tips", "wing with small tips", "highly tapered wing", "wing with a strong taper", "more tapered wing"],
                     "tr": ["daralan kanat", "uca doğru incelen kanat", "uca doğru sivrilen kanat", "konik kanat", "uçta daralan kanat"]},
    "rectangular wing": {"en": ["rectangle-shaped wing", "straight rectangular wing", "wing without taper", "constant chord wing", "Hershey-bar wing", "square-cut wing"],
                         "tr": ["dikdörtgen biçimli kanat", "daralmayan kanat", "dikdörtgen şeklinde kanat", "sabit genişlikte kanat"]},
    "swept wing": {"en": ["sweptback wing", "wing with sweep", "wing swept back", "wing with some sweep", "back-swept wing"],
                   "tr": ["ok kanat", "geriye doğru ok açılı kanat", "geri ok açılı kanat", "geriye çekik kanat"]},
    "straight wing": {"en": ["wing without sweep", "wing with no sweep", "straight wing", "zero-sweep wing"], "tr": ["düz kanat", "ok açısı sıfır kanat", "oksuz kanat"]},
    "T-tail": {"en": ["T tail", "T-shaped tail", "T-type tail", "T-tail configuration"], "tr": ["T-kuyruk", "T tipi kuyruk", "T biçimli kuyruk", "T şeklinde kuyruk"]},
    "low tail": {"en": ["low-set tail", "normal tail", "classic tail", "low-mounted tail", "standard tail"], "tr": ["alçak yatay kuyruk", "normal kuyruk", "alttan kuyruk", "standart kuyruk"]},
    "large tail": {"en": ["large tailplane", "larger tail", "bigger tail", "big stabilizer", "large horizontal tail"], "tr": ["büyük yatay kuyruk", "daha büyük kuyruk", "iri kuyruk", "büyükçe kuyruk"]},
    "small tail": {"en": ["small tailplane", "smaller tail", "small stabilizer", "small horizontal tail"], "tr": ["küçük yatay kuyruk", "daha küçük kuyruk", "küçükçe kuyruk"]},
    "long fuselage": {"en": ["longer fuselage", "long tail boom", "long hull", "very long fuselage", "long slim body"], "tr": ["daha uzun gövde", "çok uzun gövde", "uzunca gövde", "uzun ince gövde"]},
    "short fuselage": {"en": ["shorter fuselage", "very short fuselage", "short hull", "short nose-to-tail length"], "tr": ["daha kısa gövde", "çok kısa gövde", "kısaca gövde"]},
}
# the same wishes as orders about one's own drawing
ORDER = {
    "long wing": {"en": ["make the wing longer", "make the wing longer and thinner", "lengthen the wing", "make the wing more slender", "increase the aspect ratio", "stretch the wing out", "I want the wing longer"],
                  "tr": ["kanadı uzat", "kanadı daha uzun ve ince yap", "kanadı incelt", "kanatları uzat", "en-boy oranını artır", "kanat daha uzun olsun"]},
    "short wing": {"en": ["make the wing shorter", "make the wing shorter and wider", "shorten the wing", "make the wing wider", "decrease the aspect ratio", "I want the wing shorter"],
                   "tr": ["kanadı kısalt", "kanadı daha kısa ve geniş yap", "kanadı genişlet", "kanatları kısalt", "en-boy oranını azalt", "kanat daha kısa olsun"]},
    "tapered wing": {"en": ["taper the wing", "taper the wing more", "make the wing tips smaller", "make the wing tapered"], "tr": ["kanadı uca doğru daralt", "kanadı sivrilt", "kanat uçlarını küçült", "kanadı uca doğru incelt"]},
    "rectangular wing": {"en": ["make the wing rectangular", "remove the taper", "take the taper out of the wing"], "tr": ["kanadı dikdörtgen yap", "daralmayı kaldır", "kanadı dikdörtgene çevir"]},
    "swept wing": {"en": ["sweep the wing back", "sweep the wings", "add some sweep to the wing", "add wing sweep"], "tr": ["kanada ok açısı ver", "kanadı geriye doğru okla", "ok açısı ekle", "kanatlara ok açısı ver"]},
    "straight wing": {"en": ["remove the sweep", "take the sweep out of the wing", "make the wing straight", "no sweep please"], "tr": ["ok açısını kaldır", "ok açısını sıfırla", "kanadı düz yap"]},
    "T-tail": {"en": ["use a T-tail", "turn the tail into a T-tail", "change the tail to a T-tail", "make it a T-tail"], "tr": ["T kuyruk yap", "kuyruğu T kuyruk yap", "T kuyruğa çevir", "T kuyruklu yap"]},
    "low tail": {"en": ["use a low tail", "move the tail down", "change the tail to a conventional tail", "make it a conventional tail"], "tr": ["alçak kuyruk yap", "kuyruğu aşağı al", "klasik kuyruğa çevir", "kuyruğu klasik yap"]},
    "large tail": {"en": ["make the tail bigger", "make the tail larger", "enlarge the tail", "increase the tail area", "I want the tail bigger"], "tr": ["kuyruğu büyüt", "kuyruğu daha büyük yap", "kuyruk alanını artır", "kuyruk daha büyük olsun"]},
    "small tail": {"en": ["make the tail smaller", "reduce the tail", "decrease the tail area", "shrink the tail", "I want the tail smaller"], "tr": ["kuyruğu küçült", "kuyruğu daha küçük yap", "kuyruk alanını azalt", "kuyruk daha küçük olsun"]},
    "long fuselage": {"en": ["make the fuselage longer", "lengthen the fuselage", "make the body longer", "I want the fuselage longer"], "tr": ["gövdeyi uzat", "gövdeyi daha uzun yap", "gövde daha uzun olsun"]},
    "short fuselage": {"en": ["make the fuselage shorter", "shorten the fuselage", "make the body shorter", "I want the fuselage shorter"], "tr": ["gövdeyi kısalt", "gövdeyi daha kısa yap", "gövde daha kısa olsun"]},
}
WISH = {"en": ["give it {W}", "make it with {W}", "I want {W}", "change it to {W}", "it should have {W}", "please use {W}", "{W}", "add {W}", "redraw it with {W}", "can you give it {W}"],
        "tr": ["{W} olsun", "buna {W} yap", "{W} istiyorum", "{W} kullan", "{W}", "{W} ile yeniden çiz", "{W} yapar mısın", "{W} koy"]}
OPPOSITE = [("long wing", "short wing"), ("tapered wing", "rectangular wing"), ("swept wing", "straight wing"), ("T-tail", "low tail"),
            ("large tail", "small tail"), ("long fuselage", "short fuselage")]
ASK = {"en": ["Draw a UAV", "Design a UAV", "Generate a UAV", "Generate the UAV", "Draw an aircraft", "Design a small aircraft", "I need a UAV", "Make a UAV", "Please draw a drone"],
       "tr": ["Bir İHA çiz", "Bir uçak tasarla", "Bana bir İHA çiz", "İHA üret", "Bu parçalarla bir İHA tasarla", "Bir İHA tasarlar mısın", "Uçağı çiz"]}
MARGIN = {"en": ["static margin {P}", "margin {P}", "the static margin should be {P}", "around {P} margin", "with a {P} static margin", "target margin: {P}", "it should have about {P} static margin"],
          "tr": ["statik marj {P} olsun", "marj {P} olsun", "statik marj {P}", "hedef marj {P}", "yaklaşık {P} marj", "marjı {P} civarında olsun"]}
WHOLE_TAIL = {"en": ["tail", "whole tail", "tail unit", "empennage"], "tr": ["kuyruk", "kuyruk takımı"]}
# what a number of a request can mean: our model's part classes, the tail as a whole, and the static margin
MEANINGS = ("wing", "htail", "vtail", "fuselage", "whole tail", "battery", "motor", "avionics", "camera", "other", "span", "margin")
_TAG = 0xE000                                                    # private characters that mark a number while a request is put together
_TAGS = re.compile("[\ue000-\ue0ff]")
_P = re.compile(r"(?:%\s*|yüzde\s+)(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*(?:%|percent\b|per cent\b)", re.IGNORECASE)


def numbers_in(text: str) -> list[dict]:
    """Every number with a unit (iha.partslist) and every percentage, in text order. Values in kg, m and as a share."""
    out = find_numbers(text)
    for m in _P.finditer(text):
        g = 1 if m.group(1) else 2
        out.append({"start": m.start(g), "end": m.end(g), "stop": m.end(), "value": float(m.group(g).replace(",", ".")) / 100, "kind": "percent"})
    return sorted(out, key=lambda n: n["start"])


def _percent(rng, v: float, lang: str) -> str:
    s = f"{100 * v:.0f}" if rng.random() < 0.8 else f"{100 * v:.1f}"
    if lang == "tr":
        s = s.replace(".", ",")
        return str(rng.choice([f"%{s}", f"% {s}", f"yüzde {s}"], p=[0.7, 0.1, 0.2]))
    return str(rng.choice([f"{s} %", f"{s}%", f"{s} percent"], p=[0.4, 0.4, 0.2]))


_KEEP = {"grams", "gram", "inches", "inch", "metres", "meters", "metre", "meter", "pounds", "ounces", "percent", "yüzde", "kilograms"}


def _typos(rng, text: str, n: int) -> str:
    """n slips of the finger in words of five letters or more; digits, units and percentages stay as they are."""
    for _ in range(n):
        w = [m for m in re.finditer(r"[^\W\d_]{5,}", text) if m.group().lower() not in _KEEP]
        if not w:
            return text
        m = w[int(rng.integers(len(w)))]
        t, i, k = m.group(), int(rng.integers(1, len(m.group()) - 1)), int(rng.integers(3))
        t = t[:i] + t[i + 1] + t[i] + t[i + 2:] if k == 0 else t[:i] + t[i + 1:] if k == 1 else t[:i] + t[i] + t[i:]
        text = text[:m.start()] + t + text[m.end():]
    return text


def true_phrases(params: dict) -> list[str]:
    """The word classes that describe an aircraft with these parameters."""
    return [k for k, ((q, lo, hi), _) in PHRASES.items() if lo <= params[q] <= hi]


def _words(rng, keys: list, lang: str, unseen: bool, pool=None) -> str:
    """'with a long slender wing and a T-tail' / 'uzun ince kanatlı, T kuyruklu'"""
    w = [str(rng.choice(pool(k) if pool else (PHRASES[k][1]["unseen"] if unseen else PHRASES[k][1])[lang])) for k in keys]
    if lang == "en":
        return "with " + " and ".join(("" if x.startswith(("wing ", "wings")) and rng.random() < 0.3 else "an " if x[0] in "aeiou" else "a ") + x for x in w)
    ends = (("kanat", "kanatlı"), ("kuyruk", "kuyruklu"), ("gövde", "gövdeli"))
    return ", ".join(next((x[:-len(a)] + b for a, b in ends if x.endswith(a)), x) for x in w)


def write_request(rng: np.random.Generator, d: dict, show: dict | None = None, lang: str | None = None, unseen: bool = False) -> dict:
    """d: span, struct (kg), struct_x (m), comps {part: (kg, m)}, margin (share), params. show fixes what the text gives (None: drawn at
    random): span, struct (parts), struct_x, pos (payload parts whose position is written), margin, words (word classes), whole_tail.
    Returns the text, its numbers and what was given."""
    lang = lang or ("tr" if rng.random() < 0.4 else "en")
    r, s = rng.random, dict(show or {})
    if "span" not in s:
        s["span"] = r() < 0.5
    if "struct" not in s:
        s["struct"] = list(d["struct"]) if r() < 0.75 else [k for k in d["struct"] if r() < 0.6]
    if "struct_x" not in s:
        s["struct_x"] = r() < 0.12
    if "pos" not in s:
        u = r()
        s["pos"] = [] if u < 0.45 else list(d["comps"]) if u < 0.75 else [k for k in d["comps"] if r() < 0.5]
    s["pos"] = sorted(set(s["pos"]) | {k for k in d["comps"] if k.startswith("other")})
    if "margin" not in s:
        s["margin"] = r() < 0.92
    if "words" not in s:
        t = true_phrases(d["params"])
        rng.shuffle(t)
        s["words"] = t[:int(rng.integers(1, 4))] if t and r() < 0.55 else []
    if "whole_tail" not in s:
        s["whole_tail"] = {"htail", "vtail"} <= set(s["struct"]) and r() < 0.2
    tag = lambda c: chr(_TAG + MEANINGS.index(c))
    fm, fx = (lambda v, c: tag(c) + _fmt(rng, v, "mass", lang)), (lambda v, c: tag(c) + _fmt(rng, v, "length", lang))
    fill = lambda p, n, m=None, x=None: p.replace("{N}", n).replace("{M}", m or "").replace("{X}", x or "")
    pick = lambda c: str(rng.choice(NAMES[lang][c]))
    ask = str(rng.choice(ASK[lang]))
    if s["words"]:
        w = _words(rng, s["words"], lang, unseen)
        if lang == "en":
            ask = f"{ask} {w}" if r() < 0.8 else f"{w[5:]}"
        else:
            ask = (w + " bir İHA çiz" if r() < 0.5 else ask + ": " + w) if r() < 0.85 else w
    elif r() < 0.25:
        ask = ""
    mar = str(rng.choice(MARGIN[lang])).replace("{P}", _percent(rng, d["margin"], lang)) if s["margin"] else ""
    mar = re.sub(r"(?<![\d.,])(?=\d)", tag("margin"), mar, count=1)
    if mar and ask and lang == "en" and r() < 0.3:
        ask, mar = f"{ask}, {mar}", ""
    items, struct = [], [k for k in s["struct"] if not (s["whole_tail"] and k in ("htail", "vtail"))]
    for k in struct:
        x = fx(d["struct_x"][k], k) if s["struct_x"] else None
        items.append(fill(str(rng.choice((ITEM if x else MASS_ONLY)[lang])), pick(k), fm(d["struct"][k], k), x))
    if s["whole_tail"]:
        items.append(fill(str(rng.choice(MASS_ONLY[lang])), str(rng.choice(WHOLE_TAIL[lang])), fm(d["struct"]["htail"] + d["struct"]["vtail"], "whole tail")))
    for k, (m, x) in d["comps"].items():
        c = "other" if k.startswith("other") else k
        items.append(fill(str(rng.choice((ITEM if k in s["pos"] else MASS_ONLY)[lang])), pick(c), fm(m, c), fx(x, c) if k in s["pos"] else None))
    if r() < 0.3:
        rng.shuffle(items)
    sep = str(rng.choice([", ", "; ", ". ", "\n"], p=[0.5, 0.25, 0.15, 0.1]))
    parts = [ask] if ask else []
    body = [sep.join(items)] if items else []
    if s["span"]:
        body.insert(int(rng.integers(0, 2)), fill(str(rng.choice(SPAN[lang])), pick("span"), None, fx(d["span"], "span")))
    if mar:
        (body if r() < 0.8 else parts).append(mar)
    blocks = parts + body if r() < 0.75 else body + parts
    cap = r() < 0.8
    text = " ".join((b[:1].upper() + b[1:] if cap else b).rstrip(". ") + ("." if r() < 0.9 else "\n") for b in blocks if b).strip()
    if show is None and r() < 0.15:
        text = _typos(rng, text, int(rng.integers(1, 3)))
    meaning = [MEANINGS[ord(m.group()) - _TAG] for m in _TAGS.finditer(text)]
    text = _TAGS.sub("", text)
    nums = numbers_in(text)
    if len(nums) != len(meaning):                                # a slip of the finger that joined a word to a number
        return write_request(rng, d, show, lang, unseen)
    return {"text": text, "numbers": nums, "meaning": meaning, "given": s, "lang": lang}


def word_sentence(rng: np.random.Generator) -> tuple[str, list[str]]:
    """A sentence about the shape (or, one time in six, about something else) and the word classes in it: training text for the words' head."""
    lang = "tr" if rng.random() < 0.45 else "en"
    keys = [str(rng.choice(p)) for p in OPPOSITE if rng.random() < 0.28][:3]
    rng.shuffle(keys)
    if not keys and rng.random() < 0.5:
        keys = [str(rng.choice(list(PHRASES)))]
    pool = lambda k: PHRASES[k][1][lang] + MORE[k][lang]
    if keys and rng.random() < 0.25:                                           # orders: "make the wing longer and use a T-tail"
        keys = keys[:2]
        s = (" and " if lang == "en" else " ve ").join(str(rng.choice(ORDER[k][lang])) for k in keys)
    elif not keys:
        s = str(rng.choice(ASK[lang]))
    elif rng.random() < 0.5:
        w = _words(rng, keys, lang, False, pool)
        s = f"{rng.choice(ASK[lang])} {w}" if lang == "en" else f"{w} {rng.choice(['bir İHA çiz', 'bir uçak tasarla', 'bir İHA', 'İHA istiyorum'])}"
    else:
        w = [str(rng.choice(pool(k))) for k in keys]
        w = [x if lang == "tr" or x.startswith("wing ") or rng.random() < 0.15 else ("an " if x[0] in "aeiou" else "a ") + x for x in w]
        s = str(rng.choice(WISH[lang])).replace("{W}", (" and " if lang == "en" else " ve ").join(w))
    s = s[:1].upper() + s[1:] if rng.random() < 0.7 else s
    if rng.random() < 0.15:
        s = _typos(rng, s, 1)
    return s + ("." if rng.random() < 0.7 else ""), keys
