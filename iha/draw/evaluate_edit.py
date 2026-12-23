"""A wish in words about the user's own drawing, by rules written before any result (23 December 2026).

For every kind of wish, 20 aircraft that do not have it yet (technical drawing and parts list). Is the wish fulfilled on the changed aircraft,
and did only the number change that the wish is about? With wordings met in training and with wordings never met.

  python -m iha.draw.evaluate_edit --data iha_v1 --split val --drawer W --reader W --out FILE
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from iha.draw.design import Designer
from iha.draw.text import PHRASES, true_phrases
from iha.draw.data import KEYS
from iha.draw.edit import MOVED, SILENT, change, numbers_of
from iha.geometry import UAV

WISH = {"en": ["Give it a {W}.", "Make it with a {W}.", "I want a {W}.", "Change it to a {W}."], "tr": ["{W} olsun.", "Buna {W} yap.", "{W} istiyorum."]}


def wish(rng, c: str, unseen: bool, lang: str) -> str:
    w = PHRASES[c][1]["unseen"][lang] if unseen else PHRASES[c][1][lang]
    s = str(rng.choice(WISH[lang])).replace("{W}", str(rng.choice(w)))
    return s[:1].upper() + s[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--style", default="technical")
    ap.add_argument("--drawer", type=Path, required=True)
    ap.add_argument("--reader", type=Path, required=True)
    ap.add_argument("--per", type=int, default=20)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--moved", type=float, nargs="+", default=[MOVED])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    from iha.draw.evaluate import records

    from iha.draw.correct import seen_uav
    from iha.classical import scale_geometry
    from iha.planform import from_vector
    t0, des, rng = time.time(), Designer(a.drawer, a.reader, a.threads), np.random.default_rng(62)
    R, read, rows = records(a.data, a.split, 300), {}, []

    todo = []                                                                   # (kind, aircraft, unseen wording?, the wish)
    for c in PHRASES:
        far = [i for i, r in enumerate(R) if c not in true_phrases({**UAV.from_dict(r["geometry"]).params, "t_tail": float(r["family"] == "t_tail")})][:a.per]
        todo += [(c, i, u, wish(rng, c, u, "tr" if rng.random() < 0.4 else "en")) for i in far for u in (False, True)]

    def all_drafts(texts: list) -> list:
        reqs, z = des.read_all(texts), []
        for j in range(0, len(reqs), 24):
            z += [d["z"] for d in des.drafts(reqs[j:j + 24], a.k, 0, guidance=1.0, same_noise=True)]
        return z
    ids = sorted({i for _, i, _, _ in todo})
    plain = all_drafts([SILENT])[0]
    from iha.assistant import assess
    for i in ids:                                                              # the aircraft as the model reads it, if the assistant answers at all
        s = des.eye.look(a.data / R[i]["images"][a.style])
        s["ok"] = bool(s["ok"]) and bool(assess(a.data / R[i]["images"][a.style], R[i]["text"], reader=des.eye, gate=des.gate).get("ok"))
        read[i] = seen_uav(s, scale_geometry(from_vector(s["v"]), R[i]["span"]), 0.157, R[i]["family"] == "t_tail") if s["ok"] else None
    answered = sum(read[i] is not None for i in ids)
    print(f"{answered} of {len(ids)} drawings answered, {time.time() - t0:.0f} s", flush=True)
    for (c, i, unseen, w), asked in zip(todo, all_drafts([w for *_, w in todo])):
        (q, lo, hi), u = PHRASES[c][0], read[i]
        if u is None:
            continue
        value = lambda x: float(x.family == "t_tail") if q == "t_tail" else float(numbers_of(x)[KEYS.index(q)])
        for m in a.moved:
            new, names = change(u, asked, plain, m)
            rows.append({"id": R[i]["id"], "kind": c, "wish": w, "unseen": unseen, "moved": m, "changed": names, "was": value(u), "is": value(new),
                         "fulfilled": bool(lo <= value(new) <= hi), "only": set(names) <= {q}, "already": bool(lo <= value(u) <= hi)})
    for c in PHRASES:
        mean = lambda s: 100 * np.mean([x["fulfilled"] for x in rows if x["kind"] == c and x["unseen"] == s and x["moved"] == a.moved[0]])
        print(f"{c:18s} met {mean(False):.0f} %, never met {mean(True):.0f} %")
    out = {"chosen": a.moved[0], "drawings": len(ids), "answered": answered, "wishes": len(rows), "split": a.split, "style": a.style, "per": a.per, "k": a.k, "table": {}}
    for m in a.moved:
        out["table"][str(m)] = {("never met" if s else "met"): {k: 100 * float(np.mean([x[k] for x in rows if x["unseen"] == s and x["moved"] == m])) for k in ("fulfilled", "only", "already")} for s in (False, True)}
        print(m, out["table"][str(m)])
    out["seconds"], out["rows"] = time.time() - t0, rows
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
