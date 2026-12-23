"""Your drawing, your parts list and a wish in words; the changed aircraft out.  "Make it a T-tail with a longer, slender wing."

The image tower reads the drawing: its numbers are the start. The drawer then draws twice from the same noise, once from the wish alone and
once from a request that says nothing. The numbers that the wish moves are the ones it talks about; only those change, and only as far as the
wish needs. Everything else stays as drawn, and physics balances the result again (iha.draw.correct.smallest_change).

  python -m iha.draw.edit --image drawing.png --text-file parts.txt --wish "T-tail and a long slender wing" --out DIR
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from iha.draw.data import KEYS, uav_of
from iha.draw.drawer import FIELDS, N_FLAT, from_z, to_z
from iha.geometry import FAMILIES, RANGES, UAV

SILENT = "Draw a UAV."
MOVED = 0.6                       # a number is talked about when the wish moves its middle by this many standard deviations (validation split)
KEEP = (1/3, 2/3)                 # the wish is met inside this part of what the drawer gives for it (validation split)


def numbers_of(u: UAV) -> np.ndarray:
    """The 14 design numbers (order of RANGES) of an aircraft known only by its outline."""
    w, h, v = u.wing, u.htail, u.vtail
    S, Sh, Sv = w.area(), h.area(), v.area(symmetric=False)
    arm = max(h.x_frac_mac(0.25) - w.x_frac_mac(0.25), 1e-3)
    p = {"span": u.span, "aspect_ratio": u.span ** 2 / S, "taper": w.taper, "sweep_deg": np.degrees(np.arctan((w.x_le_tip - w.x_le_root) / w.semi_span)),
         "fus_len_ratio": u.fus_len / u.span, "fus_width_ratio": u.fus_width / u.fus_len, "wing_x_ratio": w.x_le_root / u.fus_len, "vh": Sh * arm / (S * w.mac()),
         "ar_h": (2 * h.semi_span) ** 2 / Sh, "taper_h": h.taper, "vv": Sv * arm / (S * u.span), "ar_v": v.semi_span ** 2 / Sv, "taper_v": v.taper, "tail_z_ratio": max(h.z, 0.0) / arm}
    return np.array([p[k] for k in KEYS])


def talked_about(with_wish: np.ndarray, without: np.ndarray) -> np.ndarray:
    """Which of the first 14 numbers the wish moves: middle of the pairwise differences (same noise) over the spread without the wish."""
    sd = np.maximum(without[:, :N_FLAT + 1].std(0), 0.35)
    return np.abs(np.median(with_wish[:, :N_FLAT + 1] - without[:, :N_FLAT + 1], 0)) / sd


def change(u: UAV, with_wish: np.ndarray, without: np.ndarray, moved: float = MOVED) -> tuple[UAV, list[str]]:
    """The aircraft with the wish's numbers. A number that already fits the wish stays as it is."""
    v, t_tail, names = numbers_of(u), u.family == "t_tail", []
    how_far = talked_about(with_wish, without)
    for f in range(N_FLAT):
        k = FIELDS[f]
        if how_far[f] < moved or k == "span":
            continue
        lo, hi = np.quantile(with_wish[:, f], KEEP)
        a, b = (from_z(np.where(np.arange(len(FIELDS)) == f, q, 0.0)[None])["values"][0, KEYS.index(k)] for q in (lo, hi))
        new = float(np.clip(v[KEYS.index(k)], a, b))
        way = np.median(with_wish[:, f] - without[:, f]) * (1 if from_z(np.eye(len(FIELDS))[None, f])["values"][0, KEYS.index(k)] > from_z(np.zeros((1, len(FIELDS))))["values"][0, KEYS.index(k)] else -1)
        if (new - v[KEYS.index(k)]) * way < 0:                                     # a large tail does not shrink when a large tail is wished for
            new = v[KEYS.index(k)]
        if abs(new - v[KEYS.index(k)]) > 1e-9:
            v[KEYS.index(k)] = new
            names.append(k)
    share, before = (with_wish[:, N_FLAT] > 0).mean(), (without[:, N_FLAT] > 0).mean()
    if abs(share - before) > 0.25 and (share > 0.5) != t_tail:
        t_tail = share > 0.5
        names.append("t_tail")
    if not names:
        return u, names
    v[KEYS.index("tail_z_ratio")] = np.clip(v[KEYS.index("tail_z_ratio")], *RANGES["tail_z_ratio"])
    try:
        new = uav_of(v, FAMILIES[int(t_tail)])
        for _ in range(6):                                                     # tail and fin keep their size unless the wish is about them
            for k, area in (("vh", lambda a: a.htail.area()), ("vv", lambda a: a.vtail.area(symmetric=False))):
                if k not in names:
                    v[KEYS.index(k)] *= area(u) / area(new)
            new = uav_of(v, FAMILIES[int(t_tail)])
    except ValueError:                                                         # numbers of no aircraft: a misread drawing stays as it is
        return u, []
    return new, names


def edit(image, text: str, wish: str, des, k: int = 128, seed: int = 0) -> dict:
    """des: design.Designer. Fields as correct.correct, with "changed" (the design numbers the wish changed)."""
    from iha.draw.correct import correct, smallest_change
    d = correct(image, text, des.eye, des.gate)
    if not d["ok"]:
        return d
    plain, asked = des.drafts([des.read(SILENT), des.read(wish)], k, seed, guidance=1.0, same_noise=True)
    old = d["before"]["uav"]
    u, names = change(old, asked["z"], plain["z"])
    items = d["before"]["comps"]
    new = smallest_change(u, d["struct"], {}, items)
    d = {**d, **new, "changed": names, "request": f"{wish} {text}", "tail_known": d["tail_known"] or "t_tail" in names}
    return {**d, "notes": [words(d)]}


def words(d: dict) -> str:
    a, b = numbers_of(d["before"]["uav"]), numbers_of(d["uav"])
    say = {"aspect_ratio": ("wing aspect ratio", "{:.1f}"), "taper": ("wing taper", "{:.2f}"), "sweep_deg": ("wing sweep", "{:.0f} degrees"), "fus_len_ratio": ("fuselage length / wingspan", "{:.2f}"),
           "fus_width_ratio": ("fuselage width / length", "{:.2f}"), "wing_x_ratio": ("wing's place / length", "{:.2f}"), "vh": ("tail volume", "{:.2f}"), "ar_h": ("tail aspect ratio", "{:.1f}"),
           "taper_h": ("tail taper", "{:.2f}"), "vv": ("fin volume", "{:.3f}"), "ar_v": ("fin aspect ratio", "{:.1f}"), "taper_v": ("fin taper", "{:.2f}")}
    out = []
    for k in d["changed"]:
        if k == "t_tail":
            out.append("tail: " + ("T-tail" if d["uav"].family == "t_tail" else "low tail"))
        else:
            n, f = say[k]
            i = KEYS.index(k)
            out.append(f"{n} {f.format(a[i])} -> {f.format(b[i])}")
    return "Changed: " + "; ".join(out) + "." if out else "The drawing already fits these words."


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--text-file", type=Path, required=True)
    ap.add_argument("--wish", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")                                 # a terminal without Turkish letters prints ? instead of failing
    from iha.draw.correct import advice, save
    from iha.draw.design import Designer
    d = edit(a.image, a.text_file.read_text(encoding="utf-8-sig"), a.wish, Designer())
    print(words(d) + " " + advice(d) if d["ok"] else d["message"])
    if d["ok"]:
        print(save(d, a.out))
