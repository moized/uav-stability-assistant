"""The design sheet: the aircraft in three dimensions, three views with sizes, the balance and the numbers, on one page."""
from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np

from iha.geometry import planform
from iha.draw.picture import COLOURS, _axis, _naca, picture

INK, MUTED, FAINT = "#191919", "#5f6368", "#c9ccd1"
NICE = {"wing": "wing", "htail": "horizontal tail", "vtail": "fin", "fuselage": "fuselage", "battery": "battery", "motor": "motor", "avionics": "avionics", "camera": "camera"}


def _colour(name: str):
    return COLOURS.get(name.split(" ")[0], COLOURS["other"])


def _light(c, k=0.0):
    return tuple(np.asarray(c) * (1 - k) + k)


def _dim(ax, a, b, text, off, vertical=False, size=8.5):
    """A dimension line between two points of an axis, off to the side."""
    kw = dict(arrowstyle="<->", color=MUTED, lw=0.8, shrinkA=0, shrinkB=0)
    if vertical:
        ax.annotate("", (off, a), (off, b), arrowprops=kw)
        ax.text(off, (a + b) / 2, text, rotation=90, ha="center", va="center", fontsize=size, color=INK, bbox=dict(fc="white", ec="none", pad=1.2))
    else:
        ax.annotate("", (a, off), (b, off), arrowprops=kw)
        ax.text((a + b) / 2, off, text, ha="center", va="center", fontsize=size, color=INK, bbox=dict(fc="white", ec="none", pad=1.2))


def _marks(ax, points, size=7):
    """points: (x, y, kind) with kind "cg" (a ring) or "np" (a triangle)."""
    for x, y, k in points:
        ax.plot(x, y, "o" if k == "cg" else "^", ms=size, mfc="white" if k == "cg" else INK, mec=INK if k == "cg" else "white", mew=1.8 if k == "cg" else 0.8, zorder=9)


def top_view(ax, u, places, x_cg, x_np, sizes=True, before=None, labels=True):
    from matplotlib.patches import Polygon, Rectangle
    c, P = 100.0, planform(u)
    if before is not None:                                                       # the aircraft as it was: old outlines, the battery's old place
        old, dash = before["uav"], dict(fill=False, ec=INK, lw=0.9, ls=(0, (4, 3)), zorder=6)
        size = lambda t: np.array([t.chord_root, t.chord_tip, t.semi_span, t.x_le_tip - t.x_le_root])
        for name in ("wing", "htail"):
            t, new = getattr(old, name), getattr(u, name)
            by, same = new.x_le_root - t.x_le_root, np.abs(size(t) - size(new)).max() < 0.003
            if same and abs(by) < 0.003:
                continue
            ax.add_patch(Polygon([(c * y, c * x) for x, y in [(t.x_le_tip, -t.semi_span), (t.x_le_root, 0), (t.x_le_tip, t.semi_span), (t.x_le_tip + t.chord_tip, t.semi_span),
                                                              (t.x_le_root + t.chord_root, 0), (t.x_le_tip + t.chord_tip, -t.semi_span)]], closed=True, **dash))
            if name == "wing" and same:
                for y in (-0.62 * t.semi_span, 0.62 * t.semi_span):
                    q = lambda s: c * (np.interp(abs(y), [0, s.semi_span], [s.x_le_root, s.x_le_tip]) + 0.25 * s.chord_root)
                    ax.annotate("", (c * y, q(new)), (c * y, q(t)), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, shrinkA=0, shrinkB=0), zorder=8)
                if labels:
                    ax.text(-c * 0.62 * t.semi_span, c * min(new.x_le_root, t.x_le_root) - 0.012 * c * u.span, f"wing {abs(c * by):.0f} cm {'aft' if by > 0 else 'forward'}", fontsize=8.5, ha="center", va="bottom", color=INK, zorder=9)
        xo, xn = before["comps"]["battery"][1], places["battery"][1]
        if abs(xo - xn) > 0.005:
            off = 1.1 * u.fus_width
            ax.annotate("", (c * off, c * xn), (c * off, c * xo), arrowprops=dict(arrowstyle="-|>", color=_light(COLOURS["battery"], 0.0), lw=2.0, shrinkA=0, shrinkB=0), zorder=8)
            w = u.wing                                                              # beside the end of the arrow that the wing does not cover
            y = min((xn, xo), key=lambda x: w.x_le_root - 0.03 * u.span < x < w.x_le_root + w.chord_root + 0.03 * u.span)
            if labels:
                ax.text(c * (off + 0.018 * u.span), c * y, f"battery {abs(c * (xn - xo)):.0f} cm {'aft' if xn > xo else 'forward'}", fontsize=8.5, va="center", color=INK, zorder=9,
                        bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.88))
    for name in ("wing", "htail"):
        for q in P[name]:
            ax.add_patch(Polygon([(c * y, c * x) for x, y in q], closed=True, fc=_light(COLOURS[name], 0.12), ec=INK, lw=0.8, zorder=2))
    ax.add_patch(Polygon([(c * y, c * x) for x, y in P["fuselage"][0]], closed=True, fc="#e9ebee", ec=INK, lw=0.8, zorder=3))
    ax.add_patch(Polygon([(c * y, c * x) for x, y in P["vtail"][0]], closed=True, fc=COLOURS["vtail"], ec=INK, lw=0.5, zorder=4))
    for k, (m, x) in places.items():
        s = min(0.55 * u.fus_width, max(0.02, (m / 1900 / 3.2) ** (1 / 3)))
        lx = float(np.clip(m / 1900 / s ** 2, 1.1 * s, 0.17 * u.fus_len))
        a = x - lx / 2
        if k == "motor":                                                         # just behind the nose, as in the picture
            s, a, lx = 0.5 * u.fus_width, max(x, 0.03 * u.fus_len), min(0.05 * u.fus_len, 0.05)
        ax.add_patch(Rectangle((-c * s / 2, c * a), c * s, c * lx, fc=_colour(k), ec=INK, lw=0.5, zorder=5))
    _marks(ax, [(0, c * x_cg, "cg"), (0, c * x_np, "np")])
    b, L = c * u.span, c * u.fus_len
    end = max(L, c * (u.htail.x_le_root + u.htail.chord_root))
    if sizes:
        _dim(ax, -b / 2, b / 2, f"{b:.0f} cm", end + 0.085 * b)
        _dim(ax, 0, L, f"{L:.0f} cm", -b / 2 - 0.05 * b, vertical=True)
        _dim(ax, c * u.wing.x_le_root, c * (u.wing.x_le_root + u.wing.chord_root), f"{c * u.wing.chord_root:.0f}", (0.17 if before is None else -0.13) * b, vertical=True, size=7.5)
        h = c * u.htail.semi_span
        ax.text(h + 0.02 * b, c * (u.htail.x_le_root + 0.5 * u.htail.chord_root), f"{2 * h:.0f} x {c * u.htail.chord_root:.0f} cm", fontsize=7.5, va="center", color=INK)
    ax.set_xlim(-0.60 * b, 0.56 * b)
    ax.set_ylim(end + 0.15 * b, -0.04 * b)
    ax.set_aspect("equal")
    ax.axis("off")


def ruler(ax, lo, hi, x_cg, x_np):
    """The balance enlarged: where the centre of gravity may lie (green, 5-25 % margin), where it is, and the neutral point, in cm from the nose."""
    c = 100.0
    a, b = c * min(lo, x_cg), c * max(hi, x_np, x_cg)
    pad = 0.12 * (b - a)
    a, b = a - pad, b + pad
    step = next(s for s in (1, 2, 5, 10, 20, 50, 100) if (b - a) / s <= 9)
    ax.plot([a, b], [0, 0], color=FAINT, lw=1.2, zorder=1)
    ax.plot([c * lo, c * hi], [0, 0], color="#2e9e5b", lw=9, solid_capstyle="butt", zorder=2)
    for t in np.arange(np.ceil(a / step) * step, b, step):
        ax.plot([t, t], [-0.55, -0.35], color=MUTED, lw=0.8)
        ax.text(t, -0.72, f"{t:.0f}", fontsize=8, color=MUTED, ha="center", va="top")
    ax.text((a + b) / 2, -1.5, "cm from the nose", fontsize=7.5, color=MUTED, ha="center", va="top")
    _marks(ax, [(c * x_cg, 0, "cg"), (c * x_np, 0, "np")], 8)
    ax.set_xlim(a, b)
    ax.set_ylim(-2.1, 0.7)
    ax.axis("off")


def side_view(ax, u, places, x_cg, x_np):
    from matplotlib.patches import Polygon
    from scipy.interpolate import PchipInterpolator
    c, L, w = 100.0, u.fus_len, u.fus_width / 2
    x = L * np.linspace(0, 1, 160)
    r = PchipInterpolator(np.array([0, 0.018, 0.042, 0.12, 0.34, 0.55, 0.78, 1.0]) * L, np.array([0, 0.48, 0.75, 1.0, 1.0, 1.0, 0.63, 0.25]) * w)(x) * 1.12
    z = _axis(u, x)
    v = u.vtail
    ax.add_patch(Polygon(c * np.array([(v.x_le_root, 0), (v.x_le_tip, v.semi_span), (v.x_le_tip + v.chord_tip, v.semi_span), (v.x_le_root + v.chord_root, 0)]), closed=True, fc=_light(COLOURS["vtail"], 0.12), ec=INK, lw=0.8))
    ax.add_patch(Polygon(c * np.c_[np.r_[x, x[::-1]], np.r_[z + r, (z - r)[::-1]]], closed=True, fc="#e9ebee", ec=INK, lw=0.8))
    for t, sec, name in ((u.wing, _naca(0.12, 0.02, 0.4, 60), "wing"), (u.htail, _naca(0.10, 0, 0.4, 60), "htail")):
        ax.add_patch(Polygon(c * np.c_[t.x_le_root + t.chord_root * sec[0], t.z + t.chord_root * sec[1]], closed=True, fc=_light(COLOURS[name], 0.12), ec=INK, lw=0.8, zorder=4))
    _marks(ax, [(c * x_cg, c * float(_axis(u, x_cg)), "cg"), (c * x_np, c * float(_axis(u, x_np)), "np")], 6)
    ax.set_xlim(-6, c * max(L, u.htail.x_le_root + u.htail.chord_root, v.x_le_root + v.chord_root) + 6)
    ax.set_ylim(c * min(-2.6 * w, -0.05 * L), c * max(v.semi_span, u.htail.z) + 4)
    ax.set_aspect("equal")
    ax.axis("off")


def front_view(ax, u, motor):
    from matplotlib.patches import Circle, Ellipse, Polygon
    c, b, w = 100.0, u.span / 2, u.fus_width
    zf = float(_axis(u, 0.3 * u.fus_len))
    band = lambda t, z, name, th: [ax.add_patch(Polygon(c * np.array([(0, z + th * t.chord_root * 0.6), (s * t.semi_span, z + th * t.chord_tip * 0.6), (s * t.semi_span, z - th * t.chord_tip * 0.4),
                                                               (0, z - th * t.chord_root * 0.4)]), closed=True, fc=_light(COLOURS[name], 0.12), ec=INK, lw=0.7, zorder=3)) for s in (1, -1)]
    v = u.vtail
    ax.add_patch(Polygon(c * np.array([(-0.05 * v.chord_root, 0), (-0.05 * v.chord_tip, v.semi_span), (0.05 * v.chord_tip, v.semi_span), (0.05 * v.chord_root, 0)]), closed=True, fc=_light(COLOURS["vtail"], 0.12), ec=INK, lw=0.7, zorder=1))
    band(u.htail, u.htail.z, "htail", 0.10)
    ax.add_patch(Ellipse((0, c * zf), c * w, 1.12 * c * w, fc="#e9ebee", ec=INK, lw=0.8, zorder=2))
    band(u.wing, 0.0, "wing", 0.12)
    low = -0.11 * u.span
    if motor:
        r = 0.5 * float(np.clip(0.17 * u.span, 0.20, 0.40))
        low = min(low, float(_axis(u, 0.0)) - r - 0.01 * u.span)
        ax.add_patch(Circle((0, c * float(_axis(u, 0.0))), c * r, fc="none", ec=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=5))
    ax.set_xlim(-c * b * 1.04, c * b * 1.04)
    ax.set_ylim(c * min(-1.4 * w, low), c * max(v.semi_span, u.htail.z) + 4)
    ax.set_aspect("equal")
    ax.axis("off")


def sheet(d: dict, path: Path, dpi: int = 150) -> Path:
    """d: uav, request (text), places {part: (kg, m)}, struct {part: kg}, x_cg, x_np, margin (physics, share), read_margin (share or None),
    cg_range (m, m), notes [str], assumed [part names that the request does not give], before (a corrected aircraft: uav, comps and margin as they were), tail_known (False: nobody said how high the tail sits), title."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    u, c = d["uav"], 100.0
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(14, 9.1), dpi=dpi, facecolor="white")
    said, size = textwrap.wrap(" ".join(d["request"].split()), 122), 10.5
    if len(said) > 2:                                                            # a long parts list: smaller letters, three lines at most
        said, size = textwrap.wrap(" ".join(d["request"].split()), 150), 8.8
        said = said[:3] if len(said) < 4 else said[:2] + [said[2][:140] + " ..."]
    old = d.get("before")
    fig.text(0.03, 0.972, d.get("title") or ("Your aircraft, corrected" if old else "Drawn from the request"), fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.935, "\u201c" + "\n".join(said) + "\u201d", fontsize=size, color=MUTED, va="top", linespacing=1.4, style="italic")
    ax = fig.add_axes([0.015, 0.385, 0.665, 0.49])
    ax.imshow(picture(u, d["places"], size=(1360, 652), ss=2))
    ax.axis("off")
    # the numbers
    x0, y = 0.705, 0.862
    fig.add_artist(FancyBboxPatch((x0 - 0.012, 0.735), 0.292, 0.142, boxstyle="round,pad=0,rounding_size=0.008", fc="#f3f6fa", ec="none", transform=fig.transFigure))
    fig.text(x0, y, "Static margin", fontsize=10, color=MUTED, va="top")
    fig.text(x0, y - 0.022, f"{c * d['margin']:.1f} %", fontsize=27, fontweight="bold", color=INK, va="top")
    said = f"before: {c * old['margin']:.0f} %" if old else f"read back by the model: {c * d['read_margin']:.1f} %" if d.get("read_margin") is not None else ""
    fig.text(x0 + 0.118, y - 0.030, "physics on the drawn aircraft\n" + said, fontsize=9, color=INK, va="top", linespacing=1.6)
    lo, hi = d["cg_range"]
    fig.text(x0, 0.758, f"Centre of gravity {c * d['x_cg']:.0f} cm from the nose; {c * lo:.0f}-{c * hi:.0f} cm is safe", fontsize=8.8, color=INK, va="center")
    total = sum(d["struct"].values()) + sum(m for m, _ in d["places"].values())
    S = u.wing.area()
    rows = [("Wingspan", f"{c * u.span:.0f} cm"), ("Length", f"{c * u.fus_len:.0f} cm"), ("Wing area", f"{100 * S:.0f} dm\u00b2"), ("Aspect ratio", f"{u.span ** 2 / S:.1f}"),
            ("Mean chord", f"{c * u.wing.mac():.0f} cm"), ("Mass", f"{1000 * total:.0f} g"), ("Wing loading", f"{10 * total / S:.0f} g/dm\u00b2"), ("Tail", ("T-tail" if u.family == "t_tail" else "low tail") if d.get("tail_known", True) else "low, assumed")]
    for k, (a, b) in enumerate(rows):
        xx, yy = x0 + (k % 2) * 0.146, 0.706 - (k // 2) * 0.0335
        fig.text(xx, yy, a, fontsize=9.2, color=MUTED, va="center")
        fig.text(xx + 0.128, yy, b, fontsize=9.8, color=INK, va="center", ha="right", fontweight="bold")
    fig.add_artist(plt.Line2D([x0, x0 + 0.274], [0.578, 0.578], color=FAINT, lw=0.8))
    parts = [(k, m, None) for k, m in d["struct"].items()] + [(k, m, x) for k, (m, x) in d["places"].items()]
    step = min(0.0245, 0.185 / max(len(parts), 1))
    for k, (n, m, x) in enumerate(parts):
        yy = 0.560 - k * step
        fig.text(x0, yy, "\u25a0", fontsize=9, color=_colour(n) if n != "fuselage" else "#b9bec6", va="center")
        fig.text(x0 + 0.014, yy, NICE.get(n, n) + (" (assumed)" if n in d.get("assumed", ()) else ""), fontsize=9.2, color=MUTED if n in d.get("assumed", ()) else INK, va="center")
        fig.text(x0 + 0.160, yy, f"{1000 * m:.0f} g", fontsize=9.2, color=INK, va="center", ha="right")
        if x is not None:
            fig.text(x0 + 0.274, yy, f"{c * x:.0f} cm from the nose", fontsize=9.2, color=INK if n == "battery" else MUTED, va="center", ha="right")
    # three views
    top_view(fig.add_axes([0.015, 0.045, 0.40, 0.335]), u, d["places"], d["x_cg"], d["x_np"], before=old)
    side_view(fig.add_axes([0.43, 0.215, 0.255, 0.155]), u, d["places"], d["x_cg"], d["x_np"])
    front_view(fig.add_axes([0.43, 0.065, 0.255, 0.115]), u, "motor" in d["places"])
    fig.text(0.557, 0.196, "side", fontsize=8.5, color=MUTED, ha="center")
    fig.text(0.557, 0.052, "front", fontsize=8.5, color=MUTED, ha="center")
    fig.text(x0, 0.318, "\u25cb centre of gravity     \u25b2 neutral point", fontsize=9, color=INK, va="center")
    fig.text(x0 + 0.178, 0.318, "\u25ac", fontsize=11, color="#2e9e5b", va="center")
    fig.text(x0 + 0.194, 0.318, "safe range", fontsize=9, color=INK, va="center")
    ruler(fig.add_axes([x0, 0.222, 0.274, 0.085]), lo, hi, d["x_cg"], d["x_np"])
    y = 0.208
    for t in d.get("notes", []):
        lines = textwrap.wrap(t, 62)
        fig.text(x0, y, "\n".join(lines), fontsize=8.4, color=MUTED, va="top", linespacing=1.45)
        y -= 0.0195 * len(lines) + 0.008
    fig.text(0.03, 0.016, "First-order design aid for longitudinal static stability. Not a clearance to fly. The outline from above, the sizes and the places are the model's; airfoils and heights are for the eye.", fontsize=8, color=MUTED)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
