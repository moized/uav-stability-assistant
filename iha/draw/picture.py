"""A shaded three-dimensional picture of a UAV from its geometry alone: numpy only, no graphics card, no new dependency.

Every surface (wing, tail, fin: airfoil sections; fuselage: elliptic sections) is sampled more finely than the pixels, lit, and written
into a depth buffer; the fuselage is see-through, so the battery and the other parts inside it are visible. A soft shadow falls on the
ground. The outline from above is exactly iha.geometry.planform; heights, airfoils and the propeller are for the eye.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

COLOURS = {"wing": (0.16, 0.50, 0.88), "htail": (0.96, 0.46, 0.20), "vtail": (0.96, 0.46, 0.20), "fuselage": (0.80, 0.82, 0.85),
           "battery": (0.00, 0.70, 0.56), "motor": (0.28, 0.30, 0.34), "avionics": (0.42, 0.30, 0.86), "camera": (0.93, 0.70, 0.12),
           "other": (0.55, 0.57, 0.60), "propeller": (0.16, 0.17, 0.19)}


def _naca(t: float, m: float, p: float, n: int):
    """Upper and lower surface of a NACA four-digit section: x and y as shares of the chord, from the trailing edge around the nose."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    y = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    c = np.where(x < p, m / p ** 2 * (2 * p * x - x * x), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x * x)) if m else 0 * x
    return np.concatenate([x[::-1], x[1:]]), np.concatenate([(c + y)[::-1], (c - y)[1:]])


def _panel(root, tip, side, section, nu, nv, z0=0.0, rise=0.0):
    """A straight-tapered surface as a grid of points; root and tip: (x of the leading edge, chord, distance along the span)."""
    cx, cy = section
    k = np.linspace(0, len(cx) - 1, nv)
    cx, cy = np.interp(k, np.arange(len(cx)), cx), np.interp(k, np.arange(len(cy)), cy)
    s = np.linspace(0, 1, nu)[:, None]
    x0, c, y = root[0] + s * (tip[0] - root[0]), root[1] + s * (tip[1] - root[1]), root[2] + s * (tip[2] - root[2])
    thin = np.sqrt(np.clip((1 - s) / 0.018, 0, 1))                      # the tip closes in a round edge
    P = np.stack([x0 + c * cx, side * y + 0 * cx, z0 + rise * y + c * cy * (0.15 + 0.85 * thin)], -1)
    return P, np.broadcast_to(cx, P.shape[:2]), np.broadcast_to(s, P.shape[:2])


def _body(u, nu, nv):
    L, w = u.fus_len, u.fus_width / 2
    r = PchipInterpolator(np.array([0, 0.018, 0.042, 0.12, 0.34, 0.55, 0.78, 1.0]) * L, np.array([0, 0.48, 0.75, 1.0, 1.0, 1.0, 0.63, 0.25]) * w)
    x = L * np.linspace(0, 1, nu) ** 1.25
    a = np.linspace(0, 2 * np.pi, nv)
    ca, sa = np.cos(a), np.sin(a)
    q = 1 / (np.abs(ca) ** 2.6 + np.abs(sa) ** 2.6) ** (1 / 2.6)              # a slightly squared ellipse
    zc = _axis(u, x)
    return np.stack([np.broadcast_to(x[:, None], (nu, nv)), r(x)[:, None] * q * ca, zc[:, None] + 1.12 * r(x)[:, None] * q * sa], -1)


def _axis(u, x):
    """Height of the fuselage's centre line: it hangs under the wing, its back level with the wing, and rises to the tail."""
    w = u.fus_width / 2
    end = (u.wing.x_le_root + u.wing.chord_root) / u.fus_len
    return -1.04 * w * (1 - np.clip((np.asarray(x) / u.fus_len - end) / (1 - end), 0, 1) ** 1.2) + 0.03 * w


def _box(x, z, lx, ly, lz, n=60):
    out, t = [], np.linspace(-0.5, 0.5, n)
    A, B = np.meshgrid(t, t, indexing="ij")
    for ax, sg in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
        c = [None, None, None]
        c[ax] = np.full_like(A, 0.5 * sg)
        c[(ax + 1) % 3], c[(ax + 2) % 3] = (A, B) if sg > 0 else (B, A)
        out.append(np.stack([x + lx * c[0], ly * c[1], z + lz * c[2]], -1))
    return out


class _Scene:
    def __init__(self, size, ss, target, dist, azimuth, elevation, fov):
        self.w, self.h = size[0] * ss, size[1] * ss
        a, e = np.radians(azimuth), np.radians(elevation)
        d = np.array([-np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])   # from the target to the eye: ahead of the nose, to the right, above
        self.eye, f = np.asarray(target) + dist * d, -d
        r = np.cross(f, [0, 0, 1.0])
        r /= np.linalg.norm(r)
        self.R, self.k = np.stack([r, np.cross(r, f), f]), 0.5 * self.w / np.tan(np.radians(fov) / 2)
        self.light = np.array([-0.35, 0.45, 0.82]) / np.linalg.norm([-0.35, 0.45, 0.82])
        self.shift = np.zeros(2)

    def project(self, P):
        q = (P - self.eye) @ self.R.T
        return self.w / 2 + self.k * q[..., 0] / q[..., 2] + self.shift[0], self.h / 2 - self.k * q[..., 1] / q[..., 2] + self.shift[1], q[..., 2]

    def layer(self):
        return np.full(self.w * self.h, np.inf, np.float32), np.zeros((self.w * self.h, 3), np.float32)

    def put(self, buf, P, colour, tone=None, gloss=0.35, two_sided=True):
        """Splats one grid of points; colour: (3,) or (nu, nv, 3); tone multiplies the colour (lines, hinge gaps)."""
        P = P.astype(np.float32)
        N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
        N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
        V = self.eye - P
        V /= np.linalg.norm(V, axis=-1, keepdims=True)
        if two_sided:
            N = np.where((N * V).sum(-1, keepdims=True) < 0, -N, N)
        H = V + self.light
        H /= np.linalg.norm(H, axis=-1, keepdims=True)
        lit = np.clip(N @ self.light, 0, 1)
        sky = 0.5 + 0.5 * N[..., 2]
        c = np.asarray(colour, np.float32) * (0.42 + 0.18 * sky + 0.52 * lit)[..., None]
        if tone is not None:
            c = c * tone[..., None]
        c = c + gloss * np.clip((N * H).sum(-1), 0, 1)[..., None] ** 42
        u, v, z = self.project(P)
        i, j = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        ok = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
        idx, z, c = (j * self.w + i)[ok], z[ok].astype(np.float32), c[ok]
        zb, cb = buf
        np.minimum.at(zb, idx, z)
        best = z <= zb[idx] + 1e-6
        cb[idx[best]] = c[best]

    def shadow(self, mask, P, ground):
        t = (P[..., 2] - ground) / self.light[2]
        G = P - t[..., None] * self.light
        u, v, _ = self.project(G)
        i, j = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        ok = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
        mask[(j * self.w + i)[ok]] = 1


def surfaces(u, n: float):
    """(name, points, tone) of the lifting surfaces; n: samples per metre."""
    out = []
    grid = lambda span, chord: (max(int(span * n), 60), max(int(2.3 * chord * n), 60))
    for name, t, sec, hinge, move in (("wing", u.wing, _naca(0.12, 0.02, 0.4, 90), 0.76, (0.55, 0.96)), ("htail", u.htail, _naca(0.10, 0, 0.4, 90), 0.62, (0.10, 0.97))):
        for side in (1, -1):
            P, cx, s = _panel((t.x_le_root, t.chord_root, 0.0), (t.x_le_tip, t.chord_tip, t.semi_span), side, sec, *grid(t.semi_span, t.chord_root), z0=t.z)
            wide = 0.0035 / max(t.chord_root, 0.05)
            tone = 1 - 0.45 * ((np.abs(cx - hinge) < wide) & (s > move[0]) & (s < move[1])) \
                - 0.45 * (((np.abs(s - move[0]) < 0.0025 / t.semi_span) | (np.abs(s - move[1]) < 0.0025 / t.semi_span)) & (cx > hinge))
            out.append((name, P, tone))
    v = u.vtail
    P, cx, s = _panel((v.x_le_root, v.chord_root, 0.0), (v.x_le_tip, v.chord_tip, v.semi_span), 1, _naca(0.10, 0, 0.4, 90), *grid(v.semi_span, v.chord_root))
    P = np.stack([P[..., 0], P[..., 2], P[..., 1]], -1)
    out.append(("vtail", P, 1 - 0.45 * ((np.abs(cx - 0.62) < 0.0035 / max(v.chord_root, 0.05)) & (s < 0.93))))
    return out


def spin(u, places: dict | None, path, frames: int = 30, size=(640, 400), elevation: float = 24) -> None:
    """The aircraft turning once, as an animated GIF. The camera keeps its distance: the scale is the smallest of all views."""
    angles = [38 + 360 * k / frames for k in range(frames)]
    zoom = min(picture(u, places, size, 1, a, elevation, only_zoom=True) for a in angles[:: max(1, frames // 12)])
    shades = [tuple(np.clip(np.array(c) * k, 0, 1)) for c in dict.fromkeys(COLOURS.values()) for k in np.linspace(0.45, 1.25, 12)] \
        + [tuple(np.clip(0.48 * np.array(COLOURS[n]) * k + 0.52 * g, 0, 1)) for n in ("battery", "motor", "avionics", "camera", "other") for k in (0.8, 1.1) for g in (0.6, 0.75, 0.9)] \
        + [(g, g, g) for g in np.linspace(0.35, 1, 90)]                       # one palette for all frames, in which small parts keep their colours
    palette = Image.new("P", (1, 1))
    palette.putpalette([int(255 * x) for c in shades[:256] for x in c])
    ims = [picture(u, places, size, 2, a, elevation, zoom=zoom, fade=0.0).quantize(palette=palette, dither=Image.Dither.NONE) for a in angles]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(6000 / frames), loop=0, optimize=True)


def picture(u, places: dict | None = None, size=(1000, 620), ss: int = 2, azimuth: float = 38, elevation: float = 27, background=(1.0, 1.0, 1.0), zoom: float | None = None, only_zoom: bool = False,
            fade: float = 0.045) -> Image.Image:
    """u: iha.geometry.UAV; places: payload part -> (mass kg, x m), drawn inside the see-through fuselage. zoom: a fixed scale instead of
    the one that fills the frame."""
    L, b = u.fus_len, u.span
    big = max(b, 1.05 * L)
    sc = _Scene(size, ss, (0.47 * L, 0.0, -0.02 * b), 3.1 * big, azimuth, elevation, 24)
    surf = surfaces(u, 1.35 * sc.k / (2.6 * big))
    allp = np.concatenate([P[::7, ::7].reshape(-1, 3) for _, P, _ in surf] + [_body(u, 60, 24).reshape(-1, 3)])
    x, y, _ = sc.project(allp)                                                 # fill the frame, whatever the proportions
    fit = min(0.90 * sc.w / (x.max() - x.min()), 0.74 * sc.h / (y.max() - y.min()))
    if only_zoom:
        return fit
    fit = fit if zoom is None else zoom
    sc.k *= fit
    x, y, _ = sc.project(allp)
    sc.shift = np.array([sc.w / 2 - 0.5 * (x.max() + x.min()), 0.445 * sc.h - 0.5 * (y.max() + y.min())])
    n = 1.2 * sc.k / (3.1 * big - 0.5 * big)
    surf = surfaces(u, n)
    ground = -0.105 * b - 0.8 * u.fus_width
    dark = np.zeros(sc.w * sc.h, np.float32)
    solid, glass = sc.layer(), sc.layer()
    for name, P, tone in surf:
        sc.put(solid, P, COLOURS[name], tone)
        sc.shadow(dark, P[::2, ::2], ground)
    w = u.fus_width
    for name, (m, xp) in (places or {}).items():
        key = name.split(" ")[0]
        key = key if key in COLOURS else "other"
        if key == "motor":
            lx = min(0.05 * L, 0.05)
            a = np.linspace(0, 2 * np.pi, max(200, int(1.8 * n * w)))
            q, rr = np.meshgrid(np.linspace(0, 1, max(90, int(1.5 * n * lx))), a, indexing="ij")
            cyl = np.stack([max(xp, 0.03 * L) + lx * q, 0.26 * w * np.cos(rr), _axis(u, 0.05 * L) + 0.26 * w * np.sin(rr)], -1)
            sc.put(solid, cyl, COLOURS["motor"])
            cyl[..., 0] = max(xp, 0.03 * L)
            sc.put(solid, cyl[:1] + (cyl[-1:] * [1, 0, 0] + [0, 0, float(_axis(u, 0.05 * L))] - cyl[:1]) * q[..., None], COLOURS["motor"])     # its face
            continue
        vol = m / 1900.0                                                         # m3: the density of a LiPo pack, good enough for the eye
        side = min(0.62 * w, max(0.022, (vol / 3.2) ** (1 / 3)))
        lx = float(np.clip(vol / side ** 2, 1.1 * side, 0.17 * L))
        for f in _box(xp, float(_axis(u, xp)) - 0.05 * w, lx, side, 0.8 * side, max(60, int(n * max(lx, side)))):
            sc.put(solid, f, COLOURS[key], gloss=0.2)
    if places and "motor" in places:
        zc, d = float(_axis(u, 0.0)), 0.5 * float(np.clip(0.17 * b, 0.20, 0.40))
        r = np.linspace(0.06, 1, max(80, int(n * d)))[:, None]
        q = np.linspace(-0.5, 0.5, 40)[None]
        chord = 0.17 * d * np.sin(np.pi * np.clip(r * 0.93 + 0.1, 0, 1)) ** 0.7
        for sg in (1, -1):
            twist = 0.5 * (1 - 0.75 * r)
            ang = np.radians(62)
            along, across = sg * r * d, chord * q
            B = np.stack([-0.016 * L + across * np.sin(twist) * sg, along * np.cos(ang) - across * np.cos(twist) * np.sin(ang),
                          zc + along * np.sin(ang) + across * np.cos(twist) * np.cos(ang)], -1)
            sc.put(solid, B, COLOURS["propeller"], gloss=0.5)
        q, a = np.meshgrid(np.linspace(0, 1, 160), np.linspace(0, 2 * np.pi, 220), indexing="ij")          # the spinner
        rs = 0.115 * d * np.sqrt(np.clip(1 - (1 - q) ** 2, 0, 1))
        sc.put(solid, np.stack([-0.016 * L - 0.17 * d + (0.17 * d + 0.03 * L) * q, rs * np.cos(a), zc + rs * np.sin(a)], -1), COLOURS["motor"], gloss=0.7)
    body = _body(u, max(200, int(1.2 * n * L)), max(120, int(3.6 * n * w)))
    sc.put(glass, body, COLOURS["fuselage"], gloss=0.55)
    sc.shadow(dark, body[::2, ::2], ground)
    shape = (sc.h, sc.w)
    q = 4                                                                       # a soft shadow needs no fine grid
    small = np.pad(dark.reshape(shape), ((0, -sc.h % q), (0, -sc.w % q)), mode="edge").reshape(-(-sc.h // q), q, -(-sc.w // q), q).mean((1, 3))
    small = 0.55 * gaussian_filter(small, 0.006 * sc.w / q) + 0.45 * gaussian_filter(small, 0.02 * sc.w / q)
    dark = np.asarray(Image.fromarray(small.astype(np.float32)).resize((small.shape[1] * q, small.shape[0] * q), Image.BILINEAR))[:sc.h, :sc.w]
    yy = np.linspace(0, 1, sc.h)[:, None, None]
    im = np.asarray(background) * (1.0 - fade * yy) * (1 - 0.34 * np.clip(dark, 0, 1))[..., None]
    zs, cs, zg, cg = solid[0].reshape(shape), solid[1].reshape(*shape, 3), glass[0].reshape(shape), glass[1].reshape(*shape, 3)
    on = np.isfinite(zs)
    im = np.where(on[..., None], cs, im)
    front = np.isfinite(zg) & (zg < zs)                                         # the near side of the fuselage: a pane of milky glass
    im = np.where(front[..., None], 0.52 * cg + 0.48 * im, im)
    out = Image.fromarray((np.clip(im, 0, 1) ** (1 / 1.06) * 255).astype(np.uint8))
    return out.reduce(ss) if ss > 1 else out


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from iha.geometry import sample_uav
    for s, fam in ((3, "classic"), (4, "t_tail")):
        u = sample_uav(np.random.default_rng(s), fam)
        picture(u, {"battery": (0.5, 0.25 * u.fus_len), "motor": (0.15, 0.02 * u.fus_len), "avionics": (0.1, 0.42 * u.fus_len), "camera": (0.3, 0.33 * u.fus_len)}).save(f"{sys.argv[1]}/u{s}.png")
