"""Sub-pixel, differentiable measurement of the planform from class probabilities (decision 58).

iha.segment.geometry_from_classes takes the most likely class of every pixel, turns the map upright and fits
straight edges to the first and last pixel of each column. That loses everything below one pixel, and on a thin wing
one pixel is 5-6 % of the mean chord. Here nothing is rounded:

  frame     the wing's own axes: its centroid and principal direction, corrected by the left-right difference of the
            mid-chord line (no rotation of the image)
  surfaces  wing and horizontal tail: at every spanwise station the chord is the SUM of the class probabilities along
            the chord and the mid-chord is their mean position; straight lines through the stations outside the
            fuselage give root and tip values (the parts are straight-tapered)
  tips      the last station is found from the area beyond a reference station divided by the fitted chord
  nose, end the edge of the body on the centre line, from the probabilities in a window around it

The result is the 11 numbers of iha.clip_hybrid.to_vector (lengths divided by the wingspan) and the wingspan in
pixels. Gradients flow into the probabilities, so an error in the static margin can train the reader; the frame, the
windows and the station choice are held fixed during back-propagation.

Check without any network (exact masks of the synthetic test and out-of-distribution drawings, 4 times oversampled):
  python -m iha.soft_measure --data data/iha_v1 --out results/multimodal_v1/measurement_check.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

BG, FUS, WING, HTAIL, FIN = range(5)
HALF = 150                       # bins on each side of the centre [px]
NOSE_TIP = 1.0                   # px; median over exact masks of training drawings: 0.97 (sd 0.19)
FIN_ENDS = 1.2                   # px lost at the two ends of the fin's profile, from the same masks
FIELDS_11 = ("fus_len", "wing.x_le_root", "wing.chord_root", "wing.x_le_tip", "wing.chord_tip", "wing.semi_span",
             "htail.x_le_root", "htail.chord_root", "htail.x_le_tip", "htail.chord_tip", "htail.semi_span")


def _sharpen(p: torch.Tensor, eps: float = 0.03) -> torch.Tensor:
    """Remove the small leakage far from an edge (0.01 instead of 0, 0.99 instead of 1), keep the edge itself."""
    return ((p - eps) / (1 - 2 * eps)).clamp(0.0, 1.0)


def _splat(weight: torch.Tensor, coord: torch.Tensor) -> torch.Tensor:
    """Sum the weights (B, N) into unit bins -HALF..HALF at real-valued coordinates (B, N), shared linearly."""
    n = 2 * HALF + 1
    x = (coord + HALF).clamp(0, n - 1.001)
    i = x.floor().long()
    f = (x - i).to(weight.dtype)
    out = weight.new_zeros(weight.shape[0], n)
    return out.scatter_add(1, i, weight * (1 - f)).scatter_add(1, i + 1, weight * f)


def _wls(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Weighted least squares per item: X (B, N, K), y (B, N), w (B, N) -> (B, K). Runs in double precision."""
    X, y, w = X.double(), y.double(), w.double()
    A = torch.einsum("bnk,bn,bnl->bkl", X, w, X)
    b = torch.einsum("bnk,bn,bn->bk", X, w, y)
    eye = torch.eye(X.shape[-1], dtype=A.dtype, device=A.device)
    return torch.linalg.solve(A + 1e-6 * eye, b.unsqueeze(-1)).squeeze(-1)


def _surface(p: torch.Tensor, eta: torch.Tensor, xi: torch.Tensor, inner: torch.Tensor, centre: torch.Tensor,
             semi: torch.Tensor):
    """Chord and mid-chord lines of one symmetric surface. p, eta, xi: (B, N); inner (B): where the fuselage ends;
    centre, semi (B): current estimate of the centre line and half span in eta. Returns the fitted line parameters
    (chord c0 + c1 |e|, mid-chord m0 + m1 |e| + t e with e = eta - centre), the refined centre and half span, and a
    flag that enough stations were found."""
    e = eta - centre[:, None]
    chord = _splat(p, e)                                                    # px (probability mass per unit of span)
    mid = _splat(p * xi, e) / chord.clamp_min(1e-3)
    bins = torch.arange(-HALF, HALF + 1, device=p.device, dtype=p.dtype)[None].expand_as(chord)
    a = bins.abs()
    with torch.no_grad():
        use = (a > inner[:, None]) & (a < 0.92 * semi[:, None] - 1) & (chord > 1.0)
        w = use.to(p.dtype)
        ok = (w * (bins > 0)).sum(1).ge(4) & (w * (bins < 0)).sum(1).ge(4)
        w = torch.where(ok[:, None], w, (a < 10).to(p.dtype))               # harmless placeholder rows when not ok
    one = torch.ones_like(a)
    # one robust pass: stations far from the line (a stray patch, a covered station) lose their weight
    c = _wls(torch.stack([one, a], -1), chord, w)
    with torch.no_grad():
        res = (chord.double() - (c[:, :1] + c[:, 1:] * a)).abs()
        scale = (res * w).sum(1, keepdim=True) / w.sum(1, keepdim=True) + 0.15
        w = w * (res < 4 * scale).to(p.dtype)
    c = _wls(torch.stack([one, a], -1), chord, w)
    m = _wls(torch.stack([one, a, bins], -1), mid, w)
    fit = (c[:, :1] + c[:, 1:] * a).clamp_min(1.0)
    ratio = chord.double() / fit
    ref = (0.6 * semi).round()[:, None]
    far = (a > ref) & (a < 1.25 * semi[:, None] + 4)
    right = ref[:, 0] + 0.5 + (ratio * (far & (bins > 0))).sum(1)
    left = ref[:, 0] + 0.5 + (ratio * (far & (bins < 0))).sum(1)
    return c, m, centre + 0.5 * (right - left), 0.5 * (right + left), ok


def _edge(profile: torch.Tensor, first: bool, win: int = 5) -> torch.Tensor:
    """Sub-pixel position of the first (or last) edge of a 0..1 profile over the unit bins, counted from the centre."""
    n = profile.shape[1]
    q = profile if first else profile.flip(1)
    with torch.no_grad():
        inside = q > 0.5
        # the edge that bounds the piece of the body containing the centre bin
        mid = n // 2
        gaps = (~inside[:, :mid + 1]).to(torch.int64) * torch.arange(1, mid + 2, device=q.device)
        e = gaps.max(1).values.clamp(win, mid)                              # index of the first inside bin
        idx = e[:, None] + torch.arange(-win, win, device=q.device)[None]
    s = q.gather(1, idx.clamp(0, n - 1)).sum(1)
    pos = (e + win).to(profile.dtype) - 0.5 - s - (n // 2)                  # bin centres are integers
    return pos if first else -pos


def measure(prob: torch.Tensor, iters: int = 3, with_fin: bool = False):
    """prob (B, 5, H, W), nose up -> (vector (B, 11), wingspan in pixels (B,), valid (B,) bool). with_fin adds the
    length of the fin seen from above, in wingspans (B,): the fin is a line one or two pixels wide on the fuselage, so
    its length is the area of its profile along the centre line divided by the profile's height."""
    b, _, h, w = prob.shape
    prob = _sharpen(prob)
    v, u = torch.meshgrid(torch.arange(h, dtype=prob.dtype, device=prob.device),
                          torch.arange(w, dtype=prob.dtype, device=prob.device), indexing="ij")
    u, v = u.reshape(1, -1), v.reshape(1, -1)
    P = prob.flatten(2)
    pw, ph, pf = P[:, WING], P[:, HTAIL], P[:, FUS]
    body = (1 - P[:, BG]).clamp(0, 1)
    with torch.no_grad():
        def moments(q):
            s = q.sum(1).clamp_min(1e-3)
            uc, vc = (q * u).sum(1) / s, (q * v).sum(1) / s
            du, dv = u - uc[:, None], v - vc[:, None]
            return uc, vc, (q * du * du).sum(1) / s, (q * dv * dv).sum(1) / s, (q * du * dv).sum(1) / s
        uc, vc, suu, svv, suv = moments(pw)
        theta = 0.5 * torch.atan2(2 * suv, suu - svv)
        semi_w = 1.7 * suu.clamp_min(1.0).sqrt()                            # half span of a uniform wing = sqrt(3) sd
        uh, vh, huu, _, _ = moments(ph)
        semi_h = 1.7 * huu.clamp_min(1.0).sqrt()
        cw = torch.zeros(b, dtype=prob.dtype, device=prob.device)
        ch = None
        for _ in range(iters):
            cos, sin = theta.cos()[:, None], theta.sin()[:, None]
            eta = (u - uc[:, None]) * cos + (v - vc[:, None]) * sin
            xi = -(u - uc[:, None]) * sin + (v - vc[:, None]) * cos
            near = (xi.abs() < 6).to(prob.dtype)                            # fuselage half width at the wing
            half_f = 0.5 * (pf * near).sum(1) / 11.0
            _, m, cw2, semi_w, ok_w = _surface(pw, eta, xi, half_f + 2.5, cw, semi_w)
            theta = theta + torch.where(ok_w, m[:, 2].atan().to(theta.dtype), torch.zeros_like(theta)).clamp(-0.1, 0.1)
            cw, semi_w = cw2.to(prob.dtype), semi_w.to(prob.dtype).clamp(5, HALF - 5)
            if ch is None:
                ch = (uh - uc) * cos[:, 0] + (vh - vc) * sin[:, 0]
            _, _, ch2, semi_h, _ = _surface(ph, eta, xi, 0 * half_f + 4.0, ch, semi_h)
            ch, semi_h = ch2.to(prob.dtype), semi_h.to(prob.dtype).clamp(3, HALF - 5)
        cos, sin = theta.cos()[:, None], theta.sin()[:, None]
        eta = (u - uc[:, None]) * cos + (v - vc[:, None]) * sin
        xi = -(u - uc[:, None]) * sin + (v - vc[:, None]) * cos
        near = (xi.abs() < 6).to(prob.dtype)
        half_f = 0.5 * (pf * near).sum(1) / 11.0
    c, m, cw2, sw, ok_w = _surface(pw, eta, xi, half_f + 2.5, cw, semi_w)
    ct, mt, _, sh, ok_h = _surface(ph, eta, xi, 0 * half_f + 4.0, ch, semi_h)
    # nose: the edge of the body on the centre line, from the mean probability within 1.5 px of it. The nose is
    # pointed, so this mean reaches one half one pixel behind the tip (NOSE_TIP). End: the horizontal tail may reach
    # past the fuselage, so only the fuselage and the fin on top of it count, within 0.75 px (the tail end is thin),
    # relative to the level just before the edge.
    off = (eta - cw2[:, None].detach().to(eta.dtype)).abs()
    band = (off <= 1.5).to(prob.dtype)
    prof = _splat(body * band, xi) / _splat(band, xi).clamp_min(1e-3)
    nose = _edge(prof, True).double() - NOSE_TIP
    slim = (1.25 - off).clamp(0.0, 1.0)
    rear = _splat((1 - P[:, BG] - ph).clamp(0, 1) * slim, xi) / _splat(slim, xi).clamp_min(1e-3)
    with torch.no_grad():
        bins = torch.arange(-HALF, HALF + 1, device=prob.device, dtype=prob.dtype)[None]
        last = torch.where(rear > 0.35, bins, torch.full_like(bins, -HALF)).max(1).values[:, None]
        near = ((bins <= last - 3) & (bins >= last - 12)).to(prob.dtype)
        level = ((rear * near).sum(1, keepdim=True) / near.sum(1, keepdim=True).clamp_min(1)).clamp(0.35, 1.0)
    end = _edge((rear / level).clamp(max=1.0), False).double()
    span = 2 * sw

    def part(cc, mm, semi):
        chord_root, chord_tip = cc[:, 0], cc[:, 0] + cc[:, 1] * semi
        mid_root, mid_tip = mm[:, 0], mm[:, 0] + mm[:, 1] * semi
        return [mid_root - 0.5 * chord_root - nose, chord_root, mid_tip - 0.5 * chord_tip - nose, chord_tip, semi]

    vec = torch.stack([end - nose, *part(c, m, sw), *part(ct, mt, sh)], 1) / span[:, None].clamp_min(1.0)
    valid = ok_w & ok_h & (span > 20) & torch.isfinite(vec).all(1) & (c[:, 0] > 1) & (ct[:, 0] > 1)
    if with_fin:
        fin = _splat(P[:, FIN] * band, xi) / _splat(band, xi).clamp_min(1e-3)
        top = fin.detach().max(1, keepdim=True).values.clamp_min(0.1)
        return vec, span, valid, ((fin / top).clamp(max=1.0).sum(1).double() + FIN_ENDS) / span.clamp_min(1.0)
    return vec, span, valid


def check(data: Path, splits=("test", "ood")) -> dict:
    """What the measurement alone loses: the 11 numbers from exact masks against the true aircraft, in pixels, and the
    static-margin error this causes (classical formula on both sides), beside the earlier measurement on the
    dataset's own masks (iha.segment.geometry_from_classes)."""
    import numpy as np
    from PIL import Image

    from iha.baselines import load
    from iha.clip_hybrid import to_vector
    from iha.geometry import UAV
    from iha.multimodal import drawing_seed, exact_vector, formula_margin, soft_mask
    from iha.segment import geometry_from_classes
    from iha.text import parse
    ds_seed = json.loads((data / "summary.json").read_text())["seed"]
    res = {"what": check.__doc__.split("\n\n")[0].replace("\n    ", " ")}
    for split in splits:
        first = {}
        for r in load(data, split):
            first.setdefault(r["geometry_id"], []).append(r)
        E, new, old = [], [], []
        for gid, recs in first.items():
            r = recs[0]
            m = soft_mask(UAV.from_dict(r["geometry"]), drawing_seed(gid, ds_seed), "sketch", lambda x, y: (x, y))
            v, px, ok = measure(torch.from_numpy(m)[None].float() / 255)
            t = exact_vector(r)
            v = v[0].numpy()
            E.append((v - t) * float(px[0]) if bool(ok[0]) else np.full(11, np.nan))
            g = geometry_from_classes(np.array(Image.open(data / r["masks"]["sketch"])))
            for q in recs:
                p = {**parse(q["text"]), "cg_x": None}
                want = formula_margin(t, p)
                new.append(abs(formula_margin(v, p) - want) if bool(ok[0]) else 1e6)
                old.append(abs(formula_margin(to_vector(g), p) - want) if g is not None else 1e6)
        E = np.array(E)
        res[split] = {"drawings": len(E), "unreadable": int(np.isnan(E).any(1).sum()),
                      "median_px": dict(zip(FIELDS_11, np.nanmedian(E, 0).round(3).tolist())),
                      "sd_px": dict(zip(FIELDS_11, np.nanstd(E, 0).round(3).tolist())),
                      "largest_median_px": float(np.abs(np.nanmedian(E, 0)).max()), "largest_sd_px": float(np.nanstd(E, 0).max()),
                      "margin_error_median_pct_mac": float(np.median(new)), "earlier_measurement_margin_error_median_pct_mac": float(np.median(old))}
    return res


def main():
    ap = argparse.ArgumentParser(description="Check the sub-pixel measurement on exact masks (no network).")
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--out", type=Path, default=Path("results/multimodal_v1/measurement_check.json"))
    a = ap.parse_args()
    r = check(a.data)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: {q: v for q, v in d.items() if not isinstance(v, dict)} for k, d in r.items() if k != "what"}, indent=1))


if __name__ == "__main__":
    main()
