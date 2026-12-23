"""A phone's photo of a drawing on paper, made into a drawing the model knows.

The model was trained on clean and hand-drawn sheets, not on photographs: the light that changes over the sheet, shadows, the table around it and a slanted
view make it refuse nearly every photo. None of that says anything about the aircraft, so ordinary image processing takes it away before the model looks;
nothing is trained here. The sheet's edges are found and it is laid flat (the proportions of A4 are known), everything but thin dark lines is dropped
(so shadows, the table and the pale squares of squared paper go), and the drawing is turned until its two halves mirror each other.

A picture with one even background, as every drawing from a computer or a scanner has, is not touched (is_photo). Measured in iha.eval_photo.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as nd

LONG = 900                                               # the work is done on a picture of this length
A4 = 297 / 210


def grey(im: Image.Image | str, long: int = LONG) -> np.ndarray:
    im = im if isinstance(im, Image.Image) else Image.open(im)
    im = ImageOps.exif_transpose(im).convert("RGB")
    k = long / max(im.size)
    if k < 1:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BOX)
    return np.asarray(im).astype(np.float32).mean(2)


def without_ink(g: np.ndarray, size: int) -> np.ndarray:
    """The sheet as it would look without the lines: thin dark things are closed, then smoothed."""
    k = max(3, size | 1)
    return nd.gaussian_filter(nd.minimum_filter(nd.maximum_filter(g, k), k), k / 3)


def even(im) -> float:
    """The share of the picture that has the one brightness of its background, give or take 1.5 %."""
    g = nd.gaussian_filter(grey(im, 256), 2.0)
    n = np.bincount(g.astype(int).ravel(), minlength=264).astype(float)
    return float(np.convolve(n, np.ones(9), "same").max() / g.size)


def is_photo(im) -> bool:
    """A drawing from a computer or a scanner has one background; in a photograph the light changes over the sheet."""
    return even(im) < 0.45


def _lines(mask: np.ndarray) -> np.ndarray | None:
    """The four corners of a sheet of paper from its mask: a straight line fitted to each side (None when they do not make a quadrilateral)."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) < 0.15 * H * W:
        return None
    left, right = np.full(H, -1), np.full(H, -1)
    any_row = mask.any(1)
    left[any_row], right[any_row] = mask.argmax(1)[any_row], W - 1 - mask[:, ::-1].argmax(1)[any_row]
    top, bottom = np.full(W, -1), np.full(W, -1)
    any_col = mask.any(0)
    top[any_col], bottom[any_col] = mask.argmax(0)[any_col], H - 1 - mask[::-1].argmax(0)[any_col]

    def fit(at: np.ndarray, val: np.ndarray, limit: int):
        ok = (val >= 0)
        n = np.flatnonzero(ok)
        n = n[(n > n[0] + 0.15 * (n[-1] - n[0])) & (n < n[-1] - 0.15 * (n[-1] - n[0]))]          # the middle of the side: not the corners
        p = np.polyfit(at[n], val[n], 1)
        for _ in range(6):
            r = np.abs(np.polyval(p, at[n]) - val[n])
            good = r <= max(1.5, 2.0 * np.median(r))
            p = np.polyfit(at[n][good], val[n][good], 1)
        return p, bool(np.median(val[n]) <= 2 or np.median(val[n]) >= limit - 3)
    (l, le), (r, re) = fit(np.arange(H), left, W), fit(np.arange(H), right, W)                   # x = p0 * y + p1
    (t, te), (b, be) = fit(np.arange(W), top, H), fit(np.arange(W), bottom, H)                   # y = p0 * x + p1
    if sum((le, re, te, be)) >= 2:                       # the sheet leaves the frame: no corners to go by
        return None

    def meet(v, h):
        y = (h[0] * v[1] + h[1]) / (1 - h[0] * v[0])
        return v[0] * y + v[1], y
    return np.array([meet(l, t), meet(r, t), meet(r, b), meet(l, b)])


def homography(src, dst) -> np.ndarray:
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.append(np.linalg.solve(np.array(A, float), np.array(b, float)), 1).reshape(3, 3)


def sheet_of(g: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """The region of the paper around the middle of the photo, and its corners when all of it is in the picture."""
    b = without_ink(g, round(0.03 * max(g.shape)))
    edge = np.hypot(nd.sobel(b, 0), nd.sobel(b, 1)) / 8 / np.maximum(b, 20)                      # relative change per pixel
    calm = edge < 0.012
    lab, n = nd.label(calm)
    H, W = g.shape
    mid = lab[int(0.3 * H):int(0.7 * H), int(0.3 * W):int(0.7 * W)]
    best = np.bincount(mid[mid > 0]).argmax() if (mid > 0).any() else 0
    region = nd.binary_fill_holes(lab == best) if best else np.ones_like(calm)
    region = nd.binary_dilation(nd.binary_opening(region, iterations=4), iterations=round(0.012 * max(g.shape)))
    return region, _lines(region)


def ink_of(g: np.ndarray) -> np.ndarray:
    """0 paper ... 1 the pen, whatever the light. A closing fills thin dark lines and leaves the edge of a shadow or of the sheet as it is, so what
    it changes is ink. The pen's own darkness sets the scale: the pale lines of squared paper stay near 0."""
    f = nd.gaussian_filter(g, 0.8)
    k = max(9, round(0.017 * max(g.shape)) | 1)
    b = nd.minimum_filter(nd.maximum_filter(f, k), k)
    r = f / np.maximum(b, 1)
    r = np.clip(r / np.median(r), 0, 1)
    pen = float(np.sort(r.ravel())[:max(20, r.size // 250)].mean())                               # the darkest 0.4 %
    return np.clip((1 - r) / max(1 - pen, 0.06), 0, 1)


def drawing_of(ink: np.ndarray, table: np.ndarray | None = None) -> np.ndarray:
    """Only the lines of the drawing: clear lines, with the paler pieces that touch them, near the heaviest group of lines."""
    strong = ink > 0.5
    if table is not None:
        strong &= ~table
        ink = ink * ~table
    far = ~nd.maximum_filter(strong, round(0.02 * max(ink.shape)) | 1)                            # the paper away from the lines: noise, squares
    weak = ink > np.clip(1.3 * np.percentile(ink[far], 99) if far.any() else 0.2, 0.13, 0.30)
    lab, n = nd.label(weak, np.ones((3, 3)))
    if not n:
        return np.zeros_like(ink)
    size, core = np.bincount(lab.ravel(), minlength=n + 1), np.bincount(lab[strong], minlength=n + 1)
    rim = np.ones(ink.shape, bool)
    e = round(0.04 * max(ink.shape))
    rim[e:-e, e:-e] = False
    if table is not None:
        rim |= nd.maximum_filter(table, e | 1)
    along = np.bincount(lab[rim], minlength=n + 1)                                                # what runs along the edge of the sheet or of the picture
    good = (core >= 3) & (size >= 0.012 * max(ink.shape)) & (along <= 0.6 * size)
    good[0] = False
    lines = good[lab]
    d = round(0.022 * max(ink.shape))                                                            # gaps of a hand-drawn line are bridged
    group, m = nd.label(nd.maximum_filter(lines, 2 * d + 1))
    if not m:
        return np.zeros_like(ink)
    weight = nd.sum(ink * lines, group, np.arange(1, m + 1))
    main = int(np.argmax(weight)) + 1
    lines &= group == main
    top = nd.maximum_filter(ink * lines, round(0.02 * max(ink.shape)) | 1)                        # the pen pressed harder here than there: evened out
    return np.where(lines, np.clip(ink / np.maximum(nd.uniform_filter(top, 9), 0.13), 0, 1), 0)


def upright(ink: np.ndarray, n: int = 96) -> np.ndarray:
    """The turn and the slant that make the two halves of the aircraft mirror each other, taken out: a slanted photo of a symmetric aircraft is
    not symmetric. Returns the 2x2 matrix that leads from the straightened picture back to the photo (x, y)."""
    k = n / max(ink.shape)
    a = np.asarray(Image.fromarray((255 * ink).astype(np.uint8)).resize((max(1, round(ink.shape[1] * k)), max(1, round(ink.shape[0] * k))), Image.BOX)).astype(np.float32) / 255
    m = 2 * n
    big = np.zeros((m, m), np.float32)
    y0, x0 = (m - a.shape[0]) // 2, (m - a.shape[1]) // 2
    big[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
    big = nd.gaussian_filter(big, 1.2)
    c = np.array([m / 2 - 0.5] * 2)

    def matrix(turn: float, slant: float) -> np.ndarray:
        t = np.radians(turn)
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.array([[1, 0], [slant, 1]])

    def score(turn: float, slant: float) -> float:
        M = matrix(turn, slant)[::-1, ::-1]                                                       # scipy counts (y, x)
        q = nd.affine_transform(big, M, c - M @ c, order=1)
        f = np.fft.rfft(q, 2 * m, axis=1)
        return float(np.fft.irfft((f * f).sum(0), 2 * m).max() / max((q * q).sum(), 1e-9))        # best mirror line: the peak of the picture with its mirror image
    best = max(((score(t, s), t, s) for t in range(-14, 15, 2) for s in (-0.12, -0.06, 0.0, 0.06, 0.12)))
    for step_t, step_s in ((1.0, 0.03), (0.5, 0.015), (0.25, 0.0075)):
        _, t, s = best
        best = max([best] + [(score(t + i * step_t, s + j * step_s), t + i * step_t, s + j * step_s) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])
    return matrix(best[1], best[2])


def from_photo(im, size: int = 256) -> Image.Image:
    """im: a picture or its path. The drawing on it as dark lines on a square sheet of the size the model reads; the picture itself when there are no lines."""
    im = im if isinstance(im, Image.Image) else Image.open(im)
    g = grey(im)
    region, corners = sheet_of(g)
    H, W = g.shape
    if corners is not None:
        side = lambda i, j: float(np.hypot(*(corners[i] - corners[j])))
        w, h = (side(0, 1) + side(3, 2)) / 2, (side(0, 3) + side(1, 2)) / 2
        ratio = h / w
        for known in (A4, 1 / A4):                       # a sheet of the usual format: its true proportions are known
            if abs(np.log(ratio / known)) < 0.12:
                ratio = known
        w2 = int(round(w)); h2 = int(round(w * ratio))
        M = homography([(0, 0), (w2, 0), (w2, h2), (0, h2)], corners)
        src = Image.fromarray(g)
        flat = np.asarray(src.transform((w2, h2), Image.PERSPECTIVE, (M / M[2, 2]).flatten()[:8], Image.BICUBIC))
        cut = max(4, round(0.018 * max(w2, h2)))         # the sheet's own edge is not drawn
        g, region = flat[cut:-cut, cut:-cut], None
    ink = drawing_of(ink_of(g), None if region is None else ~nd.binary_erosion(region, iterations=round(0.022 * max(g.shape)), border_value=1))
    ys, xs = np.nonzero(ink > 0.3)
    if not len(ys):
        return ImageOps.exif_transpose(im).convert("RGB")
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    M = upright(ink)
    pad = round(0.35 * max(ink.shape))
    ink = np.pad(ink, pad)
    c = np.array(ink.shape[::-1]) / 2 - 0.5
    q = M @ -c + c
    ink = np.asarray(Image.fromarray((255 * ink).astype(np.uint8)).transform(ink.shape[::-1], Image.AFFINE, (M[0, 0], M[0, 1], q[0], M[1, 0], M[1, 1], q[1]), Image.BICUBIC)).astype(np.float32) / 255
    ys, xs = np.nonzero(ink > 0.3)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    # onto a square sheet of the size the model reads, lines as wide as a pen's there
    k = 0.88 * size / max(ink.shape)
    small = Image.fromarray((255 * ink).astype(np.uint8)).resize((max(1, round(ink.shape[1] * k)), max(1, round(ink.shape[0] * k))), Image.BOX)
    a = np.asarray(small).astype(np.float32) / 255
    top = np.percentile(a[a > 0.15], 80) if (a > 0.15).any() else 1.0
    a = np.clip(a / max(top, 0.2), 0, 1)
    out = np.full((size, size), 246.0)
    y0, x0 = (size - a.shape[0]) // 2, (size - a.shape[1]) // 2
    out[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = 246 - (246 - 65) * a
    return Image.fromarray(np.repeat(out[..., None], 3, 2).astype(np.uint8))
