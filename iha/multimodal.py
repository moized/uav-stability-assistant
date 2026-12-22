"""Two-tower CLIP for the stability assistant (decision 58): the drawing and the parts list go in together, both CLIP
towers are trained together, and the static margin comes out.

  see      the image tower's patch tokens (blocks 3, 6, 9, 12) are decoded into a mask of the parts, as in the dense
           reader of iha.clip_dense; a small branch on the drawing's own pixels sharpens the edges, because CLIP sees
           the drawing in 32-pixel patches and a thin wing's margin hangs on less than one pixel
  measure  the planform is measured below one pixel (iha.soft_measure)
  read     the text tower reads the whole parts list piece by piece (nothing is cut at 77 tokens) and gives every
           number an embedding; the digits themselves are copied from the text, never generated
  match    CLIP's own mechanism, similarity: each number is matched with the region of the drawing its part belongs to
           (wing, tail, fin, fuselage) or with a learned word embedding (battery, motor, ..., wingspan, irrelevant)
  check    the wingspan that the masses and the drawing's proportions imply together is compared with the one written:
           neither input can do this alone (the drawing has no scale, the list has no shape)
  compute  centre of gravity from the matched masses, neutral point from physics

Training: one loss for both towers. Masks and planform numbers teach the image side, number classes teach the text
side, and the error of the static margin, computed from both through a differentiable formula, reaches both.

Data (the student's rule): training aircraft only. New parts lists are written for the same training aircraft; no shape
like the unseen ones is added.

Run (one seed; the image tower starts from the dense reader trained on the same aircraft, 85 % of the training drawings are
made anew from the same aircraft):
  python -m iha.multimodal --data data/iha_v1 --seed 0 --part range --redraw 0.85 --tag _redraw    # trained up to aspect ratio 10, exam 10-12
  python -m iha.multimodal --data data/iha_v1 --seed 0 --part final --redraw 0.85                  # all training aircraft; test and OOD once
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from torch import nn

from iha.clip_dense import SIZE, TAPS, DenseCLIP, _conv, _image
from iha.eval_range_split import STYLE
from iha.partslist import CLASSES, STRUCT, assemble, find_numbers, group_items, sentences, write_list
from iha.soft_measure import measure

N_REGION = len(STRUCT)                                    # the first classes are regions of the drawing
WORDS = CLASSES[N_REGION:]
SPAN, CG, NONE = CLASSES.index("span"), CLASSES.index("cg"), CLASSES.index("none")
MASK_OF = {"fuselage": 1, "wing": 2, "htail": 3, "vtail": 4}
SEG_WEIGHTS = (0.2, 1.0, 1.0, 1.5, 2.0)                   # iha.clip_dense.segmentation_loss
WORD_PROMPTS = {"battery": "a battery pack", "motor": "an electric motor", "avionics": "a flight controller and receiver",
                "camera": "a camera", "other": "another part of the equipment", "span": "the wingspan",
                "cg": "the centre of gravity", "none": "a number that does not matter"}


def _has_bf16() -> bool:
    """Does this processor compute in 16-bit bfloat? There the towers run about three times faster; elsewhere PyTorch
    would only imitate it, slowly, so ordinary 32-bit numbers are used (answers differ by a few hundredths of a % MAC).
    IHA_NO_BF16=1 asks for 32-bit numbers everywhere: the demo's saved answers were made so, as on an ordinary computer."""
    if os.environ.get("IHA_NO_BF16"):
        return False
    try:
        return bool(torch.cpu._is_avx512_bf16_supported() or torch.cpu._is_amx_tile_supported())
    except Exception:                                      # another processor or another version of PyTorch
        return False


BF16 = _has_bf16()


def _two(cin: int, c: int) -> nn.Sequential:
    return nn.Sequential(_conv(cin, c), _conv(c, c))


class Detail(nn.Module):
    """Edges from the drawing's own pixels, guided by the decoder's features (17 channels at 112 x 112). Its field of
    view is local (about 40 pixels), so it cannot memorise whole shapes; its last layer starts at zero, so training
    starts from the dense reader exactly."""

    def __init__(self, c: int = 12, base: int = 17):
        super().__init__()
        self.e1, self.e2, self.e3 = _two(1, c), _two(c, 2 * c), _two(2 * c, 4 * c)
        self.f3, self.f2 = _two(4 * c + base, 4 * c), _two(6 * c + base, 2 * c)
        self.f1, self.out = _conv(3 * c, c + 4), nn.Conv2d(c + 4, 5, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, gray: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        def up(t, s):
            return F.interpolate(t, size=(s, s), mode="bilinear", align_corners=False)
        a = self.e1(gray)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        c = self.f3(torch.cat([c, up(feat, SIZE // 4)], 1))
        b = self.f2(torch.cat([b, up(c, SIZE // 2), up(feat, SIZE // 2)], 1))
        return self.out(self.f1(torch.cat([a, up(b, SIZE)], 1)))


class TwoTowerCLIP(nn.Module):
    def __init__(self, clip: nn.Module, dim: int = 256):
        super().__init__()
        self.image = DenseCLIP(clip.visual)
        self.detail = Detail()
        self.register_buffer("log_w", torch.log(torch.tensor(SEG_WEIGHTS))[None, :, None, None])
        # text tower
        self.token_embedding, self.transformer, self.ln_final = clip.token_embedding, clip.transformer, clip.ln_final
        self.positional_embedding = clip.positional_embedding
        width = clip.ln_final.normalized_shape[0]
        self.register_buffer("causal", torch.full((77, 77), float("-inf")).triu(1), persistent=False)
        self.context = nn.TransformerEncoderLayer(width, 8, 2 * width, dropout=0.0, activation="gelu", batch_first=True,
                                                  norm_first=True)
        self.number = nn.Linear(2 * width, dim)
        # matching
        self.region = nn.Linear(clip.visual.transformer.width, dim)
        nn.init.zeros_(self.region.weight)              # the joint stage starts from what the text stage learned
        nn.init.zeros_(self.region.bias)
        self.no_drawing = nn.Parameter(torch.randn(N_REGION, dim) * 0.02)
        self.words = nn.Parameter(torch.randn(len(WORDS), dim) * 0.02)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
        # check: how the scale estimates of the parts combine (log wingspan)
        self.scale = nn.Sequential(nn.Linear(9, 48), nn.GELU(), nn.Linear(48, 48), nn.GELU(), nn.Linear(48, 2))
        nn.init.zeros_(self.scale[-1].weight)
        nn.init.zeros_(self.scale[-1].bias)
        # what the top view hides: the tail's height above the wing, as a share of the tail arm (log)
        self.height = nn.Sequential(nn.Linear(9, 48), nn.GELU(), nn.Linear(48, 48), nn.GELU(), nn.Linear(48, 1))
        nn.init.zeros_(self.height[-1].weight)
        nn.init.zeros_(self.height[-1].bias)

    # ---- see -------------------------------------------------------------------------------------------------------
    def see(self, x: torch.Tensor, gray: torch.Tensor):
        """x: CLIP's preprocessed 224 px drawing; gray: the drawing at 256 px in [-1, 1]. Returns the mask logits at
        256 px, calibrated (the class weights of the dense reader's loss are taken out), and the last patch tokens."""
        im = self.image
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=BF16):
            tokens = im._tokens(x)
            maps = [p(t).transpose(1, 2).reshape(x.shape[0], -1, *im.grid) for p, t in zip(im.projections, tokens)]
            h = im.decoder[:-1](torch.cat(maps, 1))
            coarse = im.decoder[-1](h)
            fine = self.detail(gray, torch.cat([h, coarse], 1))
        logits = F.interpolate(coarse.float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False) - self.log_w
        return logits + fine.float(), tokens[-1].float()

    def regions(self, patch: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
        """One embedding per region of the drawing (B, 4, dim): the patch tokens averaged under the predicted mask."""
        cover = F.adaptive_avg_pool2d(prob.detach(), self.image.grid).flatten(2)          # (B, 5, 49)
        w = torch.stack([cover[:, MASK_OF[k]] for k in STRUCT], 1) + 1e-4
        pooled = torch.einsum("bkn,bnd->bkd", w / w.sum(-1, keepdim=True), patch)
        return self.region(pooled) + self.no_drawing

    # ---- read ------------------------------------------------------------------------------------------------------
    def read(self, tokens: torch.Tensor, at: torch.Tensor, piece: torch.Tensor) -> torch.Tensor:
        """tokens (P, L): the pieces of the lists; at, piece (N): the token index and the piece of every number.
        Returns one embedding per number (N, dim)."""
        length = tokens.argmax(1) + 1                                         # up to CLIP's end-of-text token
        order = length.argsort()
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order))
        out = [None] * len(at)
        for a in range(0, len(order), 32):                                    # pieces of similar length together
            idx = order[a:a + 32]
            n = int(length[idx].max())
            t = tokens[idx, :n]
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=BF16):
                h = self.token_embedding(t) + self.positional_embedding[:n]
                h = self.ln_final(self.transformer(h, attn_mask=self.causal[:n, :n]))
                h = self.context(h, src_key_padding_mask=t == 0)              # both directions: "470 g battery"
            here = ((rank[piece] >= a) & (rank[piece] < a + 32)).nonzero()[:, 0]
            if len(here):
                row = rank[piece[here]] - a
                q = self.number(torch.cat([h[row, at[here]].float(), h[row, length[piece[here]] - 1].float()], -1))
                for k, i in enumerate(here.tolist()):
                    out[i] = q[k]
        return torch.stack(out)

    # ---- match -----------------------------------------------------------------------------------------------------
    def match(self, numbers: torch.Tensor, regions: torch.Tensor | None, owner: torch.Tensor) -> torch.Tensor:
        """Similarity logits (N, 12) of every number with the 4 regions of its own drawing and the 8 words."""
        q = F.normalize(numbers, dim=-1)
        if regions is None:
            regions = self.no_drawing[None].expand(int(owner.max()) + 1, -1, -1)
        r = F.normalize(regions, dim=-1)[owner]
        w = F.normalize(self.words, dim=-1)
        sim = torch.cat([torch.einsum("nd,nkd->nk", q, r), q @ w.T], 1)
        return sim * self.logit_scale.exp().clamp(max=100)

    # ---- check -----------------------------------------------------------------------------------------------------
    def implied_span(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and log standard deviation of the log wingspan implied by the list's masses and positions together
        with the drawing's proportions (scale_features). Only differences of the parts' estimates enter the network,
        so doubling every size doubles the answer."""
        base = feats[:, 0]
        have = feats[:, 6:]
        diff = (feats[:, 1:6] - base[:, None]) * torch.cat([have, torch.ones_like(have[:, :2])], 1)[:, :5]
        out = self.scale(torch.cat([diff, have, base[:, None] * 0], 1))
        return base + out[:, 0], out[:, 1] - 1.5

    def tail_height(self, feats: torch.Tensor) -> torch.Tensor:
        """Tail height / tail arm (height_features), at the start the training median for every aircraft."""
        return HEIGHT_0 * self.height(feats)[:, 0].clamp(-3, 3).exp()


HEIGHT_0 = 0.157                                         # median tail height / tail arm of the training aircraft


def height_features(v: np.ndarray, fin: float, items: dict | None) -> list[float]:
    """What the drawing and the list say about the tail's height. The drawing: the fin's length seen from above, and
    whether the tail ends with the fuselage (a tail on the fuselage) or not (a tail on top of the fin). The list: the
    fin's mass, which with the fin's length gives its area and so its height; the last number says whether the list
    is used."""
    def quarter_chord(i):                                                # x of the quarter-chord point of the mean chord
        xr, cr, xt, ct = v[i:i + 4]
        lam = ct / max(cr, 1e-6)                                         # early in training a tail can measure zero
        return xr + (xt - xr) * (1 + 2 * lam) / (3 * (1 + lam)) + 0.25 * 2 / 3 * cr * (1 + lam + lam * lam) / (1 + lam)
    v = [float(x) for x in v]
    arm = max(quarter_chord(6) - quarter_chord(1), 0.05)
    s_w = (v[2] + v[4]) * v[5]
    fin = max(fin, 0.01)
    past = v[6] + v[7] - v[0]                                            # tail's trailing edge behind the fuselage's end
    lg = lambda x: float(np.log(max(x, 1e-9)))
    out = [lg(fin / arm) + 1.5, 10 * past, 60 * abs(past), lg(v[7] / fin), lg(s_w) + 2.2, lg(arm) + 0.9]
    st, b = (items or {}).get("struct", {}), (items or {}).get("span")
    if items is None or not b or "vtail" not in st or "htail" not in st:
        return out + [0.0, 0.0, 0.0]
    return out + [lg(st["vtail"] / (b * b * fin * arm)) + 2.0, lg(st["vtail"] / st["htail"]) + 0.8, 1.0]


def scale_features(v: np.ndarray, items: dict) -> list[float]:
    """What each part of the list says about the size, given the drawing's proportions v (lengths / wingspan):
    a surface's mass over its drawn area grows with the square of the span, a length with the span itself."""
    s_w, s_h, length = (v[2] + v[4]) * v[5], (v[7] + v[9]) * v[10], v[0]
    st, comps = items["struct"], items["comps"]
    lg = lambda x: float(np.log(max(x, 1e-6)))
    x = {k: p for k, (_, p) in comps.items()}
    far = max(x.values()) if x else None
    f_w = 0.5 * (lg(st["wing"]) - lg(s_w))
    f_h = 0.5 * (lg(st["htail"]) - lg(s_h)) if "htail" in st else f_w
    f_f = lg(st["fuselage"]) - lg(length) if "fuselage" in st else f_w
    f_far = lg(far) - lg(length) if far else f_w
    f_av = lg(x["avionics"]) - lg(length) if x.get("avionics", 0) > 0 else f_w
    f_cam = lg(x["camera"]) - lg(length) if x.get("camera", 0) > 0 else f_w
    return [f_w, f_h, f_f, f_far, f_av, f_cam, float("htail" in st), float("fuselage" in st), float("camera" in x)]


# ---- compute (differentiable, for training) -----------------------------------------------------------------------------

def surfaces(v: torch.Tensor) -> dict:
    """Mean chord, its leading edge, area and aspect ratio of the wing and the tail from the 11 numbers."""
    out = {}
    for name, i in (("wing", 1), ("htail", 6)):
        xr, cr, xt, ct, s = (v[:, i + k] for k in range(5))
        lam = ct / cr
        mac = 2 / 3 * cr * (1 + lam + lam * lam) / (1 + lam)
        x = xr + (xt - xr) * (1 + 2 * lam) / (3 * (1 + lam))
        area = (cr + ct) * s
        out[name] = (x, mac, area, (2 * s) ** 2 / area)
    return out


def struct_positions(v: torch.Tensor) -> torch.Tensor:
    """Centre of mass of the wing, tail, fin and fuselage in spans from the nose (B, 4), as in the labels."""
    g = surfaces(v)
    tail = g["htail"][0] + 0.42 * g["htail"][1]
    return torch.stack([g["wing"][0] + 0.42 * g["wing"][1], tail, tail, 0.45 * v[:, 0]], 1)


def neutral_point(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The classical wing-tail formula of iha.classical.analytic_neutral_point and the wing's mean chord, in spans."""
    g = surfaces(v)
    (xw, cw, sw, aw), (xt, ct, st, at) = g["wing"], g["htail"]
    lw, lt = 2 * np.pi * aw / (aw + 2), 2 * np.pi * at / (at + 2)
    k = lt * st / sw * (1 - 2 * lw / (np.pi * aw))
    return (lw * (xw + 0.25 * cw) + k * (xt + 0.25 * ct)) / (lw + k), cw


def huber(e: torch.Tensor, d: float) -> torch.Tensor:
    a = e.abs()
    return torch.where(a < d, 0.5 * a * a / d, a - 0.5 * d)


# ---- text to tensors ---------------------------------------------------------------------------------------------------

class Lists:
    """Cuts parts lists into pieces, tokenises them and finds every number's token."""

    def __init__(self):
        import open_clip
        self.tok = open_clip.get_tokenizer("ViT-B-32")

    def __call__(self, texts: list[str], numbers: list[list[dict]] | None = None) -> dict:
        numbers = numbers or [find_numbers(t) for t in texts]
        seqs, at, piece, owner, local = [], [], [], [], []
        for i, (t, nums) in enumerate(zip(texts, numbers)):
            for j, (a, b) in enumerate(sentences(t)):
                a0 = a
                ids = [self.tok.sot_token_id]
                inside = [n for n in nums if a <= n["start"] < b]
                for n in inside:                                   # encode up to the end of each number in turn
                    new = self.tok.encode(t[a0:n["end"]])
                    if len(ids) + len(new) > 74:                   # a very long sentence: go on in a new sequence
                        seqs.append(ids + [self.tok.eot_token_id])
                        ids = [self.tok.sot_token_id]
                        new = new[-70:]
                    ids += new
                    a0 = n["end"]
                    at.append(len(ids) - 1)
                    piece.append(len(seqs))
                    owner.append(i)
                    local.append(j)
                ids += self.tok.encode(t[a0:b])[:76 - len(ids)]
                seqs.append(ids + [self.tok.eot_token_id])
        n = max(len(s) for s in seqs)
        T = torch.zeros(len(seqs), n, dtype=torch.long)
        for k, s in enumerate(seqs):
            T[k, :len(s)] = torch.tensor(s)
        return {"tokens": T, "at": torch.tensor(at, dtype=torch.long), "piece": torch.tensor(piece, dtype=torch.long),
                "owner": torch.tensor(owner, dtype=torch.long), "local": local, "numbers": numbers}


# ---- training drawings -------------------------------------------------------------------------------------------------

def exact_vector(rec: dict) -> np.ndarray:
    from iha.clip_landmarks import physical_vector
    from iha.geometry import UAV
    return physical_vector(UAV.from_dict(rec["geometry"]))


def true_height(rec: dict) -> float:
    """Tail height above the wing / tail arm, of a training aircraft."""
    return rec["geometry"]["htail"]["z"] / rec["geometry"]["params"]["l_t"]


def drawing_seed(gid: str, ds_seed: int, style: str = STYLE) -> int:
    """The seed of a dataset drawing (iha.dataset.build)."""
    from iha.dataset import _seed
    return _seed(ds_seed, gid, style)


def drawing_transform(uav, seed: int, style: str):
    """Polygons of the parts and the map to pixels of the drawing that render(uav, style, rng=default_rng(seed)) makes:
    its first random draws (rotation, shift, scale) are replayed."""
    from iha.render import _transform
    r = np.random.default_rng(seed)
    if style == "sketch":
        rot, shift, sj = r.uniform(-6, 6), tuple(r.uniform(-8, 8, 2)), r.uniform(0.85, 1.0)
    elif style == "technical":
        rot, shift, sj = r.uniform(-2, 2), tuple(r.uniform(-6, 6, 2)), r.uniform(0.78, 0.95)
    else:
        rot, shift, sj = 0.0, (0.0, 0.0), 1.0
    polys, to_px, _ = _transform(uav, SIZE, 12, rot, shift, sj)
    return polys, to_px


def soft_mask(uav, seed: int, style: str, fwd, ss: int = 4) -> np.ndarray:
    """Share of every pixel covered by each class (5, 256, 256) uint8, drawn 4 times larger from the exact corners of
    the drawing's own transform after the augmentation `fwd` of the pixel coordinates."""
    from iha.render import CLASSES as MASK, DRAW_ORDER
    polys, to_px = drawing_transform(uav, seed, style)
    big = Image.new("L", (SIZE * ss, SIZE * ss), 0)
    d = ImageDraw.Draw(big)
    for part in DRAW_ORDER:
        for poly in polys[part]:
            q = [fwd(*to_px(x, y)) for x, y in poly]
            d.polygon([((x + 0.5) * ss - 0.5, (y + 0.5) * ss - 0.5) for x, y in q], fill=MASK[part])
    out = np.zeros((5, SIZE, SIZE), np.uint8)
    for c in range(1, 5):
        out[c] = np.asarray(big.point([255 if i == c else 0 for i in range(256)]).reduce(ss))
    out[0] = 255 - np.minimum(out[1:].astype(np.int32).sum(0), 255)
    return out


def augment(image: Image.Image, rng: np.random.Generator):
    """The dense reader's rotation, scale and shift (iha.clip_dense._paired_affine), then now and then what a scan or a
    small file does to a drawing: blur, noise, fewer pixels, JPEG. All milder than the corruption test
    (iha.eval_robustness: blur 2 px, noise 25-40, 96 px, JPEG 10, rotation 15 degrees, occlusion). Returns the image and
    the map of pixel coordinates. Proportions never change: no thinner wing is made."""
    import io
    angle = np.deg2rad(rng.uniform(-5, 5))
    scale = rng.uniform(0.9, 1.05)
    dx, dy = rng.uniform(-0.03, 0.03, 2) * SIZE
    a, b = np.cos(angle) / scale, np.sin(angle) / scale
    c = SIZE / 2
    m = (a, b, c - a * (c + dx) - b * (c + dy), -b, a, c + b * (c + dx) - a * (c + dy))
    im = image.transform(image.size, Image.AFFINE, m, Image.BILINEAR, fillcolor=(255, 255, 255))
    if rng.random() < 0.25:
        im = im.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 1.2))))
    if rng.random() < 0.15:
        n = int(rng.integers(128, 224))
        im = im.resize((n, n), Image.BILINEAR).resize((SIZE, SIZE), Image.BILINEAR)
    if rng.random() < 0.25:
        x = np.asarray(im, np.float32)
        im = Image.fromarray((x + rng.normal(0, rng.uniform(3, 20), x.shape)).clip(0, 255).astype(np.uint8))
    if rng.random() < 0.15:
        f = io.BytesIO()
        im.save(f, "JPEG", quality=int(rng.integers(25, 80)))
        im = Image.open(f).convert("RGB")
    inv = np.linalg.inv(np.array([[m[0], m[1]], [m[3], m[4]]]))
    t = np.array([m[2], m[5]])

    def fwd(x, y):
        o = inv @ (np.array([x + 0.5, y + 0.5]) - t) - 0.5
        return float(o[0]), float(o[1])
    return im, fwd


def gray_of(im: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(im.convert("L"), np.float32))[None] / 127.5 - 1


class Batches(torch.utils.data.IterableDataset):
    """Training batches: augmented drawings, exact masks and planforms, one freshly
    written parts list per drawing. redraw: the share of drawings made anew by the generator's hand (new wobble, pen,
    paper, small rotation) from the same training aircraft, in the styles of STYLES; the rest are the dataset's own.
    Only the hand changes, never the aircraft."""

    STYLES = (("sketch", 0.8), ("technical", 0.12), ("drawing", 0.08))

    def __init__(self, data: Path, draws: list, prep, lists: Lists, rng, batch: int, ds_seed: int, steps: int,
                 with_images: bool = True, redraw: float = 0.0, skip: int = 0):
        """skip: the first batches are not made, only their random numbers are drawn, so that a stopped run goes on with
        the batches it would have seen."""
        from iha.geometry import UAV
        self.data, self.draws, self.prep, self.lists, self.rng = data, draws, prep, lists, rng
        self.batch, self.ds_seed, self.steps, self.with_images = batch, ds_seed, steps, with_images
        self.redraw, self.skip = redraw, skip
        self.uav = [UAV.from_dict(r["geometry"]) for r in draws]
        self.vec = np.stack([exact_vector(r) for r in draws])
        self.cache = {}

    def _pass_over(self, idx) -> None:
        """Draw the random numbers of _make(idx) and nothing else."""
        from iha.physics import realistic_layout
        blank = Image.new("RGB", (SIZE, SIZE), "white")
        for i in idx:
            if self.with_images:
                if self.rng.random() < self.redraw:
                    self.rng.choice([k for k, _ in self.STYLES], p=[w for _, w in self.STYLES])
                    self.rng.integers(2 ** 31)
                augment(blank, self.rng)
            st, comps, _ = realistic_layout(self.uav[i], self.draws[i]["x_np"], self.rng)
            write_list(self.rng, self.uav[i].span, st, comps)

    def _make(self, idx) -> dict:
        from iha.physics import realistic_layout
        from iha.render import render
        x, gray, masks, texts, nums, classes, spans = [], [], [], [], [], [], []
        for i in idx:
            r, u = self.draws[i], self.uav[i]
            if self.with_images:
                if self.rng.random() < self.redraw:
                    style = str(self.rng.choice([k for k, _ in self.STYLES], p=[w for _, w in self.STYLES]))
                    seed = int(self.rng.integers(2 ** 31))
                    im = render(u, style, rng=np.random.default_rng(seed))[0]
                else:
                    style, seed, p = STYLE, drawing_seed(r["geometry_id"], self.ds_seed), r["images"][STYLE]
                    if p not in self.cache:
                        self.cache[p] = _image(self.data / p)
                    im = self.cache[p]
                im, fwd = augment(im, self.rng)
                x.append(self.prep(im))
                gray.append(gray_of(im))
                masks.append(soft_mask(u, seed, style, fwd))
            st, comps, _ = realistic_layout(u, r["x_np"], self.rng)
            w = write_list(self.rng, u.span, st, comps)
            texts.append(w["text"])
            nums.append(w["numbers"])
            classes += [CLASSES.index(c) for c in w["classes"]]
            spans.append(u.span)
        out = {**self.lists(texts, nums), "classes": torch.tensor(classes), "v": torch.from_numpy(self.vec[idx]),
               "height": [true_height(self.draws[i]) for i in idx],
               "fin": torch.tensor([u.vtail.chord_root / u.span for u in (self.uav[i] for i in idx)], dtype=torch.float64),
               "span": torch.tensor(spans, dtype=torch.float64), "texts": texts, "idx": torch.as_tensor(np.asarray(idx))}
        if self.with_images:
            out.update(x=torch.stack(x), gray=torch.stack(gray), y=torch.from_numpy(np.stack(masks)))
        return out

    def __iter__(self):
        order = np.array([], dtype=int)
        for k in range(self.steps):
            while len(order) < self.batch:
                order = np.concatenate([order, self.rng.permutation(len(self.draws))])
            idx, order = order[:self.batch], order[self.batch:]
            if k < self.skip:
                self._pass_over(idx)
            else:
                yield self._make(idx)


def in_worker(batches: Batches):
    """The same batches in the same order, made in one other process so that training does not wait for drawing."""
    return torch.utils.data.DataLoader(batches, batch_size=None, num_workers=1, prefetch_factor=3)


def soft_cg(batch: dict, logits: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Centre of gravity (in spans) of every list of the batch from the match probabilities and the planform: each
    mass sits at the drawn position of the region it matches, or at the position written next to it. Differentiable
    in both. Also returns a flag that the list has masses."""
    prob = logits.softmax(-1).double()
    b = len(batch["texts"])
    pos = struct_positions(v)                                                  # (B, 4)
    mass, where, owner = [], [], []
    k = 0
    for i, nums in enumerate(batch["numbers"]):
        names = [CLASSES[c] for c in batch["classes"][k:k + len(nums)].tolist()]
        for it in group_items(nums, names, batch["local"][k:k + len(nums)]):
            if "mass" not in it or it["cls"] in ("span", "cg"):
                continue
            p, g = prob[k + it["mass"]], nums[it["mass"]]["value"]
            keep = 1 - p[SPAN] - p[CG] - p[NONE]                                # counted at all?
            if "x" in it:
                x = keep * (nums[it["x"]]["value"] / batch["span"][i])
            else:                                                              # placed by the drawing
                x = (p[:N_REGION] * pos[i]).sum() + (keep - p[:N_REGION].sum()) * pos[i, 3]
            mass.append(g * keep)
            where.append(g * x)
            owner.append(i)
        k += len(nums)
    owner = torch.tensor(owner)
    m = torch.zeros(b, dtype=torch.float64).index_add(0, owner, torch.stack(mass))
    mx = torch.zeros(b, dtype=torch.float64).index_add(0, owner, torch.stack(where))
    return mx / m.clamp_min(1e-6), m > 1e-6


# ---- the model as a reader (no training code below needs the labels) ----------------------------------------------------

def reading(model: TwoTowerCLIP, lists: Lists, texts: list[str], regions: torch.Tensor | None,
            batch: int = 24) -> list[dict]:
    """The parts lists as the model reads them: iha.text.parse's fields, the class of every number and the model's
    lowest certainty. regions: one row per text (from the text's own drawing) or None (text without a drawing)."""
    out = []
    for i in range(0, len(texts), batch):
        t = lists(texts[i:i + batch])
        if len(t["at"]) == 0:
            out += [{**assemble([], [], []), "classes": [], "certainty": 0.0, "numbers": []} for _ in texts[i:i + batch]]
            continue
        with torch.no_grad():
            q = model.read(t["tokens"], t["at"], t["piece"])
            pr = model.match(q, None if regions is None else regions[i:i + batch], t["owner"]).softmax(-1)
        top, cls = pr.max(-1)
        k = 0
        for nums in t["numbers"]:
            names = [CLASSES[c] for c in cls[k:k + len(nums)].tolist()]
            d = assemble(nums, names, t["local"][k:k + len(nums)])
            d.update(classes=names, certainty=float(top[k:k + len(nums)].min()) if nums else 0.0, numbers=nums)
            out.append(d)
            k += len(nums)
    return out


# The same drawing turned by up to 2 degrees and moved by less than a pixel: every time the pixels and CLIP's patches fall
# differently on its lines, so the averaged measurement depends less on where they happen to fall.
MOVES = (None, (1.5, 0.4, 0.3), (-2.0, -0.3, 0.6), (0.8, -0.6, -0.4))


def moved(im: Image.Image, move: tuple | None) -> Image.Image:
    """The drawing turned about its centre by move[0] degrees and shifted by (move[1], move[2]) pixels."""
    if move is None:
        return im
    a, dx, dy = np.deg2rad(move[0]), move[1], move[2]
    ca, sa, c = float(np.cos(a)), float(np.sin(a)), SIZE / 2
    return im.transform(im.size, Image.AFFINE, (ca, sa, c - ca * (c + dx) - sa * (c + dy), -sa, ca, c + sa * (c + dx) - ca * (c + dy)),
                        Image.BILINEAR, fillcolor=(255, 255, 255))


def look(model: TwoTowerCLIP, prep, images: list, batch: int = 16, looks: int = 1) -> dict:
    """What the image tower reads from drawings (paths or PIL images): v the 11 planform numbers (n, 11), span_px the
    wingspan in pixels, ok whether the parts were found, fin the fin's length in spans, regions the embeddings of the
    four parts, classes the class maps. looks: how many slightly moved copies of every drawing are measured (MOVES);
    v and fin are their means, the rest comes from the drawing itself."""
    keys = ("v", "span_px", "ok", "fin", "regions", "classes")
    out = {k: [] for k in keys}
    todo = [(im, m) for im in images for m in MOVES[:looks]]
    for i in range(0, len(todo), batch):
        ims = [moved(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR) if isinstance(im, Image.Image) else _image(im), m)
               for im, m in todo[i:i + batch]]
        with torch.no_grad():
            logits, patch = model.see(torch.stack([prep(im) for im in ims]), torch.stack([gray_of(im) for im in ims]))
            prob = logits.softmax(1)
            v, px, ok, fin = measure(prob, with_fin=True)
            for k, t in zip(keys, (v, px, ok, fin, model.regions(patch, prob), prob.argmax(1).to(torch.uint8))):
                out[k].append(t)
    res = {k: torch.cat(t).unflatten(0, (len(images), looks)) for k, t in out.items()}
    w = res["ok"].double()
    n = w.sum(1)
    for k in ("v", "fin"):
        q = torch.nan_to_num(res[k]) * (w if k == "fin" else w[:, :, None])
        mean = q.sum(1) / (n if k == "fin" else n[:, None]).clamp_min(1)
        res[k] = torch.where((n if k == "fin" else n[:, None]) > 0, mean, res[k][:, 0])
    res["ok"] = 2 * n > looks                                                # found in most of the looks
    for k in ("span_px", "regions", "classes"):
        res[k] = res[k][:, 0]
    return {k: (t if k == "regions" else t.numpy()) for k, t in res.items()}


def complete(items: dict) -> bool:
    """Everything the static margin needs from the text: the wingspan, the four structural masses and a payload."""
    return bool(items["span"]) and all(k in items["struct"] for k in STRUCT) and bool(items["comps"])


def formula_margin(v: np.ndarray, items: dict) -> float:
    """Static margin (% MAC) with the classical formula from a planform and a list as read."""
    t = torch.from_numpy(np.asarray(v, dtype=np.float64))[None]
    x_np, mac = neutral_point(t)
    return float(100 * (x_np[0] - centre_of_gravity(v, items)) / mac[0])


def centre_of_gravity(v: np.ndarray, items: dict) -> float:
    """x of the centre of gravity in spans from the nose."""
    pos = dict(zip(STRUCT, struct_positions(torch.from_numpy(np.asarray(v, dtype=np.float64))[None])[0].tolist()))
    b, st = items["span"], items["struct"]
    pos.update({k: x / b for k, x in items["struct_x"].items()})
    m = sum(st.values()) + sum(a for a, _ in items["comps"].values())
    return (sum(st[k] * pos[k] for k in st) + sum(a * x / b for a, x in items["comps"].values())) / m


def vlm_neutral_points(V: np.ndarray, heights: np.ndarray, workers: int = 4) -> np.ndarray:
    """Neutral point in spans from the nose of every planform and tail height (/ tail arm) with the vortex-lattice
    method, one process per core. Lengths scale out, so the span is set to 1 m."""
    import os
    from multiprocessing import get_context
    jobs = [(v, 1.0, float(h)) for v, h in zip(V, heights)]
    if workers <= 1 or len(jobs) < 8:
        return np.array([_vlm_job(j) for j in jobs])
    # one BLAS thread per process: the variables must be there before the new processes import numpy
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    before = {k: os.environ.get(k) for k in names}
    os.environ.update({k: "1" for k in names})
    try:
        with get_context("spawn").Pool(workers) as pool:
            return np.array(pool.map(_vlm_job, jobs, chunksize=8))
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.update({k: v})


def _vlm_job(job) -> float:
    from iha.baselines import uav_from_perceived
    from iha.clip_hybrid import from_vector
    from iha.classical import scale_geometry
    from iha.physics import neutral_point as vlm
    v, span, z = job
    if not np.isfinite(v).all():
        return float("nan")
    return vlm(uav_from_perceived(scale_geometry(from_vector(v), span), z)) / span


# ---- training -----------------------------------------------------------------------------------------------------------

DENSE = {"range": "weights/clip_dense_range_seed{seed}.pt", "final": "weights/clip_dense_blocks8_final_seed{seed}.pt"}
UNREADABLE = 1e6                                           # % MAC: an unanswered drawing counts as the largest error


def split_records(data: Path, part: str, seed: int) -> tuple[list, list, dict]:
    """Training drawings, held-out drawings (10 % of the training geometries, the same draw as the dense reader's, so
    the starting weights have not seen them) and the evaluation records. No geometry or drawing may appear twice."""
    from iha.baselines import load
    from iha.clip_hybrid import targets
    from iha.eval_range_split import _parts
    if part == "range":
        sp = json.loads(Path("results/range_split_v1/split.json").read_text(encoding="utf-8"))
        fit, outer = _parts(data, sp, None)
        evals = {"outer": outer}
    else:
        fit, evals = load(data, "train"), {s: load(data, s) for s in ("test", "ood")}
    for name, recs in evals.items():
        for key in (lambda r: r["geometry_id"], lambda r: r["images"][STYLE]):
            if {key(r) for r in fit} & {key(r) for r in recs}:
                raise ValueError(f"training and {name} overlap")
    first = {}
    for r in fit:
        first.setdefault(r["images"][STYLE], r)
    draws = list(first.values())
    ok = np.isfinite(targets(data, draws, STYLE)).all(axis=1)
    draws = [r for r, o in zip(draws, ok) if o]
    groups = np.array(sorted({r["geometry_id"] for r in draws}))
    hold = set(np.random.default_rng(seed).choice(groups, max(1, len(groups) // 10), replace=False).tolist())
    return [r for r in draws if r["geometry_id"] not in hold], [r for r in fit if r["geometry_id"] in hold], evals


def new_model(seed: int, dense: Path | None):
    from iha.end2end import clip_model
    torch.manual_seed(seed)
    clip, prep = clip_model()
    model = TwoTowerCLIP(clip).float()
    if dense is not None:
        model.image.load_state_dict(torch.load(dense, map_location="cpu"))
    return model, prep


def trainable(model: TwoTowerCLIP, text_blocks: int = 4, image_blocks: int = 8) -> dict:
    """Parameter groups. The last blocks of both towers train; the first blocks, the token embeddings and the parts of
    CLIP that are not used stay as OpenAI trained them."""
    from iha.clip_dense import configure_trainable
    for p in model.parameters():
        p.requires_grad_(False)
    image = configure_trainable(model.image, image_blocks) if image_blocks else []
    text = [p for b in list(model.transformer.resblocks)[-text_blocks:] for p in b.parameters()] + list(model.ln_final.parameters())
    groups = {"image_tower": image, "text_tower": text,
              "decoder": [*model.image.projections.parameters(), *model.image.decoder.parameters()],
              "detail": list(model.detail.parameters()),
              "match": [*model.context.parameters(), *model.number.parameters(), *model.region.parameters(), model.no_drawing,
                        model.words, model.logit_scale],
              "check": list(model.scale.parameters()), "height": list(model.height.parameters())}
    for ps in groups.values():
        for p in ps:
            p.requires_grad_(True)
    return groups


def _scale_loss(model: TwoTowerCLIP, batch: dict, v: np.ndarray) -> torch.Tensor:
    """Gaussian negative log-likelihood of the true log wingspan given the list (true classes) and the read planform."""
    F_, T, k = [], [], 0
    for i, nums in enumerate(batch["numbers"]):
        names = [CLASSES[c] for c in batch["classes"][k:k + len(nums)].tolist()]
        items = assemble(nums, names, batch["local"][k:k + len(nums)])
        k += len(nums)
        if "wing" in items["struct"] and np.isfinite(v[i]).all():
            F_.append(scale_features(v[i], items))
            T.append(float(torch.log(batch["span"][i])))
    if not F_:
        return torch.zeros(())
    mu, log_sd = model.implied_span(torch.tensor(F_, dtype=torch.float32))
    return (0.5 * ((torch.tensor(T, dtype=torch.float32) - mu) / log_sd.exp()) ** 2 + log_sd).mean()


def _height_loss(model: TwoTowerCLIP, batch: dict, v: np.ndarray, fin: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
    """Error of the log tail height; three lists in ten are withheld, so the head also works from the drawing alone."""
    F_, T, k = [], [], 0
    for i, nums in enumerate(batch["numbers"]):
        names = [CLASSES[c] for c in batch["classes"][k:k + len(nums)].tolist()]
        items = assemble(nums, names, batch["local"][k:k + len(nums)])
        k += len(nums)
        if np.isfinite(v[i]).all():
            F_.append(height_features(v[i], float(fin[i]), None if rng.random() < 0.3 else items))
            T.append(float(batch["height"][i]))
    if not F_:
        return torch.zeros(())
    return huber(model.tail_height(torch.tensor(F_, dtype=torch.float32)).log() - torch.tensor(T, dtype=torch.float32).log(), 0.3).mean()


def train_text(model: TwoTowerCLIP, data: Path, draws: list, lists: Lists, seed: int, steps: int, ds_seed: int,
               batch: int = 16) -> list:
    """Stage 1, text only: what does every number mean? Freshly written lists of the training aircraft."""
    g = trainable(model)
    opt = torch.optim.AdamW([{"params": g["text_tower"], "lr": 2e-5}, {"params": g["match"], "lr": 1e-3}], weight_decay=1e-4,
                            fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-5, 1e-3], total_steps=steps + 1, pct_start=0.1)
    log, t0, tot = [], time.perf_counter(), []
    model.train()
    for k, b in enumerate(in_worker(Batches(data, draws, None, lists, np.random.default_rng([seed, 1]), batch, ds_seed,
                                            steps, False))):
        z = model.match(model.read(b["tokens"], b["at"], b["piece"]), None, b["owner"])
        loss = F.cross_entropy(z, b["classes"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for q in opt.param_groups for p in q["params"]], 1.0)
        opt.step()
        sched.step()
        tot.append((loss.item(), float((z.argmax(1) == b["classes"]).float().mean())))
        if (k + 1) % 50 == 0 or k + 1 == steps:
            log.append({"step": k + 1, "loss": float(np.mean([t[0] for t in tot])), "number_accuracy": float(np.mean([t[1] for t in tot])),
                        "seconds": time.perf_counter() - t0})
            print("text", json.dumps(log[-1]), flush=True)
            tot = []
    return log


def margin_errors(b: dict, z: torch.Tensor, v: torch.Tensor, ok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-margin error (% MAC) that the match logits z and the planforms v cause, both sides with the classical formula, and
    the aircraft it holds for. A planform that could not be measured (not ok) is replaced by the true one before the
    physics: it does not count either way, but a chord of zero (a tail not seen at all) would divide by zero and turn every
    gradient of the step into NaN."""
    v = torch.where(ok[:, None], v, b["v"].to(v.dtype))
    x_np, mac = neutral_point(v)
    t_np, t_mac = neutral_point(b["v"])
    cg, has = soft_cg(b, z, v)
    with torch.no_grad():
        t_cg, _ = soft_cg(b, F.one_hot(b["classes"], len(CLASSES)).float() * 50, b["v"])
    return 100 * ((x_np - cg) / mac - (t_np - t_cg) / t_mac), ok & has


def train_joint(model: TwoTowerCLIP, prep, data: Path, draws: list, hold: list, lists: Lists, seed: int, ds_seed: int,
                epochs: int, batch: int = 8, margin_loss: bool = True, budget_minutes: float = 0,
                redraw: float = 0.0, checkpoint: Path | None = None) -> dict:
    """Stage 2: drawings and parts lists together, both towers. The averaged weights (EMA) of the epoch with the
    smallest static-margin error on the held-out training aircraft are kept. checkpoint: a file written after every
    epoch; if it exists, training goes on from there with the batches it would have seen."""
    import copy
    g = trainable(model)
    lr = {"image_tower": 5e-6, "text_tower": 5e-6, "decoder": 2e-4, "detail": 2e-3, "match": 3e-4, "check": 3e-3, "height": 3e-3}
    opt = torch.optim.AdamW([{"params": g[k], "lr": lr[k], "weight_decay": 0.05 if k.endswith("tower") else 1e-4} for k in lr],
                            fused=True)
    per_epoch = len(draws) // batch
    steps = epochs * per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr[k] for k in lr], total_steps=steps + 1, pct_start=0.1)
    ema = copy.deepcopy(model).eval()
    ema_params = [dict(ema.named_parameters())[n] for n, p in model.named_parameters() if p.requires_grad]
    live = [p for _, p in model.named_parameters() if p.requires_grad]
    log, best, state, t0, tot, norms, best_ep, skipped = [], None, None, time.perf_counter(), [], [], -1, []
    stop, height_rng, done, resumed = "epochs", np.random.default_rng([seed, 6]), 0, []
    names = [n for n, p in model.named_parameters() if p.requires_grad]                      # all that training changes

    def changed(full: dict) -> dict:
        return {n: full[n] for n in names}
    if checkpoint is not None and checkpoint.is_file():
        c = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"], strict=False)
        ema.load_state_dict(c["ema"], strict=False)
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        height_rng.bit_generator.state = c["height_rng"]
        log, best, best_ep, done, resumed = c["log"], c["best"], c["best_epoch"], c["steps"], [*c["resumed"], c["log"][-1]["epoch"]]
        skipped = c.get("skipped", [])
        state = {**{n: t.detach().clone() for n, t in ema.state_dict().items()}, **c["state"]}
        t0 -= c["log"][-1]["seconds"]
        del c                                                                              # 1.4 GB
        print("goes on after epoch", log[-1]["epoch"], flush=True)
    else:
        log.append({"epoch": -1, **holdout_score(ema, prep, data, hold, lists)})
        print(json.dumps(log[-1]), flush=True)
    model.train()
    batches = Batches(data, draws, prep, lists, np.random.default_rng([seed, 2]), batch, ds_seed, steps, redraw=redraw, skip=done)
    for k, b in enumerate(in_worker(batches) if done < steps else (), start=done):
        b["y"] = b["y"].float() / 255
        logits, patch = model.see(b["x"], b["gray"])
        lp = logits.log_softmax(1)
        prob = lp.exp()
        ce = -(b["y"] * lp).sum(1).mean()
        inter = (prob * b["y"])[:, 1:].sum((0, 2, 3))
        dice = 1 - ((2 * inter + 1) / (prob[:, 1:].sum((0, 2, 3)) + b["y"][:, 1:].sum((0, 2, 3)) + 1)).mean()
        z = model.match(model.read(b["tokens"], b["at"], b["piece"]), model.regions(patch, prob), b["owner"])
        words = F.cross_entropy(z, b["classes"])
        v, span_px, ok, fin = measure(prob, with_fin=True)
        geo = sm = torch.zeros(())
        if ok.any():
            geo = huber(((torch.cat([v, fin[:, None]], 1) - torch.cat([b["v"], b["fin"][:, None]], 1))
                         * span_px.detach()[:, None])[ok], 1.0).mean().float()
            if margin_loss:                       # what the reading errors of both towers do to the static margin
                e, keep = margin_errors(b, z, v, ok)
                if keep.any():
                    sm = (huber(e[keep], 3.0).mean() / 3).float()
        v_np = v.detach().numpy()
        check, height = _scale_loss(model, b, v_np), _height_loss(model, b, v_np, fin.detach().numpy(), height_rng)
        loss = 5 * ce + dice + 0.3 * geo + 0.3 * sm + 0.3 * words + 0.05 * check + 0.1 * height
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # each part on its own: one common limit let the towers' gradients starve the small heads
        norms.append([float(torch.nn.utils.clip_grad_norm_(g[k], 1.0)) for k in lr])
        if np.isfinite(norms[-1]).all():
            opt.step()
        else:                                                                             # one bad batch must not ruin the weights
            norms.pop()
            skipped.append(k)
            print("step", k, "skipped: a gradient is not finite", flush=True)
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, live, 0.05 if k < per_epoch else 0.01)
        tot.append([loss.item(), ce.item(), dice.item(), float(geo.detach()), float(sm.detach()), words.item(), float(check.detach()),
                    float(height.detach())])
        if (k + 1) % per_epoch == 0:
            ep = (k + 1) // per_epoch - 1
            h = holdout_score(ema, prep, data, hold, lists)
            log.append({"epoch": ep, "train": dict(zip(("loss", "ce", "dice", "planform", "margin", "words", "check", "height"),
                                                        np.mean(tot, 0).round(4).tolist())), **h,
                        "gradient_norms": dict(zip(lr, np.median(norms, 0).round(3).tolist())),
                        "seconds": time.perf_counter() - t0})
            print(json.dumps(log[-1]), flush=True)
            tot, norms = [], []
            key = (h["unreadable"], h["margin_error"])
            if best is None or key < best:
                best, best_ep = key, ep
                state = {n: t.detach().clone() for n, t in ema.state_dict().items()}
            model.train()
            if checkpoint is not None:
                tmp = checkpoint.with_suffix(".tmp")
                torch.save({"model": changed(model.state_dict()), "ema": changed(ema.state_dict()), "state": changed(state),
                            "opt": opt.state_dict(), "sched": sched.state_dict(), "height_rng": height_rng.bit_generator.state,
                            "log": log, "best": best, "best_epoch": best_ep, "steps": k + 1, "resumed": resumed,
                            "skipped": skipped}, tmp)
                tmp.replace(checkpoint)
            if budget_minutes and time.perf_counter() - t0 > 60 * budget_minutes:
                stop = "time_budget"
                break
    model.load_state_dict(state)
    model.eval()
    return {"log": log, "best_epoch": best_ep, "stop_reason": stop, "seconds": time.perf_counter() - t0,
            "n_drawings": len(draws), "epochs_max": epochs, "margin_loss": margin_loss, "redraw": redraw,
            "resumed_after_epochs": resumed, "skipped_steps": skipped}


def refit_heads(model: TwoTowerCLIP, prep, data: Path, draws: list, hold: list, lists: Lists, seed: int, ds_seed: int,
                redraw: float = 0.0, lists_per_drawing: int = 6, steps: int = 3000, batch: int = 64) -> dict:
    """Stage 3: the two small heads (tail height, wingspan check) once more, on what the finished towers read. During the
    joint stage the measurements they learn from are still changing: whether a tail ends with the fuselage, which tells
    a low tail from a T-tail, is a question of one pixel. The towers stay as they are; the training drawings are looked
    at once more, each with several new lists, and the step with the smallest loss on the held-out aircraft is kept."""
    import copy
    t0 = time.perf_counter()
    rng = np.random.default_rng([seed, 7])
    writer = Batches(data, draws, None, lists, np.random.default_rng([seed, 8]), 16, ds_seed, 0, with_images=False)
    S, H = ([], []), ([], [])                                        # features and targets of the two heads

    def collect(store_s, store_h, b, v, fin, ok, withhold):
        k = 0
        for i, nums in enumerate(b["numbers"]):
            names = [CLASSES[c] for c in b["classes"][k:k + len(nums)].tolist()]
            items = assemble(nums, names, b["local"][k:k + len(nums)])
            k += len(nums)
            if not ok[i]:
                continue
            if "wing" in items["struct"]:
                store_s[0].append(scale_features(v[i], items))
                store_s[1].append(float(torch.log(b["span"][i])))
            for it in ((items, None) if withhold is None else (None if rng.random() < withhold else items,)):
                store_h[0].append(height_features(v[i], float(fin[i]), it))
                store_h[1].append(float(np.log(b["height"][i])))
    model.eval()
    for b in in_worker(Batches(data, draws, prep, lists, np.random.default_rng([seed, 9]), 16, ds_seed, len(draws) // 16,
                               redraw=redraw)):
        with torch.no_grad():
            v, _, ok, fin = measure(model.see(b["x"], b["gray"])[0].softmax(1), with_fin=True)
        for _ in range(lists_per_drawing):
            collect(S, H, writer._make(b["idx"].numpy()), v.numpy(), fin.numpy(), ok.numpy(), 0.3)
    first = {}
    for r in hold:
        first.setdefault(r["geometry_id"], r)
    recs = list(first.values())
    seen, Sv, Hv = look(model, prep, [data / r["images"][STYLE] for r in recs]), ([], []), ([], [])
    judge = Batches(data, recs, None, lists, np.random.default_rng([seed, 10]), 16, ds_seed, 0, with_images=False)
    for _ in range(lists_per_drawing):
        collect(Sv, Hv, judge._make(np.arange(len(recs))), seen["v"], seen["fin"], seen["ok"], None)
    T = lambda a: torch.tensor(np.array(a), dtype=torch.float32)

    def scale_loss(f, y):
        mu, log_sd = model.implied_span(f)
        return (0.5 * ((y - mu) / log_sd.exp()) ** 2 + log_sd).mean()

    def height_loss(f, y):
        return huber(model.tail_height(f).log() - y, 0.3).mean()
    out, pick = {"drawings": len(draws) // 16 * 16, "lists_per_drawing": lists_per_drawing}, torch.Generator().manual_seed(seed)
    for name, net, loss_of, (F_, Y), (Fv, Yv) in (("check", model.scale, scale_loss, S, Sv), ("height", model.height, height_loss, H, Hv)):
        F_, Y, Fv, Yv = T(F_), T(Y), T(Fv), T(Yv)
        for q in net.parameters():
            q.requires_grad_(True)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        with torch.no_grad():
            before = float(loss_of(Fv, Yv))
        best, state, at = before, copy.deepcopy(net.state_dict()), 0
        for k in range(steps):
            i = torch.randint(0, len(F_), (batch,), generator=pick)
            loss = loss_of(F_[i], Y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if (k + 1) % 100 == 0:
                with torch.no_grad():
                    e = float(loss_of(Fv, Yv))
                if e < best:
                    best, state, at = e, copy.deepcopy(net.state_dict()), k + 1
        net.load_state_dict(state)
        out[name] = {"examples": len(F_), "holdout_loss_before": before, "holdout_loss_after": best, "step": at}
    out["seconds"] = time.perf_counter() - t0
    print("heads", json.dumps(out), flush=True)
    return out


def holdout_score(model: TwoTowerCLIP, prep, data: Path, recs: list, lists: Lists, looks: int = 1) -> dict:
    """Median static-margin error (% MAC) that reading the drawing and the raw list causes on held-out training
    aircraft: classical formula on what was read against the same formula on the true planform and list."""
    from iha.text import parse
    paths = sorted({r["images"][STYLE] for r in recs})
    seen = look(model, prep, [data / p for p in paths], looks=looks)
    V, ok = seen["v"], seen["ok"]
    at = {p: i for i, p in enumerate(paths)}
    ix = np.array([at[r["images"][STYLE]] for r in recs])
    read = reading(model, lists, [r["text"] for r in recs], seen["regions"][ix])
    e, good, h_err = [], 0, []
    for r, i, it in zip(recs, ix, read):
        p = parse(r["text"])
        good += same_list(it, p)
        if not (ok[i] and complete(it)):
            e.append(UNREADABLE)
            continue
        e.append(formula_margin(V[i], it) - formula_margin(exact_vector(r), p))
        h_err.append(abs(np.log(tail_height_of(model, V[i], seen["fin"][i], it) / true_height(r))))
    e = np.array(e)
    return {"margin_error": float(np.median(np.abs(e))), "margin_bias": float(np.median(e)),
            "margin_error_p90": float(np.percentile(np.abs(e), 90)), "unreadable": int((~ok).sum()),
            "lists_read_exactly": good / len(recs), "height_log_error": float(np.median(h_err)) if h_err else None}


def same_list(got: dict, want: dict) -> bool:
    """Every value of the list read right (iha.text.parse's fields), nothing missing and nothing added."""
    near = lambda a, b: a is not None and b is not None and abs(a - b) <= 1e-6 + 1e-3 * abs(b)
    return near(got["span"], want["span"]) and set(got["struct"]) == set(want["struct"]) \
        and all(near(got["struct"][k], want["struct"][k]) for k in want["struct"]) \
        and sorted((round(m, 5), round(x, 4)) for m, x in got["comps"].values()) \
        == sorted((round(m, 5), round(x, 4)) for m, x in want["comps"].values())


# ---- evaluation -----------------------------------------------------------------------------------------------------------

def tail_height_of(model: TwoTowerCLIP, v: np.ndarray, fin: float, items: dict | None) -> float:
    """Tail height / tail arm from the drawing and the list (items None: from the drawing alone)."""
    with torch.no_grad():
        return float(model.tail_height(torch.tensor([height_features(v, fin, items)], dtype=torch.float32))[0])


def implied_span(model: TwoTowerCLIP, v: np.ndarray, items: dict) -> tuple[float, float]:
    """The wingspan [m] that the list's masses and the drawing's proportions imply, and its log standard deviation.
    The written wingspan is not used."""
    with torch.no_grad():
        mu, log_sd = model.implied_span(torch.tensor([scale_features(v, items)], dtype=torch.float32))
    return float(mu.exp()[0]), float(log_sd.exp()[0])


def span_z(model: TwoTowerCLIP, v: np.ndarray, items: dict) -> float:
    b, sd = implied_span(model, v, items)
    return float((np.log(items["span"]) - np.log(b)) / sd)


def calibrate_check(model: TwoTowerCLIP, prep, data: Path, hold: list, seed: int, per_aircraft: int = 20,
                    false_alarms: float = 0.01, looks: int = 1) -> dict:
    """The check's threshold: |z| exceeded by 1 % of correct lists, newly written for the held-out training aircraft."""
    from iha.geometry import UAV
    from iha.physics import realistic_layout
    first = {}
    for r in hold:
        first.setdefault(r["geometry_id"], r)
    recs = list(first.values())
    seen = look(model, prep, [data / r["images"][STYLE] for r in recs], looks=looks)
    V, ok = seen["v"], seen["ok"]
    rng, z = np.random.default_rng([seed, 3]), []
    for r, v, o in zip(recs, V, ok):
        if not o:
            continue
        u = UAV.from_dict(r["geometry"])
        for _ in range(per_aircraft):
            st, comps, _ = realistic_layout(u, r["x_np"], rng)
            z.append(abs(span_z(model, v, {"span": u.span, "struct": st, "comps": comps})))
    return {"z_threshold": float(np.quantile(z, 1 - false_alarms)), "lists": len(z), "aircraft": len(recs),
            "false_alarms_target": false_alarms, "z_sd": float(np.std(z))}


def outside_parts(v: np.ndarray, items: dict) -> list:
    """Parts of the list that would sit outside the drawn fuselage (the rule of iha.eval_conflict)."""
    length = v[0] * items["span"]
    return [k for k, (_, x) in items["comps"].items() if x > 1.02 * length or x < -0.02 * length]


def typical(train: list) -> dict:
    """What a model without one of the inputs falls back on, from the training aircraft: the centre of gravity as a
    share of the fuselage length (no list), the median planform (no drawing), or the median static margin (%), the best
    constant answer."""
    return {"margin": 100 * float(np.median([r["static_margin"] for r in train])),
            "cg_share": float(np.median([r["x_cg"] / r["fus_len"] for r in train])),
            "planform": np.median(np.stack([exact_vector(r) for r in train]), 0)}


def evaluate(model: TwoTowerCLIP, prep, lists: Lists, data: Path, recs: list, conflicts: list, z_ratio: float,
             fallback: dict, z_threshold: float, looks: int = 1, ablations: bool = True) -> tuple[dict, list, list]:
    """One split, once: the static margin from the raw drawing and the raw list, the ablations, and the check.
    ablations=False leaves out the ones that need their own neutral points (for the corrupted copies of the split)."""
    from iha.stats import boot_ci_median
    from iha.text import parse
    t0 = time.perf_counter()
    paths = sorted({r["images"][STYLE] for r in [*recs, *conflicts]})
    seen = look(model, prep, [data / p for p in paths], looks=looks)
    V, S, ok, R, fin = (seen[k] for k in ("v", "span_px", "ok", "regions", "fin"))
    t_look = time.perf_counter() - t0
    at = {p: i for i, p in enumerate(paths)}
    ix = np.array([at[r["images"][STYLE]] for r in recs])
    read = reading(model, lists, [r["text"] for r in recs], R[ix])
    typ = fallback["planform"]
    mac = np.array([float(neutral_point(torch.from_numpy(v)[None])[1][0]) for v in V])
    mac_typical = float(neutral_point(torch.from_numpy(typ)[None])[1][0])
    # the tail height, which no top view shows: the answer takes the training median; inferred, it is an ablation
    h_list = np.array([tail_height_of(model, V[j], fin[j], it) if ok[j] else HEIGHT_0 for j, it in zip(ix, read)])
    h_draw = np.array([tail_height_of(model, v, f, None) if o else HEIGHT_0 for v, f, o in zip(V, fin, ok)])
    V_np = np.where(ok[:, None], V, np.nan)
    n_d = len(paths)
    V_more = V_np if ablations else np.full_like(V_np, np.nan)               # not a number: no solve, no answer
    x_all = vlm_neutral_points(np.vstack([V_np, V_more[ix], V_more, typ[None]]),
                               np.concatenate([np.full(n_d, z_ratio), h_list, h_draw, [z_ratio]]))
    x_np, x_np_list, x_np_draw, x_np_typical = np.split(x_all, [n_d, n_d + len(ix), 2 * n_d + len(ix)])
    x_np_typical = float(x_np_typical[0])
    y = 100 * np.array([r["static_margin"] for r in recs])
    groups = np.array([r["geometry_id"] for r in recs])
    n = len(recs)
    # another aircraft's list for every drawing: the records of the next aircraft (cyclic, a fixed order)
    order = {g: k for k, g in enumerate(sorted(set(groups)))}
    by = {}
    for i, g in enumerate(groups):
        by.setdefault(order[g], []).append(i)
    other = [by[(order[g] + 1) % len(by)][0] for g in groups]
    pred = {k: np.full(n, np.nan) for k in ("vlm", "formula", "no_text", "shuffled_text", "no_drawing", "no_span",
                                            "height_inferred", "height_from_drawing")}
    pred["median_margin"] = np.full(n, fallback["margin"])                   # no input at all
    z = np.full(n, np.nan)
    rows, exact, cg_err, flagged_clean, outside_clean = [], 0, [], [], []
    for i, (r, j, it) in enumerate(zip(recs, ix, read)):
        exact += same_list(it, parse(r["text"]))
        if not ok[j]:
            continue
        pred["no_text"][i] = 100 * (x_np[j] - fallback["cg_share"] * V[j][0]) / mac[j]
        if complete(it):
            cg = centre_of_gravity(V[j], it)
            pred["vlm"][i] = 100 * (x_np[j] - cg) / mac[j]
            pred["height_inferred"][i] = 100 * (x_np_list[i] - cg) / mac[j]
            pred["height_from_drawing"][i] = 100 * (x_np_draw[j] - cg) / mac[j]
            pred["formula"][i] = formula_margin(V[j], it)
            pred["no_drawing"][i] = 100 * (x_np_typical - centre_of_gravity(fallback["planform"], it)) / mac_typical
            z[i] = span_z(model, V[j], it)
            flagged_clean.append(abs(z[i]) > z_threshold)
            outside_clean.append(bool(outside_parts(V[j], it)))
            b, _ = implied_span(model, V[j], it)                            # the list without its wingspan
            pred["no_span"][i] = 100 * (x_np[j] - centre_of_gravity(V[j], {**it, "span": b})) / mac[j]
            cg_err.append(100 * (cg - r["x_cg"] / r["span"]) / (r["mac"] / r["span"]))
        if complete(read[other[i]]):
            pred["shuffled_text"][i] = 100 * (x_np[j] - centre_of_gravity(V[j], read[other[i]])) / mac[j]
    err = {k: np.where(np.isfinite(p), np.abs(p - y), UNREADABLE) for k, p in pred.items()}
    rng = np.random.default_rng(0)
    res = {"n": n, "n_unanswered": int((~np.isfinite(pred["vlm"])).sum()), "lists_read_exactly": exact / n,
           "errors": {k: {"median": float(np.median(e)), "ci95": boot_ci_median(e, np.random.default_rng(0), 2000, groups),
                          "mean_answered": float(e[e < UNREADABLE].mean()) if (e < UNREADABLE).any() else None,
                          "stable_acc": float(np.mean(((pred[k] > 0) == (y > 0))[np.isfinite(pred[k])]))}
                      for k, e in err.items()},
           "bias_median": float(np.nanmedian(pred["vlm"] - y))}
    x_np_true = np.array([r["x_np"] / r["span"] for r in recs])
    mac_true = np.array([r["mac"] / r["span"] for r in recs])
    good = ok[ix]
    T = {r["images"][STYLE]: exact_vector(r) for r in recs}
    D_px = np.stack([(V[j] - T[r["images"][STYLE]]) * S[j] for r, j in zip(recs, ix)])[good]
    from iha.soft_measure import FIELDS_11
    res["perception"] = {
        "mac_rel_error_median_pct": float(np.median(np.abs(mac[ix] / mac_true - 1)[good]) * 100),
        "np_error_median_pct_mac": float(np.median(np.abs((x_np[ix] - x_np_true) / mac_true)[good]) * 100),
        "np_bias_median_pct_mac": float(np.median(((x_np[ix] - x_np_true) / mac_true)[good]) * 100),
        "tail_height_median_abs_log_error": {
            k: float(np.median(np.abs(np.log(h / np.array([true_height(r) for r in recs])))[good]))
            for k, h in (("drawing_and_list", h_list), ("drawing", h_draw[ix]), ("assumed_median", np.full(n, z_ratio)))},
        "cg_error_median_pct_mac": float(np.median(np.abs(cg_err))) if cg_err else None,
        "error_px_sd": dict(zip(FIELDS_11, D_px.std(0).round(3).tolist())),
        "error_px_median": dict(zip(FIELDS_11, np.median(D_px, 0).round(3).tolist()))}
    # the check, on lists that contradict the drawing
    cix = [at[r["images"][STYLE]] for r in conflicts]
    cread = reading(model, lists, [r["text"] for r in conflicts], R[cix]) if conflicts else []
    c = {"z_threshold": z_threshold, "clean_lists": len(flagged_clean),
         "false_alarm_span": float(np.mean(flagged_clean)), "false_alarm_outside": float(np.mean(outside_clean)),
         "false_alarm_either": float(np.mean(np.array(flagged_clean, bool) | np.array(outside_clean, bool)))}
    crow = []
    for r, j, it in zip(conflicts, cix, cread):
        if not ok[j] or not complete(it):
            continue
        zz, (b, _) = span_z(model, V[j], it), implied_span(model, V[j], it)
        silent = 100 * (x_np[j] - centre_of_gravity(V[j], it)) / mac[j]
        fixed = 100 * (x_np[j] - centre_of_gravity(V[j], {**it, "span": b})) / mac[j]
        crow.append({"id": r["id"], "kind": r["conflict"], "z": zz, "span_written": it["span"], "span_implied": b, "span_true": r["span"],
                     "flag_span": bool(abs(zz) > z_threshold), "flag_outside": bool(outside_parts(V[j], it)),
                     "error_as_written": abs(silent - 100 * r["static_margin"]), "error_with_implied_span": abs(fixed - 100 * r["static_margin"])})
    for kind in ("span_mismatch", "battery_outside"):
        q = [w for w in crow if w["kind"] == kind]
        if q:
            c[kind] = {"n": len(q), "caught_by_span_check": float(np.mean([w["flag_span"] for w in q])),
                       "caught_by_outside_rule": float(np.mean([w["flag_outside"] for w in q])),
                       "caught_by_either": float(np.mean([w["flag_span"] or w["flag_outside"] for w in q]))}
            if kind == "span_mismatch":
                c[kind]["median_error_as_written"] = float(np.median([w["error_as_written"] for w in q]))
                c[kind]["median_error_with_implied_span"] = float(np.median([w["error_with_implied_span"] for w in q]))
                c[kind]["median_abs_log_error_of_implied_span"] = float(np.median([abs(np.log(w["span_implied"] / w["span_true"])) for w in q]))
    res["check"] = c
    res["seconds_reading_drawings"] = t_look
    for i, r in enumerate(recs):
        j = ix[i]
        rows.append({"id": r["id"], "geometry_id": r["geometry_id"], "static_margin": y[i], **{k: pred[k][i] for k in pred},
                     "x_np": x_np[j], "tail_height_inferred": h_list[i], "fin": fin[j], "x_cg": centre_of_gravity(V[j], read[i]) if ok[j] and complete(read[i]) else float("nan"), "mac": mac[j], "z": z[i],
                     "outside": bool(ok[j] and complete(read[i]) and outside_parts(V[j], read[i])),
                     **{f"v{k}": V[j][k] for k in range(11)}})
    return res, rows, crow


def range_conflicts(recs: list, seed: int = 0) -> list:
    """Lists that contradict the drawing for the exam aircraft, made as in the dataset (iha.dataset._conflict)."""
    from iha.dataset import _conflict
    rng = np.random.default_rng([seed, 4])
    out = []
    for r in recs:
        if r["id"].endswith("_l0"):
            c = _conflict(r, rng)
            c["id"] = r["id"] + "_conflict"
            out.append(c)
    return out


def save_model(model: TwoTowerCLIP, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save({"state": state, "meta": meta}, path)


def load_model(path: Path):
    """The trained model without downloading CLIP: the file holds every weight of both towers."""
    import logging

    import open_clip

    from iha.end2end import CLIP_NAME, QUICK_GELU
    logging.disable(logging.WARNING)
    try:
        clip, _, prep = open_clip.create_model_and_transforms(CLIP_NAME, pretrained=None, force_quick_gelu=QUICK_GELU)
    finally:
        logging.disable(logging.NOTSET)
    model = TwoTowerCLIP(clip).float()
    d = torch.load(path, map_location="cpu")
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in d["state"].items()})
    return model.eval(), prep, d["meta"]


class MultimodalReader:
    """The trained two-tower model as the assistant's reader: it takes the drawing and the parts list together."""

    def __init__(self, weights: Path, threads: int = 4):
        torch.set_num_threads(threads)
        self.model, self.prep, self.meta = load_model(Path(weights))
        self.lists = Lists()

    def look(self, image) -> dict:
        """One drawing (a path or a PIL image): the entries of look() without the batch axis."""
        s = look(self.model, self.prep, [image], looks=self.meta["looks"])
        return {k: (t if k == "regions" else t[0]) for k, t in s.items()}

    def classes(self, image) -> np.ndarray:
        """The 256 px class map, for the reading-quality gate."""
        return self.look(image)["classes"]

    def read(self, text: str, seen: dict | None = None) -> dict:
        """The parts list, each number matched with a region of the drawing `seen` (or without a drawing)."""
        return reading(self.model, self.lists, [text], None if seen is None else seen["regions"])[0]

    def height(self, seen: dict, items: dict | None) -> float:
        """Tail height / tail arm for the neutral point: the training median. The model's own estimate (tail_height_of)
        did not lower the static margin's error on the range exam, so the answer does not use it."""
        return float(self.meta["tail_height_ratio"])

    def check(self, seen: dict, items: dict) -> dict | None:
        """The wingspan the masses and the drawing's proportions imply together, and whether the written one agrees.
        None when the list does not give the wing's mass, on which the estimate stands."""
        if "wing" not in items["struct"]:
            return None
        b, sd = implied_span(self.model, seen["v"], items)
        out = {"implied_span_m": b, "low_m": b * float(np.exp(-2 * sd)), "high_m": b * float(np.exp(2 * sd))}
        if items.get("span"):
            z = float((np.log(items["span"]) - np.log(b)) / sd)
            out.update(z=z, threshold=self.meta["z_threshold"], agrees=abs(z) <= self.meta["z_threshold"])
        return out


def text_stage(model: TwoTowerCLIP, data: Path, draws: list, lists: Lists, seed: int, steps: int, ds_seed: int,
               store: Path) -> list:
    """train_text, kept on disk: the designs compared on one seed start from the same text tower."""
    parts = ("transformer.", "ln_final.", "context.", "number.", "words", "no_drawing", "logit_scale")
    if store.is_file():
        d = torch.load(store, map_location="cpu")
        model.load_state_dict(d["state"], strict=False)
        return d["log"]
    log = train_text(model, data, draws, lists, seed, steps, ds_seed)
    store.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v for k, v in model.state_dict().items() if k.startswith(parts)}, "log": log}, store)
    return log


def run(data: Path, out: Path, part: str, seed: int, epochs: int, text_steps: int, margin_loss: bool, tag: str,
        budget_minutes: float, threads: int, limit: int | None, redraw: float = 0.0, score_only: bool = False,
        refit: bool = True, finish_only: bool = False) -> dict:
    """Train one seed, save it, and score what was saved. score_only: score the saved weights again. finish_only: the
    steps after the joint stage alone, on saved weights: the third stage if it is missing, the number of looks, the check's
    threshold, the score."""
    import csv

    from iha.baselines import load, tail_height_ratio
    torch.set_num_threads(threads)
    ds_seed = json.loads((data / "summary.json").read_text())["seed"]
    draws, hold, evals = split_records(data, part, seed)
    ids = {r["geometry_id"] for r in [*draws, *hold]}
    fit = [r for r in load(data, "train") if r["geometry_id"] in ids]
    if limit:
        draws, hold = draws[:limit], hold[:limit]
        evals = {k: v[:limit] for k, v in evals.items()}
    name = f"{part}_seed{seed}{tag}" + ("_limit" if limit else "")
    checkpoint = Path("weights") / f"checkpoint_{name}.pt"                    # only while the run is not finished
    weights, summary, lists = Path("weights") / f"multimodal_{name}.pt", out / f"{name}.json", Lists()
    out.mkdir(parents=True, exist_ok=True)
    if score_only:
        res = json.loads(summary.read_text(encoding="utf-8"))
    else:
        start = Path(DENSE[part].format(seed=seed))
        heads = None
        if finish_only:
            old = json.loads(summary.read_text(encoding="utf-8"))
            (model, prep, _), text_log, tr = load_model(weights), old["text_stage"], old["joint_stage"]
            redraw, heads = tr["redraw"], old.get("heads_stage")
        else:
            model, prep = new_model(seed, start)
            text_log = text_stage(model, data, draws, lists, seed, text_steps, ds_seed,
                                  Path("weights") / f"text_stage_{part}_seed{seed}_{text_steps}{'_limit' if limit else ''}.pt")
            tr = train_joint(model, prep, data, draws, hold, lists, seed, ds_seed, epochs, margin_loss=margin_loss,
                             budget_minutes=budget_minutes, redraw=redraw, checkpoint=checkpoint)
        if refit and heads is None:
            heads = refit_heads(model, prep, data, draws, hold, lists, seed, ds_seed, redraw)
        # one look at a drawing or several? decided on the held-out training aircraft
        tried = {n: holdout_score(model, prep, data, hold, lists, n) for n in (1, len(MOVES))}
        looks = min(tried, key=lambda n: (tried[n]["unreadable"], tried[n]["margin_error"]))
        z_ratio, cal = tail_height_ratio(fit), calibrate_check(model, prep, data, hold, seed, looks=looks)
        save_model(model, weights, {"part": part, "seed": seed, "tail_height_ratio": z_ratio, "looks": looks, **cal})
        res = {"what": __doc__.split("\n\n")[0], "part": part, "seed": seed, "margin_loss": margin_loss,
               "started_from": str(start), "tail_height_ratio": z_ratio, "check_calibration": cal, "looks": looks,
               "holdout_by_looks": tried, "text_stage": text_log, "joint_stage": tr, "heads_stage": heads}
        summary.write_text(json.dumps(res, indent=1), encoding="utf-8")
        checkpoint.unlink(missing_ok=True)
    model, prep, meta = load_model(weights)                                  # score what is delivered
    res["splits"], fallback = {}, typical(fit)
    for split, recs in evals.items():
        conf = range_conflicts(recs, 0) if part == "range" else load(data, split, conflicts=True)
        r, rows, crow = evaluate(model, prep, lists, data, recs, conf[:limit], meta["tail_height_ratio"], fallback,
                                 meta["z_threshold"], meta["looks"])
        res["splits"][split] = r
        for kind, q in (("predictions", rows), ("conflicts", crow)):
            if q:
                with open(out / f"{kind}_{name}_{split}.csv", "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(q[0]))
                    w.writeheader()
                    w.writerows(q)
    summary.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser(description="Train the two-tower model for one seed and score it.")
    ap.add_argument("--data", type=Path, default=Path("data/iha_v1"))
    ap.add_argument("--out", type=Path, default=Path("results/multimodal_v1"))
    ap.add_argument("--part", choices=("range", "final"), default="range")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=9)
    ap.add_argument("--text-steps", type=int, default=300)
    ap.add_argument("--no-margin-loss", action="store_true", help="ablation: no training signal from the static margin")
    ap.add_argument("--redraw", type=float, default=0.0, help="share of training drawings drawn anew (same aircraft)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--budget-minutes", type=float, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--score-only", action="store_true", help="score the saved weights of this run again")
    ap.add_argument("--no-refit", action="store_true", help="leave out the third stage (refit_heads)")
    ap.add_argument("--finish-only", action="store_true", help="only the steps after the joint stage, on this run's saved weights")
    ap.add_argument("--limit", type=int, default=None, help="first records only (code check, not a result)")
    a = ap.parse_args()
    if a.limit and a.part == "final":
        ap.error("the final test is all or nothing: check the code with --part range --limit")
    r = run(a.data, a.out, a.part, a.seed, a.epochs, a.text_steps, not a.no_margin_loss, a.tag, a.budget_minutes, a.threads, a.limit,
            a.redraw, a.score_only, not a.no_refit, a.finish_only)
    print(json.dumps({s: {"errors": {k: round(e["median"], 2) for k, e in d["errors"].items()}, "stable": round(d["errors"]["vlm"]["stable_acc"], 3),
                          "unanswered": d["n_unanswered"], "lists_read_exactly": d["lists_read_exactly"], "check": d["check"]}
                      for s, d in r["splits"].items()}, indent=1))


if __name__ == "__main__":
    main()
