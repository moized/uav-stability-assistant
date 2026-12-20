"""Offline checks: no dataset, pretrained weights or open_clip required."""
import numpy as np
import torch
from torch import nn

from iha.clip_dense import DenseCLIP, segmentation_loss
from iha.clip_hybrid import to_vector
from iha.render import CLASSES
from iha.segment import geometry_from_classes


class TinyVisual(nn.Module):
    """Mimic the open_clip residual-block interface and ViT-B/32 token grid."""

    def __init__(self, sequence_first=False):
        super().__init__()
        self.grid_size = (7, 7)
        self.sequence_first = sequence_first
        self.transformer = nn.Module()
        self.transformer.width = 32
        self.transformer.resblocks = nn.ModuleList(
            [nn.Linear(32, 32) for _ in range(12)]
        )
        self.tokens = nn.Parameter(torch.randn(1, 50, 32))

    def forward(self, x):
        t = self.tokens.expand(x.shape[0], -1, -1)
        if self.sequence_first:
            t = t.transpose(0, 1)
        for block in self.transformer.resblocks:
            t = block(t)
        return t[0] if self.sequence_first else t[:, 0]


def test_dense_output_and_gradients():
    for sequence_first in (False, True):
        model = DenseCLIP(TinyVisual(sequence_first), channels=32)
        logits = model(torch.zeros(2, 3, 224, 224))
        assert logits.shape == (2, 5, 256, 256)
        assert torch.isfinite(logits).all()
        y = torch.randint(0, 5, (2, 256, 256))
        loss = segmentation_loss(logits, y)
        assert torch.isfinite(loss)
        loss.backward()
        for projection in model.projections:
            assert projection[1].weight.grad is not None
        assert model.visual.transformer.resblocks[-1].weight.grad is not None


def test_trapezoid_geometry():
    cls = np.zeros((256, 256), dtype=np.uint8)
    center = 128

    def surface(name, semi, root_le, tip_le, root_chord, tip_chord):
        for dx in range(-semi, semi + 1):
            f = abs(dx) / semi
            le = round(root_le + f * (tip_le - root_le))
            chord = round(root_chord + f * (tip_chord - root_chord))
            cls[le:le + chord, center + dx] = CLASSES[name]

    surface("wing", 100, 74, 99, 40, 18)
    surface("htail", 40, 185, 195, 22, 12)
    cls[20:231, 123:134] = CLASSES["fuselage"]
    cls[199:225, 126:131] = CLASSES["vtail"]

    g = geometry_from_classes(cls)
    assert g is not None
    assert abs(g["span_px"] - 201) <= 4
    assert abs(g["fus_len"] - 211) <= 2
    for name, semi, root, tip in (("wing", 100, 40, 18), ("htail", 40, 22, 12)):
        t = g[name]
        assert abs(t.semi_span - semi) <= 4
        assert abs(t.chord_root - root) <= 5
        assert abs(t.chord_tip - tip) <= 5
        assert t.x_le_tip > t.x_le_root
    v = to_vector(g)
    assert v.shape == (11,) and np.isfinite(v).all()


# Checks asked for by the model's review (round E), added by Claude; offline, a few seconds.
def test_selection_and_stopping():
    from iha.clip_dense import selection_key, should_stop
    assert selection_key(0.0, None, 1.0) < selection_key(0.0, None, 2.0)      # nothing readable: the loss decides
    assert selection_key(0.5, 0.3, 9.0) < selection_key(0.0, None, 0.1)       # any coverage beats none
    assert selection_key(1.0, 0.05, 1.0) < selection_key(1.0, 0.06, 0.5)      # then the MAC error
    assert selection_key(1.0, 0.05, 0.4) < selection_key(1.0, 0.05, 0.5)      # ties: the loss
    assert not should_stop(ep=8, best_ep=0, min_epochs=10, patience=6)       # no patience before epoch 10
    assert not should_stop(ep=9, best_ep=3, min_epochs=10, patience=6)       # round F: counting starts at epoch 10
    assert not should_stop(ep=14, best_ep=3, min_epochs=10, patience=6)
    assert should_stop(ep=15, best_ep=3, min_epochs=10, patience=6)
    assert not should_stop(ep=12, best_ep=8, min_epochs=10, patience=6)


def test_hooks_removed_and_deterministic():
    model = DenseCLIP(TinyVisual(), channels=16).eval()
    x = torch.randn(2, 3, 224, 224)
    a, b = model(x), model(x)
    assert torch.equal(a, b)
    assert all(len(blk._forward_hooks) == 0 for blk in model.visual.transformer.resblocks)


def test_checkpoint_round_trip():
    import io
    torch.manual_seed(0)
    m1 = DenseCLIP(TinyVisual(), channels=16).eval()
    buf = io.BytesIO()
    torch.save(m1.state_dict(), buf)
    buf.seek(0)
    torch.manual_seed(1)
    m2 = DenseCLIP(TinyVisual(), channels=16).eval()
    m2.load_state_dict(torch.load(buf))
    x = torch.randn(1, 3, 224, 224)
    assert torch.equal(m1(x), m2(x))


def test_resolution_112_to_256():
    """What the 112 px logits cost the measurement: a known class map read at 256 px and after 256 -> 112 -> 256."""
    from PIL import Image
    cls = np.zeros((256, 256), dtype=np.uint8)
    for dx in range(-100, 101):
        f = abs(dx) / 100
        le, ch = round(74 + 25 * f), round(40 - 22 * f)
        cls[le:le + ch, 128 + dx] = CLASSES["wing"]
    for dx in range(-40, 41):
        f = abs(dx) / 40
        le, ch = round(185 + 10 * f), round(22 - 10 * f)
        cls[le:le + ch, 128 + dx] = CLASSES["htail"]
    cls[20:231, 123:134] = CLASSES["fuselage"]
    small = Image.fromarray(cls).resize((112, 112), Image.NEAREST)     # round F: the network's path, logits
    labels = torch.tensor(np.asarray(small), dtype=torch.long)
    logits = torch.nn.functional.one_hot(labels, 5).permute(2, 0, 1)[None].float()
    up = torch.nn.functional.interpolate(logits, (256, 256), mode="bilinear", align_corners=False)
    g, h = geometry_from_classes(cls), geometry_from_classes(up.argmax(1)[0].numpy().astype(np.uint8))
    assert g is not None and h is not None
    for name in ("wing", "htail"):
        for attr in ("chord_root", "chord_tip", "semi_span", "x_le_root"):
            assert abs(getattr(g[name], attr) - getattr(h[name], attr)) <= 4, (name, attr)


def test_split_disjoint():
    import json
    from pathlib import Path
    sp = json.loads(Path("results/range_split_v1/split.json").read_text())
    assert not set(sp["inner"]) & set(sp["outer"])
    assert (len(sp["inner"]), len(sp["outer"])) == (980, 420)


def test_mac_rel_errors():
    from iha.clip_dense import mac_rel_errors
    y = np.array([[1.0, .2, .3, .2, .25, .5, .8, .1, .85, .08, .2]])
    from iha.clip_hybrid import from_vector
    r = {"span": 2.0, "mac": 2 * from_vector(y[0])["wing"].mac()}
    assert mac_rel_errors([y[0], None], [r, r]).tolist() == [0.0]
    assert np.isclose(mac_rel_errors([y[0]], [dict(r, mac=r["mac"] / 2)])[0], 100.0)


class _FixedRng:
    """Stands in for numpy's generator in _paired_affine: no rotation, scale 1, no shift."""

    def __init__(self):
        self.values = [0.0, 1.0, np.zeros(2)]

    def uniform(self, lo, hi, size=None):
        return self.values.pop(0)


def test_longitudinal_compression():
    """Round 2: the nose-to-tail axis (rows) shrinks by the factor about the centre, the span (columns) does not."""
    from PIL import Image

    from iha.clip_dense import _paired_affine
    mask = np.zeros((256, 256), np.uint8)
    mask[64:192, 32:224] = 2
    image = Image.fromarray(np.stack([255 - 100 * mask] * 3, -1).astype(np.uint8))
    for factor in (1.0, 0.75):
        _, m = _paired_affine(image, Image.fromarray(mask), _FixedRng(), longitudinal=factor)
        rows, cols = np.nonzero(np.asarray(m) == 2)
        assert abs((rows.max() - rows.min() + 1) - 128 * factor) <= 2
        assert abs((rows.max() + rows.min()) / 2 - 127.5) <= 1.5
        assert cols.min() == 32 and cols.max() == 223


def test_final_test_is_all_or_nothing():
    """Decision 54 (3) and Astra G: no partial look at the protected splits."""
    from pathlib import Path

    import pytest

    from iha.clip_dense import design_name, final_test
    with pytest.raises(ValueError, match="all or nothing"):
        final_test(Path("no_such_dataset"), limit=8)
    assert design_name(None) == "clip_dense_blocks8"
    assert design_name(0.75) == "clip_dense_blocks8_compress0.75"


def test_real_perception_check_scores_a_class_map(tmp_path):
    """Decision 54: another reader's class map is scored like the U-Net's on the real aircraft; a perfect mask of
    the published geometry reads the MAC and the neutral point closely."""
    from iha import real_examples as rx
    from iha.render import render
    for spec in ("VIPER", "TRITONADO"):
        d = getattr(rx, spec)
        img, mask = render(rx.uav_from_report(d), "drawing")
        img.save(tmp_path / f"{spec}.png")
        r = rx.perception_check(tmp_path / f"{spec}.png", d, classes=np.array(mask))
        assert abs(r["read"]["unet"]["mac_error_pct"]) < 5
        assert abs(r["read"]["unet"]["np_error_pct_mac"]) < 2
