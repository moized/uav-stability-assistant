import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from iha.clip_multimodal import (
    CONFLICT_NAMES,
    MultimodalDenseCLIP,
    _apply_quality_gate,
    _conflict_record,
    _consistency_metrics,
    _paired_median_comparison,
    initialize_from_dense,
)


class TinyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.grid_size = (7, 7)
        self.transformer = nn.Module()
        self.transformer.width = 32
        self.transformer.resblocks = nn.ModuleList([nn.Linear(32, 32) for _ in range(12)])
        self.tokens = nn.Parameter(torch.randn(1, 50, 32))

    def forward(self, image):
        tokens = self.tokens.expand(image.shape[0], -1, -1)
        for block in self.transformer.resblocks:
            tokens = block(tokens)
        return tokens[:, 0]


class TinyCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = TinyVisual()
        self.token_embedding = nn.Embedding(128, 32)
        self.text_projection = nn.Parameter(torch.randn(32, 32))

    def encode_text(self, tokens, normalize=False):
        features = self.token_embedding(tokens.remainder(128)).mean(dim=1) @ self.text_projection
        return F.normalize(features, dim=-1) if normalize else features


def _model():
    torch.manual_seed(4)
    class_tokens = torch.arange(5 * 8).reshape(5, 8)
    return MultimodalDenseCLIP(TinyCLIP(), class_tokens, channels=16)


def test_dual_tower_outputs_and_gradients():
    model = _model()
    image = torch.randn(2, 3, 224, 224)
    text = torch.randint(0, 100, (2, 8))
    numeric = torch.randn(2, 21)
    logits, consistency, quality = model(image, text, numeric)

    assert logits.shape == (2, 5, 256, 256)
    assert consistency.shape == (2, len(CONFLICT_NAMES))
    assert quality.shape == (2,)
    (logits.mean() + consistency.mean() + quality.mean()).backward()
    assert model.clip.token_embedding.weight.grad is not None
    assert model.text_film[0].weight.grad is not None
    assert model.patch_text[0].weight.grad is not None
    assert model.clip.visual.transformer.resblocks[-1].weight.grad is not None


def test_parts_text_conditions_segmentation_features():
    model = _model().eval()
    image = torch.randn(1, 3, 224, 224)
    numeric = torch.zeros(1, 21)
    with torch.no_grad():
        a = model(image, torch.ones(1, 8, dtype=torch.long), numeric)[0]
        b = model(image, torch.full((1, 8), 2, dtype=torch.long), numeric)[0]
    assert not torch.equal(a, b)


def test_initializes_from_dense_reader_without_changing_its_output_path(tmp_path):
    from iha.clip_dense import DenseCLIP

    torch.manual_seed(7)
    source = DenseCLIP(TinyVisual(), channels=16)
    checkpoint = tmp_path / "dense.pt"
    torch.save(source.state_dict(), checkpoint)
    target = _model()
    initialize_from_dense(target, checkpoint)

    assert torch.equal(target.projections[0][1].weight, source.projections[0][1].weight)
    assert torch.equal(target.decoder[0][0].weight[:, :64], source.decoder[0][0].weight)
    assert torch.count_nonzero(target.decoder[0][0].weight[:, 64:]) == 0
    assert all(torch.count_nonzero(layer.weight) == 0 for layer in target.text_film)
    source.eval()
    target.eval()
    image = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        expected = source(image)
        actual = target(image, torch.ones(1, 8, dtype=torch.long), torch.zeros(1, 21))[0]
    assert torch.allclose(actual, expected, atol=5e-6)


def test_conflict_labels_include_unverifiable_absolute_scale():
    record = {
        "span": 2.0,
        "fus_len": 1.5,
        "struct_m": {"wing": 1.0, "htail": 0.2, "vtail": 0.1, "fuselage": 0.5},
        "comps": {"battery": [0.4, 0.7]},
        "text": "clean list",
        "conflict": None,
    }
    rng = np.random.default_rng(10)
    battery = _conflict_record(record, 1, rng)
    span = _conflict_record(record, 2, rng)
    examples = [record, battery, span]
    probs = np.eye(3, dtype=float)
    scores = _consistency_metrics(examples, probs)

    assert battery["conflict"] == "battery_outside"
    assert span["conflict"] == "span_mismatch_unverifiable"
    assert scores["accuracy"] == 1.0
    assert scores["clean_false_alarm_rate"] == 0.0


def test_paired_error_comparison_resamples_whole_geometries():
    baseline = np.array([10.0, 20.0, 10.0, 20.0])
    result = _paired_median_comparison(
        baseline * 0.8, baseline, np.array(["g1", "g1", "g2", "g2"]), n_boot=100
    )

    assert result["new_median"] == 12.0
    assert result["dense_baseline_median"] == 15.0
    assert np.isclose(result["reduction_pct"], 20.0)
    assert np.allclose(result["reduction_ci95"], [20.0, 20.0])


def test_learned_quality_gate_abstains_below_clean_validation_threshold():
    vectors = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
    gated = _apply_quality_gate(vectors, np.array([0.49, 0.5]), 0.5)

    assert gated[0] is None
    assert np.array_equal(gated[1], vectors[1])
