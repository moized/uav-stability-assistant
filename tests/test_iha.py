"""Tests for the stability-assistant data pipeline: geometry, physics labels, text, rendering, dataset."""
import json

import numpy as np
import pytest

from iha.geometry import sample_uav
from iha.physics import (battery_position_for_margin, build_airplane, centre_of_gravity, neutral_point, payload,
                         static_margin, structural_masses)
from iha.render import CLASSES, render
from iha.text import describe, parse


@pytest.fixture(scope="module")
def uavs():
    rng = np.random.default_rng(3)
    return [sample_uav(rng, fam) for fam in ("classic", "t_tail", "classic")]


def test_geometry_matches_aerosandbox(uavs):
    for u in uavs:
        assert u.wing.area() == pytest.approx(u.span ** 2 / u.params["aspect_ratio"], rel=1e-9)
        w = build_airplane(u).wings[0]
        assert u.wing.mac() == pytest.approx(w.mean_aerodynamic_chord(), rel=1e-6)
        assert u.wing.x_frac_mac(0.25) == pytest.approx(float(w.aerodynamic_center()[0]), abs=1e-6)
        assert u.params["vh"] == pytest.approx(u.htail.area() * u.params["l_t"] / (u.wing.area() * u.wing.mac()), rel=0.02)


def test_fin_does_not_move_neutral_point(uavs):
    u = uavs[0]
    assert abs(neutral_point(u, with_fin=True) - neutral_point(u)) / u.wing.mac() < 0.005


def test_battery_recommendation_hits_target(uavs):
    rng = np.random.default_rng(0)
    u = uavs[1]
    x_np = neutral_point(u)
    sm_, comps = structural_masses(u, rng), payload(u, rng)
    x_b = battery_position_for_margin(u, sm_, comps, x_np, 0.10)
    comps["battery"] = (comps["battery"][0], x_b)
    _, x_cg = centre_of_gravity(u, sm_, comps)
    assert static_margin(x_np, x_cg, u.wing.mac()) == pytest.approx(0.10, abs=1e-9)


def test_text_round_trip(uavs):
    rng = np.random.default_rng(1)
    u = uavs[2]
    sm_, comps = structural_masses(u, rng), payload(u, rng)
    p = parse(describe(u.span, sm_, comps))
    assert p["span"] == pytest.approx(u.span, abs=0.005)
    assert set(p["struct"]) == set(sm_) and set(p["comps"]) == set(comps)
    for k, (m, x) in comps.items():
        assert p["comps"][k][0] == pytest.approx(m, abs=0.0005) and p["comps"][k][1] == pytest.approx(x, abs=0.005)


def test_render_and_mask(uavs):
    for style in ("drawing", "sketch"):
        img, mask = render(uavs[0], style, rng=np.random.default_rng(7))
        img2, mask2 = render(uavs[0], style, rng=np.random.default_rng(7))
        m = np.array(mask)
        assert img.size == (256, 256) and np.array_equal(np.array(img), np.array(img2))
        assert set(np.unique(m)) <= set(CLASSES.values())
        assert (m == CLASSES["wing"]).sum() > (m == CLASSES["htail"]).sum() > 0
        assert (m == CLASSES["fuselage"]).sum() > 0


def test_dataset_small(tmp_path):
    from iha.dataset import build
    s = build(tmp_path, n=6, n_ood=2, layouts=2, seed=1, workers=2)
    recs = [json.loads(l) for l in open(tmp_path / "records.jsonl")]
    assert s["n_records"] == len(recs)
    assert sum(r["split"] == "ood" for r in recs if r["conflict"] is None) == 4
    assert all((tmp_path / r["images"]["sketch"]).exists() for r in recs)
    c = [r for r in recs if r["conflict"]]
    assert c and all(r["split"] in ("val", "test", "ood") for r in c)
    for r in recs:
        if r["conflict"] is None:
            assert r["stable"] == (r["static_margin"] > 0)


def test_classical_baseline_on_clean_drawing(uavs):
    from iha.classical import analytic_neutral_point, extract_geometry, scale_geometry
    u = uavs[0]
    img, _ = render(u, "drawing", rng=np.random.default_rng(0))
    g = extract_geometry(img)
    assert g is not None
    G = scale_geometry(g, u.span)
    assert abs(G["fus_len"] - u.fus_len) / u.fus_len < 0.06
    assert abs(G["wing"].mac() - u.wing.mac()) / u.wing.mac() < 0.10
    x_np = neutral_point(u)
    assert abs(analytic_neutral_point(G["wing"], G["htail"]) - x_np) / u.wing.mac() < 0.08


def test_unet_shapes_and_oracle_geometry(uavs):
    import torch
    from iha.classical import analytic_neutral_point, scale_geometry
    from iha.segment import UNet, geometry_from_classes
    out = UNet()(torch.zeros(2, 3, 128, 128))
    assert out.shape == (2, 5, 128, 128)
    u = uavs[1]
    _, mask = render(u, "sketch", rng=np.random.default_rng(4))      # rotated sketch: tests the deskew
    g = geometry_from_classes(np.array(mask))
    G = scale_geometry(g, u.span)
    assert abs(analytic_neutral_point(G["wing"], G["htail"]) - neutral_point(u)) / u.wing.mac() < 0.08


def test_baselines_harness_runs(tmp_path):
    """Structure only (tiny data): every method returns a prediction per test record and saves files."""
    pytest.importorskip("open_clip")
    from iha.baselines import run, text_features
    from iha.dataset import build
    build(tmp_path, n=14, n_ood=0, layouts=2, seed=2, workers=2)
    res = run(tmp_path, None, "val", tmp_path / "out", style="drawing", seed=0)
    assert set(res["methods"]) >= {"text_only", "image_only", "classical", "oracle_geom", "shuffled"}
    assert (tmp_path / "out" / "predictions_val_drawing.csv").exists()
    assert res["methods"]["oracle_geom"]["stable_acc"] > 0.9          # oracle reproduces the label
    assert text_features("Wingspan 200 cm. Structure: wing 400 g, horizontal tail 50 g, fin 20 g, fuselage 300 g. "
                         "Equipment: motor 100 g at 2 cm from the nose; battery 300 g at 20 cm from the nose.").shape == (21,)
