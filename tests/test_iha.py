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
