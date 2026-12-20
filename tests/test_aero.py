"""Verification tests for the stability physics (AeroSandbox VLM): analytic, convergence, identity, second method."""
import pytest

from aero import verify


@pytest.mark.parametrize("AR", [4.0, 8.0, 16.0])
def test_wing_alone_neutral_point_and_lift_slope(AR):
    r = verify.wing_alone(AR)
    assert abs(r["np_minus_quarter_mac_vlm_pct_mac"]) < 2.5      # thin-wing theory: NP at quarter MAC
    assert r["cla_vlm_rel_err_vs_helmbold"] < 0.06                # Helmbold lift slope


def test_vlm_panel_convergence():
    r = verify.convergence()
    assert r["x_np_change_last_pct_mac"] < 0.2
    assert r["cla_change_last_rel"] < 0.02


def test_moment_transfer_identity():
    assert verify.moment_transfer()["abs_err"] < 1e-3


def test_vlm_matches_analytic_wing_tail():
    for row in verify.tail_sweep():
        assert abs(row["vlm_minus_analytic_pct_mac"]) < 2.0


@pytest.mark.skipif(not __import__("os").environ.get("AVL_BIN"), reason="AVL not built (aero/build_avl.sh)")
def test_avl_agrees_with_vlm():
    import numpy as np
    from aero.avl import neutral_point as avl_np
    from iha.geometry import sample_uav
    from iha.physics import neutral_point as vlm_np
    rng = np.random.default_rng(5)
    diffs = []
    for _ in range(8):
        u = sample_uav(rng)
        diffs.append(abs(avl_np(u) - vlm_np(u)) / u.wing.mac())
    assert np.median(diffs) < 0.04 and max(diffs) < 0.12   # label-uncertainty band, % of MAC
