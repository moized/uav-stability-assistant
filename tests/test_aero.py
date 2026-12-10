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
