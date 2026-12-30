"""Unit tests for distillpy.mccabe: mass balance, q-line, tangent pinch & textbook checks."""

import pytest

from distillpy.data import get_system
from distillpy.mccabe import (
    InfeasibleSeparationError,
    compute_minimum_reflux,
    design_column,
)
from distillpy.thermo import VLEModel


def test_geankoplis_example_11_4_1_and_11_4_2_benzene_toluene() -> None:
    """Verify against Geankoplis (4th ed.) Examples 11.4-1 & 11.4-2.

    Problem: Benzene-Toluene at 101.325 kPa, F=100 kmol/h, xF=0.45, xD=0.95,
    xW=0.10, subcooled liquid feed at 327.6 K (q=1.195), R=4.0.
    Textbook graphical results: D=41.2, W=58.8 kmol/h, N_total~7.6 (tray 4-5 feed),
    R_min~1.17 (Ex. 11.4-2), N_min~5.8.
    """
    vle = VLEModel(get_system("Benzene-Toluene"), "Raoult")
    res = design_column(vle, F=100.0, xF=0.45, xD=0.95, xB=0.10, q=1.195, R=4.0)

    assert res.D == pytest.approx(41.1765, abs=1e-3)
    assert res.B == pytest.approx(58.8235, abs=1e-3)
    assert res.mass_balance_err_total < 1e-12
    assert res.mass_balance_err_comp < 1e-12
    assert res.pinch.pinch_type == "Feed Pinch"
    # Continuous Antoine-Raoult vs 7-point hand-drawn curve in Geankoplis
    assert 1.10 <= res.pinch.R_min <= 1.20
    assert 5.5 <= res.N_min_total <= 6.0
    assert 7.1 <= res.N_total_exact <= 7.8
    assert res.feed_stage in (4, 5)


def test_all_five_feed_thermal_states_monotonic_Rmin() -> None:
    """Increasing feed quality q (from superheated vapor to subcooled liquid) lowers R_min."""
    vle = VLEModel(get_system("Benzene-Toluene"), "Raoult")
    q_values = [-0.3, 0.0, 0.5, 1.0, 1.3]
    rmins = []
    for q in q_values:
        res = design_column(vle, F=100.0, xF=0.50, xD=0.92, xB=0.08, q=q, R_factor=1.35)
        assert res.mass_balance_err_total < 1e-12
        assert res.N_total_exact > res.N_min_total
        rmins.append(res.pinch.R_min)

    for i in range(len(rmins) - 1):
        assert rmins[i] > rmins[i + 1], f"Expected R_min to decrease as q rises: {rmins}"


def test_non_ideal_tangent_pinch_ethanol_and_acetone() -> None:
    """Verify automatic Rectifying Tangent Pinch detection exceeds naive feed-pinch R_min."""
    ew = VLEModel(get_system("Ethanol-Water"), "NRTL")
    p_ew = compute_minimum_reflux(ew, F=100.0, xF=0.25, xD=0.82, xB=0.02, q=1.0)
    assert p_ew.pinch_type == "Rectifying Tangent Pinch"
    assert p_ew.R_min > p_ew.R_min_feed * 1.25  # Substantial underestimate if tangent pinch ignored!

    aw = VLEModel(get_system("Acetone-Water"), "NRTL")
    p_aw = compute_minimum_reflux(aw, F=100.0, xF=0.20, xD=0.92, xB=0.02, q=1.0)
    assert p_aw.pinch_type == "Rectifying Tangent Pinch"
    assert p_aw.R_min > p_aw.R_min_feed


def test_azeotrope_boundary_and_low_reflux_guards() -> None:
    ew = VLEModel(get_system("Ethanol-Water"), "NRTL")
    # Cannot distill past the minimum-boiling azeotrope (~0.882)
    with pytest.raises(InfeasibleSeparationError):
        design_column(ew, F=100.0, xF=0.25, xD=0.92, xB=0.02, q=1.0, R_factor=1.3)

    # Cannot operate below R_min
    bt = VLEModel(get_system("Benzene-Toluene"), "Raoult")
    pinch = compute_minimum_reflux(bt, F=100.0, xF=0.5, xD=0.95, xB=0.05, q=1.0)
    with pytest.raises(InfeasibleSeparationError):
        design_column(bt, F=100.0, xF=0.5, xD=0.95, xB=0.05, q=1.0, R=pinch.R_min * 0.95)


def test_reflux_limiting_behavior_and_murphree_efficiency() -> None:
    bt = VLEModel(get_system("Benzene-Toluene"), "Raoult")
    r_low = design_column(bt, F=100.0, xF=0.5, xD=0.95, xB=0.05, q=1.0, R_factor=1.2)
    r_high = design_column(bt, F=100.0, xF=0.5, xD=0.95, xB=0.05, q=1.0, R_factor=2.5)
    r_huge = design_column(bt, F=100.0, xF=0.5, xD=0.95, xB=0.05, q=1.0, R=500.0)

    # More reflux => fewer stages, converging to N_min at very high R
    assert r_low.N_total_exact > r_high.N_total_exact > r_huge.N_total_exact
    assert r_huge.N_total_exact == pytest.approx(r_huge.N_min_total, rel=0.02)

    # Lower Murphree efficiency => strictly more actual trays
    r_eff = design_column(bt, F=100.0, xF=0.5, xD=0.95, xB=0.05, q=1.0, R=r_low.R, murphree_eff=0.70)
    assert r_eff.N_total_exact > r_low.N_total_exact
