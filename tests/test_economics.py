"""Unit tests for distillpy.economics: sizing, Turton CAPEX/OPEX & R_opt optimization."""

import pytest

from distillpy.data import get_system
from distillpy.economics import EconomicConfig, evaluate_column_economics, optimize_reflux_ratio
from distillpy.mccabe import design_column
from distillpy.thermo import VLEModel


def test_cepci_linear_capex_scaling_and_material_factor() -> None:
    vle = VLEModel(get_system("Benzene-Toluene"), "Raoult")
    mc = design_column(vle, F=100.0, xF=0.50, xD=0.95, xB=0.05, q=1.0, R_factor=1.30)

    c1 = evaluate_column_economics(vle, mc, EconomicConfig(cepci=400.0, material="CS"))
    c2 = evaluate_column_economics(vle, mc, EconomicConfig(cepci=800.0, material="CS"))
    c_ss = evaluate_column_economics(vle, mc, EconomicConfig(cepci=800.0, material="SS304"))

    # Doubling CEPCI exactly doubles CAPEX while leaving OPEX unchanged
    assert c2.capex_annual_usd_yr == pytest.approx(2.0 * c1.capex_annual_usd_yr, rel=1e-9)
    assert c2.opex_annual_usd_yr == pytest.approx(c1.opex_annual_usd_yr, rel=1e-9)

    # Stainless steel 304 must cost strictly more than Carbon Steel
    assert c_ss.C_tm_total_usd > c2.C_tm_total_usd * 1.5


def test_tac_optimization_finds_true_minimum_and_responds_to_steam_price() -> None:
    vle = VLEModel(get_system("Ethanol-Water"), "NRTL")
    cfg_low_steam = EconomicConfig(steam_cost_usd_gj=5.0, plant_life_yr=5)
    cfg_high_steam = EconomicConfig(steam_cost_usd_gj=20.0, plant_life_yr=5)

    opt_low = optimize_reflux_ratio(vle, 100.0, 0.25, 0.82, 0.02, q=1.0, config=cfg_low_steam)
    opt_high = optimize_reflux_ratio(vle, 100.0, 0.25, 0.82, 0.02, q=1.0, config=cfg_high_steam)

    # True minimum must be <= every curve sample
    assert opt_low.opt_continuous.tac_usd_yr <= opt_low.curve_df["tac_cont_usd_yr"].min() + 1e-3
    assert opt_high.opt_continuous.tac_usd_yr <= opt_high.curve_df["tac_cont_usd_yr"].min() + 1e-3
    assert opt_low.R_opt > opt_low.R_min

    # Higher steam price makes energy more expensive -> shifts optimal reflux ratio DOWN
    assert opt_high.R_opt_over_Rmin < opt_low.R_opt_over_Rmin
    assert opt_high.opt_continuous.tac_usd_yr > opt_low.opt_continuous.tac_usd_yr


def test_second_law_chilled_water_upgrade_under_vacuum() -> None:
    """At P=50 kPa, Acetone-Water overhead T_D (~37.5 C) < CW outlet (40 C), requiring chilled water."""
    vle_vac = VLEModel(get_system("Acetone-Water"), "NRTL", P_kpa=50.0)
    mc = design_column(vle_vac, F=100.0, xF=0.20, xD=0.92, xB=0.02, q=1.0, R_factor=1.30)
    ec = evaluate_column_economics(vle_vac, mc, EconomicConfig())

    assert mc.T_condenser_c < 40.0
    assert any("chilled water" in w for w in ec.warnings)
    # Chilled water ($4.43/GJ) must cost much more than naive cooling water ($0.378/GJ)
    gj_yr = ec.Q_condenser_kw * 3.6e-3 * ec.config.operating_hours_yr
    assert ec.cost_cw_usd_yr == pytest.approx(gj_yr * 4.43, rel=1e-6)


def test_slender_column_aspect_ratio_warning() -> None:
    """High-tray Ethanol-Water optimum has H/D > 30 and must emit a mechanical warning."""
    vle = VLEModel(get_system("Ethanol-Water"), "NRTL")
    opt = optimize_reflux_ratio(vle, F=100.0, xF=0.25, xD=0.82, xB=0.02, q=1.0)
    ec = opt.opt_integer
    assert ec.height_m / ec.diameter_m > 30.0
    assert any("aspect ratio H/D" in w for w in ec.warnings)
