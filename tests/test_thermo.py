"""Unit tests for distillpy.thermo: Antoine, Raoult, NRTL, Wilson, azeotrope & Gibbs-Duhem."""

import pytest

from distillpy.data import COMPONENTS, P_ATM_KPA, get_system
from distillpy.thermo import VLEModel, antoine_psat_kpa, boiling_point_c


@pytest.mark.parametrize(
    "comp_name, expected_tb_c",
    [
        ("Benzene", 80.1),
        ("Toluene", 110.6),
        ("Ethanol", 78.3),
        ("Methanol", 64.6),
        ("Acetone", 56.1),
        ("Water", 100.0),
    ],
)
def test_normal_boiling_points(comp_name: str, expected_tb_c: float) -> None:
    tb = boiling_point_c(COMPONENTS[comp_name], P_ATM_KPA)
    assert abs(tb - expected_tb_c) < 0.25
    # Round-trip Psat(Tb) == 101.325 kPa
    assert antoine_psat_kpa(COMPONENTS[comp_name], tb) == pytest.approx(P_ATM_KPA, rel=1e-6)


@pytest.mark.parametrize("sys_key", ["Benzene-Toluene", "Ethanol-Water", "Methanol-Water", "Acetone-Water"])
@pytest.mark.parametrize("model_name", ["Raoult", "NRTL", "Wilson"])
def test_activity_coefficient_pure_limits_and_gibbs_duhem(sys_key: str, model_name: str) -> None:
    vle = VLEModel(get_system(sys_key), model=model_name)
    T_mid = 0.5 * (vle.Tb1_c + vle.Tb2_c)

    # Pure component limit: gamma_i(x_i = 1) == 1.0
    g1_pure, _ = vle.activity_coefficients(1.0, T_mid)
    _, g2_pure = vle.activity_coefficients(0.0, T_mid)
    assert g1_pure == pytest.approx(1.0, abs=1e-10)
    assert g2_pure == pytest.approx(1.0, abs=1e-10)

    # Thermodynamic consistency: isothermal Gibbs-Duhem residual
    assert vle.gibbs_duhem_max_residual(T_c=T_mid) < 1e-7


@pytest.mark.parametrize("sys_key, model_name", [("Benzene-Toluene", "Raoult"), ("Ethanol-Water", "NRTL"), ("Methanol-Water", "Wilson")])
def test_bubble_dew_roundtrip_consistency(sys_key: str, model_name: str) -> None:
    vle = VLEModel(get_system(sys_key), model=model_name)
    for x in (0.15, 0.45, 0.75):
        bub = vle.bubble_point(x)
        dew = vle.dew_point(bub.y1)
        assert dew.x1 == pytest.approx(x, abs=1e-6)
        assert dew.T_c == pytest.approx(bub.T_c, abs=1e-5)


def test_ethanol_water_azeotrope_detection() -> None:
    for model_name in ("NRTL", "Wilson"):
        vle = VLEModel(get_system("Ethanol-Water"), model=model_name)
        assert vle.azeotrope is not None
        assert vle.azeotrope.az_type == "minimum-boiling"
        assert 0.87 <= vle.azeotrope.x_az <= 0.90
        assert 77.9 <= vle.azeotrope.T_az_c <= 78.3
        # Verify y(x_az) == x_az
        st = vle.bubble_point(vle.azeotrope.x_az)
        assert st.y1 == pytest.approx(st.x1, abs=1e-6)


@pytest.mark.parametrize("sys_key", ["Benzene-Toluene", "Methanol-Water", "Acetone-Water"])
def test_zeotropic_systems_no_azeotrope_at_1atm(sys_key: str) -> None:
    sys_def = get_system(sys_key)
    vle = VLEModel(sys_def, model=sys_def.default_model)
    assert vle.azeotrope is None


def test_experimental_vle_benchmarks() -> None:
    bt_val = VLEModel(get_system("Benzene-Toluene"), "Raoult").evaluate_against_experimental()
    assert bt_val is not None
    assert bt_val.rmse_T_c < 0.25
    assert bt_val.rmse_y < 0.005

    ew_nrtl_val = VLEModel(get_system("Ethanol-Water"), "NRTL").evaluate_against_experimental()
    assert ew_nrtl_val is not None
    assert ew_nrtl_val.rmse_T_c < 0.40
    assert ew_nrtl_val.rmse_y < 0.012

    ew_wilson_val = VLEModel(get_system("Ethanol-Water"), "Wilson").evaluate_against_experimental()
    assert ew_wilson_val is not None
    assert ew_wilson_val.rmse_T_c < 0.30
    assert ew_wilson_val.rmse_y < 0.010

    mw_nrtl_val = VLEModel(get_system("Methanol-Water"), "NRTL").evaluate_against_experimental()
    assert mw_nrtl_val is not None
    assert mw_nrtl_val.rmse_T_c < 0.40
    assert mw_nrtl_val.rmse_y < 0.010

    # Non-1-atm pressure must not silently compare against 1-atm experimental data
    high_p_val = VLEModel(get_system("Ethanol-Water"), "NRTL", P_kpa=180.0).evaluate_against_experimental()
    assert high_p_val is None
