"""Unit tests for distillpy.sensitivity: parameter sweeps and tornado ranking."""

from distillpy.data import get_system
from distillpy.sensitivity import sweep_parameter, tornado_sensitivity
from distillpy.thermo import VLEModel


def test_xD_purity_sweep_increases_stages_and_tac() -> None:
    vle = VLEModel(get_system("Benzene-Toluene"), "Raoult")
    df = sweep_parameter(vle, "xD", [0.85, 0.92, 0.97], F=100.0, xF=0.50, xD=0.95, xB=0.05, q=1.0)
    assert len(df) == 3
    assert df["N_actual_trays"].is_monotonic_increasing
    assert df["tac_usd_yr"].is_monotonic_increasing


def test_tornado_sensitivity_sorted_by_swing() -> None:
    vle = VLEModel(get_system("Benzene-Toluene"), "Raoult")
    tdf = tornado_sensitivity(vle, F=100.0, xF=0.50, xD=0.95, xB=0.05, q=1.0)
    assert len(tdf) >= 5
    swings = tdf["swing_pct"].to_list()
    assert swings == sorted(swings, reverse=True)
    assert swings[0] > 0.0


def test_tornado_honors_murphree_efficiency_mode() -> None:
    vle = VLEModel(get_system("Benzene-Toluene"), "Raoult")
    tdf = tornado_sensitivity(vle, F=100.0, xF=0.50, xD=0.95, xB=0.05, q=1.0, murphree_eff=0.70)
    assert "Murphree Efficiency E_MV" in tdf["parameter"].to_list()
    emv_row = tdf[tdf["parameter"] == "Murphree Efficiency E_MV"].iloc[0]
    assert emv_row["swing_pct"] > 0.5
