"""Unit tests for distillpy.shortcut: Fenske-Underwood-Gilliland & Kirkbride."""

import pytest

from distillpy.data import get_system
from distillpy.mccabe import design_column
from distillpy.shortcut import compare_with_mccabe, gilliland_eduljee, gilliland_molokanov
from distillpy.thermo import VLEModel


def test_gilliland_boundary_limits() -> None:
    assert gilliland_molokanov(0.0) == 1.0
    assert gilliland_molokanov(1.0) == 0.0
    assert gilliland_eduljee(0.0) == 1.0
    assert gilliland_eduljee(1.0) == 0.0
    assert 0.0 < gilliland_molokanov(0.3) < 1.0


def test_fug_agrees_with_mccabe_on_near_ideal_benzene_toluene() -> None:
    vle = VLEModel(get_system("Benzene-Toluene"), "Raoult")
    mc = design_column(vle, F=100.0, xF=0.50, xD=0.95, xB=0.05, q=1.0, R_factor=1.30)
    cmp = compare_with_mccabe(vle, mc)

    assert cmp.fug.is_applicable is True
    assert abs(cmp.rel_err_Nmin_pct) < 5.0
    assert abs(cmp.rel_err_Rmin_pct) < 3.0
    assert abs(cmp.rel_err_Ntotal_molokanov_pct) < 10.0
    assert abs(cmp.diff_feed_stage) <= 2


def test_fug_flags_non_ideal_ethanol_water_inapplicable() -> None:
    vle = VLEModel(get_system("Ethanol-Water"), "NRTL")
    mc = design_column(vle, F=100.0, xF=0.25, xD=0.82, xB=0.02, q=1.0, R_factor=1.30)
    cmp = compare_with_mccabe(vle, mc)

    assert cmp.fug.is_applicable is False
    assert cmp.fug.alpha_spread_ratio > 1.35
    assert len(cmp.fug.warning_message) > 10
