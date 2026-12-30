"""Unit tests for distillpy.plotting: memory-safe figure closure & Murphree curve."""

import matplotlib.pyplot as plt

from distillpy.data import get_system
from distillpy.mccabe import design_column
from distillpy.plotting import fig_to_png_bytes, mpl_mccabe_thiele, plotly_mccabe_thiele
from distillpy.thermo import VLEModel


def test_fig_to_png_bytes_closes_pyplot_figures() -> None:
    plt.close("all")
    vle = VLEModel(get_system("Benzene-Toluene"), "Raoult")
    mc = design_column(vle, F=100.0, xF=0.50, xD=0.95, xB=0.05, q=1.0, R_factor=1.30)
    for _ in range(25):
        png = fig_to_png_bytes(mpl_mccabe_thiele(vle, mc))
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(plt.get_fignums()) == 0


def test_murphree_effective_vle_curve_plotted_when_subunity() -> None:
    vle = VLEModel(get_system("Benzene-Toluene"), "Raoult")
    mc = design_column(vle, F=100.0, xF=0.50, xD=0.95, xB=0.05, q=1.0, R_factor=1.30, murphree_eff=0.70)
    pfig = plotly_mccabe_thiele(vle, mc)
    trace_names = [t.name for t in pfig.data]
    assert any("Effective VLE" in (n or "") for n in trace_names)
