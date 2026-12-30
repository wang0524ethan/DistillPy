#!/usr/bin/env python3
"""
Generate high-DPI benchmark figures in `assets/` and print verification tables
for DistillPy's README.md.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt

from distillpy.data import get_system
from distillpy.economics import EconomicConfig, optimize_reflux_ratio
from distillpy.mccabe import design_column
from distillpy.plotting import (
    fig_to_png_bytes,
    mpl_economic_tradeoff,
    mpl_mccabe_thiele,
    mpl_sensitivity_suite,
    mpl_tornado,
    mpl_vle_diagram,
)
from distillpy.sensitivity import run_standard_sensitivity_suite, tornado_sensitivity
from distillpy.thermo import VLEModel


def main() -> None:
    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ethanol-Water VLE: NRTL vs Wilson vs Raoult + experimental data + azeotrope
    ew_sys = get_system("Ethanol-Water")
    ew_nrtl = VLEModel(ew_sys, "NRTL")
    ew_wilson = VLEModel(ew_sys, "Wilson")
    ew_raoult = VLEModel(ew_sys, "Raoult")
    fig = mpl_vle_diagram(ew_nrtl, compare_models=[ew_wilson, ew_raoult], show_experimental=True)
    (assets_dir / "vle_ethanol_water.png").write_bytes(fig_to_png_bytes(fig, dpi=180))
    plt.close(fig)

    # 2. Benzene-Toluene McCabe-Thiele (Geankoplis Ex. 11.4-1 benchmark + standard case)
    bt_sys = get_system("Benzene-Toluene")
    bt_raoult = VLEModel(bt_sys, "Raoult")
    mc_bt = design_column(bt_raoult, F=100.0, xF=0.50, xD=0.95, xB=0.05, q=1.0, R_factor=1.30)
    fig = mpl_mccabe_thiele(bt_raoult, mc_bt)
    (assets_dir / "mccabe_benzene_toluene.png").write_bytes(fig_to_png_bytes(fig, dpi=180))
    plt.close(fig)

    # 3. Ethanol-Water McCabe-Thiele (showcasing Rectifying Tangent Pinch + Azeotrope)
    mc_ew = design_column(ew_nrtl, F=100.0, xF=0.25, xD=0.82, xB=0.02, q=1.0, R_factor=1.30)
    fig = mpl_mccabe_thiele(ew_nrtl, mc_ew)
    (assets_dir / "mccabe_ethanol_water.png").write_bytes(fig_to_png_bytes(fig, dpi=180))
    plt.close(fig)

    # 4. Economic Trade-off (Ethanol-Water NRTL, comparing standard 10-yr $14.05/GJ vs Luyben 3-yr $7.78/GJ)
    cfg_std = EconomicConfig(material="CS", cepci=797.9, plant_life_yr=10, interest_rate=0.10, steam_cost_usd_gj=14.05)
    opt_ew = optimize_reflux_ratio(ew_nrtl, F=100.0, xF=0.25, xD=0.82, xB=0.02, q=1.0, config=cfg_std)
    fig = mpl_economic_tradeoff(opt_ew, "Ethanol–Water (NRTL, 10-yr, $14.05/GJ)")
    (assets_dir / "economics_ethanol_water.png").write_bytes(fig_to_png_bytes(fig, dpi=180))
    plt.close(fig)

    # 5. Sensitivity 2x2 Suite (Ethanol-Water NRTL)
    suite_ew = run_standard_sensitivity_suite(ew_nrtl, F=100.0, xF=0.25, xD=0.82, xB=0.02, q=1.0, config=cfg_std, n_points=9)
    fig = mpl_sensitivity_suite(suite_ew, "Ethanol–Water (NRTL)")
    (assets_dir / "sensitivity_ethanol_water.png").write_bytes(fig_to_png_bytes(fig, dpi=180))
    plt.close(fig)

    # 6. Tornado Sensitivity (Ethanol-Water NRTL)
    tdf_ew = tornado_sensitivity(ew_nrtl, F=100.0, xF=0.25, xD=0.82, xB=0.02, q=1.0, config=cfg_std)
    fig = mpl_tornado(tdf_ew, "Ethanol–Water (NRTL)")
    (assets_dir / "tornado_ethanol_water.png").write_bytes(fig_to_png_bytes(fig, dpi=180))
    plt.close(fig)

    print("Generated assets:")
    for p in sorted(assets_dir.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")
    print("\nEthanol-Water Tornado Table:")
    print(tdf_ew.to_string(index=False))


if __name__ == "__main__":
    main()
