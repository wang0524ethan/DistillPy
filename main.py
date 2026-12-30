#!/usr/bin/env python3
"""
Command-Line Interface (CLI) for DistillPy.

Examples:
    # Run single column design + economic optimization and export figures/CSVs
    python main.py --system Ethanol-Water --model NRTL --optimize --save-dir outputs

    # Run full benchmark verification across all 4 curated binary systems
    python main.py --benchmark
"""

from __future__ import annotations

import argparse
from pathlib import Path

from distillpy.data import BINARY_SYSTEMS, P_ATM_KPA, get_system
from distillpy.economics import EconomicConfig, evaluate_column_economics, optimize_reflux_ratio
from distillpy.mccabe import design_column, feed_thermal_label
from distillpy.plotting import (
    fig_to_png_bytes,
    mpl_economic_tradeoff,
    mpl_mccabe_thiele,
    mpl_sensitivity_suite,
    mpl_tornado,
    mpl_vle_diagram,
)
from distillpy.sensitivity import run_standard_sensitivity_suite, tornado_sensitivity
from distillpy.shortcut import compare_with_mccabe
from distillpy.thermo import VLEModel


def run_benchmark() -> None:
    """Run standardized engineering verification across all curated binary systems."""
    print("=" * 88)
    print("DistillPy — Full Multi-System Benchmark & Independent Verification")
    print("=" * 88)

    for key, sys_def in BINARY_SYSTEMS.items():
        vle = VLEModel(sys_def, model=sys_def.default_model, P_kpa=P_ATM_KPA)
        val = vle.evaluate_against_experimental()
        gd_res = vle.gibbs_duhem_max_residual()
        mc = design_column(
            vle=vle,
            F=100.0,
            xF=sys_def.default_xF,
            xD=sys_def.default_xD,
            xB=sys_def.default_xB,
            q=sys_def.default_q,
            R_factor=sys_def.default_R_factor,
        )
        cmp = compare_with_mccabe(vle, mc)
        opt = optimize_reflux_ratio(
            vle=vle,
            F=100.0,
            xF=sys_def.default_xF,
            xD=sys_def.default_xD,
            xB=sys_def.default_xB,
            q=sys_def.default_q,
        )
        ec = opt.opt_integer

        print(f"\n[{sys_def.display_name}]  Model: {vle.model} | P = {vle.P_kpa:.3f} kPa")
        if vle.azeotrope:
            print(
                f"  Azeotrope     : {vle.azeotrope.az_type} at x1 = {vle.azeotrope.x_az:.4f}, "
                f"T = {vle.azeotrope.T_az_c:.2f} °C"
            )
        else:
            print("  Azeotrope     : None (zeotropic)")
        if val:
            print(
                f"  Exp. VLE Fit  : RMSE(T) = {val.rmse_T_c:.3f} °C, RMSE(y) = {val.rmse_y:.4f} "
                f"({val.n_points} pts; {val.source})"
            )
        print(f"  Gibbs-Duhem   : max |x1 dln(g1)/dx1 + x2 dln(g2)/dx1| = {gd_res:.2e}")
        print(
            f"  McCabe-Thiele : R_min = {mc.pinch.R_min:.3f} ({mc.pinch.pinch_type}; "
            f"naive feed = {mc.pinch.R_min_feed:.3f}), N_min = {mc.N_min_total:.2f}, "
            f"N_tot(1.3*Rmin) = {mc.N_total_exact:.2f}, feed = #{mc.feed_stage}"
        )
        print(
            f"  FUG Shortcut  : R_min = {cmp.fug.R_min_underwood:.3f} ({cmp.rel_err_Rmin_pct:+.1f}%), "
            f"N_min = {cmp.fug.N_min_fenske:.2f} ({cmp.rel_err_Nmin_pct:+.1f}%), "
            f"N_mol = {cmp.fug.N_total_molokanov:.2f} ({cmp.rel_err_Ntotal_molokanov_pct:+.1f}%) | "
            f"Applicable = {cmp.fug.is_applicable}"
        )
        print(
            f"  Economic Opt  : R_opt = {opt.R_opt:.3f} ({opt.R_opt_over_Rmin:.3f}x R_min), "
            f"N_act = {ec.N_actual_trays_int} trays, D = {ec.diameter_m:.2f} m, H = {ec.height_m:.1f} m, "
            f"Q_R = {ec.Q_reboiler_kw:.0f} kW"
        )
        print(
            f"  Annual Cost   : CAPEX = ${ec.capex_annual_usd_yr:,.0f}/yr | "
            f"OPEX = ${ec.opex_annual_usd_yr:,.0f}/yr | TAC = ${ec.tac_usd_yr:,.0f}/yr"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DistillPy — Binary Distillation Design & Economic Optimization CLI"
    )
    parser.add_argument("--benchmark", action="store_true", help="Run all 4 curated systems.")
    parser.add_argument("--system", choices=list(BINARY_SYSTEMS.keys()), default="Benzene-Toluene")
    parser.add_argument("--model", choices=["Raoult", "NRTL", "Wilson"], default=None)
    parser.add_argument("--P", type=float, default=P_ATM_KPA, help="Column pressure [kPa].")
    parser.add_argument("--F", type=float, default=100.0, help="Feed flow rate [kmol/h].")
    parser.add_argument("--xF", type=float, default=None, help="Feed mole fraction.")
    parser.add_argument("--xD", type=float, default=None, help="Distillate mole fraction.")
    parser.add_argument("--xB", type=float, default=None, help="Bottoms mole fraction.")
    parser.add_argument("--q", type=float, default=None, help="Feed thermal quality q.")
    parser.add_argument("--R", type=float, default=None, help="Explicit reflux ratio R.")
    parser.add_argument("--R-factor", type=float, default=None, help="Reflux ratio multiple R/R_min.")
    parser.add_argument("--murphree-eff", type=float, default=1.0, help="Murphree vapor efficiency (0, 1].")
    parser.add_argument("--tray-eff", type=float, default=0.75, help="Overall tray efficiency E_o.")
    parser.add_argument("--material", choices=["CS", "SS304"], default="CS")
    parser.add_argument("--cepci", type=float, default=797.9, help="Target CEPCI.")
    parser.add_argument("--steam-cost", type=float, default=14.05, help="LP steam price [USD/GJ].")
    parser.add_argument("--plant-life", type=int, default=10, help="Plant depreciation life [yr].")
    parser.add_argument("--interest-rate", type=float, default=0.10, help="Annual discount rate i.")
    parser.add_argument("--optimize", action="store_true", help="Optimize R_opt minimizing TAC.")
    parser.add_argument("--sensitivity", action="store_true", help="Run sensitivity suite & tornado.")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to export figures & CSVs.")
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark()
        return

    sys_def = get_system(args.system)
    xF = sys_def.default_xF if args.xF is None else args.xF
    xD = sys_def.default_xD if args.xD is None else args.xD
    xB = sys_def.default_xB if args.xB is None else args.xB
    q = sys_def.default_q if args.q is None else args.q

    vle = VLEModel(sys_def, model=args.model, P_kpa=args.P)
    cfg = EconomicConfig(
        tray_efficiency=args.tray_eff,
        material=args.material,
        cepci=args.cepci,
        steam_cost_usd_gj=args.steam_cost,
        plant_life_yr=args.plant_life,
        interest_rate=args.interest_rate,
    )

    if args.optimize:
        opt = optimize_reflux_ratio(
            vle, args.F, xF, xD, xB, q=q, config=cfg, murphree_eff=args.murphree_eff
        )
        mc = opt.opt_integer.mccabe
        ec = opt.opt_integer
    else:
        opt = None
        rf = sys_def.default_R_factor if (args.R is None and args.R_factor is None) else args.R_factor
        mc = design_column(
            vle, args.F, xF, xD, xB, q=q, R=args.R, R_factor=rf, murphree_eff=args.murphree_eff
        )
        ec = evaluate_column_economics(vle, mc, config=cfg)

    cmp = compare_with_mccabe(vle, mc)

    print("=" * 78)
    print(f"DistillPy Design Report — {sys_def.display_name} ({vle.model}, {vle.P_kpa:.2f} kPa)")
    print("=" * 78)
    print(f"Feed       : F = {mc.F:.1f} kmol/h, xF = {mc.xF:.3f}, {feed_thermal_label(mc.q)}")
    print(f"Products   : D = {mc.D:.2f} kmol/h (xD={mc.xD:.3f}), B = {mc.B:.2f} kmol/h (xB={mc.xB:.3f})")
    print(f"Mass Check : |F-(D+B)| = {mc.mass_balance_err_total:.2e}, |FxF-(DxD+BxB)| = {mc.mass_balance_err_comp:.2e}")
    print(f"Pinch      : R_min = {mc.pinch.R_min:.4f} ({mc.pinch.pinch_type}, x_pinch={mc.pinch.x_pinch:.4f})")
    print(f"Design     : R = {mc.R:.4f} ({mc.R_over_Rmin:.3f}x R_min), N_tot = {mc.N_total_exact:.2f}, Feed Stage = #{mc.feed_stage}")
    print(f"FUG Check  : N_mol = {cmp.fug.N_total_molokanov:.2f} (err {cmp.rel_err_Ntotal_molokanov_pct:+.1f}%) | {cmp.fug.warning_message}")
    print(f"Sizing     : N_actual = {ec.N_actual_trays_int} trays, D_c = {ec.diameter_m:.2f} m, H_c = {ec.height_m:.1f} m")
    print(f"Duties     : Q_C = {ec.Q_condenser_kw:.1f} kW (A={ec.area_condenser_m2:.1f} m²), Q_R = {ec.Q_reboiler_kw:.1f} kW (A={ec.area_reboiler_m2:.1f} m²)")
    print(f"Economics  : C_TM = ${ec.C_tm_total_usd:,.0f} | CAPEX_ann = ${ec.capex_annual_usd_yr:,.0f}/yr | OPEX = ${ec.opex_annual_usd_yr:,.0f}/yr | TAC = ${ec.tac_usd_yr:,.0f}/yr")

    if args.save_dir:
        out = Path(args.save_dir)
        out.mkdir(parents=True, exist_ok=True)
        # Save VLE, McCabe, Stage Table
        alt_models = [VLEModel(sys_def, m, args.P) for m in ("Raoult", "NRTL", "Wilson") if m != vle.model]
        (out / "vle_diagram.png").write_bytes(fig_to_png_bytes(mpl_vle_diagram(vle, alt_models)))
        (out / "mccabe_thiele.png").write_bytes(fig_to_png_bytes(mpl_mccabe_thiele(vle, mc)))
        mc.stage_table.to_csv(out / "stage_table.csv", index=False)
        if opt is not None:
            (out / "economic_tradeoff.png").write_bytes(fig_to_png_bytes(mpl_economic_tradeoff(opt, sys_def.display_name)))
            opt.curve_df.to_csv(out / "tac_curve.csv", index=False)
        if args.sensitivity:
            suite = run_standard_sensitivity_suite(
                vle, args.F, xF, xD, xB, q=q, config=cfg, murphree_eff=args.murphree_eff
            )
            tdf = tornado_sensitivity(
                vle, args.F, xF, xD, xB, q=q, config=cfg, murphree_eff=args.murphree_eff
            )
            (out / "sensitivity_suite.png").write_bytes(fig_to_png_bytes(mpl_sensitivity_suite(suite, sys_def.display_name)))
            (out / "tornado.png").write_bytes(fig_to_png_bytes(mpl_tornado(tdf, sys_def.display_name)))
            tdf.to_csv(out / "tornado.csv", index=False)
        print(f"\nSaved outputs to: {out.resolve()}")


if __name__ == "__main__":
    main()
