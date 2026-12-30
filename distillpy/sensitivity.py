"""
One-at-a-Time (OAT) engineering sensitivity analysis module for DistillPy.

Evaluates how variations in key operating and economic parameters — feed
composition (xF), feed thermal quality (q), distillate purity (xD), bottoms
purity (xB), steam utility price, and CEPCI — affect:
- Minimum reflux ratio (R_min)
- Optimal reflux ratio (R_opt and R_opt / R_min)
- Actual tray count (N_actual)
- Reboiler heat duty (Q_R)
- Total Annualized Cost (TAC)

Also provides a tornado sensitivity summary quantifying +/- percentage swings
around a baseline design to identify dominant cost drivers.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from distillpy.economics import EconomicConfig, optimize_reflux_ratio
from distillpy.thermo import VLEModel


def sweep_parameter(
    vle: VLEModel,
    param_name: str,
    values: Iterable[float],
    F: float,
    xF: float,
    xD: float,
    xB: float,
    q: float = 1.0,
    config: EconomicConfig = EconomicConfig(),
    murphree_eff: float = 1.0,
) -> pd.DataFrame:
    """Sweep a single design or economic parameter and re-optimize R_opt at each point.

    Supported `param_name` values:
        "xF", "q", "xD", "xB", "F", "steam_cost_usd_gj", "cepci", "tray_efficiency"
    """
    valid_params = {
        "xF", "q", "xD", "xB", "F", "steam_cost_usd_gj", "cepci",
        "tray_efficiency", "murphree_eff",
    }
    if param_name not in valid_params:
        raise ValueError(f"Unsupported parameter '{param_name}'. Choose from {sorted(valid_params)}.")

    rows: List[Dict[str, float]] = []
    for val in values:
        v = float(val)
        cur_F, cur_xF, cur_xD, cur_xB, cur_q = F, xF, xD, xB, q
        cur_cfg = config
        cur_emv = murphree_eff

        if param_name == "xF":
            cur_xF = v
        elif param_name == "q":
            cur_q = v
        elif param_name == "xD":
            cur_xD = v
        elif param_name == "xB":
            cur_xB = v
        elif param_name == "F":
            cur_F = v
        elif param_name == "steam_cost_usd_gj":
            cur_cfg = replace(config, steam_cost_usd_gj=v)
        elif param_name == "cepci":
            cur_cfg = replace(config, cepci=v)
        elif param_name == "tray_efficiency":
            cur_cfg = replace(config, tray_efficiency=v)
        elif param_name == "murphree_eff":
            cur_emv = v

        try:
            opt = optimize_reflux_ratio(
                vle=vle,
                F=cur_F,
                xF=cur_xF,
                xD=cur_xD,
                xB=cur_xB,
                q=cur_q,
                config=cur_cfg,
                murphree_eff=cur_emv,
                n_curve_points=25,
            )
            ec = opt.opt_continuous
            rows.append(
                {
                    "param_value": v,
                    "R_min": opt.R_min,
                    "R_opt": opt.R_opt,
                    "R_opt_over_Rmin": opt.R_opt_over_Rmin,
                    "N_theo_total": ec.mccabe.N_total_exact,
                    "N_actual_trays": ec.N_actual_trays,
                    "diameter_m": ec.diameter_m,
                    "Q_reboiler_kw": ec.Q_reboiler_kw,
                    "capex_annual_usd_yr": ec.capex_annual_usd_yr,
                    "opex_annual_usd_yr": ec.opex_annual_usd_yr,
                    "tac_usd_yr": ec.tac_usd_yr,
                }
            )
        except Exception:
            # Skip thermodynamically infeasible grid points cleanly
            continue

    return pd.DataFrame(rows)


def run_standard_sensitivity_suite(
    vle: VLEModel,
    F: float,
    xF: float,
    xD: float,
    xB: float,
    q: float = 1.0,
    config: EconomicConfig = EconomicConfig(),
    n_points: int = 9,
    murphree_eff: float = 1.0,
) -> Dict[str, pd.DataFrame]:
    """Run the 3 core operating sweeps (xF, q, xD) plus steam-price economic sweep."""
    # Safe bounds respecting xB < xF < xD and any azeotrope
    xF_lo = max(xB + 0.05, xF - 0.15)
    xF_hi = min(xD - 0.08, xF + 0.15)
    xF_vals = np.linspace(xF_lo, xF_hi, n_points)

    q_vals = np.linspace(0.0, 1.4, n_points)  # Saturated vapor to subcooled liquid

    xD_max_safe = (vle.azeotrope.x_az - 0.025) if (vle.azeotrope and xF < vle.azeotrope.x_az) else 0.99
    xD_lo = max(xF + 0.12, xD - 0.08)
    xD_hi = min(xD_max_safe, xD + 0.05)
    if xD_hi <= xD_lo + 0.01:
        xD_lo = max(xF + 0.08, xD_max_safe - 0.10)
        xD_hi = xD_max_safe
    xD_vals = np.linspace(xD_lo, xD_hi, n_points)

    steam_vals = np.linspace(config.steam_cost_usd_gj * 0.6, config.steam_cost_usd_gj * 1.6, n_points)

    return {
        "xF": sweep_parameter(vle, "xF", xF_vals, F, xF, xD, xB, q, config, murphree_eff=murphree_eff),
        "q": sweep_parameter(vle, "q", q_vals, F, xF, xD, xB, q, config, murphree_eff=murphree_eff),
        "xD": sweep_parameter(vle, "xD", xD_vals, F, xF, xD, xB, q, config, murphree_eff=murphree_eff),
        "steam_cost_usd_gj": sweep_parameter(vle, "steam_cost_usd_gj", steam_vals, F, xF, xD, xB, q, config, murphree_eff=murphree_eff),
    }


def tornado_sensitivity(
    vle: VLEModel,
    F: float,
    xF: float,
    xD: float,
    xB: float,
    q: float = 1.0,
    config: EconomicConfig = EconomicConfig(),
    rel_perturbation: float = 0.20,
    murphree_eff: float = 1.0,
) -> pd.DataFrame:
    """Compute +/- perturbation tornado table ranked by impact on optimal TAC."""
    base = optimize_reflux_ratio(
        vle, F, xF, xD, xB, q, config, murphree_eff=murphree_eff, n_curve_points=25
    )
    base_tac = base.opt_continuous.tac_usd_yr

    xD_cap = (vle.azeotrope.x_az - 0.015) if (vle.azeotrope and xF < vle.azeotrope.x_az) else 0.992

    if murphree_eff < 1.0 - 1e-9:
        eff_case = (
            "Murphree Efficiency E_MV",
            "murphree_eff",
            max(0.40, murphree_eff * (1 - rel_perturbation)),
            min(1.0, murphree_eff * (1 + rel_perturbation)),
        )
    else:
        eff_case = (
            "Tray Efficiency E_o",
            "tray_efficiency",
            max(0.45, config.tray_efficiency * (1 - rel_perturbation)),
            min(1.0, config.tray_efficiency * (1 + rel_perturbation)),
        )

    cases = [
        ("Feed Flowrate F", "F", F * (1 - rel_perturbation), F * (1 + rel_perturbation)),
        ("Steam Price ($/GJ)", "steam_cost_usd_gj", config.steam_cost_usd_gj * (1 - rel_perturbation), config.steam_cost_usd_gj * (1 + rel_perturbation)),
        ("CEPCI (CAPEX Index)", "cepci", config.cepci * (1 - rel_perturbation), config.cepci * (1 + rel_perturbation)),
        eff_case,
        ("Feed Quality q", "q", max(0.0, q - 0.3), q + 0.3),
        ("Feed Composition xF", "xF", max(xB + 0.05, xF * (1 - rel_perturbation)), min(xD - 0.05, xF * (1 + rel_perturbation))),
        ("Distillate Purity xD", "xD", max(xF + 0.08, xD - 0.03), min(xD_cap, xD + 0.03)),
    ]

    rows = []
    for label, pname, v_lo, v_hi in cases:
        df_two = sweep_parameter(
            vle, pname, [v_lo, v_hi], F, xF, xD, xB, q, config, murphree_eff=murphree_eff
        )
        if len(df_two) < 2:
            continue
        tac_lo = float(df_two.iloc[0]["tac_usd_yr"])
        tac_hi = float(df_two.iloc[1]["tac_usd_yr"])
        pct_lo = 100.0 * (tac_lo - base_tac) / base_tac
        pct_hi = 100.0 * (tac_hi - base_tac) / base_tac
        rows.append(
            {
                "parameter": label,
                "low_val": v_lo,
                "high_val": v_hi,
                "tac_low_usd_yr": tac_lo,
                "tac_high_usd_yr": tac_hi,
                "pct_change_low": pct_lo,
                "pct_change_high": pct_hi,
                "swing_pct": abs(pct_hi - pct_lo),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("swing_pct", ascending=False).reset_index(drop=True)
    return out
