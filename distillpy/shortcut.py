"""
Fenske-Underwood-Gilliland (FUG) & Kirkbride shortcut distillation module.

Provides rapid algebraic estimates of minimum stages (N_min), minimum reflux
ratio (R_min), theoretical stages (N_total), and feed-tray location under the
constant relative volatility assumption, together with automated comparison
and applicability diagnostics against the rigorous McCabe-Thiele solver.

References:
- Fenske, M. R. (1932), Ind. Eng. Chem. 24(5), 482-485.
- Underwood, A. J. V. (1948), Chem. Eng. Prog. 44(8), 603-614.
- Gilliland, E. R. (1940), Ind. Eng. Chem. 32(9), 1220-1223.
- Molokanov, Y. K. et al. (1972), Int. Chem. Eng. 12(2), 209-212.
- Eduljee, H. E. (1975), Hydrocarbon Processing 54(9), 120-122.
- Kirkbride, C. G. (1944), Petroleum Refiner 23(9), 321-336.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from distillpy.mccabe import McCabeResult, material_balance
from distillpy.thermo import VLEModel


@dataclass(frozen=True)
class FUGResult:
    """Results of Fenske-Underwood-Gilliland + Kirkbride shortcut design."""

    alpha_D: float              # Relative volatility at distillate xD [-]
    alpha_F: float              # Relative volatility at feed xF [-]
    alpha_B: float              # Relative volatility at bottoms xB [-]
    alpha_avg: float            # Geometric mean (alpha_D * alpha_F * alpha_B)^(1/3) [-]
    alpha_spread_ratio: float   # max(alpha) / min(alpha) across column [-]

    N_min_fenske: float         # Minimum total stages (Fenske) [-]
    theta_underwood: float      # Underwood root theta in (1, alpha_avg) [-]
    R_min_underwood: float      # Minimum reflux ratio (Underwood) [-]

    R_used: float               # Operating reflux ratio evaluated [-]
    gilliland_X: float          # (R - R_min) / (R + 1) [-]
    gilliland_Y_molokanov: float
    gilliland_Y_eduljee: float
    N_total_molokanov: float    # Total theoretical stages (Molokanov 1972) [-]
    N_total_eduljee: float      # Total theoretical stages (Eduljee 1975) [-]
    N_trays_molokanov: float    # Theoretical trays excluding partial reboiler [-]

    NR_over_NS_kirkbride: float # Ratio of rectifying to stripping trays [-]
    feed_stage_kirkbride: int   # Estimated optimal feed stage from top [-]

    is_applicable: bool         # True if constant-alpha assumption is reasonably valid
    warning_message: str        # Diagnostic explanation when non-ideal/azeotropic


@dataclass(frozen=True)
class MethodComparison:
    """Quantitative comparison between McCabe-Thiele and FUG shortcut design."""

    mccabe: McCabeResult
    fug: FUGResult
    rel_err_Nmin_pct: float
    rel_err_Rmin_pct: float
    rel_err_Ntotal_molokanov_pct: float
    rel_err_Ntotal_eduljee_pct: float
    diff_feed_stage: int


def gilliland_molokanov(X: float) -> float:
    """Molokanov (1972) analytical correlation for Gilliland curve."""
    if X <= 0.0:
        return 1.0
    if X >= 1.0:
        return 0.0
    exponent = ((1.0 + 54.4 * X) / (11.0 + 117.2 * X)) * ((X - 1.0) / np.sqrt(X))
    return float(1.0 - np.exp(exponent))


def gilliland_eduljee(X: float) -> float:
    """Eduljee (1975) simplified correlation for Gilliland curve."""
    if X <= 0.0:
        return 1.0
    if X >= 1.0:
        return 0.0
    return float(0.75 * (1.0 - X ** 0.5668))


def fug_shortcut_design(
    vle: VLEModel,
    F: float,
    xF: float,
    xD: float,
    xB: float,
    q: float = 1.0,
    R: Optional[float] = None,
    R_factor: float = 1.3,
) -> FUGResult:
    """Compute Fenske-Underwood-Gilliland + Kirkbride binary shortcut design."""
    if not (0.0 < xB < xF < xD < 1.0):
        raise ValueError("Compositions must satisfy 0 < xB < xF < xD < 1.")

    # Relative volatilities at top, feed, bottom
    alpha_D = vle.bubble_point(xD).alpha12
    alpha_F = vle.bubble_point(xF).alpha12
    alpha_B = vle.bubble_point(xB).alpha12

    alphas = [alpha_D, alpha_F, alpha_B]
    alpha_spread = max(alphas) / max(min(alphas), 1e-12)
    alpha_avg = float((alpha_D * alpha_F * alpha_B) ** (1.0 / 3.0))

    if alpha_avg <= 1.0 + 1e-6:
        raise ValueError(
            f"Geometric mean relative volatility alpha_avg = {alpha_avg:.4f} <= 1.0; "
            "FUG shortcut method cannot be applied."
        )

    # 1. Fenske minimum total equilibrium stages (including partial reboiler)
    sep_factor = (xD / (1.0 - xD)) * ((1.0 - xB) / xB)
    N_min = float(np.log(sep_factor) / np.log(alpha_avg))

    # 2. Underwood root theta in (1, alpha_avg) and minimum reflux ratio R_min
    def underwood_eq1(theta: float) -> float:
        return (alpha_avg * xF) / (alpha_avg - theta) + (1.0 - xF) / (1.0 - theta) - (1.0 - q)

    eps = 1e-7 * (alpha_avg - 1.0)
    theta = float(brentq(underwood_eq1, 1.0 + eps, alpha_avg - eps, xtol=1e-10, rtol=1e-10))
    R_min = float((alpha_avg * xD) / (alpha_avg - theta) + (1.0 - xD) / (1.0 - theta) - 1.0)
    R_min = max(1e-6, R_min)

    # Operating reflux ratio
    R_used = float(R) if R is not None else float(R_min * R_factor)

    # 3. Gilliland correlation (handle R <= R_min_underwood gracefully if non-ideal mismatch occurs)
    if R_used <= R_min:
        X = 0.0
        Y_m = 1.0
        Y_e = 1.0
        N_tot_m = float("inf")
        N_tot_e = float("inf")
    else:
        X = (R_used - R_min) / (R_used + 1.0)
        Y_m = gilliland_molokanov(X)
        Y_e = gilliland_eduljee(X)
        N_tot_m = float((N_min + Y_m) / max(1.0 - Y_m, 1e-12))
        N_tot_e = float((N_min + Y_e) / max(1.0 - Y_e, 1e-12))

    N_trays_m = max(0.0, N_tot_m - 1.0) if np.isfinite(N_tot_m) else float("inf")

    # 4. Kirkbride feed stage location
    D, B, _, _ = material_balance(F, xF, xD, xB)
    rhs = (B / D) * ((1.0 - xF) / xF) * ((xB / (1.0 - xD)) ** 2)
    NR_over_NS = float(rhs ** 0.206)
    if np.isfinite(N_trays_m):
        N_R = N_trays_m * (NR_over_NS / (1.0 + NR_over_NS))
        feed_stage_k = max(1, int(round(N_R)) + 1)
    else:
        feed_stage_k = -1

    # 5. Applicability assessment
    warnings = []
    if vle.azeotrope is not None:
        warnings.append(
            f"系統具共沸點 (x_az={vle.azeotrope.x_az:.3f})，相對揮發度隨組成劇烈變化。"
        )
    if alpha_spread > 1.35:
        warnings.append(
            f"塔頂/進料/塔底相對揮發度變化大 (alpha_D={alpha_D:.2f}, alpha_F={alpha_F:.2f}, "
            f"alpha_B={alpha_B:.2f}, max/min={alpha_spread:.2f})，固定相對揮發度假設將產生顯著誤差。"
        )
    if R_used <= R_min:
        warnings.append(
            f"指定 R={R_used:.3f} 小於 Underwood R_min={R_min:.3f}，Gilliland 無法計算。"
        )

    is_applicable = len(warnings) == 0
    warning_msg = (
        "固定相對揮發度假設良好（近理想系統），FUG 簡捷法可作為可靠獨立驗證。"
        if is_applicable
        else " ".join(warnings)
    )

    return FUGResult(
        alpha_D=float(alpha_D),
        alpha_F=float(alpha_F),
        alpha_B=float(alpha_B),
        alpha_avg=alpha_avg,
        alpha_spread_ratio=float(alpha_spread),
        N_min_fenske=N_min,
        theta_underwood=theta,
        R_min_underwood=R_min,
        R_used=R_used,
        gilliland_X=float(X),
        gilliland_Y_molokanov=float(Y_m),
        gilliland_Y_eduljee=float(Y_e),
        N_total_molokanov=N_tot_m,
        N_total_eduljee=N_tot_e,
        N_trays_molokanov=N_trays_m,
        NR_over_NS_kirkbride=NR_over_NS,
        feed_stage_kirkbride=feed_stage_k,
        is_applicable=is_applicable,
        warning_message=warning_msg,
    )


def compare_with_mccabe(vle: VLEModel, mccabe_res: McCabeResult) -> MethodComparison:
    """Evaluate FUG shortcut at the exact same operating reflux ratio R as McCabe-Thiele."""
    fug_res = fug_shortcut_design(
        vle=vle,
        F=mccabe_res.F,
        xF=mccabe_res.xF,
        xD=mccabe_res.xD,
        xB=mccabe_res.xB,
        q=mccabe_res.q,
        R=mccabe_res.R,
    )

    def pct_err(approx: float, ref: float) -> float:
        if not np.isfinite(approx) or abs(ref) < 1e-12:
            return float("nan")
        return float(100.0 * (approx - ref) / ref)

    return MethodComparison(
        mccabe=mccabe_res,
        fug=fug_res,
        rel_err_Nmin_pct=pct_err(fug_res.N_min_fenske, mccabe_res.N_min_total),
        rel_err_Rmin_pct=pct_err(fug_res.R_min_underwood, mccabe_res.pinch.R_min),
        rel_err_Ntotal_molokanov_pct=pct_err(fug_res.N_total_molokanov, mccabe_res.N_total_exact),
        rel_err_Ntotal_eduljee_pct=pct_err(fug_res.N_total_eduljee, mccabe_res.N_total_exact),
        diff_feed_stage=(
            fug_res.feed_stage_kirkbride - mccabe_res.feed_stage
            if fug_res.feed_stage_kirkbride > 0
            else 0
        ),
    )
