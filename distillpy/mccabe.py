"""
McCabe-Thiele stage-by-stage binary distillation design engine for DistillPy.

Implements:
- Overall and component material balance with explicit closure verification.
- Exact feed q-line handling across all five thermal states (q < 0, q = 0,
  0 < q < 1, q = 1, q > 1) via singularity-free 2x2 intersection.
- Rigorous minimum reflux ratio (R_min) solver supporting BOTH feed-line pinch
  AND non-ideal tangent pinch (rectifying or stripping section).
- Azeotrope boundary feasibility guard (prevents crossing distillation boundary).
- Total reflux minimum stages (N_min) via direct equilibrium stepping.
- Stage-by-stage stepping with fractional last stage, optimal feed tray location,
  and optional Murphree vapor tray efficiency (E_MV).

Key Physical Assumptions (Constant Molar Overflow, CMO):
- Steady-state, adiabatic column, negligible pressure drop across trays.
- Equal molar enthalpies of vaporization in each section (constant L, V, L_bar, V_bar).
- Total condenser (saturated liquid reflux, 0 equilibrium stages).
- Partial reboiler (1 equilibrium stage).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from distillpy.thermo import VLEModel


class InfeasibleSeparationError(ValueError):
    """Raised when target specifications violate thermodynamic feasibility."""


@dataclass(frozen=True)
class PinchResult:
    """Minimum reflux ratio and pinch-point diagnostic details."""

    R_min: float            # True global minimum reflux ratio [-]
    R_min_feed: float       # Naive feed-pinch reflux ratio (for comparison) [-]
    pinch_type: str         # "Feed Pinch", "Rectifying Tangent Pinch", or "Stripping Tangent Pinch"
    x_pinch: float          # Liquid composition at pinch point [-]
    y_pinch: float          # Vapor composition at pinch point [-]
    x_q_eq: float           # Intersection of q-line with equilibrium curve [-]
    y_q_eq: float           # Equilibrium y at x_q_eq [-]


@dataclass(frozen=True)
class McCabeResult:
    """Complete McCabe-Thiele distillation column design result."""

    # Operating inputs
    F: float                 # Feed molar flow rate [kmol/h]
    xF: float                # Feed light-key mole fraction [-]
    xD: float                # Distillate light-key mole fraction [-]
    xB: float                # Bottoms light-key mole fraction [-]
    q: float                 # Feed thermal quality [-]
    R: float                 # Operating reflux ratio L/D [-]
    murphree_eff: float      # Murphree vapor efficiency E_MV (0, 1] [-]

    # Material balances [kmol/h]
    D: float                 # Distillate flow rate [kmol/h]
    B: float                 # Bottoms flow rate [kmol/h]
    L: float                 # Rectifying liquid flow rate [kmol/h]
    V: float                 # Rectifying vapor flow rate [kmol/h]
    L_bar: float             # Stripping liquid flow rate [kmol/h]
    V_bar: float             # Stripping vapor flow rate [kmol/h]
    mass_balance_err_total: float   # |F - (D + B)| [kmol/h]
    mass_balance_err_comp: float    # |F*xF - (D*xD + B*xB)| [kmol/h]

    # Limiting conditions & operating line geometry
    pinch: PinchResult
    R_over_Rmin: float       # R / R_min [-]
    N_min_total: float       # Exact total equilibrium stages at total reflux (incl. reboiler)
    x_int: float             # Rectifying/stripping/q-line intersection x [-]
    y_int: float             # Rectifying/stripping/q-line intersection y [-]

    # Stage counts
    N_total_exact: float     # Total stages including partial reboiler (fractional) [-]
    N_total_int: int         # Ceiling integer total stages including partial reboiler [-]
    N_trays_exact: float     # Column trays excluding partial reboiler (fractional) [-]
    N_trays_int: int         # Integer column trays excluding partial reboiler [-]
    feed_stage: int          # Optimal feed tray (1-indexed from top) [-]

    # Temperatures [deg C]
    T_condenser_c: float     # Overhead saturated liquid temperature at xD [deg C]
    T_reboiler_c: float      # Bottoms bubble-point temperature at xB [deg C]
    T_feed_bubble_c: float   # Feed bubble-point temperature at xF [deg C]

    # Detailed trajectories
    stage_table: pd.DataFrame
    staircase_x: np.ndarray
    staircase_y: np.ndarray


def feed_thermal_label(q: float) -> str:
    """Return human-readable feed thermal condition label from q value."""
    if q > 1.0 + 1e-9:
        return "Subcooled liquid (q > 1)"
    if abs(q - 1.0) <= 1e-9:
        return "Saturated liquid (q = 1)"
    if q > 1e-9:
        return "Two-phase mixture (0 < q < 1)"
    if abs(q) <= 1e-9:
        return "Saturated vapor (q = 0)"
    return "Superheated vapor (q < 0)"


def validate_specs(
    vle: VLEModel,
    F: float,
    xF: float,
    xD: float,
    xB: float,
    q: float,
    murphree_eff: float = 1.0,
) -> None:
    """Validate inputs and enforce thermodynamic azeotrope boundaries."""
    if F <= 0.0:
        raise ValueError(f"Feed flow rate F must be positive (got {F}).")
    if not (0.0 < xB < xF < xD < 1.0):
        raise ValueError(
            f"Compositions must satisfy 0 < xB < xF < xD < 1 "
            f"(got xB={xB}, xF={xF}, xD={xD})."
        )
    if not (0.0 < murphree_eff <= 1.0):
        raise ValueError(f"Murphree efficiency must be in (0, 1] (got {murphree_eff}).")

    az = vle.azeotrope
    if az is not None:
        if az.az_type == "minimum-boiling":
            if xF < az.x_az and xD >= az.x_az - 1e-4:
                raise InfeasibleSeparationError(
                    f"Target distillate purity xD = {xD:.4f} reaches or exceeds the "
                    f"minimum-boiling azeotrope at x_az = {az.x_az:.4f} "
                    f"(T_az = {az.T_az_c:.2f} °C). Conventional distillation cannot "
                    f"cross an azeotropic boundary; set xD < {az.x_az - 0.005:.3f}."
                )
            if xF > az.x_az and xB <= az.x_az + 1e-4:
                raise InfeasibleSeparationError(
                    f"Target bottoms composition xB = {xB:.4f} crosses the "
                    f"minimum-boiling azeotrope at x_az = {az.x_az:.4f}."
                )
        else:
            if xB < az.x_az < xD:
                raise InfeasibleSeparationError(
                    f"Specifications [xB={xB:.4f}, xD={xD:.4f}] cross the "
                    f"maximum-boiling azeotrope at x_az = {az.x_az:.4f}."
                )

    # Verify positive driving force y*(x) > x throughout [xB, xD]
    xs_check = np.linspace(xB, xD, 100)
    gaps = np.array([vle.y_eq(float(x)) - x for x in xs_check])
    if np.min(gaps) <= 1e-6:
        raise InfeasibleSeparationError(
            "Equilibrium curve touches or falls below the y = x diagonal within "
            f"[xB={xB:.4f}, xD={xD:.4f}]. Light-key overhead separation is infeasible."
        )


def material_balance(F: float, xF: float, xD: float, xB: float) -> Tuple[float, float, float, float]:
    """Solve overall & component balances: F = D + B, F*xF = D*xD + B*xB.

    Returns (D, B, err_total, err_comp).
    """
    D = F * (xF - xB) / (xD - xB)
    B = F - D
    err_total = abs(F - (D + B))
    err_comp = abs(F * xF - (D * xD + B * xB))
    return float(D), float(B), float(err_total), float(err_comp)


def operating_intersection(xF: float, xD: float, q: float, R: float) -> Tuple[float, float]:
    """Closed-form intersection (x_int, y_int) of rectifying line and q-line.

    Solves:
        R*x - (R + 1)*y = -xD
        q*x - (q - 1)*y =  xF
    Valid without singularity for ALL q in (-inf, +inf), including q = 1 and q = 0.
    """
    denom = R + q
    if denom <= 1e-12:
        raise ValueError(f"Invalid R + q = {denom:.4e} <= 0 (superheated feed requires higher R).")
    x_int = (xD * (q - 1.0) + xF * (R + 1.0)) / denom
    y_int = (q * xD + R * xF) / denom
    return float(x_int), float(y_int)


def operating_line_y(
    x: float,
    xF: float,
    xD: float,
    xB: float,
    q: float,
    R: float,
) -> float:
    """Evaluate piecewise operating line y_op(x) at given liquid composition x."""
    x_int, y_int = operating_intersection(xF, xD, q, R)
    if x >= x_int:
        return (R / (R + 1.0)) * x + xD / (R + 1.0)
    if abs(x_int - xB) < 1e-12:
        return xB
    slope_s = (y_int - xB) / (x_int - xB)
    return xB + slope_s * (x - xB)


def _min_clearance(
    vle: VLEModel,
    xF: float,
    xD: float,
    xB: float,
    q: float,
    R: float,
) -> Tuple[float, float]:
    """Compute minimum vertical gap min_x [y*(x) - y_op(x; R)] on (xB, xD).

    Returns (min_gap, x_at_min_gap).
    """
    x_int, y_int = operating_intersection(xF, xD, q, R)
    eps = 1e-6 * (xD - xB)
    x_lo = xB + eps
    x_hi = xD - eps

    # Dense grid including exact x_int (if inside domain)
    grid = np.linspace(x_lo, x_hi, 400)
    if x_lo < x_int < x_hi:
        grid = np.sort(np.append(grid, x_int))

    # Vectorized evaluation of y_op on grid
    y_eq_vals = vle.y_eq_array(grid)
    slope_r = R / (R + 1.0)
    intercept_r = xD / (R + 1.0)
    slope_s = (y_int - xB) / (x_int - xB) if abs(x_int - xB) > 1e-12 else 1.0
    y_op_vals = np.where(
        grid >= x_int,
        slope_r * grid + intercept_r,
        xB + slope_s * (grid - xB),
    )

    gaps = y_eq_vals - y_op_vals
    idx = int(np.argmin(gaps))
    best_gap = float(gaps[idx])
    best_x = float(grid[idx])

    # Local 1D refinement around the grid minimizer (within each smooth branch)
    def gap_fn(x: float) -> float:
        y_op = slope_r * x + intercept_r if x >= x_int else xB + slope_s * (x - xB)
        return vle.y_eq(x) - y_op

    left_b = float(grid[max(0, idx - 2)])
    right_b = float(grid[min(len(grid) - 1, idx + 2)])
    # Avoid straddling the kink at x_int during smooth refinement
    if left_b < x_int < right_b:
        res_l = minimize_scalar(gap_fn, bounds=(left_b, x_int), method="bounded")
        res_r = minimize_scalar(gap_fn, bounds=(x_int, right_b), method="bounded")
        for res in (res_l, res_r):
            if float(res.fun) < best_gap:
                best_gap = float(res.fun)
                best_x = float(res.x)
    elif right_b > left_b:
        res = minimize_scalar(gap_fn, bounds=(left_b, right_b), method="bounded")
        if float(res.fun) < best_gap:
            best_gap = float(res.fun)
            best_x = float(res.x)

    return best_gap, best_x


def compute_minimum_reflux(
    vle: VLEModel,
    F: float,
    xF: float,
    xD: float,
    xB: float,
    q: float,
) -> PinchResult:
    """Compute rigorous minimum reflux ratio R_min (including non-ideal tangent pinch).

    Because y_op(x; R) strictly decreases with R for all x in (xB, xD) whenever
    boilup V_bar > 0, the clearance g(R) = min_x [y*(x) - y_op(x; R)] is strictly
    increasing in R. Solving g(R) = 0 via brentq finds the exact global R_min,
    automatically capturing feed pinch, rectifying tangent pinch, and stripping
    tangent pinch for arbitrary non-ideal VLE curves and any feed thermal state q.
    """
    validate_specs(vle, F, xF, xD, xB, q)
    D, _, _, _ = material_balance(F, xF, xD, xB)

    # 1. Naive feed-pinch calculation: intersection of q-line with equilibrium curve
    #    q*x - (q - 1)*y*(x) - xF = 0
    def q_eq_resid(x: float) -> float:
        return q * x - (q - 1.0) * vle.y_eq(x) - xF

    if abs(q - 1.0) <= 1e-12:
        x_q_eq = xF
    else:
        # Search across [0, 1] (or [0, x_az] if azeotropic)
        x_upper = vle.azeotrope.x_az - 1e-6 if (vle.azeotrope and xF < vle.azeotrope.x_az) else 1.0
        fa = q_eq_resid(0.0)
        fb = q_eq_resid(x_upper)
        if fa * fb <= 0.0:
            x_q_eq = float(brentq(q_eq_resid, 0.0, x_upper, xtol=1e-10))
        else:
            x_q_eq = float(np.clip(xF, xB, xD))

    y_q_eq = vle.y_eq(x_q_eq)
    if y_q_eq > x_q_eq + 1e-12:
        R_min_feed = max(1e-6, (xD - y_q_eq) / (y_q_eq - x_q_eq))
    else:
        R_min_feed = 1.0

    # 2. Exact global R_min via monotonic clearance root finding
    #    Physical lower bound: V_bar = (R + 1)*D - (1 - q)*F > 0 and x_int > xB
    R_boilup_min = (1.0 - q) * F / D - 1.0
    # Ensure x_int > xB: (xD*(q-1) + xF*(R+1)) / (R + q) > xB => R*(xF - xB) > xB*q - xD*(q-1) - xF
    R_xint_min = (xB * q - xD * (q - 1.0) - xF) / (xF - xB)
    R_low = max(1e-6, R_boilup_min + 1e-5, R_xint_min + 1e-5, -q + 1e-5)

    # Check if clearance is already positive at R_low (extremely easy separation)
    gap_low, x_low = _min_clearance(vle, xF, xD, xB, q, R_low)
    if gap_low >= 0.0:
        R_min = R_low
        x_pinch = x_low
    else:
        R_high = max(R_low * 2.0 + 0.5, R_min_feed * 1.5 + 0.5)
        while _min_clearance(vle, xF, xD, xB, q, R_high)[0] <= 0.0:
            R_high *= 2.0
            if R_high > 1e5:
                raise InfeasibleSeparationError(
                    "Unable to find a finite minimum reflux ratio (R_min > 1e5). "
                    "Check proximity to an azeotrope or pinch boundary."
                )
        R_min = float(
            brentq(
                lambda r: _min_clearance(vle, xF, xD, xB, q, r)[0],
                R_low,
                R_high,
                xtol=1e-8,
                rtol=1e-8,
            )
        )
        _, x_pinch = _min_clearance(vle, xF, xD, xB, q, R_min)

    y_pinch = vle.y_eq(x_pinch)
    x_int_min, _ = operating_intersection(xF, xD, q, R_min)

    if abs(x_pinch - x_int_min) <= 0.008:
        pinch_type = "Feed Pinch"
    elif x_pinch > x_int_min:
        pinch_type = "Rectifying Tangent Pinch"
    else:
        pinch_type = "Stripping Tangent Pinch"

    return PinchResult(
        R_min=R_min,
        R_min_feed=float(R_min_feed),
        pinch_type=pinch_type,
        x_pinch=float(x_pinch),
        y_pinch=float(y_pinch),
        x_q_eq=float(x_q_eq),
        y_q_eq=float(y_q_eq),
    )


def compute_total_reflux_stages(
    vle: VLEModel,
    xD: float,
    xB: float,
    max_stages: int = 500,
) -> float:
    """Compute exact minimum equilibrium stages N_min at total reflux (y_op = x)."""
    y_curr = xD
    x_prev = xD
    for stage in range(1, max_stages + 1):
        x_next = vle.x_eq(y_curr)
        if x_next <= xB:
            frac = (x_prev - xB) / max(x_prev - x_next, 1e-12)
            return float((stage - 1) + np.clip(frac, 0.0, 1.0))
        x_prev = x_next
        y_curr = x_next
    raise RuntimeError(f"Total reflux stepping did not reach xB={xB} within {max_stages} stages.")


def design_column(
    vle: VLEModel,
    F: float,
    xF: float,
    xD: float,
    xB: float,
    q: float = 1.0,
    R: Optional[float] = None,
    R_factor: Optional[float] = None,
    murphree_eff: float = 1.0,
    max_stages: int = 400,
) -> McCabeResult:
    """Execute full McCabe-Thiele stage-by-stage binary column design.

    Specify either explicit reflux ratio `R` OR `R_factor` (= R / R_min).
    If neither is given, defaults to `R_factor = 1.3`.
    """
    validate_specs(vle, F, xF, xD, xB, q, murphree_eff)
    pinch = compute_minimum_reflux(vle, F, xF, xD, xB, q)

    if R is None:
        factor = 1.3 if R_factor is None else float(R_factor)
        if factor <= 1.0:
            raise ValueError(f"R_factor must be strictly > 1.0 (got {factor}).")
        R_use = pinch.R_min * factor
    else:
        R_use = float(R)
        if R_use <= pinch.R_min * (1.0 + 1e-6):
            raise InfeasibleSeparationError(
                f"Specified reflux ratio R = {R_use:.4f} is at or below "
                f"R_min = {pinch.R_min:.4f} ({pinch.pinch_type}). Increase R."
            )

    # Material balance & internal molar flow rates (CMO)
    D, B, err_tot, err_comp = material_balance(F, xF, xD, xB)
    L = R_use * D
    V = (R_use + 1.0) * D
    L_bar = L + q * F
    V_bar = V - (1.0 - q) * F

    x_int, y_int = operating_intersection(xF, xD, q, R_use)
    N_min_total = compute_total_reflux_stages(vle, xD, xB)

    # Stage-by-stage top-down stepping from (xD, xD) down to x <= xB
    stair_x: List[float] = [xD]
    stair_y: List[float] = [xD]
    stage_rows = []
    feed_stage: Optional[int] = None

    y_curr = xD
    x_prev = xD
    N_total_exact: Optional[float] = None

    for stage in range(1, max_stages + 1):
        # Solve horizontal step to equilibrium (or Murphree effective equilibrium) curve:
        # y_eff(x) = y_op(x) + E_MV * (y*(x) - y_op(x)) = y_curr
        if abs(murphree_eff - 1.0) <= 1e-12:
            x_next = vle.x_eq(y_curr)
        else:
            def eff_resid(x: float) -> float:
                y_op = operating_line_y(x, xF, xD, xB, q, R_use)
                return y_op + murphree_eff * (vle.y_eq(x) - y_op) - y_curr

            # Bracket between [0, x_prev]; fall back to exact x_eq if reboiler reached
            f_lo = eff_resid(0.0)
            f_hi = eff_resid(x_prev)
            if f_lo * f_hi <= 0.0:
                x_next = float(brentq(eff_resid, 0.0, x_prev, xtol=1e-10))
            else:
                x_next = vle.x_eq(y_curr)

        if x_next >= x_prev - 1e-12:
            raise InfeasibleSeparationError(
                f"Stage stepping pinched at stage {stage} (x = {x_prev:.5f}). "
                f"Increase reflux ratio above R = {R_use:.4f}."
            )

        # Horizontal segment: (x_prev, y_curr) -> (x_next, y_curr)
        stair_x.append(x_next)
        stair_y.append(y_curr)

        # Check feed stage transition (optimal feed tray minimizes stages)
        if feed_stage is None and x_next <= x_int:
            feed_stage = stage
            section = "Feed"
        elif feed_stage is None:
            section = "Rectifying"
        else:
            section = "Stripping"

        T_stage = vle.T_bubble(x_next)
        stage_rows.append(
            {
                "stage": stage,
                "section": section,
                "x_liquid": x_next,
                "y_vapor": y_curr,
                "T_c": T_stage,
            }
        )

        # Check termination (reached or crossed xB)
        if x_next <= xB:
            frac = (x_prev - xB) / max(x_prev - x_next, 1e-12)
            N_total_exact = float((stage - 1) + np.clip(frac, 0.0, 1.0))
            # Terminate vertical drop onto diagonal at (x_next, x_next)
            stair_x.append(x_next)
            stair_y.append(x_next)
            stage_rows[-1]["section"] = "Reboiler"
            break

        # Vertical drop to operating line
        y_next = operating_line_y(x_next, xF, xD, xB, q, R_use)
        stair_x.append(x_next)
        stair_y.append(y_next)

        x_prev = x_next
        y_curr = y_next

    if N_total_exact is None:
        raise InfeasibleSeparationError(
            f"Design exceeded maximum {max_stages} stages at R = {R_use:.4f} "
            f"(R/R_min = {R_use / pinch.R_min:.3f}). Increase reflux ratio."
        )

    N_total_int = int(np.ceil(N_total_exact - 1e-9))
    # Partial reboiler = 1 equilibrium stage
    N_trays_exact = max(0.0, N_total_exact - 1.0)
    N_trays_int = max(1, N_total_int - 1)
    if feed_stage is None:
        feed_stage = N_trays_int

    return McCabeResult(
        F=float(F),
        xF=float(xF),
        xD=float(xD),
        xB=float(xB),
        q=float(q),
        R=float(R_use),
        murphree_eff=float(murphree_eff),
        D=D,
        B=B,
        L=float(L),
        V=float(V),
        L_bar=float(L_bar),
        V_bar=float(V_bar),
        mass_balance_err_total=err_tot,
        mass_balance_err_comp=err_comp,
        pinch=pinch,
        R_over_Rmin=float(R_use / pinch.R_min),
        N_min_total=N_min_total,
        x_int=x_int,
        y_int=y_int,
        N_total_exact=N_total_exact,
        N_total_int=N_total_int,
        N_trays_exact=N_trays_exact,
        N_trays_int=N_trays_int,
        feed_stage=int(feed_stage),
        T_condenser_c=vle.T_bubble(xD),
        T_reboiler_c=vle.T_bubble(xB),
        T_feed_bubble_c=vle.T_bubble(xF),
        stage_table=pd.DataFrame(stage_rows),
        staircase_x=np.array(stair_x),
        staircase_y=np.array(stair_y),
    )
