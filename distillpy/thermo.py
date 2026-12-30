"""
Thermodynamics & Vapor-Liquid Equilibrium (VLE) engine for DistillPy.

Implements:
- Antoine vapor-pressure equation and analytical normal/isobaric boiling points.
- Ideal solution (Raoult's Law) and non-ideal liquid activity-coefficient models:
  * NRTL (Non-Random Two-Liquid, Renon & Prausnitz, 1968)
  * Wilson (Wilson, 1964)
- Isobaric Bubble-T and Dew-T solvers via Brent root-finding (scipy.optimize.brentq).
- High-accuracy monotonic PCHIP equilibrium curve interpolation (y*(x), x*(y), T(x)).
- Automated homogeneous azeotrope detection & classification (min/max-boiling).
- Thermodynamic Gibbs-Duhem consistency check and experimental VLE error metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from distillpy.data import (
    BinarySystem,
    Component,
    KPA_PER_MMHG,
    MMHG_PER_KPA,
    P_ATM_KPA,
    R_GAS_CAL,
)

VLEModelName = Literal["Raoult", "NRTL", "Wilson"]


@dataclass(frozen=True)
class VLEState:
    """Single isobaric vapor-liquid equilibrium state point."""

    x1: float       # Liquid mole fraction of light key (comp 1) [-]
    y1: float       # Vapor mole fraction of light key (comp 1) [-]
    T_c: float      # Equilibrium temperature [deg C]
    P_kpa: float    # System pressure [kPa]
    gamma1: float   # Liquid activity coefficient of comp 1 [-]
    gamma2: float   # Liquid activity coefficient of comp 2 [-]
    K1: float       # Vapor-liquid distribution ratio y1/x1 [-]
    K2: float       # Vapor-liquid distribution ratio y2/x2 [-]
    alpha12: float  # Relative volatility K1/K2 [-]


@dataclass(frozen=True)
class AzeotropeResult:
    """Detected homogeneous binary azeotrope."""

    x_az: float          # Azeotropic mole fraction (x1 = y1) [-]
    T_az_c: float        # Azeotropic boiling temperature [deg C]
    az_type: str         # "minimum-boiling" or "maximum-boiling"


@dataclass(frozen=True)
class ValidationMetrics:
    """Quantitative error metrics comparing model predictions vs literature VLE data."""

    model_name: str
    system_name: str
    source: str
    n_points: int
    rmse_T_c: float
    mae_T_c: float
    max_err_T_c: float
    rmse_y: float
    mae_y: float
    max_err_y: float
    comparison_df: pd.DataFrame


def antoine_psat_kpa(comp: Component, T_c: float) -> float:
    """Compute pure-component saturation vapor pressure in kPa via Antoine equation.

    log10(P_sat [mmHg]) = A - B / (T [deg C] + C)
    """
    denom = T_c + comp.antoine_C
    if denom <= 0.0:
        raise ValueError(
            f"Temperature {T_c:.2f} C violates Antoine asymptote (T + C <= 0) for {comp.name}."
        )
    p_mmhg = 10.0 ** (comp.antoine_A - comp.antoine_B / denom)
    return float(p_mmhg * KPA_PER_MMHG)


def boiling_point_c(comp: Component, P_kpa: float = P_ATM_KPA) -> float:
    """Analytically invert the Antoine equation for pure boiling point [deg C]."""
    if P_kpa <= 0.0:
        raise ValueError("Pressure must be strictly positive.")
    p_mmhg = P_kpa * MMHG_PER_KPA
    log_p = np.log10(p_mmhg)
    if comp.antoine_A - log_p <= 0.0:
        raise ValueError(f"Pressure {P_kpa:.2f} kPa exceeds Antoine range for {comp.name}.")
    return float(comp.antoine_B / (comp.antoine_A - log_p) - comp.antoine_C)


class VLEModel:
    """Isobaric binary Vapor-Liquid Equilibrium solver.

    Uses Modified Raoult's Law (ideal vapor phase, non-ideal liquid phase):
        y_i * P = x_i * gamma_i(x, T) * P_i^sat(T)
    """

    def __init__(
        self,
        system: BinarySystem,
        model: Optional[VLEModelName] = None,
        P_kpa: float = P_ATM_KPA,
        n_grid: int = 201,
    ) -> None:
        if P_kpa <= 0.0:
            raise ValueError("Pressure P_kpa must be positive.")
        self.system = system
        self.model: VLEModelName = model or system.default_model  # type: ignore[assignment]
        if self.model not in ("Raoult", "NRTL", "Wilson"):
            raise ValueError(f"Unsupported VLE model '{self.model}'. Use Raoult, NRTL, or Wilson.")
        if self.model == "NRTL" and system.nrtl is None:
            raise ValueError(f"System '{system.key}' does not have NRTL parameters.")
        if self.model == "Wilson" and system.wilson is None:
            raise ValueError(f"System '{system.key}' does not have Wilson parameters.")

        self.P_kpa = float(P_kpa)
        self.Tb1_c = boiling_point_c(system.comp1, self.P_kpa)
        self.Tb2_c = boiling_point_c(system.comp2, self.P_kpa)
        self._n_grid = n_grid

        # Precompute high-resolution exact isobaric VLE table for fast interpolation
        self._grid_df = self._build_grid(n_grid)
        self._y_of_x = PchipInterpolator(self._grid_df["x1"].to_numpy(), self._grid_df["y1"].to_numpy())
        self._T_of_x = PchipInterpolator(self._grid_df["x1"].to_numpy(), self._grid_df["T_c"].to_numpy())
        # Check if y(x) is strictly increasing to build inverse interpolator x*(y)
        y_vals = self._grid_df["y1"].to_numpy()
        self._y_monotonic = bool(np.all(np.diff(y_vals) > 0.0))
        self._x_of_y = (
            PchipInterpolator(y_vals, self._grid_df["x1"].to_numpy())
            if self._y_monotonic
            else None
        )
        self._azeotrope: Optional[AzeotropeResult] = self._find_azeotrope()

    # ------------------------------------------------------------------
    # Activity coefficient models
    # ------------------------------------------------------------------
    def activity_coefficients(self, x1: float, T_c: float) -> Tuple[float, float]:
        """Compute liquid-phase activity coefficients (gamma1, gamma2) at (x1, T_c)."""
        x1 = float(np.clip(x1, 0.0, 1.0))
        x2 = 1.0 - x1

        if self.model == "Raoult":
            return 1.0, 1.0

        T_k = T_c + 273.15
        if T_k <= 0.0:
            raise ValueError(f"Absolute temperature must be positive (got T_c={T_c}).")

        if self.model == "NRTL":
            assert self.system.nrtl is not None
            p = self.system.nrtl
            tau12 = p.b12_cal / (R_GAS_CAL * T_k)
            tau21 = p.b21_cal / (R_GAS_CAL * T_k)
            G12 = float(np.exp(-p.alpha12 * tau12))
            G21 = float(np.exp(-p.alpha12 * tau21))

            denom1 = x1 + x2 * G21
            denom2 = x2 + x1 * G12
            ln_g1 = (x2 ** 2) * (
                tau21 * (G21 / denom1) ** 2 + (tau12 * G12) / (denom2 ** 2)
            )
            ln_g2 = (x1 ** 2) * (
                tau12 * (G12 / denom2) ** 2 + (tau21 * G21) / (denom1 ** 2)
            )
            return float(np.exp(ln_g1)), float(np.exp(ln_g2))

        # Wilson model
        assert self.system.wilson is not None
        p_w = self.system.wilson
        V1 = self.system.comp1.molar_vol_cm3
        V2 = self.system.comp2.molar_vol_cm3
        L12 = (V2 / V1) * float(np.exp(-p_w.a12_cal / (R_GAS_CAL * T_k)))
        L21 = (V1 / V2) * float(np.exp(-p_w.a21_cal / (R_GAS_CAL * T_k)))

        d1 = x1 + L12 * x2
        d2 = x2 + L21 * x1
        common = L12 / d1 - L21 / d2
        ln_g1 = -np.log(d1) + x2 * common
        ln_g2 = -np.log(d2) - x1 * common
        return float(np.exp(ln_g1)), float(np.exp(ln_g2))

    # ------------------------------------------------------------------
    # Exact isobaric bubble-point & dew-point solvers
    # ------------------------------------------------------------------
    def _bubble_residual(self, T_c: float, x1: float) -> float:
        g1, g2 = self.activity_coefficients(x1, T_c)
        p1 = antoine_psat_kpa(self.system.comp1, T_c)
        p2 = antoine_psat_kpa(self.system.comp2, T_c)
        return x1 * g1 * p1 + (1.0 - x1) * g2 * p2 - self.P_kpa

    def bubble_point(self, x1: float) -> VLEState:
        """Solve exact isobaric bubble-point temperature and vapor composition via brentq."""
        x1 = float(np.clip(x1, 0.0, 1.0))
        t_low = min(self.Tb1_c, self.Tb2_c) - 15.0
        t_high = max(self.Tb1_c, self.Tb2_c) + 15.0
        # Ensure valid Antoine asymptote margin
        min_safe = max(-self.system.comp1.antoine_C, -self.system.comp2.antoine_C) + 5.0
        t_low = max(t_low, min_safe)

        # Expand bracket safely if strong azeotrope pushes boiling point outside
        while self._bubble_residual(t_low, x1) > 0.0 and t_low > min_safe + 1.0:
            t_low = max(min_safe + 1.0, t_low - 15.0)
        while self._bubble_residual(t_high, x1) < 0.0:
            t_high += 15.0

        T_c = float(brentq(self._bubble_residual, t_low, t_high, args=(x1,), xtol=1e-10, rtol=1e-10))
        g1, g2 = self.activity_coefficients(x1, T_c)
        p1 = antoine_psat_kpa(self.system.comp1, T_c)
        p2 = antoine_psat_kpa(self.system.comp2, T_c)

        K1 = g1 * p1 / self.P_kpa
        K2 = g2 * p2 / self.P_kpa
        y1 = float(np.clip(x1 * K1, 0.0, 1.0))
        alpha12 = float(K1 / K2) if K2 > 0 else float("inf")

        return VLEState(
            x1=x1,
            y1=y1,
            T_c=T_c,
            P_kpa=self.P_kpa,
            gamma1=g1,
            gamma2=g2,
            K1=K1,
            K2=K2,
            alpha12=alpha12,
        )

    def dew_point(self, y1: float) -> VLEState:
        """Solve exact isobaric dew-point temperature and liquid composition via brentq."""
        y1 = float(np.clip(y1, 0.0, 1.0))
        if y1 <= 0.0:
            return self.bubble_point(0.0)
        if y1 >= 1.0:
            return self.bubble_point(1.0)

        if self.model == "Raoult":
            # Direct 1D root solve for ideal dew point
            def dew_resid(T_c: float) -> float:
                p1 = antoine_psat_kpa(self.system.comp1, T_c)
                p2 = antoine_psat_kpa(self.system.comp2, T_c)
                return y1 * self.P_kpa / p1 + (1.0 - y1) * self.P_kpa / p2 - 1.0

            t_low = min(self.Tb1_c, self.Tb2_c) - 10.0
            t_high = max(self.Tb1_c, self.Tb2_c) + 10.0
            T_c = float(brentq(dew_resid, t_low, t_high, xtol=1e-10, rtol=1e-10))
            p1 = antoine_psat_kpa(self.system.comp1, T_c)
            p2 = antoine_psat_kpa(self.system.comp2, T_c)
            K1 = p1 / self.P_kpa
            K2 = p2 / self.P_kpa
            x1 = float(np.clip(y1 / K1, 0.0, 1.0))
            return VLEState(
                x1=x1, y1=y1, T_c=T_c, P_kpa=self.P_kpa,
                gamma1=1.0, gamma2=1.0, K1=K1, K2=K2, alpha12=K1 / K2,
            )

        # General non-ideal dew-T: invert exact bubble_point(x1).y1 == y1 via brentq
        x_sol = float(
            brentq(lambda x: self.bubble_point(x).y1 - y1, 0.0, 1.0, xtol=1e-10, rtol=1e-10)
        )
        return self.bubble_point(x_sol)

    # ------------------------------------------------------------------
    # Fast interpolated evaluation & exact curve generation
    # ------------------------------------------------------------------
    def _build_grid(self, n_grid: int) -> pd.DataFrame:
        xs = np.linspace(0.0, 1.0, n_grid)
        rows = []
        for x in xs:
            st = self.bubble_point(float(x))
            rows.append(
                {
                    "x1": st.x1,
                    "y1": st.y1,
                    "T_c": st.T_c,
                    "gamma1": st.gamma1,
                    "gamma2": st.gamma2,
                    "K1": st.K1,
                    "K2": st.K2,
                    "alpha12": st.alpha12,
                }
            )
        return pd.DataFrame(rows)

    def y_eq(self, x1: float) -> float:
        """Equilibrium vapor mole fraction y1*(x1) using monotonic PCHIP curve."""
        x1 = float(np.clip(x1, 0.0, 1.0))
        return float(np.clip(self._y_of_x(x1), 0.0, 1.0))

    def y_eq_array(self, x1: np.ndarray) -> np.ndarray:
        """Vectorized equilibrium vapor mole fraction y1*(x1) for fast grid sweeps."""
        return np.clip(self._y_of_x(np.clip(x1, 0.0, 1.0)), 0.0, 1.0)

    def x_eq(self, y1: float) -> float:
        """Inverse equilibrium liquid mole fraction x1*(y1)."""
        y1 = float(np.clip(y1, 0.0, 1.0))
        if self._x_of_y is not None:
            return float(np.clip(self._x_of_y(y1), 0.0, 1.0))
        return self.dew_point(y1).x1

    def T_bubble(self, x1: float) -> float:
        """Bubble-point temperature T(x1) [deg C] using cached PCHIP curve."""
        return float(self._T_of_x(float(np.clip(x1, 0.0, 1.0))))

    def generate_curves(self, n_points: int = 101) -> pd.DataFrame:
        """Return a DataFrame of exact isobaric VLE curve points."""
        if n_points == self._n_grid:
            return self._grid_df.copy()
        return self._build_grid(n_points)

    # ------------------------------------------------------------------
    # Azeotrope detection
    # ------------------------------------------------------------------
    def _find_azeotrope(self) -> Optional[AzeotropeResult]:
        xs = self._grid_df["x1"].to_numpy()
        diffs = self._grid_df["y1"].to_numpy() - xs
        # Search strictly interior intervals (avoiding endpoints x=0 and x=1)
        for i in range(1, len(xs) - 2):
            if diffs[i] == 0.0:
                x_az = float(xs[i])
                st = self.bubble_point(x_az)
                az_type = (
                    "minimum-boiling"
                    if st.T_c < min(self.Tb1_c, self.Tb2_c)
                    else "maximum-boiling"
                )
                return AzeotropeResult(x_az=x_az, T_az_c=st.T_c, az_type=az_type)
            if diffs[i] * diffs[i + 1] < 0.0:
                x_az = float(
                    brentq(
                        lambda x: self.bubble_point(x).y1 - x,
                        float(xs[i]),
                        float(xs[i + 1]),
                        xtol=1e-10,
                    )
                )
                st = self.bubble_point(x_az)
                az_type = (
                    "minimum-boiling"
                    if st.T_c < min(self.Tb1_c, self.Tb2_c)
                    else "maximum-boiling"
                )
                return AzeotropeResult(x_az=x_az, T_az_c=st.T_c, az_type=az_type)
        return None

    @property
    def azeotrope(self) -> Optional[AzeotropeResult]:
        """Detected homogeneous azeotrope, or None if zeotropic at this pressure."""
        return self._azeotrope

    # ------------------------------------------------------------------
    # Thermodynamic verification & literature benchmarking
    # ------------------------------------------------------------------
    def gibbs_duhem_max_residual(self, T_c: Optional[float] = None, n_points: int = 41) -> float:
        """Numerically verify isothermal Gibbs-Duhem equation:
            x1 * d(ln gamma1)/dx1 + x2 * d(ln gamma2)/dx1 = 0
        Returns the maximum absolute residual over interior compositions.
        """
        T_eval = T_c if T_c is not None else 0.5 * (self.Tb1_c + self.Tb2_c)
        dx = 1e-6
        xs = np.linspace(0.05, 0.95, n_points)
        max_res = 0.0
        for x in xs:
            g1_p, g2_p = self.activity_coefficients(float(x + dx), T_eval)
            g1_m, g2_m = self.activity_coefficients(float(x - dx), T_eval)
            dln_g1 = (np.log(g1_p) - np.log(g1_m)) / (2.0 * dx)
            dln_g2 = (np.log(g2_p) - np.log(g2_m)) / (2.0 * dx)
            res = abs(x * dln_g1 + (1.0 - x) * dln_g2)
            max_res = max(max_res, float(res))
        return max_res

    def evaluate_against_experimental(
        self, allow_pressure_mismatch: bool = False
    ) -> Optional[ValidationMetrics]:
        """Quantify RMSE / MAE against curated 101.325 kPa experimental VLE data.

        Returns None if the system has no 1 atm dataset or if operating pressure
        differs from 101.325 kPa by more than 2.0 kPa (unless `allow_pressure_mismatch`).
        """
        if not self.system.exp_vle_1atm:
            return None
        if not allow_pressure_mismatch and abs(self.P_kpa - P_ATM_KPA) > 2.0:
            return None
        rows = []
        for T_exp, x_exp, y_exp in self.system.exp_vle_1atm:
            st = self.bubble_point(x_exp)
            rows.append(
                {
                    "x1_exp": x_exp,
                    "T_exp_c": T_exp,
                    "T_calc_c": st.T_c,
                    "err_T_c": st.T_c - T_exp,
                    "y1_exp": y_exp,
                    "y1_calc": st.y1,
                    "err_y1": st.y1 - y_exp,
                }
            )
        df = pd.DataFrame(rows)
        # Evaluate error over interior mixture points (0 < x < 1) for rigorous VLE check
        interior = df[(df["x1_exp"] > 0.0) & (df["x1_exp"] < 1.0)]
        err_T = interior["err_T_c"].to_numpy()
        err_y = interior["err_y1"].to_numpy()

        return ValidationMetrics(
            model_name=self.model,
            system_name=self.system.key,
            source=self.system.exp_vle_source,
            n_points=len(interior),
            rmse_T_c=float(np.sqrt(np.mean(err_T ** 2))),
            mae_T_c=float(np.mean(np.abs(err_T))),
            max_err_T_c=float(np.max(np.abs(err_T))),
            rmse_y=float(np.sqrt(np.mean(err_y ** 2))),
            mae_y=float(np.mean(np.abs(err_y))),
            max_err_y=float(np.max(np.abs(err_y))),
            comparison_df=df,
        )
