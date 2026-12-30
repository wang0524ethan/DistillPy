"""
Distillation column sizing, Turton bare-module costing, and reflux-ratio
economic optimization module for DistillPy.

Implements:
- Column hydraulic diameter sizing via Fair's flooding velocity correlation
  (Souders-Brown equation with surface tension and tray-spacing scaling),
  evaluating both rectifying (top) and stripping (bottom) sections conservatively.
- Column height and vertical vessel volume sizing.
- Condenser and kettle-reboiler heat duty and heat-transfer area sizing (LMTD).
- Bare Module Cost (C_BM) and Total Module Cost (C_TM) via Turton et al.
  (Analysis, Synthesis, and Design of Chemical Processes, Appendix A,
  Tables A.1, A.4, A.6, Fig. A.19, CEPCI_base = 397), updated via CEPCI ratio
  and annualized with the Capital Recovery Factor (CRF).
- Annual utility operating cost (cooling water + low-pressure steam, Turton Table 8.3).
- Total Annualized Cost TAC(R) = Annualized CAPEX(R) + OPEX(R) minimization via
  scipy.optimize.minimize_scalar, benchmarked against the industrial heuristic
  R_opt / R_min in [1.2, 1.5].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from distillpy.data import (
    DEFAULT_CEPCI,
    R_GAS_J,
    TURTON_CEPCI_BASE,
    TURTON_EQUIPMENT,
    TURTON_UTILITIES,
)
from distillpy.mccabe import McCabeResult, compute_minimum_reflux, design_column
from distillpy.thermo import VLEModel

MaterialName = Literal["CS", "SS304"]

# Fair (1961) flooding capacity factor C_sb [m/s] at 24 in (0.6096 m) tray spacing
# and reference surface tension sigma = 20 mN/m, tabulated against flow parameter F_LV.
_FAIR_FLV = np.array([0.01, 0.02, 0.04, 0.06, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 1.00])
_FAIR_CSB_24IN = np.array([0.116, 0.113, 0.108, 0.103, 0.095, 0.084, 0.075, 0.061, 0.045, 0.034, 0.024])


@dataclass(frozen=True)
class EconomicConfig:
    """Design, costing, and financial parameters for column economic analysis."""

    tray_efficiency: float = 0.75        # Overall tray efficiency E_o (used when E_MV == 1) [-]
    tray_spacing_m: float = 0.6096       # Tray spacing (24 in = 0.6096 m) [m]
    extra_height_m: float = 3.0          # Top disengagement + bottom sump height [m]
    flood_fraction: float = 0.80         # Design fraction of flooding velocity [-]
    active_area_fraction: float = 0.88   # Active bubbling area / total column area [-]
    material: MaterialName = "CS"        # "CS" (Carbon Steel) or "SS304" (304 Stainless Steel)
    cepci: float = DEFAULT_CEPCI         # Target CEPCI (default 2023 annual = 797.9) [-]
    interest_rate: float = 0.10          # Annual discount / interest rate i [-]
    plant_life_yr: int = 10              # Equipment service life n [yr]
    operating_hours_yr: float = TURTON_UTILITIES["operating_hours_per_yr"]
    cw_cost_usd_gj: float = TURTON_UTILITIES["cooling_water_usd_per_gj"]
    steam_cost_usd_gj: float = TURTON_UTILITIES["lp_steam_usd_per_gj"]
    cw_t_in_c: float = TURTON_UTILITIES["cw_t_in_c"]
    cw_t_out_c: float = TURTON_UTILITIES["cw_t_out_c"]
    steam_t_c: float = TURTON_UTILITIES["lp_steam_t_c"]
    U_condenser: float = TURTON_UTILITIES["U_condenser_w_m2k"]
    U_reboiler: float = TURTON_UTILITIES["U_reboiler_w_m2k"]
    use_total_module_factor: bool = True # C_TM = 1.18 * sum(C_BM) per Turton Ch. 7

    @property
    def crf(self) -> float:
        """Capital Recovery Factor: i*(1+i)^n / ((1+i)^n - 1) [1/yr]."""
        i = self.interest_rate
        n = self.plant_life_yr
        if i <= 0.0:
            return 1.0 / n
        factor = (1.0 + i) ** n
        return float(i * factor / (factor - 1.0))


@dataclass(frozen=True)
class ColumnEconomicsResult:
    """Equipment sizing, capital cost, utility cost, and TAC at a single reflux ratio R."""

    mccabe: McCabeResult
    config: EconomicConfig

    # Sizing
    N_actual_trays: float        # Actual tray count used in sizing (continuous or integer) [-]
    N_actual_trays_int: int      # Ceiling integer actual trays [-]
    diameter_m: float            # Controlling column diameter D_c [m]
    diameter_top_m: float        # Rectifying section hydraulic diameter [m]
    diameter_bottom_m: float     # Stripping section hydraulic diameter [m]
    height_m: float              # Total column height H_c [m]
    vessel_volume_m3: float      # Cylindrical shell volume [m^3]
    cross_area_m2: float         # Column cross-sectional area [m^2]
    u_flood_ctrl_m_s: float      # Controlling flooding velocity [m/s]

    # Heat exchangers
    Q_condenser_kw: float        # Condenser heat duty [kW]
    Q_reboiler_kw: float         # Reboiler heat duty [kW]
    lmtd_condenser_k: float      # Condenser LMTD [K]
    lmtd_reboiler_k: float       # Reboiler LMTD [K]
    area_condenser_m2: float     # Condenser heat-transfer area [m^2]
    area_reboiler_m2: float      # Reboiler heat-transfer area [m^2]

    # Updated Bare Module Costs [USD, at target CEPCI]
    C_bm_vessel_usd: float
    C_bm_trays_usd: float
    C_bm_condenser_usd: float
    C_bm_reboiler_usd: float
    C_bm_total_usd: float
    C_tm_total_usd: float        # Total Module Cost (1.18 * C_bm_total if enabled) [USD]

    # Annualized costs [USD/yr]
    capex_annual_usd_yr: float
    cost_cw_usd_yr: float
    cost_steam_usd_yr: float
    opex_annual_usd_yr: float
    tac_usd_yr: float

    # Engineering validity notices (e.g., Turton size extrapolation)
    warnings: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class OptimizationResult:
    """Reflux-ratio economic optimization summary and full trade-off curve."""

    R_min: float
    R_opt: float
    R_opt_over_Rmin: float
    opt_continuous: ColumnEconomicsResult
    opt_integer: ColumnEconomicsResult
    curve_df: pd.DataFrame       # Sweep of R/R_min -> CAPEX, OPEX, TAC, N_trays, D_c, Q_R
    heuristic_band: Tuple[float, float] = (1.2, 1.5)

    @property
    def within_heuristic_band(self) -> bool:
        return self.heuristic_band[0] <= self.R_opt_over_Rmin <= self.heuristic_band[1]


def _fair_csb(f_lv: float, tray_spacing_m: float, sigma_mn_m: float) -> float:
    """Interpolate Fair's flooding factor C_sb [m/s] with spacing & surface tension scaling."""
    f_clamped = float(np.clip(f_lv, _FAIR_FLV[0], _FAIR_FLV[-1]))
    csb_24 = float(np.interp(np.log(f_clamped), np.log(_FAIR_FLV), _FAIR_CSB_24IN))
    spacing_factor = (tray_spacing_m / 0.6096) ** 0.5
    sigma_factor = (max(sigma_mn_m, 5.0) / 20.0) ** 0.2
    return float(csb_24 * spacing_factor * sigma_factor)


def _turton_cp0(equip_key: str, size_A: float, warnings: List[str]) -> float:
    """Evaluate Turton Appendix A Eq. (A.1) base purchased cost C_p^0 [USD, CEPCI=397].

    If `size_A` lies outside [A_min, A_max], applies six-tenths power-law scaling
    from the nearest valid bound and appends an explicit engineering warning.
    """
    spec = TURTON_EQUIPMENT[equip_key]
    K1, K2, K3 = spec["K1"], spec["K2"], spec["K3"]
    A_min, A_max = spec["A_min"], spec["A_max"]

    def raw_cost(a: float) -> float:
        la = np.log10(a)
        return float(10.0 ** (K1 + K2 * la + K3 * (la ** 2)))

    if size_A < A_min:
        warnings.append(
            f"{equip_key} size ({size_A:.2f}) < Turton lower bound ({A_min}); "
            "six-tenths scaling applied."
        )
        return float(raw_cost(A_min) * (max(size_A, 1e-3) / A_min) ** 0.6)
    if size_A > A_max:
        warnings.append(
            f"{equip_key} size ({size_A:.2f}) > Turton upper bound ({A_max}); "
            "six-tenths scaling applied."
        )
        return float(raw_cost(A_max) * (size_A / A_max) ** 0.6)
    return raw_cost(size_A)


def _tray_quantity_factor(N_trays: float) -> float:
    """Turton Appendix A tray quantity factor F_q (N >= 20 => 1.0)."""
    if N_trays >= 20.0:
        return 1.0
    n_eff = max(1.0, float(N_trays))
    ln10 = np.log10(n_eff)
    return float(10.0 ** (0.4771 + 0.08516 * ln10 - 0.3473 * (ln10 ** 2)))


def _vessel_pressure_factor(P_kpa: float, D_m: float) -> float:
    """Turton Eq. (A.2) pressure factor F_P for vertical process vessels."""
    P_barg = (P_kpa - 101.325) / 100.0
    if P_barg <= 0.0:
        # Near atmospheric or mild vacuum; >= 1.0 (deep vacuum would use 1.25)
        return 1.25 if P_barg < -0.5 else 1.0
    # ASME hoop stress equation (Turton Eq. A.2, CA = 0.00315 m, S*E = 944 bar, t_min = 0.0063 m)
    numerator = (P_barg + 1.0) * D_m
    denominator = 2.0 * (850.0 - 0.6 * (P_barg + 1.0))
    fp = (numerator / denominator + 0.00315) / 0.0063
    return float(max(1.0, fp))


def _section_diameter(
    vle: VLEModel,
    x_comp: float,
    T_c: float,
    L_kmol_h: float,
    V_kmol_h: float,
    config: EconomicConfig,
) -> Tuple[float, float]:
    """Compute hydraulic column diameter [m] and flooding velocity [m/s] for a section."""
    c1, c2 = vle.system.comp1, vle.system.comp2
    mw_mix = x_comp * c1.mw + (1.0 - x_comp) * c2.mw  # kg/kmol (= g/mol)
    w1 = (x_comp * c1.mw) / mw_mix
    rho_L = 1.0 / (w1 / c1.rho_l_kg_m3 + (1.0 - w1) / c2.rho_l_kg_m3)
    T_k = T_c + 273.15
    rho_V = (vle.P_kpa * 1000.0) * (mw_mix / 1000.0) / (R_GAS_J * T_k)  # kg/m^3
    sigma = x_comp * c1.sigma_mn_m + (1.0 - x_comp) * c2.sigma_mn_m

    V_safe = max(V_kmol_h, 1e-6)
    f_lv = (max(L_kmol_h, 0.0) / V_safe) * np.sqrt(rho_V / rho_L)
    csb = _fair_csb(f_lv, config.tray_spacing_m, sigma)
    u_flood = csb * np.sqrt(max(rho_L - rho_V, 1.0) / rho_V)

    mass_v_kg_s = V_safe * mw_mix / 3600.0
    vol_v_m3_s = mass_v_kg_s / rho_V
    area_net = vol_v_m3_s / (config.flood_fraction * u_flood)
    area_total = area_net / config.active_area_fraction
    diam = float(np.sqrt(4.0 * area_total / np.pi))
    return max(0.30, diam), float(u_flood)


def evaluate_column_economics(
    vle: VLEModel,
    mccabe_res: McCabeResult,
    config: EconomicConfig = EconomicConfig(),
    continuous_trays: bool = False,
) -> ColumnEconomicsResult:
    """Size equipment and compute CAPEX, OPEX, and TAC for a McCabe-Thiele design.

    Parameters
    ----------
    continuous_trays : bool
        If True, uses smooth continuous tray count N_trays_exact / E_o for
        gradient-free optimization; if False, rounds up to integer actual trays.
    """
    warnings: List[str] = []
    c1, c2 = vle.system.comp1, vle.system.comp2

    # 1. Actual tray count (avoid double-counting efficiency if Murphree E_MV < 1)
    if mccabe_res.murphree_eff < 1.0 - 1e-9:
        N_act_cont = max(1.0, mccabe_res.N_trays_exact)
    else:
        N_act_cont = max(1.0, mccabe_res.N_trays_exact / config.tray_efficiency)
    N_act_int = max(1, int(np.ceil(N_act_cont - 1e-9)))
    N_act_used = N_act_cont if continuous_trays else float(N_act_int)

    # 2. Hydraulic diameter (check both top and bottom sections)
    D_top, u_top = _section_diameter(
        vle, mccabe_res.xD, mccabe_res.T_condenser_c, mccabe_res.L, mccabe_res.V, config
    )
    D_bot, u_bot = _section_diameter(
        vle, mccabe_res.xB, mccabe_res.T_reboiler_c, mccabe_res.L_bar, mccabe_res.V_bar, config
    )
    if D_top >= D_bot:
        D_c, u_ctrl = D_top, u_top
    else:
        D_c, u_ctrl = D_bot, u_bot

    cross_area = float(0.25 * np.pi * (D_c ** 2))
    H_c = float(N_act_used * config.tray_spacing_m + config.extra_height_m)
    vessel_vol = float(cross_area * H_c)
    aspect_ratio = H_c / D_c
    if aspect_ratio > 30.0:
        warnings.append(
            f"Column aspect ratio H/D = {aspect_ratio:.1f} ({H_c:.1f} m / {D_c:.2f} m) "
            "exceeds typical mechanical limit (~20–30); consider higher R, packed column, or twin shells."
        )

    # 3. Condenser & Reboiler duties [kW] and heat-transfer areas [m^2]
    dh_D = mccabe_res.xD * c1.dh_vap_kj_mol + (1.0 - mccabe_res.xD) * c2.dh_vap_kj_mol
    dh_B = mccabe_res.xB * c1.dh_vap_kj_mol + (1.0 - mccabe_res.xB) * c2.dh_vap_kj_mol
    # kmol/h * kJ/mol (= MJ/kmol) -> MJ/h; divide by 3.6 -> kW (= kJ/s)
    Q_C_kw = float(mccabe_res.V * dh_D / 3.6)
    Q_R_kw = float(mccabe_res.V_bar * dh_B / 3.6)

    # Condenser LMTD & Second-Law utility selection
    cw_price_used = config.cw_cost_usd_gj
    dT1_c = mccabe_res.T_condenser_c - config.cw_t_out_c
    dT2_c = mccabe_res.T_condenser_c - config.cw_t_in_c
    if dT1_c < 5.0:
        # Cooling water (30->40 C) violates minimum 5 K approach; switch to chilled water (5->15 C)
        ch_in = TURTON_UTILITIES["chilled_t_in_c"]
        ch_out = TURTON_UTILITIES["chilled_t_out_c"]
        cw_price_used = TURTON_UTILITIES["chilled_water_usd_per_gj"]
        dT1_ch = mccabe_res.T_condenser_c - ch_out
        dT2_ch = mccabe_res.T_condenser_c - ch_in
        if dT1_ch <= 2.0:
            lmtd_C = 5.0
        elif abs(dT2_ch - dT1_ch) < 1e-6:
            lmtd_C = float(dT1_ch)
        else:
            lmtd_C = float((dT2_ch - dT1_ch) / np.log(dT2_ch / dT1_ch))
        warnings.append(
            f"Overhead T_D ({mccabe_res.T_condenser_c:.1f} °C) < cooling-water outlet + 5 K "
            f"({config.cw_t_out_c + 5.0:.1f} °C); switched to chilled water "
            f"(5→15 °C, ${cw_price_used:.2f}/GJ) to satisfy Second-Law ΔT_min."
        )
    elif abs(dT2_c - dT1_c) < 1e-6:
        lmtd_C = float(dT1_c)
    else:
        lmtd_C = float((dT2_c - dT1_c) / np.log(dT2_c / dT1_c))

    # Reboiler LMTD & Second-Law steam grade selection
    steam_price_used = config.steam_cost_usd_gj
    lmtd_R = float(config.steam_t_c - mccabe_res.T_reboiler_c)
    if lmtd_R < 10.0:
        hp_t = TURTON_UTILITIES["hp_steam_t_c"]
        steam_price_used = max(config.steam_cost_usd_gj, TURTON_UTILITIES["hp_steam_usd_per_gj"])
        lmtd_R = max(10.0, float(hp_t - mccabe_res.T_reboiler_c))
        warnings.append(
            f"Bottoms T_B ({mccabe_res.T_reboiler_c:.1f} °C) approaches LP steam "
            f"({config.steam_t_c:.1f} °C); upgraded to HP steam "
            f"({hp_t:.0f} °C, ${steam_price_used:.2f}/GJ)."
        )

    area_C = float((Q_C_kw * 1000.0) / (config.U_condenser * lmtd_C))
    area_R = float((Q_R_kw * 1000.0) / (config.U_reboiler * lmtd_R))

    # 4. Turton Bare Module Costs (updated to target CEPCI)
    cepci_ratio = config.cepci / TURTON_CEPCI_BASE
    mat = config.material

    # 4a. Vertical vessel shell
    cp0_v = _turton_cp0("vertical_vessel", vessel_vol, warnings)
    v_spec = TURTON_EQUIPMENT["vertical_vessel"]
    fp_v = _vessel_pressure_factor(vle.P_kpa, D_c)
    fbm_v = v_spec["B1"] + v_spec["B2"] * v_spec["F_M"][mat] * fp_v
    C_bm_vessel = float(cp0_v * fbm_v * cepci_ratio)

    # 4b. Sieve trays
    cp0_t = _turton_cp0("sieve_tray", cross_area, warnings)
    t_spec = TURTON_EQUIPMENT["sieve_tray"]
    fq_t = _tray_quantity_factor(N_act_used)
    C_bm_trays = float(cp0_t * N_act_used * t_spec["F_BM"][mat] * fq_t * cepci_ratio)

    # 4c. Floating-head condenser (F_P = 1.0 for P <= 5 barg)
    cp0_c = _turton_cp0("floating_head_hx", area_C, warnings)
    hx_spec = TURTON_EQUIPMENT["floating_head_hx"]
    fbm_c = hx_spec["B1"] + hx_spec["B2"] * hx_spec["F_M"][mat] * 1.0
    C_bm_cond = float(cp0_c * fbm_c * cepci_ratio)

    # 4d. Kettle reboiler
    cp0_r = _turton_cp0("kettle_reboiler", area_R, warnings)
    reb_spec = TURTON_EQUIPMENT["kettle_reboiler"]
    fbm_r = reb_spec["B1"] + reb_spec["B2"] * reb_spec["F_M"][mat] * 1.0
    C_bm_reb = float(cp0_r * fbm_r * cepci_ratio)

    C_bm_total = C_bm_vessel + C_bm_trays + C_bm_cond + C_bm_reb
    C_tm_total = 1.18 * C_bm_total if config.use_total_module_factor else C_bm_total
    capex_annual = float(C_tm_total * config.crf)

    # 5. Annual Utility Costs (OPEX)
    # Energy [GJ/yr] = Q [kW] * 3600 [s/h] * op_hours [h/yr] * 1e-6 [GJ/kJ]
    gj_factor = 3.6e-3 * config.operating_hours_yr
    cost_cw = float(Q_C_kw * gj_factor * cw_price_used)
    cost_steam = float(Q_R_kw * gj_factor * steam_price_used)
    opex_annual = cost_cw + cost_steam
    tac = capex_annual + opex_annual

    return ColumnEconomicsResult(
        mccabe=mccabe_res,
        config=config,
        N_actual_trays=float(N_act_used),
        N_actual_trays_int=N_act_int,
        diameter_m=float(D_c),
        diameter_top_m=float(D_top),
        diameter_bottom_m=float(D_bot),
        height_m=H_c,
        vessel_volume_m3=vessel_vol,
        cross_area_m2=cross_area,
        u_flood_ctrl_m_s=float(u_ctrl),
        Q_condenser_kw=Q_C_kw,
        Q_reboiler_kw=Q_R_kw,
        lmtd_condenser_k=lmtd_C,
        lmtd_reboiler_k=lmtd_R,
        area_condenser_m2=area_C,
        area_reboiler_m2=area_R,
        C_bm_vessel_usd=C_bm_vessel,
        C_bm_trays_usd=C_bm_trays,
        C_bm_condenser_usd=C_bm_cond,
        C_bm_reboiler_usd=C_bm_reb,
        C_bm_total_usd=float(C_bm_total),
        C_tm_total_usd=float(C_tm_total),
        capex_annual_usd_yr=capex_annual,
        cost_cw_usd_yr=cost_cw,
        cost_steam_usd_yr=cost_steam,
        opex_annual_usd_yr=float(opex_annual),
        tac_usd_yr=float(tac),
        warnings=tuple(warnings),
    )


def optimize_reflux_ratio(
    vle: VLEModel,
    F: float,
    xF: float,
    xD: float,
    xB: float,
    q: float = 1.0,
    config: EconomicConfig = EconomicConfig(),
    murphree_eff: float = 1.0,
    r_factor_bounds: Tuple[float, float] = (1.01, 2.5),
    n_curve_points: int = 45,
) -> OptimizationResult:
    """Find economically optimal reflux ratio R_opt minimizing TAC(R).

    Uses bounded Brent optimization (scipy.optimize.minimize_scalar) on the
    smooth continuous-tray TAC objective, then generates the full trade-off curve
    over R/R_min and evaluates the exact integer-tray design at R_opt.
    """
    pinch = compute_minimum_reflux(vle, F, xF, xD, xB, q)
    R_min = pinch.R_min

    def objective(r_factor: float) -> float:
        try:
            mc = design_column(
                vle, F, xF, xD, xB, q=q, R=R_min * r_factor, murphree_eff=murphree_eff
            )
            econ = evaluate_column_economics(vle, mc, config=config, continuous_trays=True)
            return econ.tac_usd_yr
        except Exception:
            return 1e18

    # Non-uniform grid: denser near R_min where N(R) rises sharply
    lo_b, hi_b = r_factor_bounds
    n1 = max(8, int(n_curve_points * 0.35))
    n2 = max(8, int(n_curve_points * 0.35))
    n3 = max(6, n_curve_points - n1 - n2)
    mid1 = min(lo_b + 0.14, hi_b)
    mid2 = min(1.50, hi_b)
    if mid1 < mid2 < hi_b:
        factors = np.concatenate(
            [
                np.linspace(lo_b, mid1, n1, endpoint=False),
                np.linspace(mid1, mid2, n2, endpoint=False),
                np.linspace(mid2, hi_b, n3),
            ]
        )
    else:
        factors = np.linspace(lo_b, hi_b, n_curve_points)
    rows = []
    for rf in factors:
        try:
            mc = design_column(vle, F, xF, xD, xB, q=q, R=R_min * float(rf), murphree_eff=murphree_eff)
            ec_cont = evaluate_column_economics(vle, mc, config=config, continuous_trays=True)
            ec_int = evaluate_column_economics(vle, mc, config=config, continuous_trays=False)
            rows.append(
                {
                    "R_over_Rmin": float(rf),
                    "R": float(mc.R),
                    "N_theo_total": mc.N_total_exact,
                    "N_actual_cont": ec_cont.N_actual_trays,
                    "N_actual_int": ec_int.N_actual_trays_int,
                    "diameter_m": ec_cont.diameter_m,
                    "height_m": ec_cont.height_m,
                    "Q_reboiler_kw": ec_cont.Q_reboiler_kw,
                    "capex_annual_usd_yr": ec_cont.capex_annual_usd_yr,
                    "opex_annual_usd_yr": ec_cont.opex_annual_usd_yr,
                    "tac_cont_usd_yr": ec_cont.tac_usd_yr,
                    "tac_int_usd_yr": ec_int.tac_usd_yr,
                }
            )
        except Exception:
            continue

    curve_df = pd.DataFrame(rows)
    if curve_df.empty:
        raise RuntimeError("Failed to evaluate any feasible reflux ratio along sweep range.")

    # Bracket around best grid point for exact bounded Brent minimization
    best_idx = int(curve_df["tac_cont_usd_yr"].idxmin())
    lo_idx = max(0, best_idx - 2)
    hi_idx = min(len(curve_df) - 1, best_idx + 2)
    b_lo = float(curve_df.loc[lo_idx, "R_over_Rmin"])
    b_hi = float(curve_df.loc[hi_idx, "R_over_Rmin"])
    if b_hi <= b_lo:
        b_lo, b_hi = r_factor_bounds

    res = minimize_scalar(objective, bounds=(b_lo, b_hi), method="bounded", options={"xatol": 1e-4})
    rf_opt = float(res.x)
    R_opt = float(R_min * rf_opt)

    mc_opt = design_column(vle, F, xF, xD, xB, q=q, R=R_opt, murphree_eff=murphree_eff)
    opt_cont = evaluate_column_economics(vle, mc_opt, config=config, continuous_trays=True)
    opt_int = evaluate_column_economics(vle, mc_opt, config=config, continuous_trays=False)

    return OptimizationResult(
        R_min=R_min,
        R_opt=R_opt,
        R_opt_over_Rmin=rf_opt,
        opt_continuous=opt_cont,
        opt_integer=opt_int,
        curve_df=curve_df,
    )
