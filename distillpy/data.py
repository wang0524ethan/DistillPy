"""
Curated physical, thermodynamic, experimental VLE, and equipment-cost database
for DistillPy.

All constants are documented with explicit units, valid temperature/pressure
ranges, and primary literature sources:
- Antoine vapor-pressure constants: NIST Chemistry WebBook / Perry's Chemical
  Engineers' Handbook / DECHEMA Chemistry Data Series (log10(Psat/mmHg) = A - B/(T_C + C)).
- NRTL and Wilson binary interaction parameters: Gmehling, Onken et al.,
  DECHEMA Vapor-Liquid Equilibrium Data Collection (Vol. I); Smith, Van Ness &
  Abbott; DWSIM/DECHEMA databanks.
- Experimental isobaric VLE benchmark datasets (101.325 kPa):
  * Benzene-Toluene: Geankoplis, Transport Processes and Separation Process
    Principles (4th ed.), Table 11.1-1.
  * Ethanol-Water: Carey & Lewis (1932), Ind. Eng. Chem. 24(8), 882-883 /
    Perry's Chemical Engineers' Handbook (1 atm).
  * Methanol-Water: Gmehling & Onken, DECHEMA Vol. I, Part 1, p. 60 (1977).
  * Acetone-Water: Representative 101.325 kPa VLE compilation (DECHEMA Vol. I,
    Part 1b).
- Equipment bare-module cost correlations & utility prices: Turton, Bailie,
  Whiting, Shaeiwitz & Bhattacharyya, Analysis, Synthesis, and Design of
  Chemical Processes (4th/5th ed.), Appendix A (Tables A.1, A.4, A.6, Fig. A.19)
  and Table 8.3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

# Physical / conversion constants
R_GAS_J = 8.31446261815324       # J / (mol * K)
R_GAS_CAL = 1.98720425864083     # cal / (mol * K)
KPA_PER_MMHG = 101.325 / 760.0   # 0.1333223684 kPa / mmHg
MMHG_PER_KPA = 760.0 / 101.325   # 7.500616827 mmHg / kPa
P_ATM_KPA = 101.325              # kPa (1 atm)


@dataclass(frozen=True)
class Component:
    """Pure component physical and Antoine vapor-pressure properties.

    Antoine equation convention:
        log10(P_sat [mmHg]) = A - B / (T [deg C] + C)
    """

    name: str
    formula: str
    mw: float              # Molecular weight [g/mol]
    antoine_A: float       # [-]
    antoine_B: float       # [deg C]
    antoine_C: float       # [deg C]
    t_min_c: float         # Recommended lower temperature limit [deg C]
    t_max_c: float         # Recommended upper temperature limit [deg C]
    dh_vap_kj_mol: float   # Molar enthalpy of vaporization at normal Tb [kJ/mol]
    rho_l_kg_m3: float     # Liquid density near normal boiling point [kg/m^3]
    molar_vol_cm3: float   # Liquid molar volume at 25 deg C for Wilson eq. [cm^3/mol]
    sigma_mn_m: float      # Surface tension near normal boiling point [mN/m]
    source: str


@dataclass(frozen=True)
class NRTLParams:
    """Binary NRTL interaction parameters.

    Convention (component 1 = light key, component 2 = heavy key):
        tau_12 = b12 / (R * T_K),   tau_21 = b21 / (R * T_K)
        G_12   = exp(-alpha12 * tau_12),   G_21 = exp(-alpha12 * tau_21)
    where b12 = g12 - g22 [cal/mol], b21 = g21 - g11 [cal/mol].
    """

    b12_cal: float    # g12 - g22 [cal/mol]
    b21_cal: float    # g21 - g11 [cal/mol]
    alpha12: float    # Non-randomness parameter [-]
    source: str


@dataclass(frozen=True)
class WilsonParams:
    """Binary Wilson interaction parameters.

    Convention (component 1 = light key, component 2 = heavy key):
        Lambda_12 = (V2 / V1) * exp(-a12 / (R * T_K))
        Lambda_21 = (V1 / V2) * exp(-a21 / (R * T_K))
    where a12 = lambda12 - lambda11 [cal/mol], a21 = lambda21 - lambda22 [cal/mol].
    """

    a12_cal: float    # lambda12 - lambda11 [cal/mol]
    a21_cal: float    # lambda21 - lambda22 [cal/mol]
    source: str


@dataclass(frozen=True)
class BinarySystem:
    """Complete definition of a binary distillation mixture (comp1 = light key)."""

    key: str
    display_name: str
    comp1: Component
    comp2: Component
    default_model: str                 # "Raoult", "NRTL", or "Wilson"
    nrtl: Optional[NRTLParams]
    wilson: Optional[WilsonParams]
    # Default operating specs for quick demonstration
    default_xF: float
    default_xD: float
    default_xB: float
    default_q: float
    default_R_factor: float            # R / R_min
    description: str
    # Optional experimental isobaric VLE at 101.325 kPa: tuple of (T_C, x1, y1)
    exp_vle_1atm: Tuple[Tuple[float, float, float], ...] = ()
    exp_vle_source: str = ""


# ---------------------------------------------------------------------------
# Pure component library (NIST Chemistry WebBook / Perry's / DECHEMA)
# ---------------------------------------------------------------------------
COMPONENTS: Dict[str, Component] = {
    "Benzene": Component(
        name="Benzene",
        formula="C6H6",
        mw=78.11,
        antoine_A=6.90565,
        antoine_B=1211.033,
        antoine_C=220.790,
        t_min_c=8.0,
        t_max_c=103.0,
        dh_vap_kj_mol=30.72,
        rho_l_kg_m3=815.0,
        molar_vol_cm3=89.41,
        sigma_mn_m=21.2,
        source="NIST Chemistry WebBook / Geankoplis (4th ed.)",
    ),
    "Toluene": Component(
        name="Toluene",
        formula="C7H8",
        mw=92.14,
        antoine_A=6.95464,
        antoine_B=1344.800,
        antoine_C=219.482,
        t_min_c=6.0,
        t_max_c=137.0,
        dh_vap_kj_mol=33.18,
        rho_l_kg_m3=780.0,
        molar_vol_cm3=106.85,
        sigma_mn_m=18.4,
        source="NIST Chemistry WebBook / Geankoplis (4th ed.)",
    ),
    "Ethanol": Component(
        name="Ethanol",
        formula="C2H5OH",
        mw=46.07,
        antoine_A=8.11220,
        antoine_B=1592.864,
        antoine_C=226.184,
        t_min_c=20.0,
        t_max_c=93.0,
        dh_vap_kj_mol=38.56,
        rho_l_kg_m3=736.0,
        molar_vol_cm3=58.68,
        sigma_mn_m=17.5,
        source="DECHEMA / Perry's Chemical Engineers' Handbook",
    ),
    "Methanol": Component(
        name="Methanol",
        formula="CH3OH",
        mw=32.04,
        antoine_A=8.08097,
        antoine_B=1582.271,
        antoine_C=239.726,
        t_min_c=15.0,
        t_max_c=100.0,
        dh_vap_kj_mol=35.21,
        rho_l_kg_m3=750.0,
        molar_vol_cm3=40.73,
        sigma_mn_m=18.8,
        source="DECHEMA / NIST Chemistry WebBook",
    ),
    "Acetone": Component(
        name="Acetone",
        formula="C3H6O",
        mw=58.08,
        antoine_A=7.11714,
        antoine_B=1210.595,
        antoine_C=229.664,
        t_min_c=-13.0,
        t_max_c=80.0,
        dh_vap_kj_mol=29.10,
        rho_l_kg_m3=750.0,
        molar_vol_cm3=74.05,
        sigma_mn_m=19.2,
        source="DECHEMA / Perry's Chemical Engineers' Handbook",
    ),
    "Water": Component(
        name="Water",
        formula="H2O",
        mw=18.015,
        antoine_A=8.07131,
        antoine_B=1730.630,
        antoine_C=233.426,
        t_min_c=1.0,
        t_max_c=100.0,
        dh_vap_kj_mol=40.66,
        rho_l_kg_m3=958.0,
        molar_vol_cm3=18.07,
        sigma_mn_m=58.9,
        source="Perry's Chemical Engineers' Handbook / NIST WebBook",
    ),
}


# ---------------------------------------------------------------------------
# Experimental isobaric VLE benchmark tables at 101.325 kPa (1 atm)
# Format: (T_C, x1, y1)
# ---------------------------------------------------------------------------
EXP_VLE_BENZENE_TOLUENE: Tuple[Tuple[float, float, float], ...] = (
    (80.1, 1.000, 1.000),
    (85.0, 0.780, 0.900),
    (90.0, 0.581, 0.777),
    (95.0, 0.411, 0.632),
    (100.0, 0.258, 0.456),
    (105.0, 0.130, 0.261),
    (110.6, 0.000, 0.000),
)

EXP_VLE_ETHANOL_WATER: Tuple[Tuple[float, float, float], ...] = (
    (100.0, 0.0000, 0.0000),
    (95.5, 0.0190, 0.1700),
    (89.0, 0.0721, 0.3891),
    (86.7, 0.0966, 0.4375),
    (85.3, 0.1238, 0.4704),
    (84.1, 0.1661, 0.5089),
    (82.7, 0.2377, 0.5445),
    (82.3, 0.2608, 0.5580),
    (81.5, 0.3273, 0.5826),
    (80.7, 0.3965, 0.6122),
    (79.8, 0.5079, 0.6564),
    (79.7, 0.5198, 0.6599),
    (79.3, 0.5732, 0.6841),
    (78.74, 0.6763, 0.7385),
    (78.41, 0.7472, 0.7815),
    (78.15, 0.8943, 0.8943),
    (78.30, 1.0000, 1.0000),
)

EXP_VLE_METHANOL_WATER: Tuple[Tuple[float, float, float], ...] = (
    (100.0, 0.000, 0.000),
    (98.4, 0.012, 0.068),
    (95.1, 0.033, 0.188),
    (90.0, 0.074, 0.356),
    (86.9, 0.108, 0.440),
    (83.4, 0.164, 0.537),
    (79.1, 0.268, 0.648),
    (76.5, 0.352, 0.704),
    (74.2, 0.454, 0.760),
    (73.2, 0.502, 0.785),
    (70.9, 0.624, 0.835),
    (69.2, 0.717, 0.877),
    (68.1, 0.790, 0.910),
    (66.9, 0.857, 0.939),
    (65.7, 0.938, 0.971),
    (64.5, 1.000, 1.000),
)

EXP_VLE_ACETONE_WATER: Tuple[Tuple[float, float, float], ...] = (
    (100.0, 0.0000, 0.0000),
    (73.5, 0.0500, 0.6558),
    (67.2, 0.1000, 0.7440),
    (64.9, 0.1500, 0.7722),
    (63.7, 0.2000, 0.7864),
    (62.2, 0.3000, 0.8052),
    (60.9, 0.4000, 0.8218),
    (59.8, 0.5000, 0.8385),
    (58.8, 0.6000, 0.8557),
    (57.9, 0.7000, 0.8743),
    (57.1, 0.8000, 0.8968),
    (56.4, 0.9000, 0.9306),
    (56.1, 0.9500, 0.9577),
    (56.1, 1.0000, 1.0000),
)


# ---------------------------------------------------------------------------
# Curated binary systems
# ---------------------------------------------------------------------------
BINARY_SYSTEMS: Dict[str, BinarySystem] = {
    "Benzene-Toluene": BinarySystem(
        key="Benzene-Toluene",
        display_name="Benzene (1) – Toluene (2)",
        comp1=COMPONENTS["Benzene"],
        comp2=COMPONENTS["Toluene"],
        default_model="Raoult",
        nrtl=NRTLParams(
            b12_cal=0.0,
            b21_cal=0.0,
            alpha12=0.30,
            source="Ideal reference (b12 = b21 = 0 -> gamma = 1)",
        ),
        wilson=WilsonParams(
            a12_cal=0.0,
            a21_cal=0.0,
            source="Athermal reference (a12 = a21 = 0, slight molar-volume effect)",
        ),
        default_xF=0.50,
        default_xD=0.95,
        default_xB=0.05,
        default_q=1.0,
        default_R_factor=1.30,
        description="近理想二元系統，常作為教材基準（如 Geankoplis Ex. 11.4-1 / 11.4-2），適合對照 Raoult's Law 與 FUG 簡捷法。",
        exp_vle_1atm=EXP_VLE_BENZENE_TOLUENE,
        exp_vle_source="Geankoplis (4th ed.), Table 11.1-1 (101.32 kPa)",
    ),
    "Ethanol-Water": BinarySystem(
        key="Ethanol-Water",
        display_name="Ethanol (1) – Water (2)",
        comp1=COMPONENTS["Ethanol"],
        comp2=COMPONENTS["Water"],
        default_model="NRTL",
        nrtl=NRTLParams(
            b12_cal=-57.9601,
            b21_cal=1241.7396,
            alpha12=0.2937,
            source="DECHEMA / DWSIM Databank (Gmehling & Onken, Vol. I)",
        ),
        wilson=WilsonParams(
            a12_cal=325.0757,
            a21_cal=953.2792,
            source="Gmehling & Onken, DECHEMA VLE Data Collection, Vol. I, Part 1",
        ),
        default_xF=0.25,
        default_xD=0.82,
        default_xB=0.02,
        default_q=1.0,
        default_R_factor=1.30,
        description="強正偏差非理想系統，於 1 atm 下具有最低沸點共沸點（x ≈ 0.88–0.89, T ≈ 78.1°C）與高純度切點夾點（tangent pinch）。",
        exp_vle_1atm=EXP_VLE_ETHANOL_WATER,
        exp_vle_source="Carey & Lewis (1932), Ind. Eng. Chem. / Perry's Handbook (1 atm)",
    ),
    "Methanol-Water": BinarySystem(
        key="Methanol-Water",
        display_name="Methanol (1) – Water (2)",
        comp1=COMPONENTS["Methanol"],
        comp2=COMPONENTS["Water"],
        default_model="NRTL",
        nrtl=NRTLParams(
            b12_cal=-253.88,
            b21_cal=845.21,
            alpha12=0.2994,
            source="Gmehling & Onken, DECHEMA VLE Data Collection, Vol. I (1977)",
        ),
        wilson=WilsonParams(
            a12_cal=107.38,
            a21_cal=469.55,
            source="Gmehling & Onken, DECHEMA VLE Data Collection, Vol. I (1977)",
        ),
        default_xF=0.40,
        default_xD=0.95,
        default_xB=0.03,
        default_q=1.0,
        default_R_factor=1.30,
        description="中度非理想系統，於 1 atm 下無共沸點，可於全組成範圍比較 Raoult、Wilson 與 NRTL 設計差異。",
        exp_vle_1atm=EXP_VLE_METHANOL_WATER,
        exp_vle_source="Gmehling & Onken, DECHEMA Vol. I, p. 60 (1977, 1 atm)",
    ),
    "Acetone-Water": BinarySystem(
        key="Acetone-Water",
        display_name="Acetone (1) – Water (2)",
        comp1=COMPONENTS["Acetone"],
        comp2=COMPONENTS["Water"],
        default_model="NRTL",
        nrtl=NRTLParams(
            b12_cal=631.05,
            b21_cal=1197.41,
            alpha12=0.5343,
            source="Gmehling & Onken, DECHEMA VLE Data Collection, Vol. I",
        ),
        wilson=WilsonParams(
            a12_cal=291.27,
            a21_cal=1448.01,
            source="Gmehling & Onken, DECHEMA VLE Data Collection, Vol. I",
        ),
        default_xF=0.20,
        default_xD=0.92,
        default_xB=0.02,
        default_q=1.0,
        default_R_factor=1.30,
        description="強正偏差非理想系統，1 atm 下無共沸點，但高丙酮純度區會出現精餾切點夾點（tangent pinch）。",
        exp_vle_1atm=EXP_VLE_ACETONE_WATER,
        exp_vle_source="DECHEMA Vol. I, Part 1b representative 101.325 kPa VLE data",
    ),
}


# ---------------------------------------------------------------------------
# Turton et al. (4th/5th ed.) Equipment Cost & Utility Data (CEPCI_base = 397)
# ---------------------------------------------------------------------------
TURTON_CEPCI_BASE = 397.0     # Base year 2001 (Turton et al., Appendix A)
DEFAULT_CEPCI = 797.9         # 2023 annual average CEPCI

TURTON_EQUIPMENT: Dict[str, Dict[str, Any]] = {
    "vertical_vessel": {
        "K1": 3.4974,
        "K2": 0.4485,
        "K3": 0.1074,
        "A_min": 0.3,    # m^3 (vessel volume)
        "A_max": 520.0,  # m^3
        "B1": 2.25,
        "B2": 1.82,
        "F_M": {"CS": 1.0, "SS304": 3.1},
        "source": "Turton et al., Appendix A, Tables A.1 & A.4",
    },
    "sieve_tray": {
        "K1": 2.9949,
        "K2": 0.4465,
        "K3": 0.3961,
        "A_min": 0.07,   # m^2 (column cross-sectional area)
        "A_max": 12.3,   # m^2
        "F_BM": {"CS": 1.0, "SS304": 1.8},
        "source": "Turton et al., Appendix A, Tables A.1, A.6 & Fig. A.19",
    },
    "floating_head_hx": {
        "K1": 4.8306,
        "K2": -0.8509,
        "K3": 0.3187,
        "A_min": 10.0,   # m^2 (heat transfer area)
        "A_max": 1000.0, # m^2
        "B1": 1.63,
        "B2": 1.66,
        "F_M": {"CS": 1.0, "SS304": 2.73},
        "source": "Turton et al., Appendix A, Tables A.1 & A.4",
    },
    "kettle_reboiler": {
        "K1": 4.4646,
        "K2": -0.5277,
        "K3": 0.3955,
        "A_min": 10.0,   # m^2 (heat transfer area)
        "A_max": 100.0,  # m^2
        "B1": 1.63,
        "B2": 1.66,
        "F_M": {"CS": 1.0, "SS304": 2.73},
        "source": "Turton et al., Appendix A, Tables A.1 & A.4",
    },
}

TURTON_UTILITIES = {
    "cooling_water_usd_per_gj": 0.378,   # Turton Table 8.3 (30 -> 40/45 deg C)
    "chilled_water_usd_per_gj": 4.43,    # Turton Table 8.3 (5 -> 15 deg C refrigerated water)
    "lp_steam_usd_per_gj": 14.05,        # Turton Table 8.3 (LP steam, 5 barg, ~160 deg C)
    "hp_steam_usd_per_gj": 17.70,        # Turton Table 8.3 (HP steam, 41 barg, ~254 deg C)
    "cw_t_in_c": 30.0,
    "cw_t_out_c": 40.0,
    "chilled_t_in_c": 5.0,
    "chilled_t_out_c": 15.0,
    "lp_steam_t_c": 160.0,
    "hp_steam_t_c": 254.0,
    "U_condenser_w_m2k": 850.0,          # Typical organic vapor condenser [W/(m^2*K)]
    "U_reboiler_w_m2k": 1000.0,          # Typical kettle reboiler [W/(m^2*K)]
    "operating_hours_per_yr": 8000.0,
}


def get_system(name: str) -> BinarySystem:
    """Retrieve a curated binary system by key."""
    if name not in BINARY_SYSTEMS:
        valid = ", ".join(BINARY_SYSTEMS.keys())
        raise KeyError(f"Unknown binary system '{name}'. Available systems: {valid}")
    return BINARY_SYSTEMS[name]
