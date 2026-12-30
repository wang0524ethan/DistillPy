"""
DistillPy: Binary Distillation Design Tool with Non-ideal VLE and
Reflux-Ratio Economic Optimization.
"""

from distillpy.data import BINARY_SYSTEMS, BinarySystem, Component, get_system
from distillpy.economics import (
    ColumnEconomicsResult,
    EconomicConfig,
    OptimizationResult,
    evaluate_column_economics,
    optimize_reflux_ratio,
)
from distillpy.mccabe import (
    InfeasibleSeparationError,
    McCabeResult,
    PinchResult,
    compute_minimum_reflux,
    compute_total_reflux_stages,
    design_column,
    feed_thermal_label,
)
from distillpy.sensitivity import (
    run_standard_sensitivity_suite,
    sweep_parameter,
    tornado_sensitivity,
)
from distillpy.shortcut import (
    FUGResult,
    MethodComparison,
    compare_with_mccabe,
    fug_shortcut_design,
)
from distillpy.thermo import (
    AzeotropeResult,
    VLEModel,
    VLEState,
    ValidationMetrics,
    antoine_psat_kpa,
    boiling_point_c,
)

__version__ = "1.0.0"

__all__ = [
    "BINARY_SYSTEMS",
    "BinarySystem",
    "Component",
    "get_system",
    "VLEModel",
    "VLEState",
    "AzeotropeResult",
    "ValidationMetrics",
    "antoine_psat_kpa",
    "boiling_point_c",
    "InfeasibleSeparationError",
    "McCabeResult",
    "PinchResult",
    "compute_minimum_reflux",
    "compute_total_reflux_stages",
    "design_column",
    "feed_thermal_label",
    "FUGResult",
    "MethodComparison",
    "fug_shortcut_design",
    "compare_with_mccabe",
    "EconomicConfig",
    "ColumnEconomicsResult",
    "OptimizationResult",
    "evaluate_column_economics",
    "optimize_reflux_ratio",
    "sweep_parameter",
    "run_standard_sensitivity_suite",
    "tornado_sensitivity",
]
