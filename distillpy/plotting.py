"""
Publication-quality Matplotlib and interactive Plotly visualization routines
for DistillPy.

All Matplotlib figures use clean English axis labels and Unicode symbols so
they render reliably without missing CJK font warnings across platforms.
"""

from __future__ import annotations

import io
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from distillpy.economics import OptimizationResult
from distillpy.mccabe import McCabeResult, operating_line_y
from distillpy.thermo import VLEModel

# Consistent color palette (colorblind-friendly academic palette)
COLORS = {
    "navy": "#1F3864",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#475569",
    "light_gray": "#CBD5E1",
}


def fig_to_png_bytes(fig: plt.Figure, dpi: int = 200, close: bool = True) -> bytes:
    """Serialize a Matplotlib Figure to high-DPI PNG bytes and close it to prevent memory leaks."""
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
        buf.seek(0)
        return buf.getvalue()
    finally:
        if close:
            plt.close(fig)


def _apply_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CBD5E1",
        }
    )


# ===========================================================================
# 1. VLE Diagrams (T-x-y and x-y)
# ===========================================================================
def mpl_vle_diagram(
    vle: VLEModel,
    compare_models: Optional[List[VLEModel]] = None,
    show_experimental: bool = True,
) -> plt.Figure:
    """Create a 2-panel Matplotlib figure showing T-x-y and x-y VLE diagrams."""
    _apply_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    c1 = vle.system.comp1.name

    df = vle.generate_curves(101)
    # T-x-y panel
    ax1.plot(df["x1"], df["T_c"], color=COLORS["blue"], lw=2.2, label=f"{vle.model} Bubble (T-x)")
    ax1.plot(df["y1"], df["T_c"], color=COLORS["crimson"], lw=2.2, ls="--", label=f"{vle.model} Dew (T-y)")

    # x-y panel
    ax2.plot([0, 1], [0, 1], color=COLORS["slate"], lw=1.1, ls=":", label="y = x")
    ax2.plot(df["x1"], df["y1"], color=COLORS["blue"], lw=2.3, label=f"{vle.model} Equilibrium")

    # Optional comparison models
    alt_colors = [COLORS["teal"], COLORS["amber"], COLORS["purple"]]
    if compare_models:
        for idx, alt in enumerate(compare_models):
            if alt.model == vle.model:
                continue
            col = alt_colors[idx % len(alt_colors)]
            adf = alt.generate_curves(101)
            ax1.plot(adf["x1"], adf["T_c"], color=col, lw=1.4, ls="-.", alpha=0.85, label=f"{alt.model} T-x")
            ax2.plot(adf["x1"], adf["y1"], color=col, lw=1.6, ls="-.", alpha=0.85, label=f"{alt.model}")

    # Experimental overlay at 1 atm
    if show_experimental and vle.system.exp_vle_1atm and abs(vle.P_kpa - 101.325) < 2.0:
        exp_arr = np.array(vle.system.exp_vle_1atm)
        T_e, x_e, y_e = exp_arr[:, 0], exp_arr[:, 1], exp_arr[:, 2]
        ax1.scatter(x_e, T_e, s=28, facecolors="none", edgecolors="#111827", lw=1.2, zorder=5, label="Exp. T-x")
        ax1.scatter(y_e, T_e, s=26, marker="^", facecolors="none", edgecolors="#6B7280", lw=1.1, zorder=5, label="Exp. T-y")
        ax2.scatter(x_e, y_e, s=30, facecolors="none", edgecolors="#111827", lw=1.3, zorder=5, label="Exp. VLE (1 atm)")

    # Azeotrope marker
    if vle.azeotrope is not None:
        az = vle.azeotrope
        ax1.scatter([az.x_az], [az.T_az_c], s=75, marker="D", color=COLORS["amber"], edgecolor="black", zorder=6)
        ax1.annotate(
            f"Azeotrope\nx={az.x_az:.3f}, T={az.T_az_c:.2f}°C",
            xy=(az.x_az, az.T_az_c),
            xytext=(min(0.60, max(0.55, az.x_az - 0.28)), az.T_az_c + 7.2),
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="#FEF3C7", ec=COLORS["amber"]),
            arrowprops=dict(arrowstyle="->", color="#92400E", lw=1.1),
        )
        ax2.scatter([az.x_az], [az.x_az], s=75, marker="D", color=COLORS["amber"], edgecolor="black", zorder=6, label=f"Azeotrope (x={az.x_az:.3f})")

    ax1.set_title(f"T-x-y Diagram: {vle.system.display_name} ({vle.P_kpa:.1f} kPa)")
    ax1.set_xlabel(f"{c1} Mole Fraction, x₁ / y₁ [-]")
    ax1.set_ylabel("Temperature [°C]")
    ax1.set_xlim(0, 1)
    ax1.legend(fontsize=8, loc="best")

    ax2.set_title(f"x-y Equilibrium Diagram ({vle.model})")
    ax2.set_xlabel(f"Liquid Mole Fraction, x₁ ({c1}) [-]")
    ax2.set_ylabel(f"Vapor Mole Fraction, y₁ ({c1}) [-]")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_aspect("equal", adjustable="box")
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    return fig


def plotly_vle_diagram(
    vle: VLEModel,
    compare_models: Optional[List[VLEModel]] = None,
    show_experimental: bool = True,
) -> go.Figure:
    """Create an interactive 2-panel Plotly T-x-y and x-y diagram."""
    c1 = vle.system.comp1.name
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"T-x-y Diagram ({vle.P_kpa:.1f} kPa)",
            f"x-y Equilibrium Diagram ({vle.model})",
        ),
        horizontal_spacing=0.10,
    )
    df = vle.generate_curves(101)
    fig.add_trace(
        go.Scatter(x=df["x1"], y=df["T_c"], name=f"{vle.model} Bubble (T-x)", line=dict(color=COLORS["blue"], width=2.5)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["y1"], y=df["T_c"], name=f"{vle.model} Dew (T-y)", line=dict(color=COLORS["crimson"], width=2.5, dash="dash")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], name="y = x", line=dict(color=COLORS["slate"], width=1.2, dash="dot"), showlegend=False),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=df["x1"], y=df["y1"], name=f"{vle.model} x-y", line=dict(color=COLORS["blue"], width=2.5)),
        row=1, col=2,
    )

    alt_colors = [COLORS["teal"], COLORS["amber"], COLORS["purple"]]
    if compare_models:
        for idx, alt in enumerate(compare_models):
            if alt.model == vle.model:
                continue
            col = alt_colors[idx % len(alt_colors)]
            adf = alt.generate_curves(101)
            fig.add_trace(
                go.Scatter(x=adf["x1"], y=adf["T_c"], name=f"{alt.model} T-x", line=dict(color=col, width=1.8, dash="dashdot")),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(x=adf["x1"], y=adf["y1"], name=f"{alt.model} x-y", line=dict(color=col, width=1.8, dash="dashdot")),
                row=1, col=2,
            )

    if show_experimental and vle.system.exp_vle_1atm and abs(vle.P_kpa - 101.325) < 2.0:
        exp_arr = np.array(vle.system.exp_vle_1atm)
        fig.add_trace(
            go.Scatter(
                x=exp_arr[:, 1], y=exp_arr[:, 0], mode="markers", name="Exp. T-x (1 atm)",
                marker=dict(symbol="circle-open", size=7, color="#111827", line=dict(width=1.5)),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=exp_arr[:, 1], y=exp_arr[:, 2], mode="markers", name="Exp. x-y (1 atm)",
                marker=dict(symbol="circle-open", size=7, color="#111827", line=dict(width=1.5)),
            ),
            row=1, col=2,
        )

    if vle.azeotrope is not None:
        az = vle.azeotrope
        fig.add_trace(
            go.Scatter(
                x=[az.x_az], y=[az.T_az_c], mode="markers", name=f"Azeotrope ({az.x_az:.3f}, {az.T_az_c:.2f}°C)",
                marker=dict(symbol="diamond", size=11, color=COLORS["amber"], line=dict(color="black", width=1.2)),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[az.x_az], y=[az.x_az], mode="markers", showlegend=False,
                marker=dict(symbol="diamond", size=11, color=COLORS["amber"], line=dict(color="black", width=1.2)),
            ),
            row=1, col=2,
        )

    fig.update_xaxes(title_text=f"{c1} Mole Fraction [-]", range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="Temperature [°C]", row=1, col=1)
    fig.update_xaxes(title_text=f"Liquid Mole Fraction x₁ ({c1}) [-]", range=[0, 1], row=1, col=2)
    fig.update_yaxes(title_text=f"Vapor Mole Fraction y₁ ({c1}) [-]", range=[0, 1], scaleanchor="x2", scaleratio=1, row=1, col=2)
    fig.update_layout(height=470, template="plotly_white", legend=dict(orientation="h", y=-0.22))
    return fig


# ===========================================================================
# 2. McCabe-Thiele Staircase Diagram
# ===========================================================================
def mpl_mccabe_thiele(vle: VLEModel, res: McCabeResult) -> plt.Figure:
    """Create a publication-quality Matplotlib McCabe-Thiele diagram."""
    _apply_mpl_style()
    fig, ax = plt.subplots(figsize=(6.8, 6.4), dpi=160)
    c1 = vle.system.comp1.name
    df = vle.generate_curves(201)

    # Diagonal & equilibrium curve
    ax.plot([0, 1], [0, 1], color=COLORS["slate"], lw=1.1, ls=":", label="y = x")
    ax.plot(df["x1"], df["y1"], color=COLORS["blue"], lw=2.3, label=f"Equilibrium ({vle.model})")

    # Effective Murphree curve when E_MV < 1
    if res.murphree_eff < 1.0 - 1e-9:
        xs_eff = np.linspace(res.xB, res.xD, 150)
        ys_op = np.array([operating_line_y(float(x), res.xF, res.xD, res.xB, res.q, res.R) for x in xs_eff])
        ys_eff = ys_op + res.murphree_eff * (vle.y_eq_array(xs_eff) - ys_op)
        ax.plot(
            xs_eff, ys_eff, color=COLORS["blue"], lw=1.6, ls="--", alpha=0.8,
            label=f"Effective VLE (E_MV = {res.murphree_eff:.2f})",
        )

    # Operating lines
    ax.plot([res.x_int, res.xD], [res.y_int, res.xD], color=COLORS["crimson"], lw=2.0, label="Rectifying OL")
    ax.plot([res.xB, res.x_int], [res.xB, res.y_int], color=COLORS["teal"], lw=2.0, label="Stripping OL")

    # q-line from (xF, xF) through (x_int, y_int) extended to equilibrium curve
    ax.plot(
        [res.xF, res.pinch.x_q_eq],
        [res.xF, res.pinch.y_q_eq],
        color=COLORS["purple"],
        lw=1.7,
        ls="--",
        label=f"q-line (q = {res.q:.2f})",
    )

    # Staircase
    ax.plot(res.staircase_x, res.staircase_y, color="#111827", lw=1.35, label="Stages")

    # Label stages cleanly (avoid clutter when N > 18)
    n_stages = len(res.stage_table)
    step_label = 1 if n_stages <= 15 else (2 if n_stages <= 28 else 4)
    for _, row in res.stage_table.iterrows():
        st = int(row["stage"])
        if st == res.feed_stage or st == 1 or st == n_stages or (st % step_label == 0):
            ax.text(
                row["x_liquid"] - 0.012,
                row["y_vapor"] + 0.010,
                f"{st}",
                fontsize=7.8,
                color=COLORS["crimson"] if st == res.feed_stage else "#1F2937",
                fontweight="bold" if st == res.feed_stage else "normal",
                ha="right",
                va="bottom",
            )

    # Key markers: xB, xF, xD, pinch point, azeotrope
    ax.scatter([res.xB, res.xF, res.xD], [res.xB, res.xF, res.xD], s=36, color="#111827", zorder=5)
    ax.annotate("xB", (res.xB, res.xB), xytext=(7, 3 if res.xB < 0.05 else -12), textcoords="offset points", fontsize=8.5)
    ax.annotate("xF", (res.xF, res.xF), xytext=(6, -12), textcoords="offset points", fontsize=8.5)
    ax.annotate("xD", (res.xD, res.xD), xytext=(5, -12), textcoords="offset points", fontsize=8.5)

    if res.pinch.pinch_type != "Feed Pinch":
        ax.scatter(
            [res.pinch.x_pinch], [res.pinch.y_pinch],
            s=70, marker="*", color=COLORS["amber"], edgecolor="black", zorder=7,
            label=f"{res.pinch.pinch_type} (x={res.pinch.x_pinch:.3f})",
        )

    if vle.azeotrope is not None:
        az = vle.azeotrope
        ax.scatter(
            [az.x_az], [az.x_az],
            s=65, marker="D", color=COLORS["amber"], edgecolor="black", zorder=7,
            label=f"Azeotrope (x={az.x_az:.3f})",
        )

    # Info box
    info = (
        f"R_min = {res.pinch.R_min:.3f} ({res.pinch.pinch_type})\n"
        f"R = {res.R:.3f} ({res.R_over_Rmin:.2f} × R_min)\n"
        f"N_total = {res.N_total_exact:.2f} ({res.N_trays_int} trays + reb.)\n"
        f"Optimal Feed Stage = {res.feed_stage}"
    )
    ax.text(
        0.97, 0.04, info,
        transform=ax.transAxes,
        fontsize=8.3,
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.45", fc="#F8FAFC", ec="#94A3B8", alpha=0.95),
    )

    ax.set_title(f"McCabe-Thiele Diagram: {vle.system.display_name} ({vle.model})")
    ax.set_xlabel(f"Liquid Mole Fraction, x₁ ({c1}) [-]")
    ax.set_ylabel(f"Vapor Mole Fraction, y₁ ({c1}) [-]")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def plotly_mccabe_thiele(vle: VLEModel, res: McCabeResult) -> go.Figure:
    """Create an interactive Plotly McCabe-Thiele staircase diagram."""
    c1 = vle.system.comp1.name
    df = vle.generate_curves(201)
    fig = go.Figure()

    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="y = x", line=dict(color=COLORS["slate"], width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(x=df["x1"], y=df["y1"], name=f"Equilibrium ({vle.model})", line=dict(color=COLORS["blue"], width=2.6)))
    if res.murphree_eff < 1.0 - 1e-9:
        xs_eff = np.linspace(res.xB, res.xD, 150)
        ys_op = np.array([operating_line_y(float(x), res.xF, res.xD, res.xB, res.q, res.R) for x in xs_eff])
        ys_eff = ys_op + res.murphree_eff * (vle.y_eq_array(xs_eff) - ys_op)
        fig.add_trace(
            go.Scatter(
                x=xs_eff, y=ys_eff,
                name=f"Effective VLE (E_MV={res.murphree_eff:.2f})",
                line=dict(color=COLORS["blue"], width=1.8, dash="dash"),
            )
        )
    fig.add_trace(go.Scatter(x=[res.x_int, res.xD], y=[res.y_int, res.xD], name="Rectifying OL", line=dict(color=COLORS["crimson"], width=2.2)))
    fig.add_trace(go.Scatter(x=[res.xB, res.x_int], y=[res.xB, res.y_int], name="Stripping OL", line=dict(color=COLORS["teal"], width=2.2)))
    fig.add_trace(
        go.Scatter(
            x=[res.xF, res.pinch.x_q_eq], y=[res.xF, res.pinch.y_q_eq],
            name=f"q-line (q={res.q:.2f})", line=dict(color=COLORS["purple"], width=1.8, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res.staircase_x, y=res.staircase_y,
            name=f"Stages (N={res.N_total_exact:.2f})", line=dict(color="#111827", width=1.6),
        )
    )
    # Highlight optimal feed stage
    feed_row = res.stage_table[res.stage_table["stage"] == res.feed_stage]
    if not feed_row.empty:
        fig.add_trace(
            go.Scatter(
                x=feed_row["x_liquid"], y=feed_row["y_vapor"], mode="markers",
                name=f"Optimal Feed Stage (#{res.feed_stage})",
                marker=dict(symbol="circle", size=10, color=COLORS["crimson"], line=dict(color="white", width=1.2)),
            )
        )

    if res.pinch.pinch_type != "Feed Pinch":
        fig.add_trace(
            go.Scatter(
                x=[res.pinch.x_pinch], y=[res.pinch.y_pinch], mode="markers",
                name=f"{res.pinch.pinch_type} (x={res.pinch.x_pinch:.3f})",
                marker=dict(symbol="star", size=13, color=COLORS["amber"], line=dict(color="black", width=1)),
            )
        )

    if vle.azeotrope is not None:
        az = vle.azeotrope
        fig.add_trace(
            go.Scatter(
                x=[az.x_az], y=[az.x_az], mode="markers",
                name=f"Azeotrope (x={az.x_az:.3f})",
                marker=dict(symbol="diamond", size=11, color=COLORS["amber"], line=dict(color="black", width=1.2)),
            )
        )

    fig.update_layout(
        title=f"McCabe-Thiele Diagram: {vle.system.display_name} ({vle.model})",
        xaxis=dict(title=f"Liquid Mole Fraction x₁ ({c1}) [-]", range=[0, 1]),
        yaxis=dict(title=f"Vapor Mole Fraction y₁ ({c1}) [-]", range=[0, 1], scaleanchor="x", scaleratio=1),
        height=560,
        template="plotly_white",
        legend=dict(orientation="h", y=-0.18),
    )
    return fig


# ===========================================================================
# 3. Economic Optimization Curve (TAC vs R/R_min)
# ===========================================================================
def mpl_economic_tradeoff(opt: OptimizationResult, system_title: str) -> plt.Figure:
    """Create 2-panel Matplotlib chart: (1) CAPEX/OPEX/TAC vs R/R_min; (2) N_trays & Q_R."""
    _apply_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), dpi=160)
    df = opt.curve_df
    x = df["R_over_Rmin"]

    # Panel 1: Cost trade-off
    ax1.axvspan(opt.heuristic_band[0], opt.heuristic_band[1], color="#FEF3C7", alpha=0.65, label="Heuristic Band (1.2–1.5 × R_min)")
    ax1.plot(x, df["tac_cont_usd_yr"] / 1e3, color=COLORS["navy"], lw=2.6, label="Total Annualized Cost (TAC)")
    ax1.plot(x, df["capex_annual_usd_yr"] / 1e3, color=COLORS["blue"], lw=1.9, ls="--", label="Annualized CAPEX")
    ax1.plot(x, df["opex_annual_usd_yr"] / 1e3, color=COLORS["crimson"], lw=1.9, ls="-.", label="Annual Utility OPEX")

    # Optimal marker
    ax1.scatter(
        [opt.R_opt_over_Rmin],
        [opt.opt_continuous.tac_usd_yr / 1e3],
        s=110, marker="*", color=COLORS["amber"], edgecolor="black", zorder=7,
        label=f"Optimum: {opt.R_opt_over_Rmin:.2f} × R_min (${opt.opt_continuous.tac_usd_yr/1e3:,.1f}k/yr)",
    )
    ax1.axvline(opt.R_opt_over_Rmin, color=COLORS["amber"], lw=1.1, ls=":")
    ax1.set_title(f"Economic Trade-Off: {system_title}")
    ax1.set_xlabel("Reflux Ratio Multiple, R / R_min [-]")
    ax1.set_ylabel("Annualized Cost [thousand USD / yr]")
    ax1.set_xlim(x.min(), x.max())
    ax1.set_ylim(top=float(df["tac_cont_usd_yr"].max() / 1e3) * 1.15)
    ax1.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.24, 0.99))

    # Panel 2: Physical drivers (Actual trays vs Reboiler duty)
    ax2.axvspan(opt.heuristic_band[0], opt.heuristic_band[1], color="#FEF3C7", alpha=0.55)
    l1 = ax2.plot(x, df["N_actual_cont"], color=COLORS["blue"], lw=2.3, label="Actual Trays (N_actual)")
    ax2.set_xlabel("Reflux Ratio Multiple, R / R_min [-]")
    ax2.set_ylabel("Actual Sieve Trays [-]", color=COLORS["blue"])
    ax2.tick_params(axis="y", labelcolor=COLORS["blue"])
    ax2.axvline(opt.R_opt_over_Rmin, color=COLORS["amber"], lw=1.1, ls=":")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l2 = ax2_r.plot(x, df["Q_reboiler_kw"], color=COLORS["crimson"], lw=2.3, ls="--", label="Reboiler Duty Q_R [kW]")
    ax2_r.set_ylabel("Reboiler Heat Duty [kW]", color=COLORS["crimson"])
    ax2_r.tick_params(axis="y", labelcolor=COLORS["crimson"])
    ax2_r.grid(False)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, fontsize=8.3, loc="upper center")
    ax2.set_title("Physical Trade-Off: Tray Count vs. Reboiler Duty")
    ax2.set_xlim(x.min(), x.max())

    fig.tight_layout()
    return fig


def plotly_economic_tradeoff(opt: OptimizationResult, system_title: str) -> go.Figure:
    """Create an interactive Plotly TAC / CAPEX / OPEX vs R/R_min figure."""
    df = opt.curve_df
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(f"TAC Breakdown vs. R/R_min ({system_title})", "Physical Drivers: Trays vs. Reboiler Duty"),
        specs=[[{"secondary_y": False}, {"secondary_y": True}]],
        horizontal_spacing=0.12,
    )

    fig.add_vrect(x0=opt.heuristic_band[0], x1=opt.heuristic_band[1], fillcolor="#FEF3C7", opacity=0.55, line_width=0, row=1, col=1)
    fig.add_vrect(x0=opt.heuristic_band[0], x1=opt.heuristic_band[1], fillcolor="#FEF3C7", opacity=0.45, line_width=0, row=1, col=2)

    fig.add_trace(
        go.Scatter(x=df["R_over_Rmin"], y=df["tac_cont_usd_yr"] / 1e3, name="TAC (k$/yr)", line=dict(color=COLORS["navy"], width=3)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["R_over_Rmin"], y=df["capex_annual_usd_yr"] / 1e3, name="Annualized CAPEX", line=dict(color=COLORS["blue"], width=2, dash="dash")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["R_over_Rmin"], y=df["opex_annual_usd_yr"] / 1e3, name="Annual OPEX", line=dict(color=COLORS["crimson"], width=2, dash="dashdot")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[opt.R_opt_over_Rmin], y=[opt.opt_continuous.tac_usd_yr / 1e3], mode="markers",
            name=f"R_opt = {opt.R_opt_over_Rmin:.2f}×R_min",
            marker=dict(symbol="star", size=14, color=COLORS["amber"], line=dict(color="black", width=1.2)),
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Scatter(x=df["R_over_Rmin"], y=df["N_actual_cont"], name="Actual Trays", line=dict(color=COLORS["blue"], width=2.4)),
        row=1, col=2, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df["R_over_Rmin"], y=df["Q_reboiler_kw"], name="Reboiler Duty Q_R [kW]", line=dict(color=COLORS["crimson"], width=2.4, dash="dash")),
        row=1, col=2, secondary_y=True,
    )

    fig.update_xaxes(title_text="R / R_min [-]", row=1, col=1)
    fig.update_yaxes(title_text="Annualized Cost [kUSD/yr]", row=1, col=1)
    fig.update_xaxes(title_text="R / R_min [-]", row=1, col=2)
    fig.update_yaxes(title_text="Actual Trays [-]", row=1, col=2, secondary_y=False)
    fig.update_yaxes(title_text="Reboiler Duty [kW]", row=1, col=2, secondary_y=True)
    fig.update_layout(height=470, template="plotly_white", legend=dict(orientation="h", y=-0.22))
    return fig


# ===========================================================================
# 4. Sensitivity Analysis Plots (2x2 Sweep + Tornado Chart)
# ===========================================================================
def mpl_sensitivity_suite(suite: Dict[str, pd.DataFrame], system_title: str) -> plt.Figure:
    """Create a 2x2 Matplotlib sensitivity figure for xF, q, xD, and steam price."""
    _apply_mpl_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=160)
    panel_meta = [
        ("xF", "Feed Mole Fraction, xF [-]", "Sensitivity to Feed Composition (xF)"),
        ("q", "Feed Thermal Quality, q [-]", "Sensitivity to Feed Quality (q)"),
        ("xD", "Distillate Purity, xD [-]", "Sensitivity to Distillate Purity (xD)"),
        ("steam_cost_usd_gj", "LP Steam Price [USD/GJ]", "Sensitivity to Steam Energy Price"),
    ]

    for ax, (key, xlabel, title) in zip(axes.flat, panel_meta):
        df = suite.get(key, pd.DataFrame())
        if df.empty:
            ax.text(0.5, 0.5, "No feasible data", ha="center", va="center")
            continue
        x = df["param_value"]
        l1 = ax.plot(x, df["tac_usd_yr"] / 1e3, color=COLORS["navy"], marker="o", ms=4.5, lw=2.2, label="Optimal TAC [k$/yr]")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Optimal TAC [kUSD/yr]", color=COLORS["navy"])
        ax.tick_params(axis="y", labelcolor=COLORS["navy"])
        ax.set_title(title)

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.grid(False)
        if key == "steam_cost_usd_gj":
            l2 = ax_r.plot(x, df["R_opt_over_Rmin"], color=COLORS["amber"], marker="s", ms=4.5, lw=2.0, ls="--", label="R_opt / R_min [-]")
            ax_r.set_ylabel("Optimal R_opt / R_min [-]", color=COLORS["amber"])
            ax_r.tick_params(axis="y", labelcolor=COLORS["amber"])
        else:
            l2 = ax_r.plot(x, df["N_actual_trays"], color=COLORS["teal"], marker="s", ms=4.5, lw=2.0, ls="--", label="Actual Trays [-]")
            ax_r.set_ylabel("Actual Trays [-]", color=COLORS["teal"])
            ax_r.tick_params(axis="y", labelcolor=COLORS["teal"])

        lines = l1 + l2
        leg_loc = "lower center" if key == "steam_cost_usd_gj" else "upper left"
        ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc=leg_loc)

    fig.suptitle(f"Engineering Sensitivity Analysis — {system_title}", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def mpl_tornado(tornado_df: pd.DataFrame, system_title: str) -> plt.Figure:
    """Create a horizontal Tornado sensitivity chart ranked by TAC swing."""
    _apply_mpl_style()
    df = tornado_df.iloc[::-1].reset_index(drop=True)  # Largest driver at top
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=160)
    y_pos = np.arange(len(df))

    ax.barh(y_pos, df["pct_change_low"], height=0.55, color=COLORS["blue"], alpha=0.85, label="Low Parameter Value")
    ax.barh(y_pos, df["pct_change_high"], height=0.55, color=COLORS["crimson"], alpha=0.85, label="High Parameter Value")
    ax.axvline(0.0, color="#111827", lw=1.1)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["parameter"])
    ax.set_xlabel("Change in Optimal TAC vs. Baseline [%]")
    ax.set_title(f"Tornado Sensitivity Ranking (±20% / Operating Range) — {system_title}")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    return fig


def plotly_tornado(tornado_df: pd.DataFrame, system_title: str) -> go.Figure:
    """Create an interactive Plotly horizontal Tornado chart."""
    df = tornado_df.iloc[::-1].reset_index(drop=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=df["parameter"], x=df["pct_change_low"], orientation="h",
            name="Low Parameter Value", marker_color=COLORS["blue"],
            hovertemplate="%{y}<br>Low value -> %{x:+.1f}% TAC<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=df["parameter"], x=df["pct_change_high"], orientation="h",
            name="High Parameter Value", marker_color=COLORS["crimson"],
            hovertemplate="%{y}<br>High value -> %{x:+.1f}% TAC<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#111827")
    fig.update_layout(
        title=f"Tornado Sensitivity Ranking — {system_title}",
        xaxis_title="Change in Optimal TAC vs. Baseline [%]",
        barmode="overlay",
        height=400,
        template="plotly_white",
        legend=dict(orientation="h", y=-0.22),
    )
    return fig
