"""
DistillPy — Interactive Streamlit Web Application.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from distillpy.data import BINARY_SYSTEMS, DEFAULT_CEPCI, P_ATM_KPA, get_system
from distillpy.economics import EconomicConfig, evaluate_column_economics, optimize_reflux_ratio
from distillpy.mccabe import InfeasibleSeparationError, design_column, feed_thermal_label
from distillpy.plotting import (
    fig_to_png_bytes,
    mpl_economic_tradeoff,
    mpl_mccabe_thiele,
    mpl_sensitivity_suite,
    mpl_tornado,
    mpl_vle_diagram,
    plotly_economic_tradeoff,
    plotly_mccabe_thiele,
    plotly_tornado,
    plotly_vle_diagram,
)
from distillpy.sensitivity import run_standard_sensitivity_suite, tornado_sensitivity
from distillpy.shortcut import compare_with_mccabe
from distillpy.thermo import VLEModel

st.set_page_config(
    page_title="DistillPy — Binary Distillation Design & Optimization",
    page_icon="⚗️",
    layout="wide",
)

st.title("⚗️ DistillPy：二元蒸餾塔非理想汽液平衡與經濟最佳化設計工具")
st.caption(
    "整合 Antoine / Raoult / Wilson / NRTL 汽液平衡、非理想切點夾點 McCabe–Thiele 逐板計算、"
    "Fenske–Underwood–Gilliland 簡捷法驗證、Turton 設備成本與最適回流比最佳化。"
)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. 物系與熱力學模型")
    sys_key = st.selectbox(
        "二元物系 (Binary System)",
        options=list(BINARY_SYSTEMS.keys()),
        format_func=lambda k: BINARY_SYSTEMS[k].display_name,
    )
    sys_def = get_system(sys_key)
    st.info(sys_def.description)

    model_options = ["Raoult", "NRTL", "Wilson"]
    default_idx = model_options.index(sys_def.default_model)
    vle_model_name = st.selectbox("汽液平衡模型 (VLE Model)", model_options, index=default_idx)
    P_kpa = st.slider("操作壓力 P [kPa]", min_value=50.0, max_value=200.0, value=P_ATM_KPA, step=1.0)

    st.header("2. 製程設計條件")
    F = st.number_input("進料莫耳流率 F [kmol/h]", min_value=10.0, max_value=2000.0, value=100.0, step=10.0)
    xF = st.slider("進料輕組分莫耳分率 xF", 0.05, 0.90, float(sys_def.default_xF), 0.01, key=f"xF_{sys_key}")
    xD = st.slider("塔頂目標純度 xD", 0.50, 0.99, float(sys_def.default_xD), 0.01, key=f"xD_{sys_key}")
    xB = st.slider("塔底輕組分殘留 xB", 0.005, 0.30, float(sys_def.default_xB), 0.005, key=f"xB_{sys_key}")
    q = st.slider("進料熱狀況 q", -0.50, 1.50, float(sys_def.default_q), 0.05, key=f"q_{sys_key}")
    st.caption(f"進料狀態：**{feed_thermal_label(q)}**")

    reflux_mode = st.radio(
        "回流比指定方式",
        ["依倍數 R / R_min", "直接指定 R", "自動採用經濟最適 R_opt"],
        index=0,
    )
    if reflux_mode == "依倍數 R / R_min":
        R_factor = st.slider("回流比倍數 R / R_min", 1.05, 3.00, float(sys_def.default_R_factor), 0.05)
        R_manual = None
    elif reflux_mode == "直接指定 R":
        R_manual = st.number_input("指定回流比 R = L/D", min_value=0.10, max_value=25.0, value=2.0, step=0.1)
        R_factor = None
    else:
        R_factor = None
        R_manual = None

    murphree_eff = st.slider("Murphree 氣相板效率 E_MV", 0.40, 1.00, 1.00, 0.05)

    with st.expander("3. 經濟評估與設備參數 (Turton)"):
        material = st.selectbox("設備材質", ["CS", "SS304"], format_func=lambda m: "碳鋼 (CS)" if m == "CS" else "不鏽鋼 304 (SS304)")
        tray_eff = st.slider(
            "全塔板效率 E_o (E_MV = 1 時使用)",
            0.40, 1.00, 0.75, 0.05,
            disabled=(murphree_eff < 1.0 - 1e-9),
        )
        if murphree_eff < 1.0 - 1e-9:
            st.caption("已啟用逐板 Murphree 效率 E_MV，全塔效率 E_o 自動停用避免重複折減。")
        cepci = st.number_input("目標年份 CEPCI (2023 = 797.9)", min_value=397.0, max_value=1200.0, value=DEFAULT_CEPCI, step=10.0)
        interest_rate = st.slider("年利率 / 折現率 i [%]", 0.0, 20.0, 10.0, 1.0) / 100.0
        plant_life = st.slider("設備攤提年限 n [yr]", 3, 20, 10, 1)
        steam_cost = st.number_input("低壓蒸汽單價 [USD/GJ]", min_value=2.0, max_value=35.0, value=14.05, step=0.5)
        cw_cost = st.number_input("冷卻水單價 [USD/GJ]", min_value=0.10, max_value=3.00, value=0.378, step=0.05)


# ---------------------------------------------------------------------------
# Cached Computations
# ---------------------------------------------------------------------------
@st.cache_resource
def build_vle(system_key: str, model_name: str, pressure_kpa: float) -> VLEModel:
    return VLEModel(get_system(system_key), model=model_name, P_kpa=pressure_kpa)


vle = build_vle(sys_key, vle_model_name, P_kpa)
econ_cfg = EconomicConfig(
    tray_efficiency=tray_eff,
    material=material,  # type: ignore[arg-type]
    cepci=cepci,
    interest_rate=interest_rate,
    plant_life_yr=plant_life,
    steam_cost_usd_gj=steam_cost,
    cw_cost_usd_gj=cw_cost,
)

# Attempt column design & economic optimization (catch thermodynamic infeasibility gracefully)
design_error: str | None = None
opt_res = None
mc_res = None
ec_res = None
cmp_res = None

try:
    opt_res = optimize_reflux_ratio(
        vle=vle, F=F, xF=xF, xD=xD, xB=xB, q=q, config=econ_cfg, murphree_eff=murphree_eff
    )
    if reflux_mode == "自動採用經濟最適 R_opt":
        mc_res = opt_res.opt_integer.mccabe
        ec_res = opt_res.opt_integer
    else:
        mc_res = design_column(
            vle=vle, F=F, xF=xF, xD=xD, xB=xB, q=q,
            R=R_manual, R_factor=R_factor, murphree_eff=murphree_eff,
        )
        ec_res = evaluate_column_economics(vle, mc_res, config=econ_cfg)
    cmp_res = compare_with_mccabe(vle, mc_res)
except (InfeasibleSeparationError, ValueError) as exc:
    design_error = str(exc)


# ---------------------------------------------------------------------------
# Main Dashboard Tabs
# ---------------------------------------------------------------------------
tab_vle, tab_mt, tab_fug, tab_econ, tab_sens = st.tabs(
    [
        "1. 汽液平衡 (VLE)",
        "2. McCabe–Thiele 設計",
        "3. FUG 簡捷法驗證",
        "4. 經濟評估與最適回流比",
        "5. 敏感度分析",
    ]
)

# --- TAB 1: VLE ---
with tab_vle:
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric(f"{sys_def.comp1.name} 沸點", f"{vle.Tb1_c:.2f} °C")
    col_b.metric(f"{sys_def.comp2.name} 沸點", f"{vle.Tb2_c:.2f} °C")
    if vle.azeotrope:
        col_c.metric("偵測共沸點", f"x = {vle.azeotrope.x_az:.4f}", f"T = {vle.azeotrope.T_az_c:.2f} °C")
    else:
        col_c.metric("偵測共沸點", "無共沸 (Zeotropic)")
    gd_res = vle.gibbs_duhem_max_residual()
    col_d.metric("Gibbs–Duhem 殘差", f"{gd_res:.2e}")

    overlay_others = st.checkbox("同時疊加比較 Raoult / NRTL / Wilson 模型", value=True)
    alt_models = (
        [build_vle(sys_key, m, P_kpa) for m in ("Raoult", "NRTL", "Wilson") if m != vle_model_name]
        if overlay_others
        else None
    )
    st.plotly_chart(plotly_vle_diagram(vle, compare_models=alt_models), width="stretch")

    # Validation metrics against experimental data
    val = vle.evaluate_against_experimental()
    if val is not None and abs(P_kpa - 101.325) < 2.0:
        st.subheader(f"文獻實驗數據誤差檢核（{val.source}）")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("溫度 RMSE", f"{val.rmse_T_c:.3f} °C")
        m2.metric("溫度最大誤差", f"{val.max_err_T_c:.3f} °C")
        m3.metric("氣相組成 y₁ RMSE", f"{val.rmse_y:.4f}")
        m4.metric("氣相組成 y₁ 最大誤差", f"{val.max_err_y:.4f}")
        with st.expander("查看逐點實驗數據與模型誤差表"):
            st.dataframe(val.comparison_df.style.format("{:.4f}"), width="stretch")

    vle_df = vle.generate_curves(101)
    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "下載 VLE 數據 (CSV)",
        data=vle_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{sys_key}_{vle_model_name}_vle.csv",
        mime="text/csv",
    )
    dl2.download_button(
        "下載 VLE 高解析圖檔 (PNG)",
        data=fig_to_png_bytes(mpl_vle_diagram(vle, compare_models=alt_models)),
        file_name=f"{sys_key}_{vle_model_name}_vle.png",
        mime="image/png",
    )

# --- TAB 2: McCabe-Thiele ---
with tab_mt:
    if design_error or mc_res is None:
        st.error(f"設計條件在熱力學上不可行：{design_error}")
    else:
        if mc_res.pinch.pinch_type != "Feed Pinch":
            st.warning(
                f"偵測到非理想 **{mc_res.pinch.pinch_type}**（x_pinch = {mc_res.pinch.x_pinch:.4f}）！"
                f"真實最小回流比 **R_min = {mc_res.pinch.R_min:.4f}**，顯著高於傳統進料線交點估算值 "
                f"R_min,feed = {mc_res.pinch.R_min_feed:.4f}。"
            )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("最小回流比 R_min", f"{mc_res.pinch.R_min:.3f}", mc_res.pinch.pinch_type)
        k2.metric("操作回流比 R", f"{mc_res.R:.3f}", f"{mc_res.R_over_Rmin:.2f} × R_min")
        k3.metric("總理論板數 (含再沸器)", f"{mc_res.N_total_exact:.2f}", f"塔板 {mc_res.N_trays_int} + 再沸器 1")
        k4.metric("最適進料板 (由塔頂計)", f"第 {mc_res.feed_stage} 板")
        k5.metric("全回流最少板數 N_min", f"{mc_res.N_min_total:.2f}")

        st.plotly_chart(plotly_mccabe_thiele(vle, mc_res), width="stretch")

        st.subheader("質量平衡與內部流率摘要")
        bal_df = pd.DataFrame(
            [
                {"項目": "塔頂餾出液 D", "數值 [kmol/h]": mc_res.D, "組成 / 備註": f"xD = {mc_res.xD:.4f}, T = {mc_res.T_condenser_c:.2f} °C"},
                {"項目": "塔底釜殘液 B", "數值 [kmol/h]": mc_res.B, "組成 / 備註": f"xB = {mc_res.xB:.4f}, T = {mc_res.T_reboiler_c:.2f} °C"},
                {"項目": "精餾段液/氣流率 L / V", "數值 [kmol/h]": mc_res.V, "組成 / 備註": f"L = {mc_res.L:.2f}, V = {mc_res.V:.2f} kmol/h"},
                {"項目": "汽提段液/氣流率 L̄ / V̄", "數值 [kmol/h]": mc_res.V_bar, "組成 / 備註": f"L̄ = {mc_res.L_bar:.2f}, V̄ = {mc_res.V_bar:.2f} kmol/h"},
                {"項目": "質量守恆閉合殘差", "數值 [kmol/h]": mc_res.mass_balance_err_total, "組成 / 備註": f"組分殘差 = {mc_res.mass_balance_err_comp:.2e}"},
            ]
        )
        st.dataframe(bal_df, width="stretch", hide_index=True)

        with st.expander("逐板液氣組成與溫度分佈表"):
            st.dataframe(mc_res.stage_table, width="stretch", hide_index=True)

        d1, d2 = st.columns(2)
        d1.download_button(
            "下載逐板設計結果 (CSV)",
            data=mc_res.stage_table.to_csv(index=False).encode("utf-8"),
            file_name=f"{sys_key}_{vle_model_name}_stages.csv",
            mime="text/csv",
        )
        d2.download_button(
            "下載 McCabe–Thiele 圖檔 (PNG)",
            data=fig_to_png_bytes(mpl_mccabe_thiele(vle, mc_res)),
            file_name=f"{sys_key}_{vle_model_name}_mccabe_thiele.png",
            mime="image/png",
        )

# --- TAB 3: FUG Shortcut Verification ---
with tab_fug:
    if design_error or cmp_res is None:
        st.error(f"無法執行簡捷法比較：{design_error}")
    else:
        fug = cmp_res.fug
        if fug.is_applicable:
            st.success(f"適用性評估：{fug.warning_message}")
        else:
            st.warning(f"適用性警示：{fug.warning_message}")

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("塔頂相對揮發度 α_D", f"{fug.alpha_D:.3f}")
        a2.metric("進料相對揮發度 α_F", f"{fug.alpha_F:.3f}")
        a3.metric("塔底相對揮發度 α_B", f"{fug.alpha_B:.3f}")
        a4.metric("幾何平均 α_avg (max/min)", f"{fug.alpha_avg:.3f}", f"比值 {fug.alpha_spread_ratio:.2f}")

        comp_df = pd.DataFrame(
            [
                {
                    "指標": "最小理論板數 N_min (含再沸器)",
                    "McCabe–Thiele (非理想逐板)": f"{cmp_res.mccabe.N_min_total:.2f}",
                    "FUG 簡捷法 (Fenske / Underwood / Gilliland)": f"{fug.N_min_fenske:.2f}",
                    "相對誤差 / 差異": f"{cmp_res.rel_err_Nmin_pct:+.2f}%",
                },
                {
                    "指標": "最小回流比 R_min",
                    "McCabe–Thiele (非理想逐板)": f"{cmp_res.mccabe.pinch.R_min:.4f}",
                    "FUG 簡捷法 (Fenske / Underwood / Gilliland)": f"{fug.R_min_underwood:.4f}",
                    "相對誤差 / 差異": f"{cmp_res.rel_err_Rmin_pct:+.2f}%",
                },
                {
                    "指標": "總理論板數 N_total (Molokanov 1972)",
                    "McCabe–Thiele (非理想逐板)": f"{cmp_res.mccabe.N_total_exact:.2f}",
                    "FUG 簡捷法 (Fenske / Underwood / Gilliland)": f"{fug.N_total_molokanov:.2f}",
                    "相對誤差 / 差異": f"{cmp_res.rel_err_Ntotal_molokanov_pct:+.2f}%",
                },
                {
                    "指標": "總理論板數 N_total (Eduljee 1975)",
                    "McCabe–Thiele (非理想逐板)": f"{cmp_res.mccabe.N_total_exact:.2f}",
                    "FUG 簡捷法 (Fenske / Underwood / Gilliland)": f"{fug.N_total_eduljee:.2f}",
                    "相對誤差 / 差異": f"{cmp_res.rel_err_Ntotal_eduljee_pct:+.2f}%",
                },
                {
                    "指標": "最適進料板 (Kirkbride vs 逐板)",
                    "McCabe–Thiele (非理想逐板)": f"第 {cmp_res.mccabe.feed_stage} 板",
                    "FUG 簡捷法 (Fenske / Underwood / Gilliland)": f"第 {fug.feed_stage_kirkbride} 板 (N_R/N_S={fug.NR_over_NS_kirkbride:.2f})",
                    "相對誤差 / 差異": f"{cmp_res.diff_feed_stage:+d} 板",
                },
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)

# --- TAB 4: Economics & Optimization ---
with tab_econ:
    if design_error or opt_res is None or ec_res is None:
        st.error(f"無法執行經濟最佳化：{design_error}")
    else:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("經濟最適回流比 R_opt", f"{opt_res.R_opt:.3f}", f"{opt_res.R_opt_over_Rmin:.3f} × R_min")
        e2.metric("最低年總成本 TAC_opt", f"${opt_res.opt_integer.tac_usd_yr:,.0f} /yr")
        e3.metric("當前設計年總成本 TAC", f"${ec_res.tac_usd_yr:,.0f} /yr", f"R = {ec_res.mccabe.R:.3f}")
        e4.metric("塔徑 / 塔高 (當前設計)", f"{ec_res.diameter_m:.2f} m / {ec_res.height_m:.1f} m", f"實際板數 {ec_res.N_actual_trays_int}")

        if opt_res.within_heuristic_band:
            st.success(
                f"最適倍數 R_opt / R_min = {opt_res.R_opt_over_Rmin:.3f} 落於傳統經驗法則區間 [1.2, 1.5] 內。"
            )
        else:
            st.info(
                f"最適倍數 R_opt / R_min = {opt_res.R_opt_over_Rmin:.3f} 偏離傳統經驗區間 [1.2, 1.5]："
                "在較高蒸汽單價與長攤提年限下，公用設施操作費 (OPEX) 佔主導，將理論經濟最優點拉向較低回流比；"
                "實務設計通常仍保留 10–20% 操作裕度以確保抗擾動能力。"
            )

        st.plotly_chart(plotly_economic_tradeoff(opt_res, sys_def.display_name), width="stretch")

        c_left, c_right = st.columns([1.25, 1.0])
        with c_left:
            st.subheader("設備尺寸與 Bare Module 成本明細（當前設計）")
            eq_df = pd.DataFrame(
                [
                    {"設備項目": "蒸餾塔殼體 (Vertical Vessel)", "關鍵尺寸": f"D={ec_res.diameter_m:.2f} m, H={ec_res.height_m:.1f} m, V={ec_res.vessel_volume_m3:.1f} m³", "C_BM [USD]": f"${ec_res.C_bm_vessel_usd:,.0f}"},
                    {"設備項目": "篩板內件 (Sieve Trays)", "關鍵尺寸": f"{ec_res.N_actual_trays_int} trays, A={ec_res.cross_area_m2:.2f} m²", "C_BM [USD]": f"${ec_res.C_bm_trays_usd:,.0f}"},
                    {"設備項目": "冷凝器 (Floating-Head HX)", "關鍵尺寸": f"Q={ec_res.Q_condenser_kw:.1f} kW, A={ec_res.area_condenser_m2:.1f} m²", "C_BM [USD]": f"${ec_res.C_bm_condenser_usd:,.0f}"},
                    {"設備項目": "再沸器 (Kettle Reboiler)", "關鍵尺寸": f"Q={ec_res.Q_reboiler_kw:.1f} kW, A={ec_res.area_reboiler_m2:.1f} m²", "C_BM [USD]": f"${ec_res.C_bm_reboiler_usd:,.0f}"},
                    {"設備項目": "總模組投資成本 C_TM (1.18 × ΣC_BM)", "關鍵尺寸": f"CEPCI = {econ_cfg.cepci:.1f}, CRF = {econ_cfg.crf:.4f}", "C_BM [USD]": f"${ec_res.C_tm_total_usd:,.0f}"},
                ]
            )
            st.dataframe(eq_df, width="stretch", hide_index=True)

        with c_right:
            st.subheader("年化成本結構")
            pie_df = pd.DataFrame(
                {
                    "成本類別": ["年化設備投資 (CAPEX)", "低壓蒸汽 (Reboiler)", "冷卻水 (Condenser)"],
                    "金額 [USD/yr]": [ec_res.capex_annual_usd_yr, ec_res.cost_steam_usd_yr, ec_res.cost_cw_usd_yr],
                }
            )
            fig_pie = px.pie(pie_df, names="成本類別", values="金額 [USD/yr]", hole=0.42)
            fig_pie.update_layout(height=320, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_pie, width="stretch")

        if ec_res.warnings:
            for w in ec_res.warnings:
                st.caption(f"⚠️ 尺寸外推提示：{w}")

        ed1, ed2 = st.columns(2)
        ed1.download_button(
            "下載經濟最佳化曲線 (CSV)",
            data=opt_res.curve_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{sys_key}_{vle_model_name}_tac_curve.csv",
            mime="text/csv",
        )
        ed2.download_button(
            "下載經濟權衡圖檔 (PNG)",
            data=fig_to_png_bytes(mpl_economic_tradeoff(opt_res, sys_def.display_name)),
            file_name=f"{sys_key}_{vle_model_name}_economics.png",
            mime="image/png",
        )

# --- TAB 5: Sensitivity Analysis ---
with tab_sens:
    if design_error:
        st.error(f"請先修正基本設計條件再執行敏感度分析：{design_error}")
    else:
        st.write("點選下方按鈕執行單變數參數掃描（進料組成 xF、熱狀況 q、目標純度 xD、蒸汽單價）與龍捲風圖排名。")
        if st.button("執行完整敏感度分析", type="primary"):
            with st.spinner("正在計算多組最適回流比敏感度掃描..."):
                suite = run_standard_sensitivity_suite(
                    vle, F, xF, xD, xB, q=q, config=econ_cfg, n_points=8, murphree_eff=murphree_eff
                )
                tdf = tornado_sensitivity(
                    vle, F, xF, xD, xB, q=q, config=econ_cfg, murphree_eff=murphree_eff
                )

            st.plotly_chart(plotly_tornado(tdf, sys_def.display_name), width="stretch")
            fig_s = mpl_sensitivity_suite(suite, sys_def.display_name)
            st.image(fig_to_png_bytes(fig_s), width="stretch")

            st.subheader("敏感度龍捲風分析表")
            st.dataframe(tdf, width="stretch", hide_index=True)

            sd1, sd2 = st.columns(2)
            sd1.download_button(
                "下載龍捲風分析表 (CSV)",
                data=tdf.to_csv(index=False).encode("utf-8"),
                file_name=f"{sys_key}_{vle_model_name}_tornado.csv",
                mime="text/csv",
            )
            sd2.download_button(
                "下載敏感度四格圖 (PNG)",
                data=fig_to_png_bytes(fig_s),
                file_name=f"{sys_key}_{vle_model_name}_sensitivity.png",
                mime="image/png",
            )
