# DistillPy

二元連續板式蒸餾塔的 Python 設計與經濟估算工具。程式整合非理想汽液平衡（VLE）、McCabe–Thiele 逐板計算、Fenske–Underwood–Gilliland 簡捷法對照、設備尺寸與 Turton 成本估算，以及回流比經濟最佳化與敏感度分析，提供命令列工具與 Streamlit 互動介面。

## 1. 程式功能與目的

先前上程序控制課程時，老師提到以前課堂上還會搭配一些模擬軟體來教學，但現在因為 Python 越來越普及，那些需要授權費的模擬軟體也就不再續訂了。這件事讓我想到，既然現在化工相關的計算與模擬逐漸轉向 Python，不妨趁這個 Term Project，把自己修課學過的二元蒸餾塔設計流程直接用 Python 實作出來，做一套不需付費授權、而且每一步計算過程都透明可見的工具。

在單元操作課程中，二元蒸餾設計常以手繪 McCabe–Thiele 圖解為主，實際拿來做多組條件比較時有幾個不方便的地方：

- 只要改動進料組成、進料熱狀況（$`q`$）、純度規格或回流比，就得重新畫圖與數板數。
- 許多簡化算例假設理想溶液或固定相對揮發度；但碰到乙醇–水（具最低沸點共沸點）或丙酮–水（高純度區有切點夾點）時，理想假設與傳統進料線交點法會明顯低估最小回流比 $`R_{\min}`$，導致算出來的操作回流比在物理上根本跑不出來。
- 只算出理論板數還沒辦法決定實際設計回流比。回流比調高會減少塔板數（降 CAPEX），但同時會拉高再沸器蒸汽與冷凝器冷卻水負荷（升 OPEX），需要把設備投資與操作費放在同一個基準下比較。

本專題的目標是用 Python 寫一套計算步驟透明、方便驗證的二元蒸餾設計工具。目前內建四組有文獻實驗數據可對照的二元物系（Benzene–Toluene、Ethanol–Water、Methanol–Water、Acetone–Water），主要功能如下：

1. **汽液平衡（`thermo`）**：以 Antoine 方程式搭配 Raoult's Law、NRTL 或 Wilson 模型求解等壓泡點與露點溫度、繪製 $`T\text{-}x\text{-}y`$ 與 $`x\text{-}y`$ 圖、自動偵測共沸點，並計算恆溫 Gibbs–Duhem 殘差與實驗 VLE 數據之 RMSE。
2. **McCabe–Thiele 設計（`mccabe`）**：計算質量平衡與內部流率、處理五種進料熱狀況（$`q < 0`$ 到 $`q > 1`$）、求解包含非理想切點夾點（tangent pinch）的真實最小回流比 $`R_{\min}`$、攔截跨越共沸點的不可行規格、逐板計算理論板數與最適進料板，並支援 Murphree 氣相板效率 $`E_{MV}`$。
3. **簡捷法對照（`shortcut`）**：實作 Fenske–Underwood–Gilliland（Molokanov 1972 與 Eduljee 1975 關聯式）及 Kirkbride 進料板估算，用來獨立核對近理想系統的逐板結果，並在相對揮發度隨組成變化過大時提出警示。
4. **設備尺寸與回流比最佳化（`economics`）**：用 Fair 溢流速度估算塔徑、以 LMTD 估算冷凝器與再沸器面積，再套用 Turton 等人的 Bare Module Cost（含 CEPCI 修正與 $`F_q`$ 係數）求年總成本 $`\text{TAC}(R)`$ 最低點，並檢查高徑比（$`H/D`$）與公用設施溫差限制。
5. **敏感度分析與介面（`sensitivity`、`plotting`、`app.py`、`main.py`）**：掃描 $`x_F`$、$`q`$、$`x_D`$ 與蒸汽單價對設計與成本的影響，繪製龍捲風圖，並透過 Streamlit 介面即時調整參數與匯出 CSV／PNG。

---

## 2. 主要原理與理論依據

### 2.1 控制體積、假設與模型限制

本程式分析單一穩態、絕熱的二元連續板式蒸餾塔，包含全凝器（飽和液體回流，不計入平衡板）與部分再沸器（計為 1 塊平衡板）。主要物理假設與適用限制如下：

- **理想氣相假設**：採修正拉午耳定律（Modified Raoult's Law），忽略氣相逸度係數與 Poynting 修正，僅適用於常壓至中低壓（約 50–200 kPa）且無氣相締合反應的系統。
- **恆莫耳溢流（Constant Molar Overflow, CMO）**：假設精餾段內部汽液莫耳流率 $`(L, V)`$ 與汽提段 $`(\bar{L}, \bar{V})`$ 各自維持定值，並忽略塔板壓降對 VLE 的影響。此假設對莫耳氣化潛熱相近的物系誤差很小（例如 Benzene 30.7 vs. Toluene 33.2 kJ/mol，差約 8%；Ethanol 38.6 vs. Water 40.7 kJ/mol，差約 5%），但對 Acetone（29.1 kJ/mol）–Water（40.7 kJ/mol，差約 40%）僅屬近似，若需精算須改用含逐板焓平衡的 MESH 方程式。
- **Murphree 板效率簡化**：當使用者設定 $`E_{MV} < 1`$ 時，目前程式將同一 $`E_{MV}`$ 套用於所有階梯步驟（未將最後一步部分再沸器獨立設為 $`E = 1.0`$），屬於簡化處理；一般經濟評估預設採 $`E_{MV} = 1.0`$ 計算理論板後再以全塔效率 $`E_o`$ 換算實際板數。
- **經濟評估邊界**：成本只計入塔殼、篩板、冷凝器與再沸器四項核心設備與其冷卻水／蒸汽公用設施，未計入上游進料預熱器、回流槽、泵浦及管線。因此調整進料熱狀況 $`q`$ 時，看到的是蒸餾塔本身成本變化，全廠評估仍須加計上游預熱能耗。

### 2.2 汽液平衡（VLE）與活性係數模型

#### Antoine 蒸氣壓方程式

```math
\log_{10}\!\left(P_i^{\text{sat}}\,[\text{mmHg}]\right) = A_i - \frac{B_i}{T\,[^\circ\text{C}] + C_i}
```

其中 $`P_i^{\text{sat}}`$ 為純組分 $`i`$ 的飽和蒸氣壓（程式內部統一以 $`1\text{ mmHg} = \frac{101.325}{760}\text{ kPa}`$ 換算為 kPa），$`T`$ 為溫度 [$`^\circ\text{C}`$]，$`A_i, B_i, C_i`$ 為純物質 Antoine 常數。

#### 修正拉午耳定律與等壓泡點條件

```math
y_i P = x_i \gamma_i(x_1, T)\,P_i^{\text{sat}}(T), \qquad \sum_{i=1}^{2} x_i \gamma_i(x_1, T)\,P_i^{\text{sat}}(T) - P = 0
```

其中 $`P`$ 為操作壓力 [kPa]，$`x_i, y_i`$ 分別為組分 $`i`$ 之液相與氣相莫耳分率 [-]，$`\gamma_i`$ 為液相活性係數 [-]（理想溶液即 $`\gamma_1 = \gamma_2 = 1`$）。汽液分配係數 $`K_i = y_i / x_i`$，相對揮發度 $`\alpha_{12} = K_1 / K_2`$。若在 $`x_1 \in (0, 1)`$ 內存在 $`y_1(x_1) - x_1 = 0`$，即為均相共沸點；其沸點低於兩純組分沸點者為最低沸點共沸物，高於兩純組分者為最高沸點共沸物。

#### NRTL 模型（Renon & Prausnitz, 1968）

```math
\tau_{12} = \frac{b_{12}}{R_g T_K}, \quad \tau_{21} = \frac{b_{21}}{R_g T_K}, \quad G_{12} = \exp(-\alpha_{12}\tau_{12}), \quad G_{21} = \exp(-\alpha_{12}\tau_{21})
```

```math
\ln\gamma_1 = x_2^2 \left[\tau_{21}\left(\frac{G_{21}}{x_1 + x_2 G_{21}}\right)^2 + \frac{\tau_{12} G_{12}}{(x_2 + x_1 G_{12})^2}\right]
```

```math
\ln\gamma_2 = x_1^2 \left[\tau_{12}\left(\frac{G_{12}}{x_2 + x_1 G_{12}}\right)^2 + \frac{\tau_{21} G_{21}}{(x_1 + x_2 G_{21})^2}\right]
```

其中 $`b_{12} = g_{12} - g_{22}`$ 與 $`b_{21} = g_{21} - g_{11}`$ 為交互作用能量參數 [cal/mol]，$`\alpha_{12}`$ 為非隨機參數 [-]，$`R_g = 1.9872\text{ cal/(mol}\cdot\text{K)}`$，$`T_K = T + 273.15`$ [K]。

#### Wilson 模型（Wilson, 1964）

```math
\Lambda_{12} = \frac{V_2}{V_1}\exp\!\left(-\frac{a_{12}}{R_g T_K}\right), \quad \Lambda_{21} = \frac{V_1}{V_2}\exp\!\left(-\frac{a_{21}}{R_g T_K}\right)
```

```math
\ln\gamma_1 = -\ln(x_1 + \Lambda_{12} x_2) + x_2\!\left(\frac{\Lambda_{12}}{x_1 + \Lambda_{12} x_2} - \frac{\Lambda_{21}}{\Lambda_{21} x_1 + x_2}\right)
```

```math
\ln\gamma_2 = -\ln(x_2 + \Lambda_{21} x_1) - x_1\!\left(\frac{\Lambda_{12}}{x_1 + \Lambda_{12} x_2} - \frac{\Lambda_{21}}{\Lambda_{21} x_1 + x_2}\right)
```

其中 $`V_1, V_2`$ 為純液體於參考溫度（25 °C）之莫耳體積 [$`\text{cm}^3/\text{mol}`$]，$`a_{12} = \lambda_{12} - \lambda_{11}`$ 與 $`a_{21} = \lambda_{21} - \lambda_{22}`$ 為能量交互作用參數 [cal/mol]。

#### 恆溫 Gibbs–Duhem 一致性檢核

```math
x_1 \left(\frac{\partial \ln\gamma_1}{\partial x_1}\right)_{T,P} + (1 - x_1) \left(\frac{\partial \ln\gamma_2}{\partial x_1}\right)_{T,P} = 0
```

用來以數值微分檢查活性係數方程式實作有無代數或正負號錯誤。

### 2.3 McCabe–Thiele 設計與非理想切點夾點

#### 質量平衡與內部流率

```math
F = D + B, \qquad F x_F = D x_D + B x_B \implies D = F\frac{x_F - x_B}{x_D - x_B}, \qquad B = F - D
```

```math
L = R D, \qquad V = (R + 1) D, \qquad \bar{L} = L + q F, \qquad \bar{V} = V - (1 - q) F
```

其中 $`F, D, B`$ 分別為進料、塔頂餾出液、塔底釜殘液莫耳流率 [kmol/h]；$`x_F, x_D, x_B`$ 為對應輕組分莫耳分率 [-]；$`R = L/D`$ 為回流比 [-]；$`q`$ 為進料熱狀況 [-]，定義為將 1 mol 進料完全轉化為飽和蒸氣所需加入的熱量與莫耳氣化潛熱之比：

```math
q = \frac{H_V - H_F}{H_V - H_L}
```

其中 $`H_V, H_L, H_F`$ 分別為飽和蒸氣、飽和液體與進料的莫耳焓 [kJ/kmol]。$`q > 1`$ 為過冷液體、$`q = 1`$ 為飽和液體、$`0 < q < 1`$ 為氣液兩相、$`q = 0`$ 為飽和蒸氣、$`q < 0`$ 為過熱蒸氣。

#### 操作線與無奇異點交點

精餾段操作線為 $`y_R(x) = \frac{R}{R + 1}x + \frac{x_D}{R + 1}`$，進料 $`q`$ 線寫成 $`q x - (q - 1)y = x_F`$。兩式聯立可得無奇異點的交點座標（對 $`q = 1`$ 與 $`q = 0`$ 皆直接成立）：

```math
x_{\text{int}} = \frac{x_D(q - 1) + x_F(R + 1)}{R + q}, \qquad y_{\text{int}} = \frac{q x_D + R x_F}{R + q}
```

汽提段操作線即連接 $`(x_B, x_B)`$ 與 $`(x_{\text{int}}, y_{\text{int}})`$ 的直線。

#### 全域最小回流比與切點夾點（Tangent Pinch）

當塔底蒸氣上升量 $`\bar{V} > 0`$ 時，操作線 $`y_{\text{op}}(x; R)`$ 在 $`(x_B, x_D)`$ 上隨 $`R`$ 嚴格遞減，因此定義淨空函數：

```math
g(R) = \min_{x \in (x_B, x_D)} \left[y^*(x) - y_{\text{op}}(x; R)\right]
```

求解單調方程式 $`g(R_{\min}) = 0`$，可同時找出常見的進料夾點，以及非理想平衡曲線具反曲點時發生的精餾段或汽提段切點夾點。

#### Murphree 氣相板效率

```math
y_n = y_{\text{op}}(x_n) + E_{MV}\left[y^*(x_n) - y_{\text{op}}(x_n)\right]
```

其中 $`x_n, y_n`$ 為第 $`n`$ 板離開之液相與氣相組成，$`y^*(x_n)`$ 為與 $`x_n`$ 平衡的氣相組成，$`E_{MV}`$ 為 Murphree 氣相板效率 [-]。

### 2.4 Fenske–Underwood–Gilliland（FUG）與 Kirkbride 簡捷法

取塔頂、進料與塔底相對揮發度的幾何平均值 $`\alpha_{\text{avg}} = (\alpha_D \alpha_F \alpha_B)^{1/3}`$。

#### Fenske（1932）全回流最少板數

```math
N_{\min} = \frac{\ln\!\left(\frac{x_D}{1 - x_D} \cdot \frac{1 - x_B}{x_B}\right)}{\ln(\alpha_{\text{avg}})}
```

#### Underwood（1948）最小回流比

先求解根 $`\theta \in (1, \alpha_{\text{avg}})`$，再代入求 $`R_{\min}`$：

```math
\frac{\alpha_{\text{avg}} x_F}{\alpha_{\text{avg}} - \theta} + \frac{1 - x_F}{1 - \theta} = 1 - q, \qquad R_{\min} = \frac{\alpha_{\text{avg}} x_D}{\alpha_{\text{avg}} - \theta} + \frac{1 - x_D}{1 - \theta} - 1
```

#### Gilliland 關聯式

令 $`X = \frac{R - R_{\min}}{R + 1}`$、$`Y = \frac{N - N_{\min}}{N + 1}`$：

- Molokanov（1972）：$`Y = 1 - \exp\!\left[\left(\frac{1 + 54.4 X}{11 + 117.2 X}\right)\left(\frac{X - 1}{\sqrt{X}}\right)\right]`$
- Eduljee（1975）：$`Y = 0.75\left(1 - X^{0.5668}\right)`$

#### Kirkbride（1944）進料板上下段比例

```math
\log_{10}\!\left(\frac{N_R}{N_S}\right) = 0.206 \log_{10}\!\left[\frac{B}{D}\cdot\frac{1 - x_F}{x_F}\cdot\left(\frac{x_B}{1 - x_D}\right)^2\right]
```

其中 $`N_R, N_S`$ 分別為進料板上方精餾段與下方汽提段（含再沸器）之板數。

### 2.5 設備尺寸、Turton 成本估算與經濟最佳化

#### Fair / Souders–Brown 塔徑與塔高

```math
F_{LV} = \frac{L}{V}\sqrt{\frac{\rho_V}{\rho_L}}, \qquad u_f = C_{sb}(F_{LV}, H_t)\left(\frac{\sigma}{20}\right)^{0.2}\sqrt{\frac{\rho_L - \rho_V}{\rho_V}}
```

```math
D_c = \sqrt{\frac{4 \dot{V}_V}{\pi f_{\text{flood}} f_{\text{active}} u_f}}, \qquad N_{\text{actual}} = \frac{N_{\text{trays, theo}}}{E_o}
```

```math
H_c = N_{\text{actual}} H_t + H_{\text{extra}}, \qquad V_{\text{vessel}} = \frac{\pi}{4} D_c^2 H_c
```

其中 $`F_{LV}`$ 為汽液動能參數 [-]（以各段莫耳比近似質量比，並分別核算塔頂 $`x_D`$ 與塔底 $`x_B`$ 兩截面取大者為控制塔徑 $`D_c`$ [m]）；$`\rho_L, \rho_V`$ 為液氣相密度 [$`\text{kg/m}^3`$]；$`\sigma`$ 為液相表面張力 [mN/m]；$`C_{sb}`$ 為 Fair (1961) 溢流係數 [m/s]；$`u_f`$ 為溢流氣速 [m/s]；$`\dot{V}_V`$ 為氣相體積流率 [$`\text{m}^3/\text{s}`$]；$`f_{\text{flood}} = 0.80`$ 為操作溢流分率；$`f_{\text{active}} = 0.88`$ 為篩板有效氣泡面積比例；$`H_t = 0.6096\text{ m}`$（24 in 塔板間距）；$`H_{\text{extra}} = 3.0\text{ m}`$（塔頂除霧與塔底儲液空間）；$`E_o`$ 為全塔板效率（預設 0.75）；$`H_c`$ 為塔高 [m]；$`V_{\text{vessel}}`$ 為圓柱塔殼體積 [$`\text{m}^3`$]。

#### 冷凝器與再沸器熱負荷及傳熱面積

```math
Q_C = \frac{V\,\Delta H_{\text{vap}, D}}{3.6}, \qquad Q_R = \frac{\bar{V}\,\Delta H_{\text{vap}, B}}{3.6}\;[\text{kW}], \qquad A_{HX} = \frac{1000\,Q}{U\,\Delta T_{\text{lm}}}\;[\text{m}^2]
```

其中 $`\Delta H_{\text{vap}, D}, \Delta H_{\text{vap}, B}`$ 分別為塔頂與塔底組成加權之莫耳氣化潛熱 [kJ/mol]；$`U`$ 為總傳熱係數（冷凝器取 $`850\text{ W/(m}^2\cdot\text{K)}`$、釜式再沸器取 $`1000\text{ W/(m}^2\cdot\text{K)}`$）；$`\Delta T_{\text{lm}}`$ 為對數平均溫差 [K]（冷凝端以飽和液體溫度 $`T_D`$ 保守估算，再沸端以等溫冷凝蒸汽 $`T_{\text{steam}} - T_B`$ 估算）。

#### Turton 設備成本與年總成本（TAC）最佳化

依 Turton et al. Appendix A（基準年 2001，$`\text{CEPCI}_{\text{base}} = 397.0`$）：

```math
\log_{10} C_p^0 = K_1 + K_2 \log_{10}(A) + K_3 \left[\log_{10}(A)\right]^2
```

```math
C_{BM} = C_p^0 \cdot (B_1 + B_2 F_M F_P)\cdot\frac{\text{CEPCI}_{\text{target}}}{397.0}
```

```math
C_{BM,\text{trays}} = C_p^0 \cdot N_{\text{actual}} \cdot F_{BM,\text{tray}} \cdot F_q \cdot \frac{\text{CEPCI}_{\text{target}}}{397.0}
```

其中 $`C_p^0`$ 為常壓碳鋼基準購置成本 [USD]；$`A`$ 為設備尺寸參數（塔殼為體積 $`\text{m}^3`$、篩板為截面積 $`\text{m}^2`$、換熱器為面積 $`\text{m}^2`$；若超出關聯式有效上下限則採 0.6 次方律外推並標註提示）；$`K_1, K_2, K_3, B_1, B_2`$ 為表列設備常數；$`F_M`$ 為材質因子（碳鋼 CS 為 1.0，不鏽鋼 SS304 塔殼為 3.1、換熱器為 2.73，篩板 $`F_{BM,\text{tray}}`$ 碳鋼為 1.0、SS304 為 1.8）；$`F_P`$ 為壓力因子（塔殼依 Turton Eq. A.2 計算，近常壓為 1.0，深真空為 1.25）；$`F_q`$ 為篩板數量因子（$`N_{\text{actual}} \ge 20`$ 時為 1.0，低於 20 時 $`\log_{10} F_q = 0.4771 + 0.08516\log_{10} N - 0.3473(\log_{10} N)^2`$）。總模組投資成本 $`C_{TM} = 1.18 \sum C_{BM}`$，以資本回收因子 $`\text{CRF} = \frac{i(1+i)^n}{(1+i)^n - 1}`$ 年化（$`i`$ 為年折現率，預設 10%；$`n`$ 為攤提年限，預設 10 年）：

```math
\min_{R > R_{\min}}\;\text{TAC}(R) = \text{CRF}\cdot C_{TM}(R) + 3.6\times 10^{-3}\,t_{\text{op}}\left(Q_C c_{CW} + Q_R c_{\text{steam}}\right)
```

預設運轉時數 $`t_{\text{op}} = 8000\text{ h/yr}`$、$`\text{CEPCI}_{2023} = 797.9`$、冷卻水 $`c_{CW} = 0.378\text{ USD/GJ}`$（30→40 °C）、低壓蒸汽 $`c_{\text{steam}} = 14.05\text{ USD/GJ}`$（5 barg，160 °C，無發電折抵，Turton Table 8.3）。若真空操作使 $`T_D < T_{cw,\text{out}} + 5\text{ K}`$，程式自動改用冰水（5→15 °C，$`4.43\text{ USD/GJ}`$）；若 $`T_B > T_{\text{steam}} - 10\text{ K}`$，則自動升級高壓蒸汽（41 barg，254 °C，$`17.70\text{ USD/GJ}`$）以符合熱力學第二定律。

---

## 3. 安裝與使用方式

### 3.1 環境與套件需求
- Python 3.10 以上（本專案於 Python 3.14 / Anaconda 環境開發與測試）
- 套件：`numpy`, `scipy`, `pandas`, `matplotlib`, `plotly`, `streamlit`, `pytest`

### 3.2 安裝步驟

```bash
git clone https://github.com/wang0524ethan/DistillPy.git
cd DistillPy
pip install -r requirements.txt
```

### 3.3 執行方式

**互動式網頁介面（Streamlit）**：

```bash
streamlit run app.py
```

開啟後可在左側調整物系、VLE 模型、壓力、進料條件、回流比與經濟參數，五個分頁會同步更新圖表並提供 CSV 與 PNG 下載。

**命令列執行（CLI）**：

```bash
# 執行四組內建物系基準驗證
python main.py --benchmark

# 對單一物系執行最適回流比與敏感度分析並存檔
python main.py --system Ethanol-Water --model NRTL --optimize --sensitivity --save-dir outputs
```

**執行單元測試**：

```bash
pytest -v
```

---

## 4. 執行成果展示與正確性驗證

### 4.1 課本例題與自動化測試核對
目前 `tests/` 共有 **43 項 `pytest` 測試全數通過**，涵蓋純物質沸點、恆溫 Gibbs–Duhem 殘差、泡露點互逆一致、五種進料 $`q`$ 值單調性、共沸點防呆、真空冰水自動切換、高徑比警示與 Matplotlib 圖表關閉檢查。

以 **Geankoplis（4th ed.）Examples 11.4-1 & 11.4-2**（Benzene–Toluene，101.3 kPa，$`F = 100\text{ kmol/h}`$，$`x_F = 0.45`$，$`x_D = 0.95`$，$`x_W = 0.10`$，過冷液體進料 $`327.6\text{ K}`$ 得 $`q = 1.195`$，$`R = 4.0`$）作為對照：

| 檢核項目 | Geankoplis 課本圖解值 | DistillPy 計算值 | 差異說明 |
| :--- | :---: | :---: | :--- |
| 塔頂 / 塔底流率 $`D, W`$ [kmol/h] | 41.2 / 58.8 | 41.18 / 58.82 | 質量守恆閉合殘差 $`< 10^{-12}`$ |
| 最小回流比 $`R_{\min}`$（Ex. 11.4-2） | ~1.17（夾點 $`x' \approx 0.49, y' \approx 0.702`$） | 1.133（夾點 $`x' = 0.491, y' = 0.705`$） | 連續 Antoine 曲線與課本 7 點手繪曲線微差（~3%） |
| 全回流最少板數 $`N_{\min}`$ | ~5.8 | 5.73 | 吻合 |
| 總理論板數 $`N_{\text{total}}`$（含再沸器） | ~7.6（進料板 4–5） | 7.39（進料板 #4） | 差約 0.2 板（手繪讀值與數值內插差異） |

### 4.2 四組物系常壓基準結果
執行 `python main.py --benchmark`（$`P = 101.325\text{ kPa}`$，$`F = 100\text{ kmol/h}`$，$`q = 1.0`$，碳鋼，$`\text{CEPCI} = 797.9`$，$`10\text{ yr}`$，$`i = 10\%`$，LP 蒸汽 $`14.05\text{ USD/GJ}`$）：

| 物系（模型） | 偵測共沸點 | 實驗 VLE RMSE ($`T`$ / $`y_1`$) | Gibbs–Duhem 最大殘差 | McCabe $`R_{\min}`$（夾點類型） | FUG $`N_{\text{mol}}`$ 誤差 | 無約束最適 $`R_{\text{opt}}/R_{\min}`$ | 最適實際板數 / 塔徑 / $`H/D`$ | 最低 TAC [USD/yr] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Benzene–Toluene (Raoult) | 無 | 0.148 °C / 0.0013 | `0.00e+00` | 1.106（Feed Pinch） | +8.1%（適用） | 1.018 | 31 板 / 1.04 m / 21 | 500,922 |
| Ethanol–Water (NRTL) | $`x=0.8820`$, $`78.08^\circ\text{C}`$ | 0.295 °C / 0.0092 | `1.15e-10` | 1.260（Rectifying Tangent Pinch；進料交點 0.790） | -60.9%（不適用） | 1.080 | 52 板 / 0.61 m / **57** | 402,486 |
| Methanol–Water (NRTL) | 無 | 0.301 °C / 0.0065 | `9.19e-11` | 0.657（Feed Pinch） | +5.6%（警示） | 1.021 | 24 板 / 0.56 m / 31 | 382,562 |
| Acetone–Water (NRTL) | 無 | 1.145 °C / 0.0132 | `6.74e-11` | 0.275（Rectifying Tangent Pinch；進料交點 0.236） | ∞（不適用） | 1.154 | 20 板 / 0.40 m / 38 | 175,297 |

### 4.3 非理想 VLE 與實驗數據比較
以 Ethanol–Water 為例，在 101.3 kPa 下將 NRTL、Wilson、Raoult's Law 與 Carey & Lewis (1932) 實驗數據疊圖比較。Raoult's Law 完全無法反映低濃度區的強正偏差與共沸點，而 NRTL 與 Wilson 皆能將氣相組成 RMSE 控制在 0.01 以內。

![Ethanol-Water VLE Comparison](assets/vle_ethanol_water.png)

### 4.4 McCabe–Thiele：理想系統與切點夾點比較
下圖左為 Benzene–Toluene（進料夾點），右為 Ethanol–Water（$`x_F = 0.25, x_D = 0.82, x_B = 0.02`$）。在乙醇–水系統中，平衡曲線於高濃度區向對角線彎曲，形成精餾切點夾點（金色星號，$`x_{\text{pinch}} = 0.688`$）。真實最小回流比為 $`R_{\min} = 1.2605`$，比直接取進料 $`q`$ 線交點所得的 $`0.7896`$ 高出 59.6%（亦即進料交點法低估了 37.4%）。這也說明為什麼同一條件下 FUG 簡捷法會低估理論板數達 60.9%。

| Benzene–Toluene (Raoult, Feed Pinch) | Ethanol–Water (NRTL, Rectifying Tangent Pinch) |
| :---: | :---: |
| ![Benzene-Toluene McCabe-Thiele](assets/mccabe_benzene_toluene.png) | ![Ethanol-Water McCabe-Thiele](assets/mccabe_ethanol_water.png) |

### 4.5 經濟權衡、經驗法則比較與高徑比限制
下圖為 Ethanol–Water (NRTL) 在預設參數下的年總成本分解，黃色底帶為常見經驗法則 $`1.2\text{–}1.5 \times R_{\min}`$。

![Ethanol-Water Economic Trade-off](assets/economics_ethanol_water.png)

從結果可以觀察到兩個在實際化工廠設計上很重要的現象：

1. **為何無約束最優點低於 $`1.2\text{–}1.5 \times R_{\min}`$**：在 10 年攤提與 LP 蒸汽 $`14.05\text{ USD/GJ}`$ 下，公用設施操作費佔年總成本約 79%，把純數學最佳解推到 $`1.08 \times R_{\min}`$（TAC 402.5k USD/yr）。若改採 Luyben 教材常用的 3 年回收期與 $`7.78\text{ USD/GJ}`$ 蒸汽單價（或改用不鏽鋼 SS304），$`R_{\text{opt}}/R_{\min}`$ 就會往右移至 1.17 附近。
2. **機械結構與操作裕度限制（$`H/D`$ 檢查）**：在 $`1.08 \times R_{\min}`$ 處雖然 TAC 最低，但實際塔板高達 52 板、塔徑僅 0.61 m，高徑比 $`H/D = 57`$，遠超過板式塔常見的結構上限（$`H/D \le 20\text{–}30`$），因此程式會自動發出高徑比警示。若將操作回流比提高到 $`1.3 \times R_{\min}`$，TAC 只增加約 6.7%（429.3k USD/yr），但板數可降為 27 板、$`H/D`$ 降回 30，同時保有抗擾動的操作裕度。這正反映實務設計不能只看單一目標函數最低點，還必須同時兼顧機械與控制可行性。

### 4.6 敏感度分析
對 Ethanol–Water (NRTL) 進行參數掃描與龍捲風排序（下圖）。可以發現當塔頂純度 $`x_D`$ 從 0.82 往共沸點（0.882）僅提高 0.03 至 0.85 時，TAC 暴增 +28.3%，但往下降低 0.03 只節省 13.7%，呈現逼近共沸點時強烈的非線性成本壁壘；此外，右下圖顯示蒸汽單價從 8.4 升到 22.5 USD/GJ 時，最適倍數 $`R_{\text{opt}}/R_{\min}`$ 會由 1.115 單調下降至 1.055。至於進料熱狀況 $`q`$ 下降使塔本身 TAC 減少，主要是因為氣相進料分率提高降低了塔底再沸器負荷，實際應用須將上游進料預熱器成本一併考量。

![Ethanol-Water Sensitivity Suite](assets/sensitivity_ethanol_water.png)

![Ethanol-Water Tornado Ranking](assets/tornado_ethanol_water.png)

---

## 5. 程式架構與理論原理對應

### 5.1 檔案結構

```text
DistillPy/
├── app.py                   # Streamlit 互動介面
├── main.py                  # 命令列執行與基準測試腳本
├── distillpy/
│   ├── __init__.py          # 公開介面匯出
│   ├── data.py              # 物性常數、NRTL/Wilson 參數、實驗 VLE 與 Turton 成本係數
│   ├── thermo.py            # Antoine / Raoult / NRTL / Wilson、泡露點、共沸偵測、Gibbs-Duhem
│   ├── mccabe.py            # 質量平衡、q 線交點、切點夾點 R_min、逐板計算與 Murphree 效率
│   ├── shortcut.py          # FUG 簡捷法、Kirkbride 與適用性檢核
│   ├── economics.py         # Fair 塔徑、LMTD、Turton 成本、H/D 與第二定律檢查、TAC 最佳化
│   ├── sensitivity.py       # 單變數參數掃描與龍捲風分析
│   └── plotting.py          # Matplotlib 靜態出圖與 Plotly 互動圖表
├── tests/                   # 43 項 pytest 單元與物理測試
├── scripts/
│   └── generate_assets.py   # 產出本文件所有驗證圖檔
├── assets/                  # 產出之驗證圖檔
├── DEVELOPMENT.md           # 開發歷程、遇到的問題與原創說明
└── AI_USAGE.md              # AI 協作與驗證紀錄
```

### 5.2 模組函式與理論對應表

| 模組與函式 | 對應理論與方程式（第 2 節） | 實作方法 |
| :--- | :--- | :--- |
| `thermo.antoine_psat_kpa()`<br>`thermo.boiling_point_c()` | Antoine 方程式與純物質沸點（2.2） | 解析公式計算與 mmHg / kPa 單位換算 |
| `thermo.VLEModel.activity_coefficients()` | Raoult、NRTL (1968)、Wilson (1964)（2.2） | 計算液相活性係數 $`(\gamma_1, \gamma_2)`$，處理純組分端點 |
| `thermo.VLEModel.bubble_point()`<br>`thermo.VLEModel.dew_point()` | 修正拉午耳定律等壓泡露點條件（2.2） | `scipy.optimize.brentq` 區間求根（精度 `1e-10`） |
| `thermo.VLEModel._find_azeotrope()` | 共沸點條件 $`y_1(x_1) - x_1 = 0`$（2.2） | 201 點網格變號搜尋後以 `brentq` 精細求解並判別高低沸點 |
| `thermo.VLEModel.gibbs_duhem_max_residual()` | 恆溫 Gibbs–Duhem 方程式（2.2） | 中央有限差分（$`\Delta x = 10^{-6}`$）計算全組成最大殘差 |
| `mccabe.operating_intersection()` | 精餾操作線與 $`q`$ 線聯立交點（2.3） | 以 $`2\times 2`$ 封閉解消去 $`q=1`$ 除零奇異點 |
| `mccabe.compute_minimum_reflux()` | 全域 $`R_{\min}`$ 與切點夾點（2.3） | 以向量化 `PchipInterpolator` 評估淨空函數 $`g(R)=0`$ 並以 `brentq` 求解 |
| `mccabe.design_column()` | 質量平衡、逐板分離與 Murphree 效率（2.3） | 由塔頂向下逐板求根，自動定位最適進料板並算分數末板 |
| `shortcut.fug_shortcut_design()`<br>`shortcut.compare_with_mccabe()` | Fenske、Underwood、Gilliland、Kirkbride（2.4） | `brentq` 解 Underwood 根 $`\theta`$，並依 $`\alpha_{\max}/\alpha_{\min}`$ 判斷適用性 |
| `economics.evaluate_column_economics()` | Fair 溢流塔徑、LMTD、Turton $`C_{BM}`$ 與 CRF（2.5） | 核算塔頂／塔底控制塔徑、檢查 $`H/D`$ 與第二定律溫差後計算年化成本 |
| `economics.optimize_reflux_ratio()` | 最小化年總成本 $`\text{TAC}(R)`$（2.5） | 靠 $`R_{\min}`$ 端加密掃描後以 `scipy.optimize.minimize_scalar`（Bounded Brent）精細求極值 |
| `sensitivity.sweep_parameter()`<br>`sensitivity.tornado_sensitivity()` | 單變數參數敏感度與成本排序（4.6） | 逐點重求最適回流比並依 TAC 變動幅度排序 |

---

## 6. 參考資料來源

1. Geankoplis, C. J. (2003). *Transport Processes and Separation Process Principles* (4th ed.). Prentice Hall. (Table 11.1-1 Benzene–Toluene VLE; Examples 11.4-1 & 11.4-2).
2. Smith, J. M., Van Ness, H. C., Abbott, M. M., & Swihart, M. T. (2018). *Introduction to Chemical Engineering Thermodynamics* (8th ed.). McGraw-Hill. (Modified Raoult's Law, NRTL, Wilson, Gibbs–Duhem consistency).
3. Renon, H., & Prausnitz, J. M. (1968). Local compositions in thermodynamic excess functions for liquid mixtures. *AIChE Journal*, 14(1), 135–144.
4. Wilson, G. M. (1964). Vapor–liquid equilibrium. XI. A new expression for the excess free energy of mixing. *J. Am. Chem. Soc.*, 86(2), 127–130.
5. Gmehling, J., & Onken, U. (1977–). *Vapor–Liquid Equilibrium Data Collection*, DECHEMA Chemistry Data Series, Vol. I. (NRTL / Wilson 二元交互作用參數與 Ethanol–Water、Methanol–Water、Acetone–Water 等壓實驗 VLE 數據).
6. Carey, J. S., & Lewis, W. K. (1932). Studies in distillation: Liquid–vapor equilibria of ethyl alcohol–water mixtures. *Ind. Eng. Chem.*, 24(8), 882–883（亦收錄於 *Perry's Chemical Engineers' Handbook*）.
7. NIST Chemistry WebBook (SRD 69). https://webbook.nist.gov/chemistry/ （純組分 Antoine 常數、分子量與氣化潛熱）.
8. Seader, J. D., Henley, E. J., & Roper, D. K. (2011). *Separation Process Principles* (3rd ed.). Wiley. (Fenske 1932, Underwood 1948, Gilliland 1940, Molokanov 1972, Eduljee 1975, Kirkbride 1944, Fair 1961 溢流關聯式).
9. Turton, R., Shaeiwitz, J. A., Bhattacharyya, D., & Whiting, W. B. (2018). *Analysis, Synthesis, and Design of Chemical Processes* (5th ed.). Prentice Hall. (Appendix A Tables A.1, A.4, A.6 & Fig. A.19 Bare Module Cost; Table 8.3 公用設施單價; CEPCI 調整).
10. Luyben, W. L. (2013). *Distillation Design and Control Using Aspen Simulation* (2nd ed.). Wiley. (TAC 回收期與蒸汽成本對最適回流比之影響).
11. 使用之 Python 開源套件：NumPy、SciPy、Pandas、Matplotlib、Plotly、Streamlit、pytest。
