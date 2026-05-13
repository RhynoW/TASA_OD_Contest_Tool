# Orbital_Intercept_research_app.py — RPO Research Platform  
# Orbital_Intercept_research_app.py — RPO 研究級模擬平台

**Audience:** Mechanical engineering / aerospace graduate students and researchers  
**目標族群：** 機械工程與航太相關之大學高年級與研究所學生、研究人員  

**Topic:** Rendezvous and Proximity Operations (RPO)  
**主題：** 衛星交會與近距操作（Rendezvous and Proximity Operations, RPO）  

**Framework:** Streamlit  
**開發框架：** Streamlit 網頁應用  

**Physics engine:** `gmat_style_intercept_sim_v4.py`  
**物理核心：** `gmat_style_intercept_sim_v4.py` 軌道力學模組  

---

## Launch  
## 啟動方式

```bash
streamlit run Orbital_Intercept_research_app.py
```

- Opens the RPO research app at `http://localhost:8501`.  
- 於瀏覽器開啟 RPO 研究版應用程式，預設網址為 `http://localhost:8501`。

---

## Theoretical framework  
## 理論架構與主要參考

| Method 方法 | Source 參考文獻 |
| --- | --- |
| Quasi‑nonsingular ROE 準非奇異相對軌道元素 | D'Amico (2010), DLR‑FB 2010‑09 |
| J2‑secular ROE STM J2 長期 ROE 狀態轉移矩陣 | König, Guffanti, D'Amico (2018), AAS 17‑562 |
| CW analytical solution CW 解析解 | Clohessy & Wiltshire (1960) |
| NMC drift‑free condition NMC 無漂移條件 | Schaub & Junkins (2018) |
| GVE B‑matrix GVE B 矩陣 | Gauss Variational Equations for circular orbit 圓軌道情形下的 Gauss 變分方程 |
| Lambert / Izzo Lambert 問題（Izzo 演算法） | Izzo (2015), Celest. Mech. Dyn. Astr. 121(1) |

---

## Interface overview  
## 介面總覽

```text
Sidebar 側邊欄
  ├── Preset scenarios (4 research cases)     預設研究情境（4 組）
  ├── Chaser orbital elements                Chief / Chaser 軌道要素
  ├── Deputy/Target orbital elements         Deputy / Target 軌道要素
  ├── Mission constraints                    任務限制條件
  ├── RPO analysis parameters                RPO 分析參數（KOS 半徑、燃燒緯度等）
  ├── 🚀 Run Mission Optimiser               執行任務最佳化
  └── 🛸 Run LVLH Trajectory                 執行 LVLH 軌跡計算

Main area (5 tabs) 主視窗（五個分頁）
  ├── 🚀 Mission Optimiser                   任務最佳化
  ├── 🛸 LVLH / RPO Visualisation            LVLH / RPO 可視化  ← 核心 RPO 視圖
  ├── 📐 ROE Analysis                        ROE 相對軌道元素分析
  ├── 🛡️ Safety & Conjunction               安全與交會風險
  └── 🔧 Formation Design                    編隊設計
```

---

## Preset scenarios  
## 預設情境

| Name 名稱 | Orbit 軌道 | Strategy 策略 | Use case 使用情境 |
| --- | --- | --- | --- |
| ISS Proximity Operations | 410 km / 51.6° | Lambert | 終端近距接近與攔截 / Terminal approach & capture |
| Debris Characterisation | 600 km / 97.8° SSO | Lambert | 太空碎片近距觀測 / Close‑proximity inspection |
| Formation Flying — PCO | 550 km / 28.5° | CW two‑impulse | 被動繞飛編隊軌道（PCO）/ Passive circumnavigation orbit |
| High‑Altitude Rendezvous (GTO) | 800–850 km / 45° | Lambert | 長時間 phasing 與高軌交會 / Extended phasing rendezvous |

---

## Tab details  
## 各分頁功能說明

### 🚀 Mission Optimiser — 任務最佳化

Runs Differential Evolution optimisation over the burn sequence (same engine as the education app), then displays mission‑level results.  
使用與教學版相同的差分演化最佳化器，在給定策略下搜尋燃燒序列，並顯示任務層級結果。

- ECI 3D trajectory with Earth sphere, orbital rings, intercept path, animated markers  
  ECI 三維軌跡：地球球體、chief/deputy 軌道環、攔截轉移軌跡與動態標記。
- Burn sequence table: time, ΔV magnitude, RSW components  
  燃燒序列表格：時間戳、ΔV 大小與 RSW 分量。
- Mission metrics: total ΔV, fuel consumed, intercept time, min separation  
  任務指標：總 ΔV、燃料消耗、攔截時間與最小分離距離。

此分頁主要負責「找出一組可行任務方案」，後續 RPO 分析分頁可在此基礎上做 LVLH 與 ROE 檢視。

---

### 🛸 LVLH / RPO Visualisation — LVLH / 近距操作可視化

This is the core RPO analysis tab. It requires clicking **“🛸 Run LVLH Trajectory”** in the sidebar (independent of the mission optimiser).  
此為 RPO 核心視圖，需要在側邊欄按下 **「🛸 Run LVLH Trajectory」** 以執行 LVLH 軌跡計算，可獨立於任務最佳化運作。

#### 3D LVLH plot  
#### 三維 LVLH 相對軌跡圖

Plotly 3D scatter with multiple traces:  
使用 Plotly 三維散佈圖呈現多條軌跡：

| Trace 軌跡 | Meaning 意義 |
| --- | --- |
| Colour‑coded trajectory | 數值 propagation 得到的真實相對運動；顏色代表經過時間（Viridis 色階） / True numerical relative motion, colour = elapsed time |
| Keep‑Out Sphere (KOS) | 以 chief 為中心的半透明紅色球體，半徑可由使用者設定 / Semi‑transparent red sphere centred on the chief; user‑configurable radius |
| CW analytical overlay | 虛線紅軌跡：相同初始條件下的 CW 線性解析解 / Dashed red line — linearised CW solution |
| NMC reference | 點狀琥珀色軌跡：Natural Motion Circumnavigation (無漂移自然運動) / Dotted amber — NMC drift‑free reference |
| Start / end markers | 橙色星形標記 t₀，紅色叉號標記 t_f / Orange star at t₀, red ✕ at t_f |

Axis convention: X = S (along‑track), Y = R (radial), Z = W (cross‑track).  
軸定義：X = S 沿軌道方向，Y = R 徑向，Z = W 軌道法向；符合常見 RPO 工程圖慣例。

#### 2D projections  
#### 2D 投影圖

Three additional 2D panels below the 3D view:  
在 3D 圖下方再提供三個 2D 投影視窗：

| Panel 視窗 | Axes 座標 | Insight 物理意義 |
| --- | --- | --- |
| R‑S plane | Radial vs Along‑track | 顯示橢圓軌跡形狀；對 NMC 約為 A_S : A_R = 2 : 1 / Ellipse shape; 2:1 A_S:A_R ratio for NMC |
| S‑W plane | Along‑track vs Cross‑track | 觀察面內與面外運動耦合 / In‑plane vs out‑of‑plane coupling |
| R‑W plane | Radial vs Cross‑track | 反映傾角及面差造成的 W 分量 / Orbital inclination and plane‑difference effects |

#### Time series  
#### 時間序列圖

- Separation distance `|Δr|` (km) — with KOS radius reference line  
  相對距離 `|Δr|`（km），並標出 KOS 半徑參考線。
- Approach rate `d|Δr|/dt` (km/s) — negative values indicate closing motion  
  接近速率 `d|Δr|/dt`（km/s）；負值代表正在靠近，正值代表遠離。

#### LVLH computation notes  
#### LVLH 計算說明

Numerical propagation (`compute_rpo_trajectory`) calls `propagate_universal` at each time step for both chief and deputy, then transforms relative position and velocity into RSW at every step:  
數值函式 `compute_rpo_trajectory` 每一時間步都對 chief 與 deputy 呼叫 `propagate_universal`，再將相對位置與速度轉換到當下的 RSW 座標：

```python
T = eci_to_rsw_matrix(r_c, v_c)          # instantaneous basis 即時 RSW 基底
dr_rsw = T @ (r_d - r_c)
dv_rot = (v_d - v_c) - ω × (r_d - r_c)  # 扣除旋轉座標系的科氏項 subtract Coriolis
dv_rsw = T @ dv_rot
```

此實作同時保留了座標旋轉效應與真實數值傳播，適合用於對照線性 HCW 解與非線性真實軌跡。

---

### 📐 ROE Analysis — 相對軌道元素分析

#### Quasi‑nonsingular ROE vector  
#### 準非奇異 ROE 向量

The app uses the D’Amico‑style quasi‑nonsingular ROE definition:  
使用 D’Amico 形式的準非奇異相對軌道元素定義：

```text
δoe = [δa, δλ, δeₓ, δeᵧ, δiₓ, δiᵧ]   (dimensionless, scaled by 1/a_c)
```

| Component 分量 | Definition 定義 | Geometric meaning 幾何意義 |
| --- | --- | --- |
| δa | (a_d − a_c) / a_c | 半長軸差，相對於 chief 的比例；決定 along‑track 漂移 |
| δλ | (u_d − u_c) + (Ω_d − Ω_c)cos i | 相對平均經度；代表 along‑track 初始偏移 |
| δeₓ | e_d cos ω_d − e_c cos ω_c | 離心率向量 x 分量 / x‑component of eccentricity vector |
| δeᵧ | e_d sin ω_d − e_c sin ω_c | 離心率向量 y 分量 / y‑component of eccentricity vector |
| δiₓ | i_d − i_c | 傾角差，面外振幅的一部分 / Differential inclination |
| δiᵧ | (Ω_d − Ω_c) sin i | RAAN 差在軌道面內的投影 / Differential RAAN projected into the orbit plane |

#### ROE geometric interpretation  
#### ROE 對應的幾何量

| Quantity 量 | Formula 公式 | Physical meaning 物理意義 |
| --- | --- | --- |
| Relative eccentricity | `δe = √(δeₓ² + δeᵧ²)` | 徑向振幅（以 a_c 歸一化）/ Radial oscillation amplitude / a_c |
| Relative inclination | `δi = √(δiₓ² + δiᵧ²)` | 跨軌道面振幅（以 a_c 歸一化）/ Cross‑track oscillation amplitude / a_c |
| Radial semi‑axis | `A_R = a_c · δe` (km) | 徑向最大偏移量 / Peak radial excursion |
| Along‑track semi‑axis | `A_S = 2 a_c · δe` (km) | 沿軌道半軸，對 NMC 而言約為徑向的兩倍 / Along‑track semi‑axis, ~2 A_R for NMC |
| Cross‑track amplitude | `A_W = a_c · δi` (km) | 軌道面外最大偏移量 / Peak cross‑track excursion |
| Along‑track drift | `−3π a_c δa` km/orbit | 每軌道週期的沿軌道漂移距離（若 δa ≠ 0）/ Drift per orbit if δa ≠ 0 |

#### J2‑secular ROE propagation  
#### J2 長期 ROE 演化

Implements the closed‑form J2‑secular STM of König‑Guffanti‑D’Amico (2018) over time τ:  
根據 König–Guffanti–D’Amico (2018) 的解析公式，提供 ROE 在 J2 攝動下的長期演化：

```text
κ = (3/4) J₂ Rₑ² √μ / (a^3.5 η⁴)      # J2 precession rate coefficient
η = √(1 − e²)                         # eccentricity factor

Along-track secular drift:
  δλ(τ) = δλ₀ − (3/2) n δa · τ + 2κ sin(2i) δiᵧ · τ

Apsidal precession (rotation of δe vector):
  φ(τ)   = κ η (5cos²i − 1) · τ
  δeₓ(τ) =  cos φ · δeₓ₀ + sin φ · δeᵧ₀
  δeᵧ(τ) = −sin φ · δeₓ₀ + cos φ · δeᵧ₀

δa, δiₓ, δiᵧ are J2‑invariant at first order.
δa、δiₓ、δiᵧ 在一階 J2 模型下保持不變。
```

Plots show δoe components vs propagation time (0–30 days), with and without J2.  
圖表呈現在有／無 J2 情況下，δoe 各分量在 0–30 天內的演變差異。

#### GVE B‑matrix (circular orbit)  
#### 圓軌道情況下的 GVE B 矩陣

Maps impulsive ΔV_RSW to changes in scaled ROE:  
將 impulsive ΔV_RSW 映射為 Δ(a · δoe)：

```text
Δ(a · δoe) = (1/n) B(u) · ΔV_RSW

B(u) = [  0       2        0  ]
       [ −2       0        0  ]
       [  sin u   2cos u   0  ]
       [ −cos u   2sin u   0  ]
       [  0       0      cos u ]
       [  0       0      sin u ]
```

where u = argument of latitude (ω + M) at the burn time.  
其中 u 為燃燒時刻的緯度參數（argument of latitude, ω + M）。

The app displays the numerical 6×3 B‑matrix for the user‑selected argument of latitude u.  
應用程式會計算並顯示對應 u 值下的數值 B 矩陣，供 ΔROE 設計與解析比較。

---

### 🛡️ Safety & Conjunction — 安全與交會風險分析

#### RPO phase classification  
#### RPO 階段分類

Each trajectory sample is tagged by separation distance:  
依相對距離將軌跡點分類為不同 RPO 階段：

| Phase 階段 | Range 距離範圍 | Risk level 風險等級 |
| --- | --- | --- |
| Far Field 遠場 | > 100 km | Low 低 |
| Mid‑range 中距 | 5 – 100 km | Moderate 中 |
| Close Proximity 近距 | 0.1 – 5 km | High 高 |
| Terminal 終端 | < 100 m | Critical 極高 |

可在時間序列圖中以顏色區分各階段，協助檢視是否在適當距離才進入更高風險區域。

#### Keep‑Out Sphere (KOS) analysis  
#### Keep‑Out Sphere（KOS）分析

- Detects all time intervals where `|Δr| < r_KOS`.  
  偵測所有相對距離 `|Δr|` 小於設定 KOS 半徑 `r_KOS` 的時間區段。
- Reports: number of violations, total dwell time inside KOS, minimum approach distance.  
  輸出：違規次數、在 KOS 內停留的總時間以及整體最小接近距離。
- Displays a KOS violation timeline with highlighted segments.  
  在時間軸上以高亮區段標示 KOS 違規區間，視覺化呈現風險分布。

#### Safety recommendations  
#### 安全建議與規則式判斷

Simple rule‑based guidance derived from KOS and phase analysis:  
根據 KOS 與階段分析給出簡單規則式建議：

- If minimum approach < 0.05 km → critical alert; trajectory considered unsafe.  
  若最小接近距離小於 0.05 km → 發出「高度危險」警示，認定軌跡極不安全。
- If any KOS violation → suggest add burns or modify ROE to increase clearance.  
  若出現 KOS 違規 → 建議增加修正脈衝或調整 ROE 以增加安全距離。
- Drift‑free NMC condition (δa ≈ 0) check for long‑term passive formations.  
  對長期被動編隊檢查 NMC 無漂移條件（δa ≈ 0），提醒使用者長時間漂移風險。

---

### 🔧 Formation Design — 編隊設計工具

#### ROE‑based formation specification  
#### 基於 ROE 的編隊幾何指定

User specifies a desired relative orbit geometry using δoe sliders; the app computes derived geometry and previews motion:  
使用者透過 δoe slider 設定目標相對軌道幾何，系統計算對應的幾何量並預覽運動：

- Geometric parameters: A_R, A_S, A_W, along‑track drift per orbit.  
  幾何量：A_R、A_S、A_W 以及每軌道週期的 along‑track 漂移量。
- CW analytical preview plot in the R‑S plane for the specified ROE.  
  在 R‑S 平面上顯示依 CW 解算出的預期相對軌跡。
- J2‑secular evolution for 30 days showing apsidal rotation of the δe vector.  
  顯示 30 天內在 J2 作用下 δe 向量的進動與相對軌跡形狀變化。

#### Minimum‑norm single‑impulse ΔV  
#### 最小範數單次脈衝設計

Solves the least‑squares problem based on the GVE B‑matrix for a burn at argument of latitude u:  
利用 GVE B 矩陣，在指定 argument of latitude u 下求解最小範數單次 ΔV：

```python
dv = lstsq(B(u) / n, Δ(a · δoe))
```

The app displays required ΔV_RSW components and total magnitude.  
系統會輸出對應的 ΔV_R、ΔV_S、ΔV_W 分量及其總大小。

Note: this is a first‑order linearised estimate assuming a circular chief orbit and a single impulsive burn.  
注意：此結果為一階線性化近似，假設 chief 為圓軌道且僅施加一次 impulsive burn，適合用於初步設計與教學。

---

## Key functions (RPO module)  
## 重要函式一覽（RPO 模組）

| Function 函式 | Description 說明 |
| --- | --- |
| `eci_to_rsw_matrix(r, v)` | 建立即時 3×3 ECI→RSW 旋轉矩陣 / Instantaneous ECI→RSW rotation matrix |
| `state_to_lvlh(r_c, v_c, r_d, v_d)` | 將 chief/deputy 狀態轉換為 RSW 相對狀態（含科氏修正）/ Relative state in RSW with Coriolis correction |
| `compute_rpo_trajectory(...)` | 數值求得 LVLH 相對軌跡 / Numerical LVLH trajectory propagation |
| `cw_analytical(x0,y0,z0,xd0,yd0,zd0,n,t)` | CW 解析解，從初始狀態閉式求解 / CW closed‑form solution |
| `nmc_velocity(x0, n)` | 計算 NMC 無漂移條件下的初始速度，如 ẏ₀ = −2n x₀ / Drift‑free initial velocity for NMC |
| `compute_roe(...)` | 由 COE 計算 quasi‑nonsingular ROE / COE→ROE conversion |
| `roe_geometry(roe, a_c)` | 將 ROE 轉成幾何量（A_R, A_S, A_W 等）/ ROE→geometric dimensions (km) |
| `j2_roe_propagate(roe0, a, e, i, tau)` | 用 J2‑secular STM 推進 ROE / J2‑secular ROE propagation |
| `b_matrix_circular(a, u_rad)` | 圓軌道下的 6×3 GVE B 矩陣 / 6×3 GVE B‑matrix at argument of latitude u |
| `separation_analysis(traj)` | 分析軌跡之 KOS 違規與最小距離 / KOS violation detection and metrics |
| `rpo_phase(sep_km)` | 依距離分類 RPO 階段 / Phase classification by separation distance |

---

## Session state keys  
## Session State 變數

| Key 鍵值 | Description 說明 |
| --- | --- |
| `rpo_traj` | `compute_rpo_trajectory` 的輸出 dict，包含 LVLH 軌跡與相關時序資料 / Output dict from `compute_rpo_trajectory` |
| `last_result` | 由任務最佳化器產生的 `(chaser, target, burns, MissionResult)` 四元組 / Last `(chaser, target, burns, MissionResult)` from mission optimiser |