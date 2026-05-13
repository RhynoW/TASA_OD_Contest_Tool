# Orbital_Intercept_app.py — Bilingual STEM Education App  
# Orbital_Intercept_app.py — 雙語 STEM 軌道攔截教學應用

**Audience:** High-school physics / STEM courses  
**目標族群：** 高中物理與 STEM 課程學生與教師  

**Language:** 中文 ↔ English (runtime toggle)  
**介面語言：** 中文 / English 於執行時切換  

**Framework:** Streamlit  
**開發框架：** Streamlit 網頁應用  

**Physics engine:** `gmat_style_intercept_sim_v4.py`  
**物理核心：** `gmat_style_intercept_sim_v4.py` 軌道力學模組  

---

## Launch  
## 啟動方式

```bash
streamlit run Orbital_Intercept_app.py
```

- Opens the education app in your browser at `http://localhost:8501`.  
- 於瀏覽器開啟教學版應用程式，預設網址 `http://localhost:8501`。

---

## Interface overview  
## 介面總覽

The app opens on five sub‑tabs sharing a single sidebar. Run the optimiser once from the sidebar; all tabs update automatically.  
應用程式包含共用的側邊欄與五個主視窗分頁。從側邊欄執行一次最佳化後，所有分頁會同步更新。

```text
Sidebar 側邊欄
  ├── Language toggle (中文 / English)        語言切換
  ├── Preset scenarios                        預設情境
  ├── Chaser parameters                       追蹤星參數
  ├── Target parameters                       目標星參數
  ├── Mission constraints                     任務限制條件
  ├── Guidance strategy                       制導策略
  └── 🚀 Run Optimisation button              執行最佳化按鈕

Main area 主視窗
  ├── 📊 Full Results                         完整結果
  ├── 🌍 3D Orbit                             3D 軌道視圖
  ├── 📈 Flight History                       飛行歷程
  ├── 📋 Mission Analysis                     任務分析
  └── 📚 Classroom                            教室模式
```

---

## Sidebar controls  
## 側邊欄控制項目

### Preset scenarios  
### 預設情境

Four one‑click presets load a physically meaningful configuration. The sidebar also accepts manual parameter entry.  
提供四個一鍵載入的典型軌道情境，方便快速示範；亦可手動調整側邊欄中的各項參數。

---

### Chaser (追蹤星) parameters  
### 追蹤星參數設定

| Control 控制項 | Range 範圍 | Description 說明 |
| --- | --- | --- |
| Altitude 軌道高度 | 300 – 1000 km | 圓形軌道高度（追蹤星） / Circular orbit altitude of the chaser |
| Fuel mass 燃料質量 | 20 – 500 kg | 初始推進劑質量 / Initial propellant load |
| Total mass 總質量 | 200 – 2000 kg | 任務開始的濕質量 / Wet mass at mission start |
| Isp 比衝 | 200 – 450 s | 火箭比衝 / Specific impulse |
| *(Advanced expander 進階選單)* | — | 傾角、離心率、RAAN、近地點幅角、真近點角等軌道要素 / Inclination, eccentricity, RAAN, argument of perigee, true anomaly |

---

### Target (目標星) parameters  
### 目標星參數設定

| Control 控制項 | Range 範圍 | Description 說明 |
| --- | --- | --- |
| Altitude 軌道高度 | 300 – 1200 km | 圓形軌道高度（目標星） / Circular orbit altitude of the target |
| Phase angle 相位角 | 0 – 360 ° | 相對於追蹤星的真近點角差 / True‑anomaly offset from the chaser |
| *(Advanced expander 進階選單)* | — | 傾角、離心率、RAAN、近地點幅角 / Inclination, eccentricity, RAAN, argument of perigee |

---

### Mission constraints  
### 任務限制條件

| Control 控制項 | Range 範圍 | Description 說明 |
| --- | --- | --- |
| Time limit 時間上限 | 6 – 120 h | 任務允許的最長持續時間 / Maximum mission duration |
| Fuel budget 燃料預算 | 10 – 300 kg | 最佳化器使用的燃料上限（獨立於物理上限） / Optimiser fuel cap (separate from physical ΔV limit) |
| Capture radius 捕獲半徑 | 1 – 50 km | 判定攔截成功的距離半徑 / Success sphere radius for intercept |

---

### Guidance strategy  
### 制導策略選擇

| Option 選項 | Description 說明 |
| --- | --- |
| 🌐 Lambert | 長距離、精確的雙脈衝轉移（Izzo Lambert 解算器） / Long‑range precise two‑impulse transfer using Izzo’s Lambert solver |
| 📐 CW two‑impulse | 近距線性 CW 雙脈衝交會（RSW/LVLH 座標） / Near‑field linear CW two‑impulse rendezvous in RSW frame |

Optionally enable **J2 perturbation** for higher‑fidelity trajectory display.  
可選擇啟用 **J2 攝動** 以獲得更貼近真實的軌跡顯示。

---

## Sub-tab details  
## 各分頁功能說明

### 📊 Full Results — 完整結果

Displays key mission metrics as styled cards:  
以資訊卡形式顯示任務關鍵指標：

- Total ΔV (km/s) — 任務所需總速度增量  
- Fuel consumed (kg) — 燃料消耗量  
- Intercept time — 達成攔截的時間  
- Minimum separation (km) — 任務期間最近距離  
- Optimiser score — 依成功與效率計算的評分

Shows the burn sequence table (time, ΔV magnitude, RSW components for each burn).  
並列出燃燒序列表，包含每次燃燒的時間、ΔV 大小與 RSW 分量，方便比對與教學說明。

---

### 🌍 3D Orbit — 3D 軌道視圖

#### ECI 3D view (top)  
#### 上半部：ECI 三維視圖

Interactive Plotly globe showing:  
互動式 Plotly 地球視圖，顯示：

- Earth sphere 地球球體  
- Full chaser and target orbital rings 追蹤星與目標星完整軌道環  
- Intercept trajectory path (dotted amber) 攔截轉移軌跡（虛線）  
- Animated spacecraft markers with trail + real‑time separation line 帶軌跡尾巴的動態飛行器標記與即時分離向量  
- Play / Pause button and timeline slider 播放 / 暫停按鈕與時間軸滑桿

#### LVLH relative motion view (bottom)  
#### 下半部：LVLH 相對運動視圖

Centred on the chaser; shows the target’s relative trajectory:  
以追蹤星為原點，展示目標星在 LVLH 中的相對軌跡：

- **R‑S plane** (left): radial vs along‑track — the “football orbit” shape of CW motion. Equal‑axis scaling preserves ellipse geometry.  
  左側 R‑S 平面：徑向 vs 沿軌道方向，呈現 CW 相對運動典型的「橄欖球」軌跡，採等比例座標以保留橢圓形狀。
- **Separation vs time** (right top): `|Δr|` km over the mission.  
  右上為距離‑時間圖：任務期間相對距離的變化。
- **Cross‑track W vs time** (right bottom): out‑of‑plane component.  
  右下為 W 分量‑時間圖：軌道面外的相對位移。

> The RSW basis is computed from the chaser state at \(t = 0\) (frozen‑frame). This is accurate when the chaser orbit changes slowly relative to mission duration — a reasonable approximation for high‑school educational use.  
> RSW 座標基底以 \(t = 0\) 時刻的追蹤星狀態凍結計算，當追蹤星軌道在任務期間變化不大時，此近似對高中教學情境已足夠精確。

Axis convention:  
座標軸定義：

- R = radial (+ away from Earth) 徑向軸，指向遠離地心的方向  
- S = along‑track (prograde) 沿軌道切線方向（順行）  
- W = cross‑track (orbit normal) 軌道法向（出平面方向）

---

### 📈 Flight History — 飛行歷程

Three stacked time‑series charts:  
三個疊放的時間序列圖：

- Separation distance (km) with capture‑radius line  
  相對距離（km），並標出捕獲半徑參考線。
- Relative speed (km/s)  
  相對速度（km/s）的隨時間變化。
- Fuel remaining (kg)  
  剩餘燃料質量（kg）曲線。

Burn times are marked by vertical lines with annotations.  
每次燃燒時刻以垂直線與註記標示，幫助對照事件與軌跡變化。

---

### 📋 Mission Analysis — 任務分析

Three analysis cards summarise the mission from different angles:  
三個分析卡片從不同面向總結任務結果：

1. **Orbital geometry 軌道幾何**  
   Plane separation, semi‑major axis difference, and a simple Hohmann ΔV estimate for intuition.  
   顯示軌道面差、半長軸差與 Hohmann 型 ΔV 估算，協助建立幾何直覺。

2. **ΔV budget ΔV 預算**  
   Compares the physical Tsiolkovsky ΔV limit with actual ΔV spending.  
   將齊奧爾科夫斯基火箭方程式給出的最大可用 ΔV 與實際花費做比較。

3. **Strategy rationale 策略選擇理由**  
   Explains why Lambert or CW is more suitable given the current scenario (distance, sep/r, plane difference).  
   依據距離、sep/r 比值與軌道面差等指標，說明為何選擇 Lambert 或 CW 策略。

Additionally, a burn‑by‑burn explanation describes each manoeuvre in simple bilingual language.  
並以雙語簡要解釋每次燃燒的角色與效果，方便課堂講解。

---

### 📚 Classroom — 教室模式

Bilingual educational content; select a topic from the dropdown.  
提供雙語教學內容，從下拉選單中選擇主題。

| Topic 主題 | Content 內容 |
| --- | --- |
| 🏛️ Keplerian Elements 開普勒軌道要素 | 六個經典軌道要素，搭配互動視覺化展示。 |
| ⚡ Rocket Equation 火箭方程式 | 齊奧爾科夫斯基方程式與即時 ΔV 計算器。 |
| 🔁 Hohmann Transfer Hohmann 轉移 | 共面雙脈衝轉移，提供 Δa 輸入與 ΔV 計算。 |
| 📐 CW Relative Motion CW 近距相對運動 | Clohessy‑Wiltshire 方程式與 NMC 無漂移條件。 |
| 🌐 Lambert's Problem Lambert 問題 | 邊值問題的物理敘述與本 app 中的應用連結。 |
| 🌍 J2 Perturbation J2 攝動 | RAAN 漂移與近地點進動，附即時計算工具。 |
| 🎯 Differential Evolution 差分演化最佳化 | 介紹此類全域最佳化方法以及為何適合本問題。 |

Each topic provides a bilingual main explanation plus an **Advanced Content** expander for teachers or advanced students, containing derivations and deeper context.  
每個主題皆包含一段雙語主說明，以及一個 **進階內容** 展開區，提供推導與更完整的背景知識，給老師或程度較高的學生使用。

---

## Bilingual architecture  
## 雙語架構設計

```python
TEXT = {
    "中文":  { "key": "中文字串", ... },
    "English": { "key": "English string", ... },
}

lang = st.session_state.get("lang", "中文")   # set by sidebar radio
L = TEXT[lang]                               # use L["key"] everywhere
```

All user‑facing strings live inside the `TEXT` dictionary; the UI only references `L["key"]`.  
所有顯示給使用者的文字皆集中在 `TEXT` 辭典中，介面程式只透過 `L["key"]` 取用。

Adding a third language simply requires adding a new sub‑dictionary without changing UI logic.  
若日後要加入第三種語言，只需新增一個子辭典，不必修改其他 UI 邏輯。

---

## Session state keys  
## Session State 變數一覽

| Key 鍵值 | Type 型別 | Description 說明 |
| --- | --- | --- |
| `last_result` | 4‑tuple | 上一次模擬的 `(chaser, target, burns, MissionResult)` 結果物件 |
| `lambert_result` | 4‑tuple | 最近一次 Lambert 策略結果（用於挑戰模式比較） |
| `cw_result` | 4‑tuple | 最近一次 CW 策略結果（用於挑戰模式比較） |
| `lang` | str | 目前 UI 的語言設定（`"中文"` or `"English"`） |
| `ch_alt`, `tg_alt`, … | various | 側邊欄各 slider / widget 的狀態，用於保留使用者調整值 |
