# Orbital Intercept & RPO Simulator  
# 軌道攔截與近距操作模擬器

A GMAT‑inspired orbital mechanics sandbox for education and research.  
受 GMAT 啟發的軌道力學教學與研究用模擬平台。

Two Streamlit web apps share a common astrodynamics core but target different user groups.  
兩個 Streamlit 網頁應用共用同一套軌道力學核心，面向不同程度的使用者。

---

## Applications 應用程式一覽

| File 檔案 | Target Audience 目標族群 | Description 說明 |
| --- | --- | --- |
| `Orbital_Intercept_app.py` | High‑school / STEM 教育 | Bilingual (中文/English) 互動式軌道攔截教學工具，提供 5 個分析分頁（結果、3D 軌道、歷程、任務分析、教室模式）。 |
| `Orbital_Intercept_research_app.py` | University / Graduate 研究 | 研究級 RPO 平台，含 LVLH 視覺化、ROE 分析、J2 長期 STM、GVE B‑matrix 與編隊設計工具。 |
| `gmat_style_intercept_sim_v4.py` | Shared physics engine 共享物理核心 | 純演算法模組，不含 UI，提供傳播、Lambert、CW、最佳化與火箭質量模型，供兩個 app 匯入使用。 |

---

## Features 主要功能

### Physics Engine (`gmat_style_intercept_sim_v4.py`)  
### 物理核心引擎

- Universal‑variable two‑body propagation with Stumpff functions and Newton iterations.  
  使用 universal variable 與 Stumpff 函數的二體軌道推進（含牛頓迭代求解）。
- J2 oblateness perturbation via RK4 integrator with tunable internal step size.  
  以四階 RK 积分計算 J2 地球扁率攝動，內部步長可調。
- Lambert solver based on Izzo’s algorithm, checking both prograde and retrograde arcs.  
  基於 Izzo 演算法的 Lambert 解算器，同時評估順行與逆行轉移解。
- Clohessy–Wiltshire (CW) two‑impulse rendezvous in the RSW/LVLH frame.  
  RSW（LVLH）座標下的 CW 雙脈衝近距交會策略。
- Differential Evolution global optimiser with Hohmann‑inspired seeding and soft constraints.  
  差分演化全域最佳化器，使用 Hohmann 類型初始族群與連續懲罰函數處理約束。
- Tsiolkovsky rocket equation for propellant usage and remaining mass tracking.  
  以齊奧爾科夫斯基火箭方程式計算燃料消耗與剩餘質量。

---

### Education App (`Orbital_Intercept_app.py`)  
### 教學版應用程式

- 中文 / English 語言切換，介面文案雙語並列。  
- 五個分析子頁籤：  
  - Full Results 完整結果  
  - 3D Orbit 三維軌道（ECI 動畫 + LVLH 相對運動）  
  - Flight History 飛行歷程  
  - Mission Analysis 任務分析  
  - Classroom 教室模式（概念講解與小實驗）  
- Classroom 模組涵蓋：  
  - Keplerian elements 開普勒軌道要素  
  - Rocket equation 火箭方程式  
  - Hohmann transfer Hohmann 轉移  
  - CW relative motion CW 近距相對運動  
  - Lambert’s problem Lambert 問題  
  - J2 perturbation J2 攝動  
  - Differential evolution 差分演化搜尋  
- 預設情境一鍵載入，適合課堂示範與學生自學。

---

### Research App (`Orbital_Intercept_research_app.py`)  
### 研究版 RPO 平台

- LVLH / RSW 3D relative trajectory with time‑coloured path and keep‑out sphere overlay.  
  LVLH / RSW 座標下的三維相對軌跡，可依時間上色並疊加安全區／避讓球。
- Quasi‑nonsingular Relative Orbit Elements (ROE) as in D’Amico (2010).  
  採用 D’Amico (2010) 提出的準非奇異 ROE 參數化描述編隊幾何。
- J2‑secular ROE State Transition Matrix from König–Guffanti–D’Amico (2018).  
  使用 König, Guffanti, D’Amico (2018) 的 J2 長期 ROE 狀態轉移矩陣進行長期演化。
- Gauss Variational Equations (GVE) B‑matrix for mapping impulsive ΔV to ΔROE.  
  利用 GVE B‑matrix 建立 impulsive ΔV 與 ROE 變化之間的線性關係。
- RPO phase classification: Far‑field, Mid‑range, Close Proximity, Terminal.  
  自動依距離與幾何區分 RPO 階段：遠場、中距、近距與終端段。
- Keep‑Out Sphere (KOS) violation detection and dwell‑time metrics.  
  偵測進出 KOS 的事件與停留時間，用於安全性評估。
- Formation design tools: ROE target specification and minimum‑norm single‑impulse solutions.  
  編隊設計工具，可指定目標 ROE 並求解最小範數單次脈衝解。

---

## Installation 安裝方式

### Requirements 系統需求

- Python ≥ 3.10（已在 3.13 測試）  
- pip 套件管理工具

### Quick Install 快速安裝

```bash
git clone https://github.com/<your-org>/TASA_OD_Contest.git
cd TASA_OD_Contest/output
pip install -r requirements.txt
```

If `requirements.txt` is missing, install key packages manually:  
若目錄中沒有 `requirements.txt`，可手動安裝核心套件：

```bash
pip install streamlit numpy scipy pandas plotly
```

Tested package versions 測試過的版本：

| Package 套件 | Tested version 測試版本 |
| --- | --- |
| streamlit | 1.54.0 |
| numpy | 2.2.4 |
| scipy | 1.16.3 |
| pandas | 2.2.3 |
| plotly | 6.5.2 |

---

## Usage 使用方式

### Run the education app  
### 執行教學版 App

```bash
streamlit run Orbital_Intercept_app.py
```

Default URL: `http://localhost:8501`  
預設於瀏覽器開啟 `http://localhost:8501`。

### Run the research app  
### 執行研究版 App

```bash
streamlit run Orbital_Intercept_research_app.py
```

Also opens at `http://localhost:8501` (port reuse).  
同樣使用 `http://localhost:8501` 連線（單機僅啟動一個 app）。

> Both apps import `gmat_style_intercept_sim_v4.py` automatically.  
> 兩個應用程式皆會自動匯入 `gmat_style_intercept_sim_v4.py`，請將三個檔案放在同一目錄下。

---

## File Structure 檔案結構

```text
output/
├── gmat_style_intercept_sim_v4.py          # Core physics engine 物理核心
├── Orbital_Intercept_app.py                # HS / STEM education app 高中教學版
├── Orbital_Intercept_research_app.py       # University / RPO research app 大學/研究版
├── gmat_style_intercept_sim_v4.md          # Physics module reference 物理模組說明
├── Orbital_Intercept_app.md                # Education app documentation 教學版說明
├── Orbital_Intercept_research_app.md       # Research app documentation 研究版說明
└── README.md                               # This file 本說明檔
```

---

## Theoretical Background 理論背景與文獻

| Topic 主題 | Reference 參考文獻 |
| --- | --- |
| Quasi‑nonsingular ROE | D'Amico, S. (2010). *Autonomous Formation Flying in Low Earth Orbit*. DLR‑FB 2010‑09. |
| J2‑secular ROE STM | König, Guffanti, D'Amico (2018). *Relative Orbit Elements for Satellites in Elliptical Orbits*, AAS 17‑562. |
| Lambert / Izzo solver | Izzo, D. (2015). *Revisiting Lambert's Problem*. Celest. Mech. Dyn. Astron., 121(1). |
| CW equations | Clohessy & Wiltshire (1960). *Terminal Guidance System for Satellite Rendezvous*, J. Aerosp. Sci. 27(9). |
| NMC condition | Schaub & Junkins (2018). *Analytical Mechanics of Space Systems*, 3rd ed., AIAA. |

---

## License 授權條款

MIT License — see `LICENSE` for details.  
採用 MIT 授權條款，詳見專案中的 `LICENSE` 檔案。