# gmat_style_intercept_sim_v4.py — Physics Engine Reference  
# gmat_style_intercept_sim_v4.py — 軌道力學核心模組說明

**Version:** 4.1  
**版本：** 4.1  

**Role:** Shared astrodynamics core used by both Streamlit applications. This module has no UI and focuses purely on numerical algorithms.  
**角色：** 由兩個 Streamlit 應用共用的軌道力學核心，只包含數值演算法，不包含任何 UI。

---

## Overview  
## 概觀

This module implements a GMAT‑style two‑spacecraft orbital intercept pipeline:  
本模組實作一個類 GMAT 的「雙衛星軌道攔截」計算流程：

1. Convert classical orbital elements → ECI state vectors.  
   將開普勒軌道要素轉換為慣性座標系（ECI）的狀態向量。  
2. Propagate each spacecraft under two‑body gravity with optional J2 perturbation.  
   在二體引力模型下推進衛星軌道，可選擇加入 J2 地球扁率攝動。  
3. Solve the intercept burn sequence using either Lambert or CW‑based guidance.  
   透過 Lambert 或 CW 近似求解攔截所需的脈衝序列。  
4. Run a global optimiser (Differential Evolution) to balance ΔV and flight time under constraints.  
   使用差分演化（Differential Evolution）在各種限制下尋找兼顧 ΔV 與時間的最佳方案。  
5. Return detailed trajectories (chaser/target) and mission‑level performance metrics.  
   回傳追蹤星與目標星的軌跡，以及任務層級的評分與統計指標。

---

## Constants  
## 物理常數

| Name 名稱 | Value 數值 | Description 說明 |
| --- | --- | --- |
| `MU_EARTH` | 398600.4418 km³/s² | Earth gravitational parameter 地球標準重力參數 |
| `R_EARTH` | 6371.0 km | Mean Earth radius 地球平均半徑 |
| `J2` | 1.08263×10⁻³ | Second zonal harmonic, Earth oblateness coefficient 地球扁率係數 |
| `G0` | 9.80665×10⁻³ km/s² | Standard gravity at sea level 標準重力加速度 |

---

## Public API  
## 公開 API 介面

### Coordinate conversions  
### 座標與軌道要素轉換

#### `coe_to_rv(a, e, inc_deg, raan_deg, argp_deg, ta_deg, mu=MU_EARTH)`

Convert classical orbital elements (COE) to an ECI position–velocity pair.  
將經典軌道要素（COE）轉換為 ECI 座標的 \((\mathbf{r}, \mathbf{v})\) 向量。

| Parameter 參數 | Unit 單位 | Description 說明 |
| --- | --- | --- |
| `a` | km | Semi‑major axis 半長軸 |
| `e` | — | Eccentricity 離心率 |
| `inc_deg` | ° | Inclination 軌道傾角 |
| `raan_deg` | ° | Right ascension of ascending node (Ω) 升交點赤經 |
| `argp_deg` | ° | Argument of perigee (ω) 近地點幅角 |
| `ta_deg` | ° | True anomaly (ν) 真近點角 |

Returns `(r, v)` — NumPy 1‑D arrays of length 3 in km and km/s.  
回傳 `(r, v)`，皆為長度 3 的 NumPy 陣列，單位分別為 km 與 km/s。

---

#### `eci_to_rsw_basis(r, v)`

Return a 3×3 rotation matrix that maps ECI vectors into the local RSW frame.  
回傳一個 3×3 旋轉矩陣，用於將 ECI 向量轉換到 RSW 局部座標系。

- Rows correspond to unit vectors \(\hat{R}, \hat{S}, \hat{W}\).  
- R = radial outward from Earth, S = along‑track (prograde), W ≈ orbit normal (R×S).  
- 矩陣的每一列分別為 \(\hat{R}, \hat{S}, \hat{W}\) 單位向量：  
  - R：徑向軸，指向遠離地心方向  
  - S：沿軌道切線方向（順行）  
  - W：軌道法向，約為 R×S

---

### Propagation  
### 軌道推進

#### `propagate_universal(r, v, dt, use_j2=False, max_step_s=60.0)`

Propagate an orbital state forward by `dt` seconds using the universal‑variable formulation.  
使用 universal variable 形式將軌道狀態在時間上推進 `dt` 秒。

- Two‑body case (`use_j2=False`):  
  - Uses Stumpff functions and Newton iterations to solve the universal Kepler equation.  
  - 適用純二體情況，透過 Stumpff 函數與牛頓迭代解通用 Kepler 方程。  
- With J2 (`use_j2=True`):  
  - Integrates the full acceleration (central gravity + J2) via RK4.  
  - Internally sub‑steps by at most `max_step_s` seconds to control integration error.  
  - 啟用 J2 時，以 RK4 積分中央引力加上 J2 攝動，內部子步長不超過 `max_step_s` 以控制誤差。  

Robustness: if the Newton loop fails to converge within the configured iteration limit, a `RuntimeError` is raised instead of returning an invalid state.  
為避免產生「看似正常、實則錯誤」的結果，若牛頓迭代在設定次數內未收斂，函式會丟出 `RuntimeError`，而非默默回傳垃圾狀態。

Returns `(r_new, v_new)` in km and km/s.  
回傳推進後的新位置與速度 `(r_new, v_new)`，單位與輸入一致。

---

### Data classes  
### 資料類別

#### `Spacecraft`

```python
Spacecraft(r, v, dry_mass, fuel_mass, isp_s)
```

Represents a single spacecraft with a simple point‑mass model and a finite propellant tank.  
以簡化點質量模型描述單一航天器，並追蹤有限燃料庫存。

| Field 欄位 | Description 說明 |
| --- | --- |
| `r` | ECI position (km) 衛星在 ECI 座標的三維位置 |
| `v` | ECI velocity (km/s) 衛星在 ECI 座標的速度向量 |
| `dry_mass` | 乾質量（結構 + 酬載），在任務中不變 (kg) |
| `fuel_mass` | 可用燃料質量，隨燃燒而減少 (kg) |
| `isp_s` | 推進系統比衝 (s) |

Key methods 主要方法：

- `copy()`  
  Deep copy the current spacecraft state, including position, velocity, dry mass, fuel mass, and mission time tag.  
  建立一個深層複本，保留當下所有狀態（位置、速度、乾質量、剩餘燃料與時間）。

- `impulsive_burn(dv_vec_kms, frame="RSW")`  
  Apply an impulsive ΔV in the specified frame (ECI or RSW). Tsiolkovsky’s rocket equation is used to update fuel mass. Raises `RuntimeError` if required propellant exceeds what is available.  
  在指定座標系（ECI 或 RSW）下施加 impulsive ΔV，並以齊奧爾科夫斯基火箭方程計算燃料消耗；若所需燃料大於剩餘量，會丟出 `RuntimeError`。

- `propagate(dt, use_j2=True, max_step_s=60.0)`  
  In‑place propagation of the internal state via `propagate_universal`.  
  透過 `propagate_universal` 將自身狀態向前推進，支援 J2 攝動與子步長控制。

- `from_mass0(name, r, v, mass0, fuel_mass, isp_s)` (classmethod)  
  Backwards‑compatible constructor accepting initial total mass and fuel mass; `dry_mass` is inferred.  
  相容舊版介面的類別建構子，給定總質量與燃料質量後自動推得乾質量。

---

#### `BurnEvent`

```python
BurnEvent(time_s, dv, frame="RSW", note="")
```

Represents a single impulsive manoeuvre in the mission timeline.  
代表任務時間軸上的一次瞬時燃燒事件。

- `time_s` — time since mission start (seconds).  
  自任務起點算起的時間（秒）。  
- `dv` — ΔV vector (km/s), interpreted in the given `frame`.  
  以指定座標系表示的 ΔV 向量（km/s）。  
- `frame` — `"RSW"` (default) or `"ECI"`.  
  座標系選擇，預設為 RSW。  
- `note` — optional human‑readable label for UI / logging.  
  可選文字標記，方便在 UI 或 log 中辨識此燃燒。

---

#### `MissionResult`

```python
MissionResult(success, intercept_time_s, min_range_km,
              total_dv_kms, fuel_used_kg, score, history,
              ch_traj, tg_traj)
```

Aggregates the outcome of a full intercept mission run.  
彙整一次完整攔截任務模擬的結果。

| Field 欄位 | Description 說明 |
| --- | --- |
| `success` | `True` if the chaser entered the capture sphere at least once; `False` otherwise. 攔截成功與否 |
| `intercept_time_s` | Time of first capture event in seconds, or `None` if capture never occurred. 第一次進入捕獲半徑的時間，若未成功則為 `None` |
| `min_range_km` | Minimum chaser–target separation over the mission (km). 任務期間的最小分離距離 |
| `total_dv_kms` | Sum of all burn magnitudes (km/s). 所有燃燒 ΔV 的總和 |
| `fuel_used_kg` | Total propellant consumed (kg). 燃料總消耗量 |
| `score` | Scalar objective value used by the optimiser (higher = better or lower = better depending on sign convention; this module使用負號回傳供 DE 最小化). |
| `history` | List of per‑step dictionaries containing time stamps, range, relative speed, and fuel state for post‑analysis. 用於事後分析的歷程資料列表（含時間、距離、相對速度與燃料資訊） |
| `ch_traj` | Chaser ECI positions, shape `(N, 3)` in km. 追蹤星 ECI 位置序列 |
| `tg_traj` | Target ECI positions, shape `(N, 3)` in km. 目標星 ECI 位置序列 |

---

#### `InterceptMission`

```python
InterceptMission(chaser, target,
                 capture_radius_km=10.0,
                 time_limit_s=172800,
                 use_j2=True,
                 max_step_s=60.0)
```

High‑level mission runner wrapping the propagator and guidance models.  
任務模擬器，高層封裝軌道推進與制導模型。

- `capture_radius_km` — distance threshold at which the mission is considered intercepted.  
  捕獲半徑，距離小於此值視為完成攔截。  
- `time_limit_s` — hard cap on mission duration; integration stops at this time.  
  任務時間上限，超過即停止模擬。  
- `use_j2`, `max_step_s` — passed down to `propagate_universal`.  
  J2 是否啟用與內部積分子步長上限。

Method 主要方法：

- `run(burns, step_s=60.0) -> MissionResult`  
  - Copies the input `chaser` and `target` so the caller’s objects remain unchanged.  
  - 在每個 step_s 以內更新兩衛星狀態、執行排定的 `BurnEvent`，並紀錄歷程。  
  - 回傳完整的 `MissionResult`。

---

### Guidance solvers  
### 制導與交會求解器

#### `hill_guidance_two_impulse(r_c, v_c, dr0, dv0, tof_s, dv_limit_kms=0.5)`

Implements a two‑impulse Clohessy–Wiltshire rendezvous solution in the RSW frame.  
在 RSW 座標下實作 CW 兩脈衝交會解。

- `r_c`, `v_c` — chief/chaser ECI state at t₀.  
- `dr0`, `dv0` — initial relative position and velocity in RSW (km, km/s). 初始相對狀態（RSW）。  
- `tof_s` — time of flight between the two impulses. 兩次燃燒之間的飛行時間。  
- `dv_limit_kms` — soft cap on each impulse magnitude to avoid numerically exploding solutions when the CW B‑matrix is ill‑conditioned.  
  單次燃燒 ΔV 的建議上限，用於避免在 B 矩陣條件數很差時產生不合理的巨大解。

Returns `(dv1_rsw, dv2_rsw)` in km/s.  
回傳兩次 impulsive ΔV 的 RSW 向量。

> **On ΔV limits:**  
> `dv_limit_kms` is a numerical safety guard inside the CW solver. The actual hardware/propellant limit is enforced in the optimisation objective via `max_dv_kms` derived from the spacecraft mass and fuel load.  
> **關於 ΔV 上限：** `dv_limit_kms` 只是 CW 解算器中的數值防護；真正的推進劑上限由 `_objective` 中根據質量與燃料計算出的 `max_dv_kms` 來約束。

---

#### `lambert_izzo(r1, r2, tof, mu=MU_EARTH, prograde=True, max_iter=50, tol=1e-12)`

Solves Lambert’s boundary‑value problem using Izzo’s universal‑variable method.  
使用 Izzo 的 universal‑variable 演算法求解 Lambert 邊值問題。

- Inputs: two position vectors `r1`, `r2` (km), time of flight `tof` (s), gravitational parameter `mu`.  
- 輸入為起訖位置向量、飛行時間與重力參數。  
- The `prograde` flag selects the short‑arc solution consistent with the direction of motion; retrograde can be probed separately.  
  `prograde` 旗標指定尋找順行解，必要時可另行嘗試逆行解。  
- Returns `(v1, v2)` — departure and arrival velocities in km/s.  
  回傳起點與終點的速度向量。  
- Raises `RuntimeError` if convergence fails (`max_iter`/`tol` control the Newton iterations).  
  若迭代在 `max_iter` 內未達 `tol`，將丟出 `RuntimeError`。

---

#### `lambert_dual_impulse(r_ch, v_ch, r_tg, tof, mu=MU_EARTH)`

Convenience wrapper that calls `lambert_izzo` for both prograde and retrograde arcs, then selects the lower‑ΔV solution.  
封裝函式，針對順行與逆行兩種幾何各呼叫一次 `lambert_izzo`，選擇總 ΔV 較小者。

Returns `(dv1, dv2)` in km/s, suitable for use as a two‑impulse intercept profile.  
回傳兩次 impulsive ΔV，直接可用於雙脈衝攔截策略。

---

### Optimiser  
### 全域最佳化器

#### `search_best_plan_optimized(chaser, target, time_limit_s, fuel_cap_kg, capture_radius_km, strategy, use_j2, on_iter=None, max_step_s=60.0)`

Uses SciPy’s Differential Evolution (DE) to search for an intercept plan subject to mission constraints.  
透過 SciPy 的差分演化演算法，在給定任務限制下搜尋合適的攔截計畫。

**Decision variables 決策變數：**

視 `strategy` 而定，典型包含：

| Variable 變數 | Meaning 意義 | Bounds 範圍 |
| --- | --- | --- |
| `bt` | Burn time — coast duration before first burn 首次燃燒前的等待時間 | \([0,\ 0.7 \times time\_limit]\) s |
| `tof` | Time of flight between first and second burn 兩次燃燒之間的飛行時間 | \([600,\ 0.9 \times time\_limit]\) s |
| `dv_r`, `dv_s`, `dv_w` | First‑burn ΔV components in RSW (Lambert strategy only) RSW 座標下首次燃燒的 ΔV 分量 | 典型為 ±2 km/s |

**Penalty structure (soft) 懲罰函數設計（連續化）：**

- Time constraint: if `bt + tof` exceeds `time_limit_s`, a smoothly increasing penalty is applied rather than a flat “∞”.  
  時間超限時以線性成長懲罰而非固定大數，保留 DE 可用的梯度資訊。  
- ΔV ceiling: a Tsiolkovsky‑derived `max_dv_kms` from the spacecraft’s dry mass and fuel is used as a hard physical limit; exceeding it yields a strong penalty.  
  超過由齊奧爾科夫斯基方程推得的物理最大 ΔV 時給予高額懲罰。  
- Lambert/CW solver failure (no real solution, non‑convergence) triggers a range‑based fallback penalty instead of crashing the optimisation.  
  若 Lambert 或 CW 解算失敗（幾何奇異或不收斂），以目標位置與當前 chaser 間距離為基準給懲罰。

**Hohmann seed Hohmann 初始族群：**

A co‑planar circular Hohmann‑style transfer is injected into part of the initial DE population to give a physically reasonable starting cluster.  
最佳化起始族群中會加入一組 Hohmann 型轉移解作為種子，加速收斂並避免完全隨機起始。

Returns a 4‑tuple `(best_chaser, best_target, burns, result)` where `result` is a `MissionResult` instance.  
回傳最佳解對應的 `(chaser, target, burns, MissionResult)` 四元組。

---

### Utilities  
### 實用小工具

#### `pretty_seconds(s) -> str`

Formats a duration in seconds into a compact human‑readable string, e.g. `"2 h 14 min 07 s"`.  
將秒數格式化為易讀的時間字串，例如 `"2 h 14 min 07 s"`。

#### `example_scenario() -> (Spacecraft, Spacecraft)`

Constructs a representative chaser/target pair (e.g. ISS‑like LEO orbits) for quick tests and demos.  
建立一組代表性的追蹤星 / 目標星初始條件（如類 ISS 低軌），方便進行快速測試與教學示範。

---

## Version history  
## 版本沿革

| Version 版本 | Key changes 主要變更 |
| --- | --- |
| v4.1 | Fix 6: `max_step_s` wired through `InterceptMission` and `_objective` for consistent J2 stepping; Fix 7: removal of unused `ch0j`/`tg0j` code; clarified distinction between numerical `dv_limit_kms` and physical `max_dv_kms`. |
| v4.0 | Fix 1–5: 修正 `Spacecraft.copy` 的質量守恆問題；為 universal‑variable 迭代加入收斂檢查；將 J2 子步長參數化；將時間約束懲罰改為平滑函數；修正 `max_dv` 計算公式，使其基於當前質量與乾質量之比。 |
| v3 | 初版 GMAT‑style 攔截模組，包含 Lambert 雙弧解、CW 兩脈衝與差分演化最佳化器。 |