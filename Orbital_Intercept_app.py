"""
Orbital Intercept STEM Education App — Streamlit GUI v3 (Bilingual High-school Edition)
========================================================================================
Play Mode  (體驗模式 / Play & Explore): 3-step guided experience for students.
Learn Mode (解析模式 / Learn & Explain): Full technical analysis for advanced users.

Language toggle: 中文 ↔ English with unified TEXT[lang] dictionary.
All physics imported from gmat_style_intercept_sim_v4.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from gmat_style_intercept_sim_v4 import (
    MU_EARTH, G0, R_EARTH, J2,
    norm,
    coe_to_rv,
    propagate_universal,
    Spacecraft, BurnEvent, MissionResult,
    InterceptMission,
    search_best_plan_optimized,
    pretty_seconds,
)

# ── LVLH helper ────────────────────────────────────────────────────────────────
def _eci_to_rsw(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return 3×3 matrix mapping ECI column vectors to RSW frame (R=radial, S=along-track, W=cross-track)."""
    R_hat = r / norm(r)
    W_hat = np.cross(r, v); W_hat = W_hat / norm(W_hat)
    S_hat = np.cross(W_hat, R_hat)
    return np.array([R_hat, S_hat, W_hat])

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Orbital Intercept / 軌道攔截模擬器",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS (white / light theme) ──────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://api.fontshare.com/v2/css?f[]=satoshi@400,500,700&f[]=cabinet-grotesk@700,800&display=swap');
:root {
  --bg:#ffffff; --surface:#f6f8fa; --surface2:#eaeef2;
  --border:#d0d7de; --text:#1f2328; --muted:#57606a;
  --faint:#8c959f; --primary:#1a7f37; --primary-dim:#dafbe1;
  --accent:#0969da; --warn:#9a6700; --error:#cf222e; --radius:8px;
}
html,body,[class*="css"]{font-family:'Satoshi','Inter',sans-serif!important;
  background-color:var(--bg)!important;color:var(--text)!important;}
.stApp{background-color:var(--bg)!important;}
[data-testid="stSidebar"]{background-color:var(--surface)!important;
  border-right:1px solid var(--border);}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown p{
  color:var(--muted)!important;font-size:12px!important;font-weight:500!important;
  text-transform:uppercase;letter-spacing:.05em;}
[data-testid="stSidebar"] .stMarkdown h3{color:var(--accent)!important;
  font-size:12px!important;font-weight:700;text-transform:uppercase;letter-spacing:.1em;
  border-bottom:1px solid var(--border);padding-bottom:5px;
  margin-top:18px!important;margin-bottom:6px!important;}
[data-testid="stMetric"]{background:var(--surface)!important;
  border:1px solid var(--border)!important;border-radius:var(--radius)!important;
  padding:14px 18px!important;}
[data-testid="stMetricLabel"]{color:var(--muted)!important;font-size:11px!important;
  text-transform:uppercase;letter-spacing:.05em;}
[data-testid="stMetricValue"]{color:var(--text)!important;font-size:22px!important;
  font-weight:700!important;}
.stButton>button{background:var(--primary-dim)!important;color:var(--primary)!important;
  border:1px solid #2da44e!important;border-radius:var(--radius)!important;
  font-weight:700!important;font-size:13px!important;padding:9px 18px!important;
  transition:all .2s;}
.stButton>button:hover{background:var(--primary)!important;color:#ffffff!important;}
.stTabs [data-baseweb="tab-list"]{background:var(--surface)!important;
  border-bottom:2px solid var(--border)!important;gap:4px;}
.stTabs [data-baseweb="tab"]{background:transparent!important;
  color:var(--muted)!important;font-weight:600!important;font-size:13px!important;
  border-radius:6px 6px 0 0!important;padding:8px 14px!important;border:none!important;}
.stTabs [aria-selected="true"]{background:var(--bg)!important;
  color:var(--accent)!important;border-bottom:2px solid var(--accent)!important;}
h1{font-size:26px!important;font-weight:800!important;color:var(--text)!important;
  letter-spacing:-.02em;}
h2{font-size:17px!important;font-weight:700!important;color:var(--text)!important;}
.info-box{background:#ddf4ff;border:1px solid #54aeff;border-radius:var(--radius);
  padding:12px 16px;margin:8px 0;font-size:13px;color:#0550ae;line-height:1.6;}
.warn-box{background:#fff8c5;border:1px solid #d4a72c;border-radius:var(--radius);
  padding:12px 16px;margin:8px 0;font-size:13px;color:var(--warn);line-height:1.6;}
.success-box{background:var(--primary-dim);border:1px solid #2da44e;
  border-radius:var(--radius);padding:12px 16px;margin:8px 0;
  font-size:13px;color:var(--primary);line-height:1.6;}
.error-box{background:#ffebe9;border:1px solid #ff8182;border-radius:var(--radius);
  padding:12px 16px;margin:8px 0;font-size:13px;color:var(--error);line-height:1.6;}
.preset-card{background:var(--surface);border:1px solid var(--border);
  border-radius:var(--radius);padding:12px 15px;margin:4px 0;min-height:100px;}
.preset-card h4{font-size:12px;font-weight:700;color:var(--accent);margin-bottom:4px;}
.preset-card p{font-size:11px;color:var(--muted);line-height:1.5;margin:0;}
.concept-card{background:var(--surface);border:1px solid var(--border);
  border-radius:var(--radius);padding:14px 18px;margin:6px 0;}
.concept-card h4{font-size:13px;font-weight:700;color:var(--accent);margin-bottom:5px;}
.concept-card p{font-size:12px;color:var(--muted);line-height:1.65;margin:0;}
.step-header{background:linear-gradient(90deg,#ddf4ff,#f6f8fa);
  border:1px solid #54aeff;border-radius:var(--radius);
  padding:10px 16px;margin:12px 0 6px;
  font-size:14px;font-weight:700;color:#0550ae;}
.challenge-card{background:var(--surface);border:2px solid var(--border);
  border-radius:var(--radius);padding:16px 20px;margin:8px 0;}
.challenge-card h4{font-size:13px;font-weight:700;color:var(--warn);margin-bottom:6px;}
.challenge-card p{font-size:12px;color:var(--muted);line-height:1.6;margin:0;}
.challenge-card .hint{font-size:11px;color:var(--faint);margin-top:6px;}
.summary-card{background:var(--surface);border:1px solid var(--border);
  border-radius:var(--radius);padding:16px 20px;margin:8px 0;}
.summary-card h4{font-size:13px;font-weight:700;color:var(--text);margin-bottom:8px;
  padding-bottom:6px;border-bottom:1px solid var(--border);}
.summary-card p,.summary-card li{font-size:12px;color:var(--muted);
  line-height:1.8;margin:2px 0;}
.summary-card .highlight{color:var(--accent);font-weight:600;}
.summary-card .good{color:var(--primary);font-weight:600;}
.summary-card .warn-text{color:var(--warn);font-weight:600;}
hr{border-color:var(--border)!important;margin:14px 0!important;}
[data-testid="stRadio"] label{color:var(--text)!important;font-size:13px!important;
  text-transform:none!important;letter-spacing:0!important;}
</style>
""", unsafe_allow_html=True)

# ── i18n TEXT dictionary ───────────────────────────────────────────────────────
TEXT: dict[str, dict] = {
    "中文": {
        # App meta
        "app_title":    "🛰️ 軌道攔截模擬器",
        "app_subtitle": "GMAT-style Orbital Intercept Simulator · 高中 STEM 軌道力學教育平台",
        # Outer tabs
        "tab_play":  "▷ 體驗模式",
        "tab_learn": "∑ 解析模式",
        # Learn sub-tabs
        "sub_results":   "📊 完整結果",
        "sub_3d":        "🌍 3D 軌道",
        "sub_history":   "📈 飛行歷程",
        "sub_summary":   "📋 任務分析",
        "sub_classroom": "📚 教室",
        # Sidebar
        "presets_title":   "📋 預設場景",
        "load_btn":        "載入",
        "chaser_title":    "追蹤星 Chaser",
        "target_title":    "目標星 Target",
        "mission_title":   "任務限制",
        "strategy_title":  "制導策略",
        "adv_orbit_ch":    "🔧 進階軌道要素（追蹤星）",
        "adv_orbit_tg":    "🔧 進階軌道要素（目標星）",
        "run_btn":         "🚀 執行最佳化模擬",
        # Orbital param labels (bilingual)
        "altitude":      "軌道高度 altitude (km)",
        "inclination":   "軌道傾角 i (inclination °)",
        "eccentricity":  "離心率 e (eccentricity)",
        "raan":          "升交點赤經 Ω (RAAN °)",
        "argp":          "近地點幅角 ω (arg. perigee °)",
        "true_anomaly":  "真近點角 ν (true anomaly °)",
        "phase_angle":   "相位角 (phase angle) ν (°)",
        "total_mass":    "總質量 (kg)",
        "fuel_mass":     "燃料質量 fuel mass (kg)",
        "isp":           "比衝 Isp (s)",
        "time_limit":    "時間限制 time limit (h)",
        "fuel_cap":      "燃料上限 fuel cap (kg)",
        "cap_radius":    "捕獲半徑 capture radius (km)",
        # Strategy
        "lambert_label": "🌐 Lambert（遠距精確）",
        "cw_label":      "📐 CW 雙脈衝（近距線性）",
        "use_j2":        "啟用 J2 攝動 (J2 perturbation)",
        # Play mode steps
        "step1_title": "步驟 1：選擇情境 Choose a Scenario",
        "step2_title": "步驟 2：確認設定 Review Setup",
        "step3_title": "步驟 3：執行模擬 Run Simulation",
        "step3_hint":  "確認參數後，按左側「🚀 執行最佳化模擬」開始計算。",
        "step2_note":  "如需調整，使用左側 Sidebar 的滑桿，或在上方重新載入情境。",
        # Play results
        "play_no_result":  "尚未執行模擬 — 請先載入情境，再按「🚀 執行最佳化模擬」。",
        "result_success":  "✅ 攔截成功！",
        "result_fail":     "⚠️ 最近距離超出捕獲半徑",
        "result_no_plan":  "❌ 在目前限制下找不到可行方案",
        "metric_outcome":  "任務結果 / Result",
        "metric_fuel":     "燃料消耗 / Fuel used",
        "metric_range":    "最近距離 / Min range",
        "metric_dv":       "總速度增量 / Total ΔV",
        "success_yes":     "✅ 成功 Success",
        "success_no":      "❌ 未成功 Failed",
        # Progress
        "prog_init":  "初始化差分演化族群…",
        "prog_iter":  "差分演化 — 第 {n}/{mx} 代 | 等待 {bt:.2f}h · TOF {tof:.2f}h",
        "prog_done":  "完成！耗時 {t:.1f} s",
        "lbl_iter":   "迭代",
        "lbl_conv":   "收斂指標",
        "lbl_best":   "當前最佳得分",
        "lbl_log":    "📋 迭代日誌（最近 15 筆）",
        # Charts
        "chart_3d_cap":    "藍色 = 追蹤星，橙色 = 目標星，紅點 = 攔截點。動畫：按▶播放。",
        "chart_range":     "相對距離 Range (km)",
        "chart_speed":     "相對速度 Relative speed (km/s)",
        "chart_fuel":      "剩餘燃料 Fuel remaining (kg)",
        "chart_xaxis":     "時間 Time (h)",
        "chart_cap":       "🔴 紅色虛線 = 燃燒時刻 · 🟢 綠色虛線 = 捕獲半徑",
        "burn1_lbl":       "首次點火 First burn",
        "burn2_lbl":       "終端修正 Terminal burn",
        "capture_lbl":     "捕獲半徑",
        # 3D animation
        "play_btn":    "▶ 播放",
        "pause_btn":   "⏸ 暫停",
        "time_prefix": "時間：",
        "anim_hint":   "🎬 按「▶ 播放」自動播放，或拖動時間軸。紅色虛線 = 即時距離。",
        # Orbit info cards
        "orbit_ch":    "🔵 追蹤星軌道參數",
        "orbit_tg":    "🟠 目標星軌道參數",
        # Learn tab messages
        "no_result":      "請先執行模擬（體驗模式或此頁「🚀 執行最佳化模擬」按鈕）。",
        "err_prefix":     "⚠️ 參數錯誤：",
        "no_plan_msg":    "❌ 未找到可行方案",
        "no_plan_hints":  "建議：增加燃料上限 · 放寬時間限制 · 降低軌道面差異 · 增大捕獲半徑",
        "burn_plan_hdr":  "🔥 燃燒計畫",
        "search_note":    "搜尋使用 use_j2=False（快速通用變數法）；切換至「📋 任務分析」查看策略評估。",
        # Mission analysis labels
        "geo_title":      "🔭 初始軌道幾何分析",
        "dv_title":       "⚡ ΔV 預算分析",
        "strat_title":    "🎯 制導策略分析",
        "burn_expl_hdr":  "🚀 燃燒序列解析",
        # Challenges
        "ch_title":       "🎯 任務挑戰 Challenges",
        "ch1_title":      "挑戰 1：省油高手 Fuel Saver",
        "ch1_desc":       "在成功攔截目標的前提下，讓燃料消耗低於 40 kg。",
        "ch1_hint":       "💡 提示：嘗試縮小兩星高度差，或增加任務時限。",
        "ch2_title":      "挑戰 2：Lambert vs CW 比較",
        "ch2_desc":       "對同一情境分別用 Lambert 和 CW 兩種策略執行模擬，哪種比較省燃料？",
        "ch2_hint":       "💡 提示：切換左側「制導策略」Radio Button 後重新執行模擬。",
        "check_btn":      "✔ 檢查結果 Check",
        "ch_pass":        "🏆 挑戰達成！Well done!",
        "ch_fail":        "🔄 尚未達成，再試一次！",
        "ch_no_result":   "請先執行模擬！",
        "ch2_need_both":  "請分別用 Lambert 和 CW 各執行一次！",
        # Classroom
        "edu_select":     "選擇教學主題 / Choose a topic",
        "edu_kepler":     "🏛️ 克卜勒六要素 Keplerian Elements",
        "edu_rocket":     "⚡ 火箭方程式 Rocket Equation",
        "edu_hohmann":    "🔁 霍曼轉移 Hohmann Transfer",
        "edu_cw":         "📐 CW 相對運動 CW Relative Motion",
        "edu_lambert":    "🌐 Lambert 問題 Lambert's Problem",
        "edu_j2":         "🌍 J2 攝動 J2 Perturbation",
        "edu_de":         "🎯 差分演化 Differential Evolution",
        "adv_section":    "🔬 進階內容（教師 / 資優生）Advanced Content",
        # LVLH relative motion
        "lvlh_title":    "🛸 相對運動視角（LVLH 框架）",
        "lvlh_subtitle": "以追蹤星為中心，觀察目標星的相對飛行軌跡",
        "lvlh_rs_title": "R-S 平面（徑向 vs 沿軌方向）",
        "lvlh_no_traj":  "執行模擬後此處將顯示相對運動圖",
        "lvlh_hint":     "💡 R 軸：徑向（正向遠離地球）· S 軸：沿軌方向（飛行方向）· W 軸：法向（垂直軌道面）",
        "lvlh_chief":    "追蹤星（原點）",
        "lvlh_deputy":   "目標星軌跡",
        "lvlh_start":    "起始",
        "lvlh_end":      "末端",
        # Errors
        "fuel_err":       "燃料質量必須小於總質量",
    },
    "English": {
        # App meta
        "app_title":    "🛰️ Orbital Intercept Simulator",
        "app_subtitle": "GMAT-style Orbital Intercept Simulator · High-school STEM Orbital Mechanics Platform",
        # Outer tabs
        "tab_play":  "▷ Play / Explore",
        "tab_learn": "∑ Learn / Explain",
        # Learn sub-tabs
        "sub_results":   "📊 Full Results",
        "sub_3d":        "🌍 3D Orbit",
        "sub_history":   "📈 Flight History",
        "sub_summary":   "📋 Mission Analysis",
        "sub_classroom": "📚 Classroom",
        # Sidebar
        "presets_title":   "📋 Preset Scenarios",
        "load_btn":        "Load",
        "chaser_title":    "Chaser 追蹤星",
        "target_title":    "Target 目標星",
        "mission_title":   "Mission Constraints",
        "strategy_title":  "Guidance Strategy",
        "adv_orbit_ch":    "🔧 Advanced Orbital Elements (Chaser)",
        "adv_orbit_tg":    "🔧 Advanced Orbital Elements (Target)",
        "run_btn":         "🚀 Run Optimisation",
        # Orbital param labels
        "altitude":      "Altitude 軌道高度 (km)",
        "inclination":   "Inclination i 傾角 (°)",
        "eccentricity":  "Eccentricity e 離心率",
        "raan":          "RAAN Ω 升交點赤經 (°)",
        "argp":          "Arg. of Perigee ω 近地點幅角 (°)",
        "true_anomaly":  "True Anomaly ν 真近點角 (°)",
        "phase_angle":   "Phase angle ν (°)",
        "total_mass":    "Total mass (kg)",
        "fuel_mass":     "Fuel mass 燃料質量 (kg)",
        "isp":           "Specific impulse Isp 比衝 (s)",
        "time_limit":    "Time limit 時間限制 (h)",
        "fuel_cap":      "Fuel budget 燃料上限 (kg)",
        "cap_radius":    "Capture radius 捕獲半徑 (km)",
        # Strategy
        "lambert_label": "🌐 Lambert (long-range precise)",
        "cw_label":      "📐 CW two-impulse (near-field linear)",
        "use_j2":        "Enable J2 perturbation 啟用J2攝動",
        # Play mode steps
        "step1_title": "Step 1: Choose a Scenario 選擇情境",
        "step2_title": "Step 2: Review Setup 確認設定",
        "step3_title": "Step 3: Run the Simulation 執行模擬",
        "step3_hint":  "Click '🚀 Run Optimisation' in the sidebar to start the calculation.",
        "step2_note":  "To adjust parameters, use the sidebar sliders, or load a different preset above.",
        # Play results
        "play_no_result":  "No simulation yet — load a preset and click '🚀 Run Optimisation'.",
        "result_success":  "✅ Intercept achieved!",
        "result_fail":     "⚠️ Chaser closest approach outside capture radius",
        "result_no_plan":  "❌ No feasible plan found within current constraints",
        "metric_outcome":  "Result / 任務結果",
        "metric_fuel":     "Fuel used / 燃料消耗",
        "metric_range":    "Min range / 最近距離",
        "metric_dv":       "Total ΔV",
        "success_yes":     "✅ Success 成功",
        "success_no":      "❌ Failed 未成功",
        # Progress
        "prog_init":  "Initialising differential evolution population…",
        "prog_iter":  "Differential Evolution — Gen {n}/{mx} | wait {bt:.2f}h · TOF {tof:.2f}h",
        "prog_done":  "Done! Elapsed {t:.1f} s",
        "lbl_iter":   "Iterations",
        "lbl_conv":   "Convergence",
        "lbl_best":   "Best score so far",
        "lbl_log":    "📋 Iteration log (last 15 entries)",
        # Charts
        "chart_3d_cap":    "Blue = chaser orbit, orange = target orbit, red = intercept point. Press ▶ to animate.",
        "chart_range":     "Range (km)",
        "chart_speed":     "Relative speed (km/s)",
        "chart_fuel":      "Fuel remaining (kg)",
        "chart_xaxis":     "Time (h)",
        "chart_cap":       "🔴 Red dashed = burn times · 🟢 Green dashed = capture radius",
        "burn1_lbl":       "First burn 首次點火",
        "burn2_lbl":       "Terminal burn 終端修正",
        "capture_lbl":     "Capture radius",
        # 3D animation
        "play_btn":    "▶ Play",
        "pause_btn":   "⏸ Pause",
        "time_prefix": "Time: ",
        "anim_hint":   "🎬 Press ▶ Play to animate, or drag the timeline slider. Red line = real-time separation.",
        # Orbit info cards
        "orbit_ch":    "🔵 Chaser Orbital Parameters",
        "orbit_tg":    "🟠 Target Orbital Parameters",
        # Learn tab messages
        "no_result":      "Run a simulation first (Play mode or '🚀 Run Optimisation' button here).",
        "err_prefix":     "⚠️ Parameter error: ",
        "no_plan_msg":    "❌ No feasible plan found",
        "no_plan_hints":  "Try: increase fuel budget · relax time limit · reduce plane difference · enlarge capture radius",
        "burn_plan_hdr":  "🔥 Burn Sequence",
        "search_note":    "Search used use_j2=False for speed. See '📋 Mission Analysis' for strategy guidance.",
        # Mission analysis labels
        "geo_title":      "🔭 Initial Orbital Geometry",
        "dv_title":       "⚡ ΔV Budget Analysis",
        "strat_title":    "🎯 Guidance Strategy Analysis",
        "burn_expl_hdr":  "🚀 Burn Sequence Explanation",
        # Challenges
        "ch_title":       "🎯 Challenges 任務挑戰",
        "ch1_title":      "Challenge 1: Fuel Saver 省油高手",
        "ch1_desc":       "Intercept the target using less than 40 kg of fuel.",
        "ch1_hint":       "💡 Hint: Try reducing the altitude gap, or allowing more mission time.",
        "ch2_title":      "Challenge 2: Lambert vs CW",
        "ch2_desc":       "Run the same scenario with both Lambert and CW strategies. Which one uses less fuel?",
        "ch2_hint":       "💡 Hint: Switch the guidance strategy radio button in the sidebar and re-run.",
        "check_btn":      "✔ Check 檢查",
        "ch_pass":        "🏆 Challenge complete! 挑戰達成！",
        "ch_fail":        "🔄 Not yet — try again! 再試一次！",
        "ch_no_result":   "Run a simulation first! 請先執行模擬！",
        "ch2_need_both":  "Run both Lambert and CW strategies first!",
        # Classroom
        "edu_select":     "Choose a topic / 選擇教學主題",
        "edu_kepler":     "🏛️ Keplerian Elements 克卜勒六要素",
        "edu_rocket":     "⚡ Rocket Equation 火箭方程式",
        "edu_hohmann":    "🔁 Hohmann Transfer 霍曼轉移",
        "edu_cw":         "📐 CW Relative Motion 相對運動",
        "edu_lambert":    "🌐 Lambert's Problem Lambert問題",
        "edu_j2":         "🌍 J2 Perturbation 地球扁率攝動",
        "edu_de":         "🎯 Differential Evolution 差分演化",
        "adv_section":    "🔬 Advanced Content (Teachers / Gifted Students) 進階內容",
        # LVLH relative motion
        "lvlh_title":    "🛸 Relative Motion View (LVLH Frame)",
        "lvlh_subtitle": "Target trajectory centred on the chaser",
        "lvlh_rs_title": "R-S Plane (Radial vs Along-track)",
        "lvlh_no_traj":  "Run a simulation to see the relative motion plot",
        "lvlh_hint":     "💡 R: radial (+away from Earth) · S: along-track (flight direction) · W: cross-track (orbit-normal)",
        "lvlh_chief":    "Chaser (origin)",
        "lvlh_deputy":   "Target trajectory",
        "lvlh_start":    "Start",
        "lvlh_end":      "End",
        # Errors
        "fuel_err":       "Fuel mass must be less than total mass",
    },
}

# ── Preset scenarios ───────────────────────────────────────────────────────────
PRESETS: dict[str, dict] = {
    "ISS 近距相位追尾": {
        "en_name": "ISS Close-range Phasing",
        "ch_alt": 410, "ch_inc": 51.6, "ch_ecc": 0.001,
        "ch_raan": 0.0, "ch_argp": 0.0, "ch_ta": 0.0,
        "ch_mass": 500, "ch_fuel": 120, "ch_isp": 315,
        "tg_alt": 412, "tg_inc": 51.6, "tg_ecc": 0.001,
        "tg_raan": 0.0, "tg_argp": 0.0, "tg_ta": 18.0,
        "time_limit_h": 24, "fuel_cap": 80, "cap_radius": 15,
        "strategy": "lambert", "use_j2": True,
        "description": "ISS 高度（410–412 km，i=51.6°）同平面追尾。目標超前 18°（≈2100 km），測試相位調整效率。",
        "description_en": "ISS-altitude (410–412 km, i=51.6°) co-planar phasing. Target leads by 18° (~2100 km). Tests phase-adjustment efficiency.",
    },
    "高低軌道 Hohmann 型攔截": {
        "en_name": "High–Low Orbit Hohmann Intercept",
        "ch_alt": 450, "ch_inc": 28.5, "ch_ecc": 0.001,
        "ch_raan": 15.0, "ch_argp": 0.0, "ch_ta": 0.0,
        "ch_mass": 600, "ch_fuel": 140, "ch_isp": 315,
        "tg_alt": 650, "tg_inc": 28.5, "tg_ecc": 0.001,
        "tg_raan": 15.0, "tg_argp": 0.0, "tg_ta": 90.0,
        "time_limit_h": 48, "fuel_cap": 80, "cap_radius": 15,
        "strategy": "lambert", "use_j2": True,
        "description": "共面場景：高度差 200 km + 相位差 90°。模擬 Hohmann 轉移型攔截，展示 Lambert 遠距精確能力。",
        "description_en": "Co-planar scenario: 200 km altitude gap + 90° phase difference. Simulates Hohmann-like intercept using long-range Lambert guidance.",
    },
    "CW 近距終端交會": {
        "en_name": "CW Near-field Terminal Rendezvous",
        "ch_alt": 400, "ch_inc": 51.6, "ch_ecc": 0.001,
        "ch_raan": 0.0, "ch_argp": 0.0, "ch_ta": 0.0,
        "ch_mass": 500, "ch_fuel": 120, "ch_isp": 315,
        "tg_alt": 402, "tg_inc": 51.6, "tg_ecc": 0.001,
        "tg_raan": 0.0, "tg_argp": 0.0, "tg_ta": 0.3,
        "time_limit_h": 12, "fuel_cap": 60, "cap_radius": 15,
        "strategy": "cw_two_impulse", "use_j2": False,
        "description": "CW 近距終端交會：高度差 2 km，相位差 0.3°（初始距離 ≈ 35 km）。驗證 CW 線性化方程在近距條件下的精度。",
        "description_en": "CW near-field rendezvous: 2 km altitude gap, 0.3° phase (~35 km separation). Validates the CW linearised equations at close range.",
    },
}

DEFAULT_PARAMS = {
    "ch_alt": 500, "ch_inc": 28.5, "ch_ecc": 0.001,
    "ch_raan": 45.0, "ch_argp": 0.0, "ch_ta": 0.0,
    "ch_mass": 600, "ch_fuel": 140, "ch_isp": 315,
    "tg_alt": 520, "tg_inc": 29.0, "tg_ecc": 0.003,
    "tg_raan": 45.5, "tg_argp": 0.0, "tg_ta": 35.0,
    "time_limit_h": 24, "fuel_cap": 85, "cap_radius": 15,
    "strategy": "lambert", "use_j2": True,
}

for k, v in DEFAULT_PARAMS.items():
    if k not in st.session_state:
        st.session_state[k] = v
if "lang" not in st.session_state:
    st.session_state.lang = "中文"

# Apply any pending preset before widgets are instantiated
if "_pending_preset" in st.session_state:
    _pp = st.session_state.pop("_pending_preset")
    for _k, _v in _pp.items():
        st.session_state[_k] = _v

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    # Language toggle (top of sidebar)
    st.markdown("""
<div style="text-align:center;padding:6px 0 10px">
  <span style="font-size:11px;color:#8c959f;text-transform:uppercase;letter-spacing:.1em">
    Language / 語言
  </span>
</div>""", unsafe_allow_html=True)
    st.radio(
        "Language / 語言", ["中文", "English"],
        horizontal=True, key="lang", label_visibility="collapsed",
    )

lang: str = st.session_state.get("lang", "中文")
L: dict    = TEXT[lang]

with st.sidebar:
    st.markdown("---")
    # ── Presets ────────────────────────────────────────────────────────────────
    st.markdown(f"### {L['presets_title']}")
    for pname, pdata in PRESETS.items():
        dname = pdata["en_name"] if lang == "English" else pname
        desc  = pdata["description_en"] if lang == "English" else pdata["description"]
        st.markdown(f'<div class="preset-card"><h4>{dname}</h4><p>{desc}</p></div>',
                    unsafe_allow_html=True)
        if st.button(f"{L['load_btn']}: {dname}", key=f"sb_load_{pname}",
                     width='stretch'):
            for k, v in pdata.items():
                if k not in ("description", "description_en", "en_name"):
                    st.session_state[k] = v
            st.session_state.pop("last_result", None)
            st.rerun()

    st.markdown("---")

    # ── Chaser ─────────────────────────────────────────────────────────────────
    st.markdown(f"### 🔵 {L['chaser_title']}")
    ch_alt  = st.slider(L["altitude"],   300,  1000, key="ch_alt",  step=10)
    ch_fuel = st.slider(L["fuel_mass"],   20,   500, key="ch_fuel", step=10)
    ch_mass = st.slider(L["total_mass"], 200,  2000, key="ch_mass", step=50)
    ch_isp  = st.slider(L["isp"],        200,   450, key="ch_isp",  step=5)

    with st.expander(L["adv_orbit_ch"]):
        ch_inc  = st.slider(L["inclination"],  0.0, 110.0, key="ch_inc",  step=0.5)
        ch_ecc  = st.slider(L["eccentricity"], 0.0,   0.3, key="ch_ecc",  step=0.001,
                            format="%.3f")
        ch_raan = st.slider(L["raan"],         0.0, 360.0, key="ch_raan", step=1.0)
        ch_argp = st.slider(L["argp"],         0.0, 360.0, key="ch_argp", step=1.0)
        ch_ta   = st.slider(L["true_anomaly"], 0.0, 360.0, key="ch_ta",   step=1.0)

    # ── Target ─────────────────────────────────────────────────────────────────
    st.markdown(f"### 🟠 {L['target_title']}")
    tg_alt = st.slider(L["altitude"],     300, 1200, key="tg_alt", step=10)
    tg_ta  = st.slider(L["phase_angle"],  0.0, 360.0, key="tg_ta", step=1.0)

    with st.expander(L["adv_orbit_tg"]):
        tg_inc  = st.slider(L["inclination"],  0.0, 110.0, key="tg_inc",  step=0.5)
        tg_ecc  = st.slider(L["eccentricity"], 0.0,   0.3, key="tg_ecc",  step=0.001,
                            format="%.3f")
        tg_raan = st.slider(L["raan"],         0.0, 360.0, key="tg_raan", step=1.0)
        tg_argp = st.slider(L["argp"],         0.0, 360.0, key="tg_argp", step=1.0)

    # ── Mission constraints ────────────────────────────────────────────────────
    st.markdown(f"### ⚙️ {L['mission_title']}")
    time_limit_h = st.slider(L["time_limit"],  6, 120, key="time_limit_h", step=6)
    fuel_cap     = st.slider(L["fuel_cap"],   10, 300, key="fuel_cap",     step=5)
    cap_radius   = st.slider(L["cap_radius"],  1,  50, key="cap_radius",   step=1)

    st.markdown(f"**{L['strategy_title']}**")
    strategy = st.radio(
        L["strategy_title"],
        options=["lambert", "cw_two_impulse"],
        format_func=lambda x: L["lambert_label"] if x == "lambert" else L["cw_label"],
        key="strategy", label_visibility="collapsed",
    )
    use_j2 = st.checkbox(L["use_j2"], key="use_j2")

    st.markdown("---")
    run_btn = st.button(L["run_btn"], width='stretch')

# ── Header ─────────────────────────────────────────────────────────────────────
col_logo, col_title = st.columns([1, 10])
with col_logo:
    st.markdown("""
<svg width="48" height="48" viewBox="0 0 52 52" fill="none" xmlns="http://www.w3.org/2000/svg"
     style="margin-top:6px">
  <circle cx="26" cy="26" r="24" stroke="#1a7f37" stroke-width="1.5" opacity="0.3"/>
  <ellipse cx="26" cy="26" rx="20" ry="8" stroke="#1a7f37" stroke-width="1.5"
           transform="rotate(-25 26 26)" fill="none"/>
  <circle cx="26" cy="26" r="5" fill="#dafbe1"/>
  <circle cx="40" cy="18" r="3" fill="#0969da"/>
  <path d="M38 16 L42 16 M40 14 L40 18" stroke="#0969da" stroke-width="1.5" stroke-linecap="round"/>
  <circle cx="14" cy="34" r="3" fill="#f0883e"/>
  <path d="M12 32 L16 32 M14 30 L14 34" stroke="#f0883e" stroke-width="1.5" stroke-linecap="round"/>
  <path d="M40 18 Q30 10 14 34" stroke="#9a6700" stroke-width="1.2"
        stroke-dasharray="3 2" fill="none" opacity="0.8"/>
</svg>""", unsafe_allow_html=True)
with col_title:
    st.markdown(f"""
<h1 style="margin:0;padding:0">{L['app_title']}</h1>
<p style="color:#57606a;font-size:12px;margin:3px 0 0 2px">{L['app_subtitle']}</p>
""", unsafe_allow_html=True)
st.markdown("---")

# ── Helper: build spacecraft from current session state ────────────────────────
def build_spacecraft() -> tuple[Optional[Spacecraft], Optional[Spacecraft], Optional[str]]:
    try:
        if ch_fuel >= ch_mass:
            return None, None, L["fuel_err"]
        r1, v1 = coe_to_rv(R_EARTH + ch_alt, ch_ecc, ch_inc, ch_raan, ch_argp, ch_ta)
        r2, v2 = coe_to_rv(R_EARTH + tg_alt, tg_ecc, tg_inc, tg_raan, tg_argp, tg_ta)
        chaser = Spacecraft.from_mass0("Chaser", r1, v1,
                                       mass0=float(ch_mass), fuel_mass=float(ch_fuel),
                                       isp_s=float(ch_isp))
        target = Spacecraft.from_mass0("Target", r2, v2,
                                       mass0=800.0, fuel_mass=0.0, isp_s=1.0)
        return chaser, target, None
    except Exception as ex:
        return None, None, str(ex)

# ── Computation (triggered by run_btn, results stored in session_state) ────────
_MAXITER = 60

if run_btn:
    chaser0, target0, err0 = build_spacecraft()
    if err0:
        st.markdown(f'<div class="error-box">{L["err_prefix"]}{err0}</div>',
                    unsafe_allow_html=True)
    else:
        _prog  = st.progress(0.0, text=L["prog_init"])
        _col1, _col2, _col3 = st.columns(3)
        _iter_m = _col1.empty()
        _conv_m = _col2.empty()
        _best_m = _col3.empty()
        with st.expander(L["lbl_log"], expanded=False):
            _log_a = st.empty()
        _iter_m.metric(L["lbl_iter"], f"0 / {_MAXITER}")
        _conv_m.metric(L["lbl_conv"], "—")
        _best_m.metric(L["lbl_best"], "—")

        _cb: dict = {"n": 0, "logs": []}

        def _on_iter(xk, convergence: float) -> bool:
            _cb["n"] += 1
            n   = _cb["n"]
            _prog.progress(
                min(1.0, n / _MAXITER),
                text=L["prog_iter"].format(
                    n=n, mx=_MAXITER,
                    bt=xk[0] / 3600.0, tof=xk[1] / 3600.0),
            )
            _iter_m.metric(L["lbl_iter"], f"{n} / {_MAXITER}")
            _conv_m.metric(L["lbl_conv"], f"{convergence:.2e}")
            _cb["logs"].append(
                f"[{n:3d}/{_MAXITER}]  wait={xk[0]/3600:6.3f}h  "
                f"tof={xk[1]/3600:6.3f}h  conv={convergence:.2e}")
            if len(_cb["logs"]) > 15:
                _cb["logs"].pop(0)
            _log_a.code("\n".join(_cb["logs"]), language=None)
            return False

        t0 = time.time()
        best, opt_results = search_best_plan_optimized(
            chaser0, target0,
            time_limit_s=time_limit_h * 3600,
            fuel_cap_kg=float(fuel_cap),
            capture_radius_km=float(cap_radius),
            strategy=strategy,
            maxiter=_MAXITER,
            use_j2=use_j2,
            callback=_on_iter,
        )
        elapsed = time.time() - t0
        _prog.progress(1.0, text=L["prog_done"].format(t=elapsed))

        if best is not None:
            st.session_state["last_result"] = best
            # Track per-strategy results for Challenge 2
            if strategy == "lambert":
                st.session_state["lambert_result"] = best
            elif strategy == "cw_two_impulse":
                st.session_state["cw_result"] = best
        else:
            st.session_state.pop("last_result", None)
        st.session_state["last_best"]    = best
        st.session_state["last_elapsed"] = elapsed

# ══════════════════════════════════════════════════════════════════════════════
# LEARN TAB — nested sub-tabs with full technical content
# ══════════════════════════════════════════════════════════════════════════════

(st_results, st_3d, st_hist, st_summ, st_class) = st.tabs([
    L["sub_results"], L["sub_3d"],
    L["sub_history"], L["sub_summary"], L["sub_classroom"],
])

# ─────────────────────────────────────────────────────────────────────────
# Sub-tab 1 — Full simulation results
# ─────────────────────────────────────────────────────────────────────────
with st_results:
    last_l = st.session_state.get("last_result")
    elapsed_l = st.session_state.get("last_elapsed", 0.0)

    if last_l is None:
        st.markdown(f'<div class="info-box">{L["no_result"]}</div>',
                    unsafe_allow_html=True)
    else:
        bt_h_l, tof_h_l, burns_l, res_l = last_l

        if res_l.success:
            st.markdown(f"""
<div class="success-box">
✅ <strong>{L['result_success']}</strong>
— {pretty_seconds(res_l.intercept_time_s)}
— min range {res_l.min_range_km:.2f} km
— optimised in {elapsed_l:.1f} s
</div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="warn-box">
⚠️ <strong>{L['result_fail']}</strong>
— closest {res_l.min_range_km:.2f} km
</div>""", unsafe_allow_html=True)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Score", f"{res_l.score:.1f}")
        k2.metric(L["metric_dv"],   f"{res_l.total_dv_kms*1000:.1f} m/s")
        k3.metric(L["metric_fuel"], f"{res_l.fuel_used_kg:.1f} kg",
                  delta=f"-{res_l.fuel_used_kg/max(ch_fuel,1)*100:.0f}%")
        k4.metric("Wait time / 等待", f"{bt_h_l:.2f} h")
        k5.metric("TOF / 轉移時間",   f"{tof_h_l:.2f} h")

        st.markdown(f"#### {L['burn_plan_hdr']}")
        burn_rows = [
            {
                "Burn": f"Burn {i}",
                "Time (h)":   f"{b.time_s/3600:.3f}",
                "Frame":      b.frame,
                "|ΔV| (m/s)": f"{norm(b.dv)*1000:.2f}",
                "ΔV_x":       f"{b.dv[0]*1000:.3f}",
                "ΔV_y":       f"{b.dv[1]*1000:.3f}",
                "ΔV_z":       f"{b.dv[2]*1000:.3f}",
                "Note":       b.note,
            }
            for i, b in enumerate(burns_l, 1)
        ]
        st.dataframe(pd.DataFrame(burn_rows), width='stretch', hide_index=True)
        st.markdown(f'<div class="info-box">{L["search_note"]}</div>',
                    unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────
# Sub-tab 2 — 3D orbit visualisation + animation
# ─────────────────────────────────────────────────────────────────────────
with st_3d:
    ch3, tg3, err3 = build_spacecraft()
    if err3:
        st.markdown(f'<div class="error-box">{L["err_prefix"]}{err3}</div>',
                    unsafe_allow_html=True)
    else:
        T_ch3 = 2*math.pi*math.sqrt((R_EARTH+ch_alt)**3/MU_EARTH)
        T_tg3 = 2*math.pi*math.sqrt((R_EARTH+tg_alt)**3/MU_EARTH)

        def orbit_trace(sc: Spacecraft, period: float, n_pts: int = 200):
            pts, r, v = [], sc.r.copy(), sc.v.copy()
            pts.append(r.copy())
            dt = period / n_pts
            for _ in range(n_pts - 1):
                r, v = propagate_universal(r, v, dt, use_j2=False)
                pts.append(r.copy())
            return np.array(pts)

        ch_pts3 = orbit_trace(ch3, T_ch3)
        tg_pts3 = orbit_trace(tg3, T_tg3)
        u3, v3_ang = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
        xe3 = R_EARTH * np.cos(u3) * np.sin(v3_ang)
        ye3 = R_EARTH * np.sin(u3) * np.sin(v3_ang)
        ze3 = R_EARTH * np.cos(v3_ang)

        last_3d = st.session_state.get("last_result")
        has_traj = (last_3d is not None and last_3d[3].ch_traj is not None
                    and len(last_3d[3].ch_traj) > 1)

        fig3d = go.Figure()
        fig3d.add_trace(go.Surface(
            x=xe3, y=ye3, z=ze3,
            colorscale=[[0,"#c8e6c9"],[0.5,"#a5d6a7"],[1,"#81c784"]],
            showscale=False, opacity=0.85, hoverinfo="skip", name="Earth"))
        fig3d.add_trace(go.Scatter3d(
            x=ch_pts3[:,0], y=ch_pts3[:,1], z=ch_pts3[:,2],
            mode="lines", line=dict(color="#0969da",width=2),
            name="Chaser 軌道", opacity=0.6))
        fig3d.add_trace(go.Scatter3d(
            x=tg_pts3[:,0], y=tg_pts3[:,1], z=tg_pts3[:,2],
            mode="lines", line=dict(color="#f0883e",width=2),
            name="Target 軌道", opacity=0.6))
        fig3d.add_trace(go.Scatter3d(
            x=[ch3.r[0]], y=[ch3.r[1]], z=[ch3.r[2]],
            mode="markers+text", marker=dict(size=8,color="#0969da"),
            text=["Chaser t₀"], textposition="top center",
            name="Chaser t₀"))
        fig3d.add_trace(go.Scatter3d(
            x=[tg3.r[0]], y=[tg3.r[1]], z=[tg3.r[2]],
            mode="markers+text", marker=dict(size=8,color="#f0883e"),
            text=["Target t₀"], textposition="top center",
            name="Target t₀"))

        if has_traj:
            ch_tr = last_3d[3].ch_traj
            tg_tr = last_3d[3].tg_traj
            n_tr  = len(ch_tr)
            step_sub = max(1, n_tr // 150)
            ct = ch_tr[::step_sub]
            fig3d.add_trace(go.Scatter3d(
                x=ct[:,0], y=ct[:,1], z=ct[:,2], mode="lines",
                line=dict(color="#9a6700",width=3,dash="dot"),
                name="Intercept path 攔截軌跡"))
            fig3d.add_trace(go.Scatter3d(
                x=[ch_tr[0,0]], y=[ch_tr[0,1]], z=[ch_tr[0,2]],
                mode="markers",
                marker=dict(size=12,color="#0969da",
                            line=dict(color="#ffffff",width=2)),
                name="Chaser pos"))
            fig3d.add_trace(go.Scatter3d(
                x=[tg_tr[0,0]], y=[tg_tr[0,1]], z=[tg_tr[0,2]],
                mode="markers",
                marker=dict(size=12,color="#f0883e",symbol="diamond",
                            line=dict(color="#ffffff",width=2)),
                name="Target pos"))
            TRAIL = 25
            fig3d.add_trace(go.Scatter3d(
                x=ch_tr[:1,0], y=ch_tr[:1,1], z=ch_tr[:1,2],
                mode="lines", line=dict(color="#0969da",width=4),
                name="Chaser trail", showlegend=False))
            fig3d.add_trace(go.Scatter3d(
                x=[ch_tr[0,0],tg_tr[0,0]],
                y=[ch_tr[0,1],tg_tr[0,1]],
                z=[ch_tr[0,2],tg_tr[0,2]],
                mode="lines",
                line=dict(color="#cf222e",width=2,dash="dash"),
                name="Separation 距離"))

            N_FRAMES = min(100, n_tr)
            stride_f = max(1, n_tr // N_FRAMES)
            idxs = list(range(0, n_tr, stride_f))
            secs_per_pt = (time_limit_h * 3600) / n_tr
            frames = []
            slider_steps = []
            for idx in idxs:
                t_h   = idx * secs_per_pt / 3600.0
                sep_k = float(norm(ch_tr[idx] - tg_tr[idx]))
                ts    = max(0, idx - TRAIL * stride_f)
                ti    = list(range(ts, idx + 1, max(1, stride_f // 3)))
                frames.append(go.Frame(
                    data=[
                        go.Scatter3d(x=[ch_tr[idx,0]],y=[ch_tr[idx,1]],
                                     z=[ch_tr[idx,2]],
                                     marker=dict(size=12,color="#0969da",
                                                 line=dict(color="#ffffff",width=2))),
                        go.Scatter3d(x=[tg_tr[idx,0]],y=[tg_tr[idx,1]],
                                     z=[tg_tr[idx,2]],
                                     marker=dict(size=12,color="#f0883e",
                                                 symbol="diamond",
                                                 line=dict(color="#ffffff",width=2))),
                        go.Scatter3d(x=ch_tr[ti,0],y=ch_tr[ti,1],z=ch_tr[ti,2],
                                     mode="lines",
                                     line=dict(color="#0969da",width=4)),
                        go.Scatter3d(x=[ch_tr[idx,0],tg_tr[idx,0]],
                                     y=[ch_tr[idx,1],tg_tr[idx,1]],
                                     z=[ch_tr[idx,2],tg_tr[idx,2]],
                                     mode="lines",
                                     line=dict(color="#cf222e",width=2,dash="dash")),
                    ],
                    traces=[6,7,8,9],
                    name=f"{t_h:.2f}h|{sep_k:.1f}km",
                ))
                slider_steps.append(dict(
                    args=[[frames[-1].name],
                          {"frame":{"duration":0,"redraw":True},
                           "mode":"immediate","transition":{"duration":0}}],
                    label=f"{t_h:.1f}h", method="animate"))
            fig3d.frames = frames
            fig3d.update_layout(
                updatemenus=[dict(
                    type="buttons", showactive=False,
                    x=0.05, y=0.05, xanchor="left", yanchor="bottom",
                    buttons=[
                        dict(label=L["play_btn"], method="animate",
                             args=[None,{"frame":{"duration":120,"redraw":True},
                                         "fromcurrent":True,
                                         "transition":{"duration":60,"easing":"linear"}}]),
                        dict(label=L["pause_btn"], method="animate",
                             args=[[None],{"frame":{"duration":0,"redraw":False},
                                           "mode":"immediate",
                                           "transition":{"duration":0}}]),
                    ])],
                sliders=[dict(
                    active=0, steps=slider_steps,
                    x=0.05, y=0.02, len=0.92,
                    xanchor="left", yanchor="top",
                    pad=dict(b=10,t=50),
                    currentvalue=dict(
                        prefix=L["time_prefix"],
                        visible=True, xanchor="center",
                        font=dict(size=12,color="#1f2328")),
                    transition=dict(duration=60),
                    bgcolor="#f6f8fa", bordercolor="#d0d7de",
                    font=dict(color="#57606a",size=10),
                )],
            )
            st.markdown(
                f'<div class="info-box">{L["anim_hint"]}</div>',
                unsafe_allow_html=True)

        fig3d.update_layout(
            paper_bgcolor="#ffffff",
            scene=dict(
                bgcolor="#f6f8fa",
                xaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                yaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                zaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                aspectmode="data"),
            legend=dict(font=dict(color="#57606a",size=11),
                        bgcolor="rgba(246,248,250,0.9)",
                        bordercolor="#d0d7de",borderwidth=1),
            margin=dict(l=0,r=0,t=20,b=80 if has_traj else 0),
            height=620)
        st.plotly_chart(fig3d, width='stretch')
        st.caption(L["chart_3d_cap"])

        oc1, oc2 = st.columns(2)
        a_ch = R_EARTH + ch_alt
        a_tg = R_EARTH + tg_alt
        with oc1:
            st.markdown(f"""
<div class="concept-card">
<h4>{L['orbit_ch']}</h4>
<p>
Semi-major axis a (半長軸) = {a_ch:.1f} km<br>
Orbital period (週期) = {T_ch3/60:.1f} min<br>
Speed (速度) ≈ {math.sqrt(MU_EARTH/a_ch):.3f} km/s<br>
Inclination (傾角) = {ch_inc}°
</p>
</div>""", unsafe_allow_html=True)
        with oc2:
            st.markdown(f"""
<div class="concept-card">
<h4>{L['orbit_tg']}</h4>
<p>
Semi-major axis a (半長軸) = {a_tg:.1f} km<br>
Orbital period (週期) = {T_tg3/60:.1f} min<br>
Speed (速度) ≈ {math.sqrt(MU_EARTH/a_tg):.3f} km/s<br>
Inclination (傾角) = {tg_inc}°
</p>
</div>""", unsafe_allow_html=True)

        # ── LVLH relative motion view ──────────────────────────────────
        st.markdown("---")
        st.markdown(f"#### {L['lvlh_title']}")
        st.caption(L["lvlh_subtitle"])
        if has_traj:
            # Frozen RSW basis at t=0 (valid approximation for HS purposes)
            T_rsw = _eci_to_rsw(ch3.r, ch3.v)
            dr_eci  = last_3d[3].tg_traj - last_3d[3].ch_traj  # (N,3) km ECI
            dr_rsw  = (T_rsw @ dr_eci.T).T                      # (N,3): [R, S, W]
            n_lvlh  = len(dr_rsw)
            t_h_lv  = np.linspace(0.0, time_limit_h, n_lvlh)

            col_l1, col_l2 = st.columns([3, 2])
            with col_l1:
                fig_rs = go.Figure()
                fig_rs.add_trace(go.Scatter(
                    x=dr_rsw[:, 1], y=dr_rsw[:, 0],
                    mode="lines",
                    line=dict(color="#0969da", width=2.5),
                    name=L["lvlh_deputy"]))
                fig_rs.add_trace(go.Scatter(
                    x=[0], y=[0], mode="markers+text",
                    marker=dict(size=14, color="#1a7f37", symbol="star"),
                    text=[L["lvlh_chief"]], textposition="top center",
                    name=L["lvlh_chief"]))
                fig_rs.add_trace(go.Scatter(
                    x=[dr_rsw[0, 1]], y=[dr_rsw[0, 0]],
                    mode="markers+text",
                    marker=dict(size=10, color="#f0883e"),
                    text=[L["lvlh_start"]], textposition="top right",
                    showlegend=False))
                fig_rs.add_trace(go.Scatter(
                    x=[dr_rsw[-1, 1]], y=[dr_rsw[-1, 0]],
                    mode="markers+text",
                    marker=dict(size=10, color="#cf222e", symbol="x"),
                    text=[L["lvlh_end"]], textposition="top left",
                    showlegend=False))
                fig_rs.update_layout(
                    title=dict(text=L["lvlh_rs_title"], font=dict(size=13)),
                    xaxis_title="S  Along-track 沿軌 (km)",
                    yaxis_title="R  Radial 徑向 (km)",
                    xaxis=dict(zeroline=True, zerolinecolor="#d0d7de",
                               zerolinewidth=1.5),
                    yaxis=dict(zeroline=True, zerolinecolor="#d0d7de",
                               zerolinewidth=1.5,
                               scaleanchor="x", scaleratio=1),
                    paper_bgcolor="#ffffff", plot_bgcolor="#f6f8fa",
                    legend=dict(font=dict(size=11),
                                bgcolor="rgba(246,248,250,0.9)",
                                bordercolor="#d0d7de", borderwidth=1),
                    margin=dict(l=55, r=20, t=40, b=50),
                    height=350)
                st.plotly_chart(fig_rs, use_container_width=True)

            with col_l2:
                sep_km = np.sqrt(np.sum(dr_rsw**2, axis=1))
                fig_sep = go.Figure()
                fig_sep.add_trace(go.Scatter(
                    x=t_h_lv, y=sep_km, mode="lines",
                    line=dict(color="#9a6700", width=2),
                    fill="tozeroy", fillcolor="rgba(154,103,0,0.08)"))
                fig_sep.update_layout(
                    xaxis_title=L["chart_xaxis"],
                    yaxis_title=L["chart_range"],
                    paper_bgcolor="#ffffff", plot_bgcolor="#f6f8fa",
                    margin=dict(l=55, r=20, t=10, b=45),
                    height=168, showlegend=False)
                st.plotly_chart(fig_sep, use_container_width=True)

                fig_w = go.Figure()
                fig_w.add_trace(go.Scatter(
                    x=t_h_lv, y=dr_rsw[:, 2], mode="lines",
                    line=dict(color="#8250df", width=2),
                    fill="tozeroy", fillcolor="rgba(130,80,223,0.1)"))
                fig_w.update_layout(
                    xaxis_title=L["chart_xaxis"],
                    yaxis_title="W  Cross-track 法向 (km)",
                    paper_bgcolor="#ffffff", plot_bgcolor="#f6f8fa",
                    margin=dict(l=55, r=20, t=10, b=45),
                    height=168, showlegend=False)
                st.plotly_chart(fig_w, use_container_width=True)

            st.markdown(
                f'<div class="info-box">{L["lvlh_hint"]}</div>',
                unsafe_allow_html=True)
        else:
            st.info(L["lvlh_no_traj"])

# ─────────────────────────────────────────────────────────────────────────
# Sub-tab 3 — Flight history charts
# ─────────────────────────────────────────────────────────────────────────
with st_hist:
    last_h = st.session_state.get("last_result")
    if last_h is None:
        st.markdown(f'<div class="info-box">{L["no_result"]}</div>',
                    unsafe_allow_html=True)
    else:
        bt_h_h, tof_h_h, burns_h_h, res_h = last_h
        states_h  = [x for x in res_h.history if x["event"] == "state"]
        burnsh_h  = [x for x in res_h.history if x["event"] == "burn"]
        df_h = pd.DataFrame(states_h)
        if not df_h.empty:
            df_h["t_h"] = df_h["t_s"] / 3600.0
            fig_h = make_subplots(
                rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                subplot_titles=(L["chart_range"], L["chart_speed"], L["chart_fuel"]))

            fig_h.add_trace(go.Scatter(
                x=df_h["t_h"], y=df_h["range_km"],
                mode="lines", line=dict(color="#0969da",width=2), name=L["chart_range"]),
                row=1, col=1)
            fig_h.add_hline(y=cap_radius, line_dash="dash",
                            line_color="#1a7f37",
                            annotation_text=L["capture_lbl"],
                            row=1, col=1)
            fig_h.add_trace(go.Scatter(
                x=df_h["t_h"], y=df_h["rel_speed_kms"],
                mode="lines", line=dict(color="#f0883e",width=2), name=L["chart_speed"]),
                row=2, col=1)
            fig_h.add_trace(go.Scatter(
                x=df_h["t_h"], y=df_h["fuel_left_kg"],
                mode="lines", line=dict(color="#9a6700",width=2),
                fill="tozeroy", fillcolor="rgba(154,103,0,0.08)", name=L["chart_fuel"]),
                row=3, col=1)

            burn_lbls_h = [L["burn1_lbl"], L["burn2_lbl"]]
            for bi2, bh2 in enumerate(burnsh_h):
                xh2 = bh2["t_s"] / 3600.0
                lbl2 = burn_lbls_h[bi2] if bi2 < len(burn_lbls_h) else f"Burn {bi2+1}"
                for rr in [1, 2, 3]:
                    fig_h.add_vline(x=xh2, line_dash="dot",
                                    line_color="#cf222e", line_width=1.5,
                                    row=rr, col=1)
                fig_h.add_annotation(
                    x=xh2, y=1.02, xref="x", yref="paper",
                    text=lbl2, showarrow=False,
                    font=dict(size=10, color="#cf222e"), row=1, col=1)

            fig_h.update_layout(
                paper_bgcolor="#ffffff", plot_bgcolor="#f6f8fa",
                font=dict(color="#57606a"), height=500,
                showlegend=False, margin=dict(l=60,r=20,t=50,b=40))
            for rr in range(1, 4):
                fig_h.update_xaxes(gridcolor="#eaeef2", row=rr, col=1)
                fig_h.update_yaxes(gridcolor="#eaeef2", row=rr, col=1)
            fig_h.update_xaxes(title_text=L["chart_xaxis"], row=3, col=1)
            st.plotly_chart(fig_h, width='stretch')
            st.caption(L["chart_cap"])

            hc1, hc2, hc3 = st.columns(3)
            with hc1:
                st.markdown(f"""
<div class="concept-card">
<h4>Fuel efficiency 燃料效率</h4>
<p>Used 消耗：{res_h.fuel_used_kg:.2f} kg<br>
Left 剩餘：{ch_fuel - res_h.fuel_used_kg:.2f} kg<br>
Total ΔV：{res_h.total_dv_kms*1000:.2f} m/s</p>
</div>""", unsafe_allow_html=True)
            with hc2:
                st.markdown(f"""
<div class="concept-card">
<h4>Timeline 時間效益</h4>
<p>Wait 等待：{bt_h_h:.2f} h<br>
TOF 轉移：{tof_h_h:.2f} h<br>
Total 總計：{bt_h_h+tof_h_h:.2f} h</p>
</div>""", unsafe_allow_html=True)
            with hc3:
                st.markdown(f"""
<div class="concept-card">
<h4>Intercept quality 攔截品質</h4>
<p>Min range 最近：{res_h.min_range_km:.3f} km<br>
Score 得分：{res_h.score:.1f} pts<br>
Success 成功：{"✅" if res_h.success else "❌"}</p>
</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────
# Sub-tab 4 — Mission analysis / strategy recommendation
# ─────────────────────────────────────────────────────────────────────────
with st_summ:
    st.markdown(f"#### {L['geo_title']}")
    cs, ts, err_s = build_spacecraft()
    if err_s:
        st.markdown(f'<div class="error-box">{L["err_prefix"]}{err_s}</div>',
                    unsafe_allow_html=True)
    else:
        sep_km    = float(norm(ts.r - cs.r))
        r_ch_s    = float(norm(cs.r))
        r_tg_s    = float(norm(ts.r))
        alt_diff  = abs(tg_alt - ch_alt)
        inc_diff  = abs(tg_inc - ch_inc)
        raan_diff = abs(tg_raan - ch_raan)
        sep_ratio = sep_km / r_ch_s
        cos_ang   = float(np.dot(cs.r, ts.r) / (r_ch_s * r_tg_s))
        phase_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
        max_dv_ms = ch_isp * G0 * math.log(ch_mass / (ch_mass - ch_fuel))
        v_ch_s    = math.sqrt(MU_EARTH / r_ch_s)
        v_tg_s    = math.sqrt(MU_EARTH / r_tg_s)
        a_xfr_s   = (r_ch_s + r_tg_s) / 2.0
        v1_xfr_s  = math.sqrt(MU_EARTH * (2/r_ch_s - 1/a_xfr_s))
        v2_xfr_s  = math.sqrt(MU_EARTH * (2/r_tg_s - 1/a_xfr_s))
        dv_h_ms   = (abs(v1_xfr_s - v_ch_s) + abs(v_tg_s - v2_xfr_s)) * 1000
        v_mean_s  = math.sqrt(MU_EARTH / a_xfr_s)
        total_plane_deg = math.sqrt(inc_diff**2 + (raan_diff * math.cos(
            math.radians((ch_inc + tg_inc) / 2.0)))**2)
        dv_pl_ms  = 2 * v_mean_s * math.sin(math.radians(total_plane_deg/2)) * 1000
        cw_ok     = (sep_km < 500.0) and (sep_ratio < 0.10)
        budget_ok = (dv_h_ms + dv_pl_ms) < max_dv_ms * 0.85

        r1g, r2g, r3g, r4g = st.columns(4)
        r1g.metric("Separation 初始距離", f"{sep_km:.1f} km")
        r2g.metric("Altitude gap Δh 高度差", f"{alt_diff:.0f} km")
        r3g.metric("Plane diff 軌道面差 Δi", f"{inc_diff:.2f}°")
        r4g.metric("Phase angle 相位角", f"{phase_deg:.1f}°")

        st.markdown(f"""
<div class="summary-card">
<h4>Orbital geometry 幾何條件摘要</h4>
<p>
• Separation (分離距離)：<span class="highlight">{sep_km:.1f} km</span>
  sep/r = {sep_ratio:.4f}
  CW condition sep/r &lt; 0.1：{'<span class="good">✅ met 滿足</span>' if (sep_ratio < 0.1) else '<span class="warn-text">❌ not met 不滿足</span>'}<br>
• Altitude gap (高度差)：<span class="highlight">{alt_diff:.0f} km</span>
  {'<span class="good">small — low Hohmann ΔV</span>' if alt_diff < 50 else '<span class="warn-text">large — significant ΔV required</span>'}<br>
• Plane difference (軌道面差)：Δi = {inc_diff:.2f}°, effective {total_plane_deg:.2f}°
  {'<span class="good">near-coplanar 近共面</span>' if total_plane_deg < 1.0 else '<span class="warn-text">plane correction needed 需面修正</span>'}<br>
• Phase angle (相位角)：<span class="highlight">{phase_deg:.1f}°</span>
</p>
</div>""", unsafe_allow_html=True)

        st.markdown(f"#### {L['dv_title']}")
        b1g, b2g, b3g, b4g = st.columns(4)
        b1g.metric("Max ΔV (Tsiolkovsky)", f"{max_dv_ms:.0f} m/s")
        b2g.metric("Hohmann ΔV 估算",       f"{dv_h_ms:.1f} m/s")
        b3g.metric("Plane change ΔV 面修正", f"{dv_pl_ms:.1f} m/s")
        total_est = dv_h_ms + dv_pl_ms
        b4g.metric("Total estimate 估算總需",  f"{total_est:.1f} m/s",
                   delta=f"{'margin ' if budget_ok else 'over '}"
                         f"{abs(max_dv_ms - total_est):.0f} m/s",
                   delta_color="normal" if budget_ok else "inverse")

        st.markdown(f"""
<div class="summary-card">
<h4>Fuel feasibility 燃料可行性評估</h4>
<p>
• Max ΔV from Tsiolkovsky Δv = Isp·g₀·ln(m₀/m_f)：<span class="highlight">{max_dv_ms:.0f} m/s</span>
  ({ch_mass} kg total, {ch_fuel} kg fuel, Isp = {ch_isp} s)<br>
• Hohmann transfer ΔV (co-planar circular approx)：<span class="highlight">{dv_h_ms:.1f} m/s</span><br>
• Plane change ΔV estimate (軌道面修正估算)：<span class="highlight">{dv_pl_ms:.1f} m/s</span><br>
• Combined estimate vs budget：
  {'<span class="good">✅ feasible 燃料充足</span>' if budget_ok else '<span class="warn-text">⚠️ tight — consider more fuel or less plane change</span>'}<br>
<i>Note: these are two-body approximations; actual ΔV is computed by the DE optimiser.</i>
</p>
</div>""", unsafe_allow_html=True)

        # Strategy recommendation
        st.markdown(f"#### {L['strat_title']}")
        if sep_km > 500 or not cw_ok:
            rec_strat  = "lambert"
            rec_reason = ("Initial separation > 500 km or sep/r > 0.1 — "
                          "beyond CW linearisation validity. 初始距離超出 CW 有效範圍。")
        elif alt_diff > 20 or total_plane_deg > 1.0:
            rec_strat  = "lambert"
            rec_reason = ("Significant altitude gap or plane difference — "
                          "Lambert handles non-linear transfer accurately. 高度差或面差較大。")
        else:
            rec_strat  = "cw_two_impulse"
            rec_reason = ("Close, near-circular, near-coplanar — "
                          "CW STM is accurate and fuel-efficient. 近距、近圓、近共面。")

        cw_txt = "applicable 可用" if cw_ok else "not applicable 不適用"
        st.markdown(f"""
<div class="summary-card">
<h4>Strategy comparison 策略適用性對比</h4>
<p>
<strong>🌐 Lambert (long-range precise 遠距精確)</strong><br>
Applicable at any range, any plane difference, any TOF.
Solves the orbital two-point boundary-value problem exactly.<br>
Current scenario: {'<span class="good">✅ recommended 推薦</span>' if rec_strat=="lambert" else '可用，但 CW 更高效'}
</p>
<p style="margin-top:8px">
<strong>📐 CW two-impulse (near-field linear 近距線性)</strong><br>
Valid when sep &lt; 500 km AND sep/r &lt; 0.1 (linearisation error controlled).
Uses Clohessy-Wiltshire state transition matrix (STM).<br>
Current scenario: <span class="{'good' if cw_ok else 'warn-text'}">
{'✅' if cw_ok else '❌'} {cw_txt} — sep={sep_km:.1f} km, sep/r={sep_ratio:.4f}</span>
</p>
</div>""", unsafe_allow_html=True)

        strat_match = (strategy == rec_strat)
        if strat_match:
            st.markdown(f"""
<div class="success-box">
✅ <strong>Selected strategy matches recommendation 已選策略與建議一致</strong><br>
{rec_reason}
</div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="warn-box">
⚠️ <strong>Recommended strategy: {'Lambert' if rec_strat=='lambert' else 'CW two-impulse'}
建議改用：{'Lambert 雙脈衝' if rec_strat=='lambert' else 'CW 雙脈衝'}</strong><br>
{rec_reason}<br>
Current selection 目前選用：{'Lambert' if strategy=='lambert' else 'CW'} —
may yield sub-optimal or failed solution.
</div>""", unsafe_allow_html=True)

        # Burn sequence explanation (if result available)
        last_s = st.session_state.get("last_result")
        if last_s is not None:
            st.markdown("---")
            st.markdown(f"#### {L['burn_expl_hdr']}")
            _bt_h_s, _tof_h_s, _burns_s, _res_s = last_s
            if strategy == "lambert":
                burn_expl = [
                    ("Lambert departure burn 出發脈衝（Burn 1）",
                     f"After waiting {_bt_h_s:.2f} h for phase alignment — "
                     f"|ΔV| = {norm(_burns_s[0].dv)*1000:.1f} m/s (ECI frame). "
                     "Inserts chaser onto Lambert transfer arc to arrive at target's predicted position."),
                    ("Lambert rendezvous burn 到達脈衝（Burn 2）",
                     f"Applied at arrival — |ΔV| = {norm(_burns_s[1].dv)*1000:.1f} m/s (ECI frame). "
                     "Nulls relative velocity for exact rendezvous."),
                ] if len(_burns_s) >= 2 else []
            else:
                burn_expl = [
                    ("CW initiation burn 啟動脈衝（Burn 1）",
                     f"After waiting {_bt_h_s:.2f} h — "
                     f"|ΔV| = {norm(_burns_s[0].dv)*1000:.1f} m/s (RSW frame). "
                     "CW STM back-solves required velocity to arrive at target in TOF."),
                    ("CW terminal correction 終端修正（Burn 2）",
                     f"|ΔV| = {norm(_burns_s[1].dv)*1000:.1f} m/s (RSW frame). "
                     "Cancels residual relative velocity in the CW frame."),
                ] if len(_burns_s) >= 2 else []

            for title_be, desc_be in burn_expl:
                st.markdown(f"""
<div class="summary-card">
<h4>{title_be}</h4><p>{desc_be}</p>
</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────
# Sub-tab 5 — Orbital mechanics classroom (bilingual, HS-level)
# ─────────────────────────────────────────────────────────────────────────
with st_class:
    edu_topic = st.selectbox(L["edu_select"], [
        L["edu_kepler"],
        L["edu_rocket"],
        L["edu_hohmann"],
        L["edu_cw"],
        L["edu_lambert"],
        L["edu_j2"],
        L["edu_de"],
    ])
    st.markdown("---")

    # ── Keplerian elements ─────────────────────────────────────────────
    if L["edu_kepler"] in edu_topic:
        if lang == "中文":
            st.markdown("### 🏛️ 克卜勒軌道六要素")
            st.markdown('<div class="info-box">描述一顆衛星的橢圓軌道，需要六個獨立參數。把軌道想成一個有大小、形狀、方向、和衛星所在位置的幾何圖形。</div>', unsafe_allow_html=True)
        else:
            st.markdown("### 🏛️ Keplerian Orbital Elements")
            st.markdown('<div class="info-box">Six independent numbers fully describe a satellite\'s elliptical orbit: its size, shape, orientation in space, and the satellite\'s current position on that orbit.</div>', unsafe_allow_html=True)

        ek_cols = st.columns(2)
        elements_zh = [
            ("半長軸 a (semi-major axis)", "決定軌道大小與能量。圓形軌道中，a 等於軌道半徑。"),
            ("離心率 e (eccentricity)",     "決定軌道形狀。e=0 圓形；0&lt;e&lt;1 橢圓。"),
            ("傾角 i (inclination)",        "軌道面與地球赤道面的夾角。SSO 約 97–98°。"),
            ("升交點赤經 Ω (RAAN)",          "決定軌道面在慣性空間的方向（類似經度）。J2 攝動使 Ω 持續漂移。"),
            ("近地點幅角 ω",                "決定橢圓在軌道面內的朝向。"),
            ("真近點角 ν (true anomaly)",   "衛星目前在軌道上的位置角度。"),
        ]
        elements_en = [
            ("Semi-major axis a",   "Sets the orbit size and energy. For a circular orbit, a equals the orbital radius."),
            ("Eccentricity e",      "Sets the orbit shape. e=0: circle; 0<e<1: ellipse."),
            ("Inclination i",       "Angle between orbit plane and equatorial plane. Sun-synchronous orbits use ~97–98°."),
            ("RAAN Ω",              "Orients the orbit plane in inertial space (like a longitude). J2 perturbation causes Ω to drift steadily."),
            ("Arg. of perigee ω",   "Orients the ellipse within the orbit plane."),
            ("True anomaly ν",      "Satellite's current angular position along the orbit."),
        ]
        elements = elements_zh if lang == "中文" else elements_en
        for i, (title_e, desc_e) in enumerate(elements):
            with ek_cols[i % 2]:
                st.markdown(f'<div class="concept-card"><h4>{title_e}</h4><p>{desc_e}</p></div>',
                            unsafe_allow_html=True)

        with st.expander(L["adv_section"]):
            if lang == "中文":
                st.markdown("""
**六要素 → 狀態向量**

給定 (a, e, i, Ω, ω, ν)，可透過旋轉矩陣轉換到 ECI 慣性座標系的位置與速度 **(r, v)**：
- 先在近焦平面（PQW frame）算出 r_PF、v_PF
- 再乘以旋轉矩陣 Q = R₃(-Ω)·R₁(-i)·R₃(-ω)

這個轉換就是程式碼中的 `coe_to_rv()` 函式。
""")
            else:
                st.markdown("""
**Orbital elements → state vector**

Given (a, e, i, Ω, ω, ν), the position and velocity **(r, v)** in the ECI inertial frame are:
1. Compute r_PF, v_PF in the perifocal (PQW) frame.
2. Apply rotation Q = R₃(-Ω)·R₁(-i)·R₃(-ω).

This is what `coe_to_rv()` implements in the simulation code.
""")

    # ── Rocket equation ────────────────────────────────────────────────
    elif L["edu_rocket"] in edu_topic:
        if lang == "中文":
            st.markdown("### ⚡ 齊奧爾科夫斯基火箭方程式")
            st.markdown('<div class="info-box">太空中沒有空氣可以推開，唯一的推進方式是噴出質量（推進劑）。噴出越多、越快，速度改變越大。</div>', unsafe_allow_html=True)
        else:
            st.markdown("### ⚡ Tsiolkovsky Rocket Equation")
            st.markdown('<div class="info-box">In space there is no air to push against. The only way to change velocity is to eject mass (propellant). The more you eject, and the faster you eject it, the larger your speed change.</div>', unsafe_allow_html=True)

        st.latex(r"\Delta V = I_{sp}\, g_0 \ln \!\left(\frac{m_0}{m_f}\right)")

        rc1, rc2, rc3 = st.columns(3)
        isp_r = rc1.number_input("Isp (s)", value=315, min_value=50, max_value=5000)
        m0_r  = rc2.number_input("m₀ (kg)",  value=600.0, min_value=10.0)
        dv_r  = rc3.number_input("ΔV (m/s)", value=200.0, min_value=1.0)
        mf_r  = m0_r / math.exp(dv_r / (isp_r * G0))
        st.markdown(f"""
<div class="success-box">
Propellant needed 所需燃料 = <strong>{m0_r - mf_r:.2f} kg</strong> ·
Final mass 燃燒後質量 = {mf_r:.2f} kg ·
Mass ratio 質量比 = {m0_r/mf_r:.3f}
</div>""", unsafe_allow_html=True)

        with st.expander(L["adv_section"]):
            if lang == "中文":
                st.markdown("""
**推導（離散版）**

動量守恆：在時間 dt 內，火箭噴出質量 dm，速度增量為 dv：

m·dv = v_e·(-dm)  →  dv = v_e · d(ln m)

積分得：Δv = Isp·g₀ · ln(m₀/m_f)

**Isp 的物理意義**：1 kg 燃料所能產生的衝量（N·s），等效為推進劑噴出的等效排氣速度 / g₀。
化學火箭 Isp ≈ 300–450 s；電推進 Isp ≈ 1000–10000 s。
""")
            else:
                st.markdown("""
**Derivation (continuous)**

By momentum conservation, ejecting mass dm at exhaust velocity v_e gives:

m·dv = v_e·(-dm)  →  dv = v_e · d(ln m)

Integrating: Δv = Isp·g₀ · ln(m₀/m_f)

**Physical meaning of Isp**: the impulse (N·s) delivered per kg of propellant.
Chemical rockets: Isp ≈ 300–450 s; electric thrusters: Isp ≈ 1000–10000 s.
""")

    # ── Hohmann transfer ───────────────────────────────────────────────
    elif L["edu_hohmann"] in edu_topic:
        if lang == "中文":
            st.markdown("### 🔁 霍曼轉移軌道")
            st.markdown('<div class="info-box">在兩個同平面圓形軌道之間最節省燃料的轉移方式：一個半橢圓，兩次脈衝點火。</div>', unsafe_allow_html=True)
        else:
            st.markdown("### 🔁 Hohmann Transfer Orbit")
            st.markdown('<div class="info-box">The minimum-fuel two-impulse transfer between two co-planar circular orbits: a half-ellipse connecting the two orbit radii.</div>', unsafe_allow_html=True)

        hc1, hc2 = st.columns(2)
        with hc1:
            r1_h = st.number_input(
                "r₁ (km) — initial orbit radius 初始軌道半徑",
                value=float(R_EARTH + 500), min_value=R_EARTH + 200.0)
            r2_h = st.number_input(
                "r₂ (km) — target orbit radius 目標軌道半徑",
                value=float(R_EARTH + 800), min_value=R_EARTH + 200.0)
        a_t_h   = (r1_h + r2_h) / 2
        v1_c_h  = math.sqrt(MU_EARTH / r1_h)
        v2_c_h  = math.sqrt(MU_EARTH / r2_h)
        v1_t_h  = math.sqrt(MU_EARTH * (2 / r1_h - 1 / a_t_h))
        v2_t_h  = math.sqrt(MU_EARTH * (2 / r2_h - 1 / a_t_h))
        T_t_h   = math.pi * math.sqrt(a_t_h**3 / MU_EARTH) / 3600
        with hc2:
            st.markdown(f"""
<div class="concept-card" style="margin-top:26px">
<h4>Results 計算結果</h4>
<p>
Transfer semi-major axis a_t (轉移橢圓半長軸)：{a_t_h:.1f} km<br>
ΔV₁ (departure burn 出發脈衝)：{abs(v1_t_h-v1_c_h)*1000:.2f} m/s<br>
ΔV₂ (arrival burn 到達脈衝)：{abs(v2_c_h-v2_t_h)*1000:.2f} m/s<br>
Total ΔV 總速度增量：<strong>{(abs(v1_t_h-v1_c_h)+abs(v2_c_h-v2_t_h))*1000:.2f} m/s</strong><br>
Transfer time 轉移時間：<strong>{T_t_h:.2f} h</strong>
</p>
</div>""", unsafe_allow_html=True)

        with st.expander(L["adv_section"]):
            st.markdown("""
**Why is Hohmann minimum-fuel for two-impulse transfers?**

Any co-planar transfer between two circular orbits requires at least two ΔV manoeuvres.
The Hohmann ellipse is *tangent* to both circles at the manoeuvre points, so both burns are
purely in the along-track (prograde) direction — no wasted component.
The Hohmann argument fails for very large radius ratios (r₂/r₁ > ~11.94), where a bielliptic
transfer uses less total ΔV.

For the Lambert problem (non-coplanar, non-tangent), the Hohmann TOF is a useful *seed*
for the optimizer's initial population.
""")

    # ── CW relative motion ─────────────────────────────────────────────
    elif L["edu_cw"] in edu_topic:
        if lang == "中文":
            st.markdown("### 📐 Clohessy-Wiltshire 近距相對運動方程式")
            st.markdown('<div class="info-box">在目標星附近很近的地方，可以把相對運動線性化（把曲面近似成平面），得到一組簡單的線性方程，稱為 CW 或 Hill 方程式。</div>', unsafe_allow_html=True)
        else:
            st.markdown("### 📐 Clohessy-Wiltshire Relative Motion Equations")
            st.markdown('<div class="info-box">Very close to the target satellite, relative motion can be linearised (treat the curved orbit as locally flat), yielding a tractable set of linear ODEs — the CW or Hill equations.</div>', unsafe_allow_html=True)

        st.latex(r"\begin{cases}"
                 r"\ddot{x} - 2n\dot{y} - 3n^2 x = 0\\"
                 r"\ddot{y} + 2n\dot{x} = 0\\"
                 r"\ddot{z} + n^2 z = 0"
                 r"\end{cases}")
        if lang == "中文":
            st.markdown('<div class="warn-box">CW 有效條件：分離距離 &lt; 500 km 且 sep/r &lt; 0.1。不適用於大距離、大軌道面差，或離心率較大的場景。</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="warn-box">CW validity: separation &lt; 500 km AND sep/r &lt; 0.1. Not valid for large separations, large plane differences, or significant eccentricity.</div>', unsafe_allow_html=True)

        with st.expander(L["adv_section"]):
            if lang == "中文":
                st.markdown("""
**狀態轉移矩陣（STM）**

CW 方程組可以用矩陣形式表示：𝐱(t) = Φ(t)·𝐱(0)

其中 Φ 是解析可解的 6×6 狀態轉移矩陣，包含 sin(nt), cos(nt) 項（n = 平均角速度）。

本模擬器的 `hill_guidance_two_impulse()` 函式：
1. 用 STM 矩陣 A, B 建立兩脈衝方程組
2. 反解出第一脈衝 ΔV₁
3. 用 STM 預測 TOF 後的相對速度，再施加 ΔV₂ 消除

**per-impulse 上限 `dv_limit_kms`**：防止 B 矩陣近奇異時產生數值爆炸；這是求解器的保護上限，非齊奧爾科夫斯基的物理燃料上限。
""")
            else:
                st.markdown("""
**State Transition Matrix (STM)**

The CW system has an analytic closed-form STM: **x**(t) = Φ(t)·**x**(0)

Φ is a 6×6 matrix containing sin(nt) and cos(nt) terms (n = mean motion).

The simulation's `hill_guidance_two_impulse()` function:
1. Builds the two-impulse equations using STM blocks A and B.
2. Back-solves for the first impulse ΔV₁.
3. Propagates the post-ΔV₁ relative state to TOF, then applies ΔV₂ to null relative velocity.

**Per-impulse cap `dv_limit_kms`**: guards against numerical blow-up when B is near-singular; it is a solver safeguard, not a physical propellant limit.
""")

    # ── Lambert problem ────────────────────────────────────────────────
    elif L["edu_lambert"] in edu_topic:
        if lang == "中文":
            st.markdown("### 🌐 Lambert 問題")
            st.markdown('<div class="info-box">已知起點位置、終點位置與轉移時間，求解所需的出發速度與到達速度。這是精確交會和攔截問題的核心邊值問題。</div>', unsafe_allow_html=True)
        else:
            st.markdown("### 🌐 Lambert's Problem")
            st.markdown('<div class="info-box">Given the initial position, final position, and time of flight, find the initial and final velocities of the connecting orbit arc. This is the two-point orbital boundary-value problem at the heart of rendezvous and intercept missions.</div>', unsafe_allow_html=True)

        st.latex(r"\mathbf{v}_1 = \frac{\mathbf{r}_2 - f\,\mathbf{r}_1}{g},\qquad"
                 r"\mathbf{v}_2 = \frac{\dot{g}\,\mathbf{r}_2 - \mathbf{r}_1}{g}")

        if lang == "中文":
            st.markdown("""
<div class="concept-card">
<h4>Izzo 演算法</h4>
<p>本模擬器使用 Lancaster-Blanchard-Izzo 方法，透過一個通用變數 z 迭代求解。
程式同時嘗試順行（prograde）和逆行（retrograde）弧，取總 ΔV 較小者，
避免在高傾角南半球位置選到長弧（約 231°）造成 ΔV 被高估 10 倍的問題。</p>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
<div class="concept-card">
<h4>Izzo algorithm</h4>
<p>The simulator uses the Lancaster–Blanchard–Izzo method, iterating on a universal variable z.
Both prograde and retrograde arcs are tried; the lower total ΔV solution is used.
This avoids a known failure mode for inclined orbits at southern-hemisphere positions where the
short arc (~129°) is confused with the long arc (~231°), inflating ΔV by ~10×.</p>
</div>""", unsafe_allow_html=True)

        with st.expander(L["adv_section"]):
            st.markdown(r"""
**Key relationship** (Lagrange, f-and-g):

$$r = f\,r_0 + g\,v_0, \quad v = \dot f\,r_0 + \dot g\,v_0$$

Constraints: $f\,\dot g - \dot f\,g = 1$ (area-preservation).
The universal variable z parametrises the transfer arc:
- $z > 0$ → elliptic arc (most LEO intercepts)
- $z = 0$ → parabolic
- $z < 0$ → hyperbolic

After solving for z, the Stumpff functions $C(z)$ and $S(z)$ give f, g, ṡg directly.
""")

    # ── J2 perturbation ────────────────────────────────────────────────
    elif L["edu_j2"] in edu_topic:
        if lang == "中文":
            st.markdown("### 🌍 J2 地球扁率攝動")
            st.markdown('<div class="info-box">地球不是完美的球體，赤道處略微隆起。這個「扁率」使軌道不能完美閉合，造成升交點赤經（Ω）和近地點幅角（ω）持續漂移。</div>', unsafe_allow_html=True)
        else:
            st.markdown("### 🌍 J2 Oblateness Perturbation")
            st.markdown('<div class="info-box">Earth is not a perfect sphere — it bulges slightly at the equator. This oblateness causes the orbit not to close perfectly, producing a steady drift in RAAN (Ω) and argument of perigee (ω).</div>', unsafe_allow_html=True)

        st.latex(r"\mathbf{a}_{J_2} = \tfrac{3}{2}\frac{J_2\,\mu\,R_E^2}{r^5}"
                 r"\begin{pmatrix}x\!\left(5z^2/r^2-1\right)\\"
                 r"y\!\left(5z^2/r^2-1\right)\\z\!\left(5z^2/r^2-3\right)\end{pmatrix}")

        a_j2 = R_EARTH + ch_alt
        n_j2 = math.sqrt(MU_EARTH / a_j2**3)
        drift = -1.5 * J2 * (R_EARTH / a_j2)**2 * n_j2 * math.cos(
            math.radians(ch_inc))
        st.markdown(f"""
<div class="concept-card">
<h4>RAAN drift rate (for current Chaser parameters 追蹤星 RAAN 漂移率)</h4>
<p>
Altitude (高度)：{ch_alt} km · Inclination (傾角)：{ch_inc}°<br>
RAAN drift rate (Ω̇)：<strong>{math.degrees(drift)*86400:.4f} °/day (°/天)</strong><br>
Drift over 48 h (48小時偏移)：≈ <strong>{abs(math.degrees(drift))*86400*2:.3f}°</strong>
</p>
</div>""", unsafe_allow_html=True)

        with st.expander(L["adv_section"]):
            st.markdown(r"""
**Secular RAAN drift (analytical)**:

$$\dot\Omega = -\tfrac{3}{2}J_2\left(\frac{R_E}{a}\right)^2 n\cos i$$

For a sun-synchronous orbit (SSO): set $\dot\Omega = +0.9856°/\text{day}$
(matching Earth's ~1°/day revolution around the Sun) and solve for i ≈ 97–98° (retrograde).

**Simulator integration**: The J2 acceleration is added to the two-body gravity and integrated
with an RK4 scheme. The substep size `max_step_s` (default 60 s) controls integration accuracy.
""")

    # ── Differential evolution ─────────────────────────────────────────
    elif L["edu_de"] in edu_topic:
        if lang == "中文":
            st.markdown("### 🎯 差分演化最佳化")
            st.markdown('<div class="info-box">模擬器需要在「等待時間 bt」× 「轉移時間 TOF」這個二維空間中找到最省燃料且能成功攔截的組合。差分演化是一種全域搜尋演算法，不需要梯度資訊。</div>', unsafe_allow_html=True)
        else:
            st.markdown("### 🎯 Differential Evolution Optimisation")
            st.markdown('<div class="info-box">The simulator must search a 2-D space of (wait-time bt, transfer-time TOF) for the combination that intercepts successfully with minimum fuel. Differential Evolution is a gradient-free global optimiser.</div>', unsafe_allow_html=True)

        if lang == "中文":
            st.markdown("""
<div class="concept-card">
<h4>演算法流程</h4>
<p>
1. <strong>初始化</strong>：隨機產生一群候選解，並以 Hohmann 時間作為種子解保證覆蓋最低能量窗口<br>
2. <strong>差分變異</strong>：選取三個個體，計算擾動向量 F·(x_b − x_c)<br>
3. <strong>交叉</strong>：以交叉率 CR 混合原個體與突變個體<br>
4. <strong>選擇</strong>：目標函式值較好（得分較高）的個體進入下一代<br>
5. <strong>局部精煉</strong>：收斂後以 L-BFGS-B 做局部 polish<br>
6. <strong>軟懲罰</strong>：不可行解（超出時間限制、燃料不足）以連續增長的懲罰函式處理，讓 DE 始終能看到梯度
</p>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
<div class="concept-card">
<h4>Algorithm steps</h4>
<p>
1. <strong>Initialisation</strong>: random population seeded with Hohmann TOF to guarantee coverage of the minimum-energy window<br>
2. <strong>Mutation</strong>: pick three members, form perturbation vector F·(x_b − x_c)<br>
3. <strong>Crossover</strong>: blend original and mutant genes at rate CR<br>
4. <strong>Selection</strong>: keep whichever individual has the better objective (higher score)<br>
5. <strong>Polish</strong>: after convergence, L-BFGS-B local refinement<br>
6. <strong>Soft penalties</strong>: infeasible solutions return a continuously-growing penalty so DE always sees a gradient and does not stagnate at std=0
</p>
</div>""", unsafe_allow_html=True)

        with st.expander(L["adv_section"]):
            st.markdown("""
**Penalty hierarchy** (higher = worse):
| Violation | Penalty |
|---|---|
| bt + TOF > time_limit | 5000 × (1 + overflow_fraction) |
| Total ΔV > Tsiolkovsky max | 200 × total_ΔV_km/s |
| Fuel used > fuel_cap | |score| + 500 × excess_kg |
| Lambert/CW solver failure | 500 + 50 × range_km |

The flat 1e9 penalty used in v3 produced zero gradient at the constraint boundary, causing
the DE population std to collapse to 0 prematurely. The smooth penalty fixes this.
""")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#8c959f;font-size:11px;padding:6px 0">
GMAT-style Orbital Intercept Simulator v3 (Bilingual HS Edition) ·
J2 + Lambert + CW + scipy DE ·
Built with Streamlit &amp; Plotly
</div>""", unsafe_allow_html=True)
