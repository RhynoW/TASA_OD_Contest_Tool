#!/usr/bin/env python3
"""
Orbital Interception STEM Toolkit — Streamlit Edition  (Bilingual EN / 中文)
=============================================================================
Run:
    cd output
    streamlit run gmat_intercept_streamlit.py

Requires gmat_intercept_sim_v2.py in the same directory.
"""
from __future__ import annotations

import io, json, math, re, sys, textwrap
from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from gmat_intercept_sim_v2 import (
    BurnEvent, MissionResult, Spacecraft, ScoringConfig,
    _EXAMPLE_SCENARIO, _norm,
    coe_to_rv, find_resonant_phasing, rv_to_coe, search_plans,
    MU_EARTH, R_EARTH,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Orbital Interception STEM Toolkit",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Dark theme colours (used in matplotlib only; Streamlit theming via CSS)
# ─────────────────────────────────────────────────────────────────────────────
BG      = "#0d1117"
BG2     = "#161b22"
BG3     = "#21262d"
BORD    = "#30363d"
ACC     = "#58a6ff"
ACC2    = "#3fb950"
ACC3    = "#f85149"
WARN    = "#d29922"
FG      = "#e6edf3"
FG2     = "#8b949e"

plt.rcParams.update({
    "font.family":        ["Microsoft JhengHei", "MingLiU", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor":   BG,
    "axes.facecolor":     BG,
    "axes.edgecolor":     BORD,
    "axes.labelcolor":    FG2,
    "xtick.color":        FG2,
    "ytick.color":        FG2,
    "text.color":         FG,
    "legend.facecolor":   BG3,
    "legend.edgecolor":   BORD,
    "legend.labelcolor":  FG,
})

# ─────────────────────────────────────────────────────────────────────────────
# Minimal CSS: keep sidebar compact and apply dark palette
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Sidebar ──────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] { background: #161b22; }
[data-testid="stSidebar"] label { color: #c9d1d9 !important; font-size: 0.85rem; font-weight: 500; }
[data-testid="stSidebar"] .stMarkdown p { color: #c9d1d9; }

/* ── Page layout ──────────────────────────────────────────────────────────── */
.block-container { padding-top: 1rem; }
h1 { color: #58a6ff !important; }
h2, h3 { color: #79c0ff !important; }

/* ── Metric cards ─────────────────────────────────────────────────────────── */
div[data-testid="metric-container"] {
    background: #21262d; border: 1px solid #30363d;
    border-radius: 6px; padding: 8px;
}
div[data-testid="metric-container"] label { color: #8b949e !important; }
div[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #e6edf3 !important; font-size: 1.3rem; font-weight: 700; }

/* ── Result monospace box ─────────────────────────────────────────────────── */
.result-box { background: #21262d; border-radius: 6px; padding: 12px;
              font-family: Consolas, monospace; font-size: 0.82rem; white-space: pre; }

/* ── Number inputs — high contrast ───────────────────────────────────────── */
div[data-testid="stNumberInput"] input {
    background: #0d1117 !important;
    color: #e6edf3 !important;
    border: 1.5px solid #58a6ff !important;
    border-radius: 4px !important;
    font-size: 0.88rem !important;
}
div[data-testid="stNumberInput"] input:focus {
    border-color: #3fb950 !important;
    box-shadow: 0 0 0 2px rgba(63,185,80,0.25) !important;
}
div[data-testid="stNumberInput"] button {
    background: #21262d !important;
    color: #58a6ff !important;
    border: 1px solid #30363d !important;
}
div[data-testid="stNumberInput"] button:hover {
    background: #30363d !important;
    color: #79c0ff !important;
}

/* ── Selectbox / dropdown — high contrast ─────────────────────────────────── */
div[data-testid="stSelectbox"] > div > div {
    background: #0d1117 !important;
    color: #e6edf3 !important;
    border: 1.5px solid #58a6ff !important;
    border-radius: 4px !important;
}
div[data-testid="stSelectbox"] svg { fill: #58a6ff !important; }

/* Dropdown list popup */
div[data-baseweb="select"] ul {
    background: #161b22 !important;
    border: 1px solid #58a6ff !important;
}
div[data-baseweb="select"] li {
    background: #161b22 !important;
    color: #e6edf3 !important;
}
div[data-baseweb="select"] li:hover,
div[data-baseweb="select"] li[aria-selected="true"] {
    background: #21262d !important;
    color: #79c0ff !important;
}

/* ── Expander headers — high contrast ────────────────────────────────────── */
div[data-testid="stExpander"] summary {
    background: #21262d !important;
    color: #c9d1d9 !important;
    border: 1px solid #30363d !important;
    border-radius: 4px !important;
    font-weight: 600 !important;
    padding: 6px 12px !important;
}
div[data-testid="stExpander"] summary:hover {
    background: #30363d !important;
    color: #e6edf3 !important;
    border-color: #58a6ff !important;
}
div[data-testid="stExpander"] summary svg { fill: #58a6ff !important; }
div[data-testid="stExpander"] > div {
    background: #161b22 !important;
    border: 1px solid #21262d !important;
    border-top: none !important;
    border-radius: 0 0 4px 4px !important;
}

/* ── Tabs — high contrast ─────────────────────────────────────────────────── */
div[data-testid="stTabs"] button[role="tab"] {
    background: #6600cc !important;
    color: #8b949e !important;
    border: 1px solid #30363d !important;
    border-bottom: none !important;
    border-radius: 4px 4px 0 0 !important;
    font-weight: 500 !important;
    margin-right: 3px !important;
    padding: 6px 14px !important;
}
div[data-testid="stTabs"] button[role="tab"]:hover {
    background: #30363d !important;
    color: #c9d1d9 !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: #161b22 !important;
    color: #58a6ff !important;
    border-color: #58a6ff !important;
    border-bottom: 2px solid #161b22 !important;
    font-weight: 700 !important;
}
div[data-testid="stTabs"] div[role="tabpanel"] {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 0 4px 4px 4px !important;
    padding: 12px !important;
}

/* ── Checkbox ─────────────────────────────────────────────────────────────── */
div[data-testid="stCheckbox"] label { color: #c9d1d9 !important; }

/* ── Primary button ───────────────────────────────────────────────────────── */
button[kind="primary"] {
    background: #238636 !important;
    color: #ffffff !important;
    border: 1px solid #2ea043 !important;
    font-weight: 700 !important;
}
button[kind="primary"]:hover {
    background: #2ea043 !important;
    border-color: #3fb950 !important;
}

/* ── Divider ──────────────────────────────────────────────────────────────── */
hr { border-color: #30363d !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Bilingual strings
# ─────────────────────────────────────────────────────────────────────────────
S: Dict[str, Dict[str, str]] = {
    "app_title":    {"EN": "ORBITAL INTERCEPTION STEM TOOLKIT",
                     "ZH": "軌道攔截  STEM  工具包"},
    "app_sub":      {"EN": "GMAT-style astrodynamics engine",
                     "ZH": "基於 GMAT 的航太動力學引擎"},
    "lang_btn":     {"EN": "繁體中文", "ZH": "English"},
    "preset_lbl":   {"EN": "Preset scenario", "ZH": "預設場景"},
    "sec_orbital":  {"EN": "Orbital Elements",       "ZH": "軌道要素"},
    "sec_sc":       {"EN": "Spacecraft Properties",  "ZH": "航太器參數"},
    "sec_mission":  {"EN": "Mission Configuration",  "ZH": "任務配置"},
    "sec_scoring":  {"EN": "Score Weights",           "ZH": "評分權重"},
    "lbl_a":        {"EN": "Semi-major axis a (km)",  "ZH": "半長軸 a (km)"},
    "lbl_e":        {"EN": "Eccentricity e",          "ZH": "離心率 e"},
    "lbl_i":        {"EN": "Inclination i (°)",       "ZH": "軌道傾角 i (°)"},
    "lbl_raan":     {"EN": "RAAN Ω (°)",              "ZH": "升交點赤經 Ω (°)"},
    "lbl_argp":     {"EN": "Arg. perigee ω (°)",      "ZH": "近地點幅角 ω (°)"},
    "lbl_ta":       {"EN": "True anomaly ν (°)",      "ZH": "真近點角 ν (°)"},
    "lbl_mass":     {"EN": "Total mass (kg)",         "ZH": "整星質量 (kg)"},
    "lbl_fuel":     {"EN": "Fuel mass (kg)",          "ZH": "燃料質量 (kg)"},
    "lbl_isp":      {"EN": "Isp (s)",                 "ZH": "比衝 Isp (s)"},
    "lbl_tgmass":   {"EN": "Target mass (kg)",        "ZH": "目標質量 (kg)"},
    "lbl_tlim":     {"EN": "Time limit (h)",          "ZH": "時間限制 (h)"},
    "lbl_fuelcap":  {"EN": "Fuel budget (kg)",        "ZH": "燃料預算 (kg)"},
    "lbl_cap":      {"EN": "Capture radius (km)",     "ZH": "捕獲半徑 (km)"},
    "lbl_step":     {"EN": "Sim step (s)",            "ZH": "模擬步長 (s)"},
    "lbl_pert":     {"EN": "Enable J2 + drag",        "ZH": "啟用 J2 + 大氣阻力"},
    "lbl_base":     {"EN": "Base success (pts)",      "ZH": "成功基礎分"},
    "lbl_dvpen":    {"EN": "ΔV penalty (/km·s⁻¹)",   "ZH": "ΔV 懲罰"},
    "lbl_fuelpen":  {"EN": "Fuel penalty (/kg)",      "ZH": "燃料懲罰"},
    "lbl_appen":    {"EN": "Approach penalty",        "ZH": "接近速度懲罰"},
    "btn_run":      {"EN": "SEARCH INTERCEPT PLANS",  "ZH": "搜尋攔截方案"},
    "tab_orbits":   {"EN": "Orbits 3-D",              "ZH": "三維軌道"},
    "tab_time":     {"EN": "Time History",            "ZH": "時間歷程"},
    "tab_compare":  {"EN": "Strategy Comparison",     "ZH": "策略比較"},
    "tab_resonant": {"EN": "Resonant Analysis",       "ZH": "共振分析"},
    "tab_leader":   {"EN": "Leaderboard",             "ZH": "排行榜"},
    "tab_summary":  {"EN": "Summary",                 "ZH": "策略摘要"},
    "plt_chaser":   {"EN": "Chaser",   "ZH": "追蹤器"},
    "plt_target":   {"EN": "Target",   "ZH": "目標"},
    "plt_intercept":{"EN": "Intercept","ZH": "攔截點"},
    "plt_range":    {"EN": "Range (km)",       "ZH": "距離 (km)"},
    "plt_rvel":     {"EN": "Rel. speed (m/s)", "ZH": "相對速度 (m/s)"},
    "plt_fuelleft": {"EN": "Fuel left (kg)",   "ZH": "剩餘燃料 (kg)"},
    "plt_time_ax":  {"EN": "Mission time (h)", "ZH": "任務時間 (h)"},
    "plt_score":    {"EN": "Score",            "ZH": "得分"},
    "plt_dv_ax":    {"EN": "Total ΔV (m/s)",   "ZH": "總 ΔV (m/s)"},
    "plt_cmp1":     {"EN": "Best Score by Strategy",  "ZH": "各策略最優得分"},
    "plt_cmp2":     {"EN": "ΔV vs Score",             "ZH": "ΔV 與得分"},
    "plt_dv_land":  {"EN": "ΔV Landscape",            "ZH": "ΔV 分佈圖"},
    "plt_dh_land":  {"EN": "Altitude Drop vs N",      "ZH": "軌道降低量 vs 圈數"},
    "plt_miss":     {"EN": "Miss",    "ZH": "未命中"},
    "plt_success":  {"EN": "Success", "ZH": "成功"},
    "sum_title":    {"EN": "MISSION SUMMARY",          "ZH": "任務摘要"},
    "sum_sec_ov":   {"EN": "STRATEGY OVERVIEW",        "ZH": "策略概述"},
    "sum_sec_res":  {"EN": "SEARCH RESULTS ANALYSIS",  "ZH": "搜尋結果分析"},
    "sum_sec_win":  {"EN": "WHY THE WINNER WON",       "ZH": "最優策略解析"},
    "sum_sec_score":{"EN": "SCORE BREAKDOWN",          "ZH": "得分明細"},
}

_STRAT_OVERVIEW: Dict[str, str] = {
    "EN": textwrap.dedent("""\
    **A  CW DIRECT INTERCEPT**
    Uses Clohessy-Wiltshire (CW) linear relative-motion equations in the Hill frame.
    Valid range: separation < 500 km. Best for: targets already very close at epoch.

    **B  LAMBERT TWO-IMPULSE**
    Solves for the velocity that transfers the chaser between two positions in a chosen
    TOF (BLW universal-variable method). Single-revolution only; large phase gaps need
    multi-rev Lambert (not implemented). Best for: moderate gaps (<30°).

    **C  LAMBERT + CW TERMINAL**
    Lambert closes most of the gap, then a CW burn finishes the rendezvous.
    Best for: medium gaps where Lambert can close within CW range (<500 km).

    **D  PHASING ORBIT  ★ key strategy for large gaps ★**
    Lower orbit → chaser gains angular velocity on the target → coast N revolutions →
    raise back to target altitude. Physics: lower orbit ⟹ shorter period ⟹ faster rate.
    ΔV ≈ |v_circular − v_phasing|  (two symmetric Hohmann impulses).
    Best for: large phase gaps (>20°) with tight fuel budgets.
    """),
    "ZH": textwrap.dedent("""\
    **A  CW 直接攔截**
    使用 Clohessy-Wiltshire 線性相對運動方程（Hill 坐標系）求解。
    有效範圍：間距 < 500 km。適用：任務開始時目標已非常接近的情況。

    **B  蘭伯特雙脈衝轉移**
    通用變量法（BLW）求解給定飛行時間的轉移速度矢量。
    僅對單圈轉移可靠；大相位差需要多圈蘭伯特（本工具未實現）。

    **C  蘭伯特 + CW 末端制導**
    蘭伯特轉移至 CW 有效範圍內（<500 km），再通過 CW 脈衝完成最終交會。

    **D  相位調整軌道  ★ 大相位差的關鍵策略 ★**
    降低軌道 → 角速度增大 → 滑行 N 圈追上目標 → 升回目標軌道。
    物理原理：軌道越低 ⟹ 週期越短 ⟹ 角速度越快。
    ΔV ≈ |圓軌道速度 − 相位軌道速度|（兩次對稱霍曼機動）。
    適用：相位差較大（>20°）且燃料預算緊張的情況。
    """),
}

# ─────────────────────────────────────────────────────────────────────────────
# Preset scenarios
# ─────────────────────────────────────────────────────────────────────────────
_EASY: Dict = {
    "chaser":  {"coe": {"a": R_EARTH+500, "e": 0.001, "inc_deg": 28.5,
                        "raan_deg": 45.0, "argp_deg": 0.0, "ta_deg": 0.0},
                "mass0_kg": 600, "fuel_mass_kg": 140, "isp_s": 315},
    "target":  {"coe": {"a": R_EARTH+502, "e": 0.001, "inc_deg": 28.55,
                        "raan_deg": 45.05, "argp_deg": 0.0, "ta_deg": 5.0},
                "mass0_kg": 900, "fuel_mass_kg": 0, "isp_s": 1},
    "mission": {"time_limit_s": 86400, "capture_radius_km": 15.0,
                "fuel_cap_kg": 85.0, "step_s": 30.0, "perturbed": False},
    "scoring": {"base_success": 1000., "dv_penalty": 80.,
                "fuel_penalty": 2., "approach_penalty": 15.},
}
_HARD: Dict = {
    "chaser":  {"coe": {"a": R_EARTH+500, "e": 0.001, "inc_deg": 28.5,
                        "raan_deg": 45.0, "argp_deg": 0.0, "ta_deg": 0.0},
                "mass0_kg": 600, "fuel_mass_kg": 140, "isp_s": 315},
    "target":  {"coe": {"a": R_EARTH+550, "e": 0.01,  "inc_deg": 30.5,
                        "raan_deg": 47.0, "argp_deg": 20.0, "ta_deg": 60.0},
                "mass0_kg": 900, "fuel_mass_kg": 0, "isp_s": 1},
    "mission": {"time_limit_s": 86400, "capture_radius_km": 15.0,
                "fuel_cap_kg": 85.0, "step_s": 30.0, "perturbed": False},
    "scoring": {"base_success": 1000., "dv_penalty": 80.,
                "fuel_penalty": 2., "approach_penalty": 15.},
}

def _preset_options(lang: str) -> Dict[str, Dict]:
    if lang == "ZH":
        return {
            "中等難度 — 35° 相位差（預設）": _EXAMPLE_SCENARIO,
            "簡單     —  5° 相位差":         _EASY,
            "困難     — 60° 相位差 + 傾角偏差": _HARD,
        }
    return {
        "Medium — 35° phase gap  (default)": _EXAMPLE_SCENARIO,
        "Easy   —  5° phase gap":            _EASY,
        "Hard   — 60° gap + inc mismatch":   _HARD,
    }

# ─────────────────────────────────────────────────────────────────────────────
# Session-state initialisation
# ─────────────────────────────────────────────────────────────────────────────
def _init_state() -> None:
    defaults = {
        "lang":       "ZH",
        "last_result": None,
        "last_burns":  [],
        "all_cands":   [],
        "search_log":  "",
        # Chaser
        "ch_a":    R_EARTH+500, "ch_e": 0.001, "ch_inc": 28.5,
        "ch_raan": 45.0, "ch_argp": 0.0, "ch_ta": 0.0,
        "ch_mass": 600.0, "ch_fuel": 140.0, "ch_isp": 315.0,
        # Target
        "tg_a":    R_EARTH+520, "tg_e": 0.003, "tg_inc": 29.0,
        "tg_raan": 45.5, "tg_argp": 0.0, "tg_ta": 35.0,
        "tg_mass": 900.0,
        # Mission
        "m_tlim": 24.0, "m_fuel": 85.0, "m_cap": 15.0,
        "m_step": 30.0, "m_pert": False,
        # Scoring
        "sc_base": 1000.0, "sc_dv": 80.0, "sc_fuel": 2.0, "sc_app": 15.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ─────────────────────────────────────────────────────────────────────────────
# Translation helper
# ─────────────────────────────────────────────────────────────────────────────
def _t(key: str) -> str:
    return S.get(key, {}).get(st.session_state.lang, key)

# ─────────────────────────────────────────────────────────────────────────────
# Spacecraft builders
# ─────────────────────────────────────────────────────────────────────────────
def _build_chaser() -> Spacecraft:
    r, v = coe_to_rv(a=st.session_state.ch_a, e=st.session_state.ch_e,
                     inc_deg=st.session_state.ch_inc, raan_deg=st.session_state.ch_raan,
                     argp_deg=st.session_state.ch_argp, ta_deg=st.session_state.ch_ta)
    return Spacecraft("Chaser", r, v, mass0=st.session_state.ch_mass,
                      fuel_mass=st.session_state.ch_fuel, isp_s=st.session_state.ch_isp)

def _build_target() -> Spacecraft:
    r, v = coe_to_rv(a=st.session_state.tg_a, e=st.session_state.tg_e,
                     inc_deg=st.session_state.tg_inc, raan_deg=st.session_state.tg_raan,
                     argp_deg=st.session_state.tg_argp, ta_deg=st.session_state.tg_ta)
    return Spacecraft("Target", r, v, mass0=st.session_state.tg_mass,
                      fuel_mass=0.0, isp_s=1.0)

def _build_scoring() -> ScoringConfig:
    return ScoringConfig(base_success=st.session_state.sc_base,
                         dv_penalty=st.session_state.sc_dv,
                         fuel_penalty=st.session_state.sc_fuel,
                         approach_penalty=st.session_state.sc_app)

def _apply_scenario(cfg: Dict) -> None:
    ch = cfg.get("chaser", {}); coe = ch.get("coe", {})
    st.session_state.ch_a    = coe.get("a", R_EARTH+500)
    st.session_state.ch_e    = coe.get("e", 0.001)
    st.session_state.ch_inc  = coe.get("inc_deg", 28.5)
    st.session_state.ch_raan = coe.get("raan_deg", 45.0)
    st.session_state.ch_argp = coe.get("argp_deg", 0.0)
    st.session_state.ch_ta   = coe.get("ta_deg", 0.0)
    st.session_state.ch_mass = ch.get("mass0_kg", 600)
    st.session_state.ch_fuel = ch.get("fuel_mass_kg", 140)
    st.session_state.ch_isp  = ch.get("isp_s", 315)
    tg = cfg.get("target", {}); tcoe = tg.get("coe", {})
    st.session_state.tg_a    = tcoe.get("a", R_EARTH+520)
    st.session_state.tg_e    = tcoe.get("e", 0.003)
    st.session_state.tg_inc  = tcoe.get("inc_deg", 29.0)
    st.session_state.tg_raan = tcoe.get("raan_deg", 45.5)
    st.session_state.tg_argp = tcoe.get("argp_deg", 0.0)
    st.session_state.tg_ta   = tcoe.get("ta_deg", 35.0)
    st.session_state.tg_mass = tg.get("mass0_kg", 900)
    mc = cfg.get("mission", {})
    st.session_state.m_tlim  = mc.get("time_limit_s", 86400) / 3600
    st.session_state.m_fuel  = mc.get("fuel_cap_kg", 85.0)
    st.session_state.m_cap   = mc.get("capture_radius_km", 15.0)
    st.session_state.m_step  = mc.get("step_s", 30.0)
    st.session_state.m_pert  = mc.get("perturbed", False)
    sc = cfg.get("scoring", {})
    st.session_state.sc_base = sc.get("base_success", 1000.0)
    st.session_state.sc_dv   = sc.get("dv_penalty", 80.0)
    st.session_state.sc_fuel = sc.get("fuel_penalty", 2.0)
    st.session_state.sc_app  = sc.get("approach_penalty", 15.0)

# ─────────────────────────────────────────────────────────────────────────────
# Live orbital info
# ─────────────────────────────────────────────────────────────────────────────
def _live_info() -> str:
    try:
        ch = _build_chaser(); tg = _build_target()
    except Exception:
        return "(invalid parameters)"
    r_ch = _norm(ch.r); T_ch = 2*math.pi*math.sqrt(r_ch**3/MU_EARTH)
    r_tg = _norm(tg.r); T_tg = 2*math.pi*math.sqrt(r_tg**3/MU_EARTH)
    sep  = _norm(tg.r - ch.r); v_ch = _norm(ch.v)
    try:
        hc  = np.cross(ch.r, ch.v); hc = hc / _norm(hc)
        dot = float(np.dot(ch.r, tg.r)/(_norm(ch.r)*_norm(tg.r)))
        gap = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
        cr  = float(np.dot(np.cross(ch.r/_norm(ch.r), tg.r/_norm(tg.r)), hc))
        if cr < 0: gap = -gap
        gap_str = f"{gap:+.2f}°"
    except Exception:
        gap_str = "N/A"; gap = 0.0
    drift = math.degrees(2*math.pi/T_ch - 2*math.pi/T_tg) * 3600
    L = st.session_state.lang
    if L == "ZH":
        return (f"追蹤器: 高度={r_ch-R_EARTH:.0f} km  週期={T_ch/60:.1f} min  速度={v_ch:.3f} km/s\n"
                f"目  標: 高度={r_tg-R_EARTH:.0f} km  週期={T_tg/60:.1f} min\n"
                f"間  距: {sep:.1f} km    相位差: {gap_str}\n"
                f"飄  移: {drift:+.3f} °/h  ({'追近' if drift > 0 else '遠離'})")
    return (f"Chaser: alt={r_ch-R_EARTH:.0f} km  T={T_ch/60:.1f} min  v={v_ch:.3f} km/s\n"
            f"Target: alt={r_tg-R_EARTH:.0f} km  T={T_tg/60:.1f} min\n"
            f"Sep:    {sep:.1f} km    Phase gap: {gap_str}\n"
            f"Drift:  {drift:+.3f} °/h  ({'closing' if drift > 0 else 'opening'})")

# ─────────────────────────────────────────────────────────────────────────────
# Plot helpers
# ─────────────────────────────────────────────────────────────────────────────
def _style_ax(ax) -> None:
    ax.set_facecolor(BG)
    ax.tick_params(colors=FG2, labelsize=8)
    for sp in ("bottom", "left"):  ax.spines[sp].set_color(BORD)
    for sp in ("top",    "right"): ax.spines[sp].set_visible(False)

def _draw_earth_surface(ax) -> None:
    u = np.linspace(0, 2*np.pi, 40)
    v = np.linspace(0, np.pi,   20)
    xs = R_EARTH * np.outer(np.cos(u), np.sin(v))
    ys = R_EARTH * np.outer(np.sin(u), np.sin(v))
    zs = R_EARTH * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, color="#1e3a5f", alpha=0.35,
                    linewidth=0, antialiased=True, zorder=1)

def _fig_orbits(r: MissionResult, burns: List[BurnEvent]) -> plt.Figure:
    fig = plt.figure(figsize=(8, 6), facecolor=BG)
    ax  = fig.add_subplot(111, projection="3d", facecolor=BG)
    states = [h for h in r.history if h["event"] == "state"]
    ch_pos = np.array([s["ch_r"] for s in states])
    tg_pos = np.array([s["tg_r"] for s in states])
    t_h    = np.array([s["t_s"]/3600 for s in states])
    ax.plot(*ch_pos.T, color=ACC,  lw=1.2, label=_t("plt_chaser"), zorder=3)
    ax.plot(*tg_pos.T, color=ACC3, lw=1.0, ls="--", label=_t("plt_target"), zorder=3)
    ax.scatter(*ch_pos[0], color=ACC,  marker="^", s=60, zorder=5)
    ax.scatter(*tg_pos[0], color=ACC3, marker="s", s=60, zorder=5)
    if r.success:
        idx = int(np.argmin([s["range_km"] for s in states]))
        ax.scatter(*ch_pos[idx], color=WARN, marker="*", s=200,
                   zorder=6, label=_t("plt_intercept"))
    burn_evts = [h for h in r.history if h["event"] == "burn"]
    for be in burn_evts:
        idx = int(np.argmin(np.abs(t_h - be["t_s"]/3600)))
        ax.scatter(*ch_pos[idx], color=ACC2, marker="D", s=50, zorder=5)
    _draw_earth_surface(ax)
    ax.set_facecolor(BG)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False; pane.set_edgecolor(BORD)
    ax.tick_params(colors=FG2, labelsize=7)
    ax.set_xlabel("X (km)", color=FG2, fontsize=8)
    ax.set_ylabel("Y (km)", color=FG2, fontsize=8)
    ax.set_zlabel("Z (km)", color=FG2, fontsize=8)
    ax.set_title("Orbital Trajectories", color=FG, fontsize=10, pad=10)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig

def _fig_time_history(r: MissionResult) -> plt.Figure:
    states  = [h for h in r.history if h["event"] == "state"]
    t_h     = np.array([s["t_s"]/3600 for s in states])
    rng_km  = np.array([s["range_km"] for s in states])
    rv_ms   = np.array([s["rel_speed_kms"]*1000 for s in states])
    fuel    = np.array([s["fuel_left_kg"] for s in states])
    bt_h    = [h["t_s"]/3600 for h in r.history if h["event"] == "burn"]
    bx_dvms = [h["dv_kms"]*1000 for h in r.history if h["event"] == "burn"]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 6), sharex=True,
                                         facecolor=BG)
    fig.subplots_adjust(hspace=0.08, left=0.13, right=0.97, top=0.93, bottom=0.1)

    ax1.plot(t_h, rng_km, color=ACC, lw=1.5)
    ax1.axhline(st.session_state.m_cap, color=ACC3, lw=1, ls=":",
                label=f"capture {st.session_state.m_cap:.0f} km")
    if r.success:
        idx = int(np.argmin(rng_km))
        ax1.scatter(t_h[idx], rng_km[idx], color=WARN, s=80, zorder=5)
        ax1.annotate(f"{rng_km[idx]:.1f} km", (t_h[idx], rng_km[idx]),
                     xytext=(8, 8), textcoords="offset points", color=WARN, fontsize=8)
    for bt in bt_h: ax1.axvline(bt, color=ACC2, lw=0.8, alpha=0.7)
    ax1.set_ylabel(_t("plt_range"), fontsize=9)
    ax1.legend(fontsize=8)
    _style_ax(ax1)

    ax2.plot(t_h, rv_ms, color=ACC3, lw=1.5)
    for bt in bt_h: ax2.axvline(bt, color=ACC2, lw=0.8, alpha=0.7)
    ax2.set_ylabel(_t("plt_rvel"), fontsize=9)
    _style_ax(ax2)

    ax3.plot(t_h, fuel, color=ACC2, lw=1.5)
    for bt, dv in zip(bt_h, bx_dvms):
        ax3.axvline(bt, color=ACC2, lw=0.8, alpha=0.7)
        idx = int(np.argmin(np.abs(t_h - bt)))
        ax3.annotate(f"{dv:.1f}", (bt, fuel[min(idx, len(fuel)-1)]),
                     xytext=(3, 4), textcoords="offset points",
                     color=WARN, fontsize=7, rotation=90)
    ax3.set_ylabel(_t("plt_fuelleft"), fontsize=9)
    ax3.set_xlabel(_t("plt_time_ax"),  fontsize=9)
    _style_ax(ax3)

    fig.suptitle(_t("plt_time_ax"), color=FG, fontsize=10)
    return fig

def _fig_strategy_bars(cands: List) -> plt.Figure:
    groups: Dict[str, List[float]] = {}
    for label, _, res in cands:
        groups.setdefault(label.split()[0][:14], []).append(res.score)
    best_pg = {k: max(v) for k, v in groups.items()}
    sk = sorted(best_pg, key=best_pg.get, reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 5), facecolor=BG)
    fig.subplots_adjust(wspace=0.38, left=0.06, right=0.97, top=0.90, bottom=0.15)

    scores  = [best_pg[k] for k in sk]
    colours = [ACC2 if s > 0 else ACC3 for s in scores]
    bars = ax1.barh(sk, scores, color=colours, height=0.6)
    ax1.bar_label(bars, fmt="%.0f", color=FG2, fontsize=8, padding=4)
    ax1.set_xlabel(_t("plt_score"), fontsize=9)
    ax1.set_title(_t("plt_cmp1"), fontsize=9)
    _style_ax(ax1)

    success = [(r.total_dv_kms*1000, r.score) for _, _, r in cands if r.success]
    fail    = [(r.total_dv_kms*1000, r.score) for _, _, r in cands if not r.success]
    if fail:
        fdv, fsc = zip(*fail)
        ax2.scatter(fdv, fsc, color=FG2, s=15, alpha=0.4, label=_t("plt_miss"))
    if success:
        sdv, ssc = zip(*success)
        sc2 = ax2.scatter(sdv, ssc, c=ssc, cmap="plasma", s=40,
                          vmin=min(ssc), vmax=max(ssc), zorder=3,
                          label=_t("plt_success"))
        cb = fig.colorbar(sc2, ax=ax2, label=_t("plt_score"), shrink=0.8)
        cb.ax.yaxis.label.set_color(FG2)
        cb.ax.tick_params(colors=FG2)
    ax2.set_xlabel(_t("plt_dv_ax"), fontsize=9)
    ax2.set_ylabel(_t("plt_score"), fontsize=9)
    ax2.set_title(_t("plt_cmp2"), fontsize=9)
    _h, _lb = ax2.get_legend_handles_labels()
    if _h:
        ax2.legend(_h, _lb, fontsize=8)
    _style_ax(ax2)
    return fig

def _fig_resonant() -> Optional[plt.Figure]:
    try:
        ch = _build_chaser(); tg = _build_target()
    except Exception:
        return None
    wh_list = [0.0, 0.5, 1.0, 2.0]
    clrs    = [ACC, ACC2, WARN, ACC3]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4), facecolor=BG)
    fig.subplots_adjust(wspace=0.38, left=0.10, right=0.97, top=0.88, bottom=0.12)
    for wh, col in zip(wh_list, clrs):
        sols   = find_resonant_phasing(ch, tg, wait_s=wh*3600)
        n_orbs = [s["n_orbits"] for s in sols]
        dv_ms  = [s["dv_kms"]*1000 for s in sols]
        dh_m   = [s["dh_km"]*1000 for s in sols]
        feas   = [s["feasible"] for s in sols]
        ax1.plot(n_orbs, dv_ms, color=col, lw=1.2, label=f"wt={wh:.1f}h", alpha=0.8)
        ax1.scatter([n for n, f in zip(n_orbs, feas) if f],
                    [d for d, f in zip(dv_ms, feas) if f],
                    color=col, s=18, zorder=4)
        ax2.plot(n_orbs, [abs(d) for d in dh_m], color=col, lw=1.2, alpha=0.8)
    ax1.set_xlabel("N orbits", fontsize=9)
    ax1.set_ylabel(_t("plt_dv_ax"), fontsize=9)
    ax1.set_title(_t("plt_dv_land"), fontsize=9)
    ax1.set_ylim(bottom=0)
    ax1.legend(fontsize=8)
    _style_ax(ax1)
    ax2.set_xlabel("N orbits", fontsize=9)
    ax2.set_ylabel("|Δh| (m)", fontsize=9)
    ax2.set_title(_t("plt_dh_land"), fontsize=9)
    ax2.set_ylim(bottom=0)
    _style_ax(ax2)
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# Best-result text
# ─────────────────────────────────────────────────────────────────────────────
def _result_text(r: MissionResult, burns: List[BurnEvent]) -> str:
    ti = r.intercept_time_s or 0.0
    h, m, s = int(ti//3600), int((ti%3600)//60), int(ti%60)
    L = st.session_state.lang
    ok = ("成功攔截" if L == "ZH" else "SUCCESS") if r.success else ("未命中" if L == "ZH" else "MISS")
    if L == "ZH":
        lines = [f"  {ok}", "─"*34,
                 f"{'得分':<12}: {r.score:>9.2f} 分",
                 f"{'攔截時間':<10}: {ti/3600:>8.3f} h  ({h:02d}:{m:02d}:{s:02d})",
                 f"{'最近距離':<10}: {r.min_range_km:>8.3f} km",
                 f"{'接近速度':<10}: {r.final_rel_speed*1000:>7.2f} m/s",
                 f"{'總 ΔV':<12}: {r.total_dv_kms*1000:>7.2f} m/s",
                 f"{'消耗燃料':<10}: {r.fuel_used_kg:>7.2f} kg",
                 "─"*34, f"點火次數: {len(burns)}"]
    else:
        lines = [f"  {ok}", "─"*34,
                 f"{'Score':<16}: {r.score:>9.2f} pts",
                 f"{'Intercept':<16}: {ti/3600:>8.3f} h  ({h:02d}:{m:02d}:{s:02d})",
                 f"{'Min range':<16}: {r.min_range_km:>8.3f} km",
                 f"{'Closing speed':<16}: {r.final_rel_speed*1000:>7.2f} m/s",
                 f"{'Total ΔV':<16}: {r.total_dv_kms*1000:>7.2f} m/s",
                 f"{'Fuel used':<16}: {r.fuel_used_kg:>7.2f} kg",
                 "─"*34, f"Burns ({len(burns)}):"]
    for i, b in enumerate(burns, 1):
        lines.append(f"  #{i} t={b.time_s/3600:6.3f}h  "
                     f"|ΔV|={_norm(b.dv)*1000:6.2f} m/s\n     [{b.frame}] {b.note}")
    return "\n".join(lines)

# ─────────────────────────────────────────────────────────────────────────────
# Summary markdown builder
# ─────────────────────────────────────────────────────────────────────────────
def _strat_family(key: str) -> str:
    if key in ("Phasing", "PhasingDh"):          return "D-pure"
    if key in ("Phase+CW", "PhasDhCW"):          return "D-cw"
    if key in ("Lambert-pro", "Lambert-retro"):  return "B"
    if key in ("Lam+CW",):                       return "C"
    return "A"

_FAM_LABELS = {
    "A":      {"EN": "A  CW direct",         "ZH": "A  CW 直接攔截"},
    "B":      {"EN": "B  Lambert 2-impulse",  "ZH": "B  蘭伯特雙脈衝"},
    "C":      {"EN": "C  Lambert + CW term.", "ZH": "C  蘭伯特 + CW"},
    "D-pure": {"EN": "D  Phasing (pure)",     "ZH": "D  純相位調整"},
    "D-cw":   {"EN": "D  Phase + CW term.",   "ZH": "D  相位調整 + CW"},
}

def _build_summary_md(result: MissionResult, burns: List[BurnEvent], cands: List) -> str:
    L = st.session_state.lang
    lines: List[str] = []
    def h2(text): lines.append(f"## {text}")
    def h3(text): lines.append(f"### {text}")
    def p(text=""):  lines.append(text)
    def sep(): lines.append("---")

    # ── Title ─────────────────────────────────────────────────────────────────
    p(f"# {'任務摘要' if L=='ZH' else 'MISSION SUMMARY'}")
    sep()

    # ── Strategy Overview ─────────────────────────────────────────────────────
    h2(_t("sum_sec_ov"))
    p(_STRAT_OVERVIEW[L])
    sep()

    # ── Search Results Analysis ───────────────────────────────────────────────
    h2(_t("sum_sec_res"))

    family_cands: Dict[str, List] = {}
    for label, bl, res in cands:
        fam = _strat_family(label.split()[0])
        family_cands.setdefault(fam, []).append((label, bl, res))

    total = len(cands)
    n_ok  = sum(1 for _, _, r in cands if r.success)

    if L == "ZH":
        p(f"已評估方案總數: **{total}**  |  成功攔截: **{n_ok}**  |  未命中: **{total-n_ok}**")
    else:
        p(f"Candidates evaluated: **{total}**  |  Successful: **{n_ok}**  |  Miss: **{total-n_ok}**")

    try:
        ch = _build_chaser(); tg = _build_target()
        sep0 = _norm(tg.r - ch.r)
        hc   = np.cross(ch.r, ch.v); hc = hc / _norm(hc)
        dot_ = float(np.dot(ch.r, tg.r)/(_norm(ch.r)*_norm(tg.r)))
        gap_deg = math.degrees(math.acos(max(-1.0, min(1.0, dot_))))
        cr  = float(np.dot(np.cross(ch.r/_norm(ch.r), tg.r/_norm(tg.r)), hc))
        if cr < 0: gap_deg = -gap_deg
    except Exception:
        sep0 = None; gap_deg = None

    if sep0 is not None:
        if L == "ZH":
            p(f"> 初始相位差: **{gap_deg:+.1f}°**    初始間距: **{sep0:.0f} km**")
        else:
            p(f"> Initial phase gap: **{gap_deg:+.1f}°**    Initial separation: **{sep0:.0f} km**")
    p()

    h3("Per-family best" if L == "EN" else "各策略最優結果")
    rows = []
    for fam in ("A", "B", "C", "D-pure", "D-cw"):
        items = family_cands.get(fam, [])
        flbl  = _FAM_LABELS[fam][L]
        if not items:
            reason = "no candidates"
            if fam == "A" and sep0 and sep0 > 500:
                reason = f"sep {sep0:.0f} km > 500 km CW limit" if L=="EN" else f"間距 {sep0:.0f} km > CW 有效範圍 500 km"
            if fam in ("B","C") and gap_deg and abs(gap_deg) > 30:
                reason = "gap too large for single-rev Lambert" if L=="EN" else "相位差過大，單圈蘭伯特不適用"
            rows.append(f"| {flbl} | — | — | — | {reason} |")
        else:
            best_item = max(items, key=lambda x: x[2].score)
            res2 = best_item[2]
            ok_s = ("✓" if res2.success else "✗")
            rows.append(f"| {flbl} | {ok_s} | {res2.score:.1f} | "
                        f"{res2.total_dv_kms*1000:.1f} m/s | {res2.min_range_km:.1f} km |")

    hdr = ("| Strategy | Result | Score | ΔV | Min Range |\n"
           "|----------|--------|-------|-----|-----------|")
    p(hdr)
    for row in rows: p(row)
    sep()

    # ── Why Winner Won ────────────────────────────────────────────────────────
    h2(_t("sum_sec_win"))
    win_label = ""
    for lbl, bl, res in cands:
        if abs(res.score - result.score) < 0.1:
            win_label = lbl; break
    wfam = _strat_family(win_label.split()[0]) if win_label else "?"

    if L == "ZH":
        p(f"**最優方案：** {win_label}")
        p(f"**策略分類：** {_FAM_LABELS.get(wfam, {}).get('ZH', wfam)}")
    else:
        p(f"**Winning plan:** {win_label}")
        p(f"**Strategy type:** {_FAM_LABELS.get(wfam, {}).get('EN', wfam)}")
    p()

    if wfam in ("D-pure", "D-cw"):
        try:
            ch = _build_chaser()
            r0  = _norm(ch.r)
            n_c = math.sqrt(MU_EARTH / r0**3)
            T_c = 2*math.pi / n_c
            m_  = re.search(r"n=([0-9.]+)orb", win_label)
            n_orbs = float(m_.group(1)) if m_ else 7.0
            delta_n_needed = abs(math.radians(gap_deg or 35)) / (n_orbs * T_c)
            n_ph  = n_c + delta_n_needed
            a_ph  = (MU_EARTH / n_ph**2)**(1/3)
            T_ph  = 2*math.pi / n_ph
            dh_km = r0 - a_ph
            v_ph  = math.sqrt(max(0.0, MU_EARTH*(2/r0 - 1/a_ph)))
            dv_1  = abs(v_ph - _norm(ch.v))
            if L == "ZH":
                h3("軌道物理原理")
                p(f"- 追蹤器圓軌道: T_c = {T_c/60:.2f} min,  n_c = {n_c*1000:.4f}×10⁻³ rad/s")
                p(f"- 相位軌道: T_ph = {T_ph/60:.2f} min,  a_ph = {a_ph:.1f} km")
                p(f"- 軌道降低量: Δh = {dh_km:.2f} km  ({dh_km*1000:.0f} m)")
                p(f"- 角速度增益: Δn = {delta_n_needed*1e6:.3f}×10⁻⁶ rad/s")
                p(f"- 單次點火 ΔV: **{dv_1*1000:.2f} m/s × 2 = {dv_1*2000:.2f} m/s 總計**")
                p()
                h3("為何優於其他策略？")
                p(f"1. 間距 {sep0 or 0:.0f} km 超出 CW 有效範圍 → 策略 A 失敗")
                p(f"2. 相位差 {gap_deg or 0:.1f}° 需要多圈轉移 → 策略 B 蘭伯特不適用")
                p(f"3. 相位調整僅需 **{dv_1*2000:.1f} m/s**，遠低於蘭伯特直接轉移所需的數百至數千 m/s ΔV")
                p(f"4. 較低軌道角速度更快 → 相位差自然縮小 → 精確升回")
            else:
                h3("Orbital physics")
                p(f"- Chaser circular: T_c = {T_c/60:.2f} min,  n_c = {n_c*1000:.4f}×10⁻³ rad/s")
                p(f"- Phasing orbit:   T_ph = {T_ph/60:.2f} min,  a_ph = {a_ph:.1f} km")
                p(f"- Altitude drop:   Δh = {dh_km:.2f} km  ({dh_km*1000:.0f} m)")
                p(f"- Angular rate gain: Δn = {delta_n_needed*1e6:.3f}×10⁻⁶ rad/s")
                p(f"- Per-impulse ΔV: **{dv_1*1000:.2f} m/s × 2 = {dv_1*2000:.2f} m/s total**")
                p()
                h3("Why phasing outperforms all alternatives")
                p(f"1. Separation {sep0 or 0:.0f} km exceeds CW range → Strategy A invalid")
                p(f"2. Gap {gap_deg or 0:.1f}° requires multi-revolution transfer → Lambert fails")
                p(f"3. Two Hohmann burns cost only **{dv_1*2000:.1f} m/s** — orders of magnitude less than a direct Lambert")
                p(f"4. Lower orbit is faster → gap naturally closes → raise back exactly")
        except Exception as exc:
            p(f"*(physics detail unavailable: {exc})*")
    else:
        if L == "ZH":
            p("最優策略不屬於相位調整類型——當前軌道間距較小，CW 或蘭伯特方法可以直接實現交會。")
        else:
            p("Winner is not a phasing strategy — separation is small enough for CW or Lambert direct transfer.")
    sep()

    # ── Score Breakdown ───────────────────────────────────────────────────────
    h2(_t("sum_sec_score"))
    ti  = result.intercept_time_s or 0.0
    sc  = _build_scoring()
    base     = sc.base_success if result.success else max(0.0, 300.0 - result.min_range_km)
    tb       = max(0.0, 200.0 - ti/600.0)
    pen_dv   = sc.dv_penalty   * result.total_dv_kms
    pen_fuel = sc.fuel_penalty * result.fuel_used_kg
    pen_app  = sc.approach_penalty * result.final_rel_speed

    if L == "ZH":
        p(f"| 項目 | 數值 |")
        p(f"|------|------|")
        p(f"| 成功基礎分 | +{base:.1f} |")
        p(f"| 時間獎勵 | +{tb:.1f} (200 − {ti/3600:.2f}h × 8.33) |")
        p(f"| ΔV 懲罰 | −{pen_dv:.1f} ({result.total_dv_kms*1000:.1f} m/s × {sc.dv_penalty}) |")
        p(f"| 燃料懲罰 | −{pen_fuel:.1f} ({result.fuel_used_kg:.1f} kg × {sc.fuel_penalty}) |")
        p(f"| 接近速度懲罰 | −{pen_app:.1f} ({result.final_rel_speed*1000:.1f} m/s × {sc.approach_penalty}) |")
        p(f"| **總得分** | **{result.score:+.1f} 分** |")
    else:
        p(f"| Item | Value |")
        p(f"|------|-------|")
        p(f"| Base success | +{base:.1f} |")
        p(f"| Time bonus | +{tb:.1f} (200 − {ti/3600:.2f}h × 8.33) |")
        p(f"| ΔV penalty | −{pen_dv:.1f} ({result.total_dv_kms*1000:.1f} m/s × {sc.dv_penalty}) |")
        p(f"| Fuel penalty | −{pen_fuel:.1f} ({result.fuel_used_kg:.1f} kg × {sc.fuel_penalty}) |")
        p(f"| Approach penalty | −{pen_app:.1f} ({result.final_rel_speed*1000:.1f} m/s × {sc.approach_penalty}) |")
        p(f"| **TOTAL SCORE** | **{result.score:+.1f} pts** |")

    return "\n".join(lines)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def _sidebar() -> None:
    L = st.session_state.lang
    with st.sidebar:
        # Language toggle
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"### {'軌道攔截工具包' if L=='ZH' else 'Interception Toolkit'}")
        with col2:
            if st.button(_t("lang_btn"), key="lang_toggle"):
                st.session_state.lang = "ZH" if L == "EN" else "EN"
                st.rerun()

        # Preset selector
        opts = _preset_options(st.session_state.lang)
        names = list(opts.keys())
        chosen = st.selectbox(_t("preset_lbl"), names, key="preset_sel")
        if st.button("Load preset" if L=="EN" else "載入預設", key="load_preset"):
            _apply_scenario(opts[chosen])
            st.rerun()

        st.divider()

        # Chaser
        with st.expander(_t("sec_orbital") + " — " + ("Chaser" if L=="EN" else "追蹤器"),
                         expanded=True):
            st.session_state.ch_a    = st.number_input(_t("lbl_a"),    value=float(st.session_state.ch_a),    step=10.0,  format="%.3f", key="ch_a_ni")
            st.session_state.ch_e    = st.number_input(_t("lbl_e"),    value=float(st.session_state.ch_e),    step=0.001, format="%.4f", key="ch_e_ni")
            st.session_state.ch_inc  = st.number_input(_t("lbl_i"),    value=float(st.session_state.ch_inc),  step=0.1,   format="%.3f", key="ch_i_ni")
            st.session_state.ch_raan = st.number_input(_t("lbl_raan"), value=float(st.session_state.ch_raan), step=0.1,   format="%.3f", key="ch_r_ni")
            st.session_state.ch_argp = st.number_input(_t("lbl_argp"), value=float(st.session_state.ch_argp), step=0.1,   format="%.3f", key="ch_w_ni")
            st.session_state.ch_ta   = st.number_input(_t("lbl_ta"),   value=float(st.session_state.ch_ta),   step=1.0,   format="%.3f", key="ch_ta_ni")

        with st.expander(_t("sec_sc") + " — " + ("Chaser" if L=="EN" else "追蹤器")):
            st.session_state.ch_mass = st.number_input(_t("lbl_mass"), value=float(st.session_state.ch_mass), step=10.0,  key="ch_m_ni")
            st.session_state.ch_fuel = st.number_input(_t("lbl_fuel"), value=float(st.session_state.ch_fuel), step=5.0,   key="ch_f_ni")
            st.session_state.ch_isp  = st.number_input(_t("lbl_isp"),  value=float(st.session_state.ch_isp),  step=10.0,  key="ch_isp_ni")

        # Target
        with st.expander(_t("sec_orbital") + " — " + ("Target" if L=="EN" else "目標")):
            st.session_state.tg_a    = st.number_input(_t("lbl_a"),      value=float(st.session_state.tg_a),    step=10.0,  format="%.3f", key="tg_a_ni")
            st.session_state.tg_e    = st.number_input(_t("lbl_e"),      value=float(st.session_state.tg_e),    step=0.001, format="%.4f", key="tg_e_ni")
            st.session_state.tg_inc  = st.number_input(_t("lbl_i"),      value=float(st.session_state.tg_inc),  step=0.1,   format="%.3f", key="tg_i_ni")
            st.session_state.tg_raan = st.number_input(_t("lbl_raan"),   value=float(st.session_state.tg_raan), step=0.1,   format="%.3f", key="tg_r_ni")
            st.session_state.tg_argp = st.number_input(_t("lbl_argp"),   value=float(st.session_state.tg_argp), step=0.1,   format="%.3f", key="tg_w_ni")
            st.session_state.tg_ta   = st.number_input(_t("lbl_ta"),     value=float(st.session_state.tg_ta),   step=1.0,   format="%.3f", key="tg_ta_ni")
            st.session_state.tg_mass = st.number_input(_t("lbl_tgmass"), value=float(st.session_state.tg_mass), step=50.0,  key="tg_m_ni")

        # Mission
        with st.expander(_t("sec_mission")):
            st.session_state.m_tlim = st.number_input(_t("lbl_tlim"),    value=float(st.session_state.m_tlim),  step=1.0,   key="m_t_ni")
            st.session_state.m_fuel = st.number_input(_t("lbl_fuelcap"), value=float(st.session_state.m_fuel),  step=5.0,   key="m_f_ni")
            st.session_state.m_cap  = st.number_input(_t("lbl_cap"),     value=float(st.session_state.m_cap),   step=1.0,   key="m_c_ni")
            st.session_state.m_step = st.number_input(_t("lbl_step"),    value=float(st.session_state.m_step),  step=10.0,  key="m_s_ni")
            st.session_state.m_pert = st.checkbox(_t("lbl_pert"), value=bool(st.session_state.m_pert), key="m_p_cb")

        # Scoring
        with st.expander(_t("sec_scoring")):
            st.session_state.sc_base = st.number_input(_t("lbl_base"),    value=float(st.session_state.sc_base), step=50.0,  key="sc_b_ni")
            st.session_state.sc_dv   = st.number_input(_t("lbl_dvpen"),   value=float(st.session_state.sc_dv),   step=5.0,   key="sc_d_ni")
            st.session_state.sc_fuel = st.number_input(_t("lbl_fuelpen"), value=float(st.session_state.sc_fuel), step=0.5,   key="sc_f_ni")
            st.session_state.sc_app  = st.number_input(_t("lbl_appen"),   value=float(st.session_state.sc_app),  step=1.0,   key="sc_a_ni")
            st.caption("score = base + time_bonus − ΔV_pen − fuel_pen − app_pen")

        st.divider()

        # Run button
        run_clicked = st.button(
            f"🚀  {_t('btn_run')}",
            type="primary", use_container_width=True, key="run_btn",
        )

        # JSON I/O
        with st.expander("JSON I/O"):
            up = st.file_uploader("Load scenario JSON", type=["json"], key="json_up")
            if up is not None:
                try:
                    cfg = json.load(up)
                    _apply_scenario(cfg)
                    st.success("Loaded" if L=="EN" else "已載入")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

            if st.session_state.last_result is not None:
                r = st.session_state.last_result
                out = {
                    "success": r.success, "score": r.score,
                    "intercept_time_s": r.intercept_time_s,
                    "min_range_km": r.min_range_km,
                    "closing_speed_ms": r.final_rel_speed*1000,
                    "total_dv_ms": r.total_dv_kms*1000,
                    "fuel_used_kg": r.fuel_used_kg,
                    "burns": [{"time_s": b.time_s, "dv_kms": list(b.dv),
                               "frame": b.frame, "note": b.note}
                              for b in st.session_state.last_burns],
                    "all_candidates": [{"label": lbl, "score": res.score,
                                        "dv_ms": res.total_dv_kms*1000,
                                        "success": res.success}
                                       for lbl, _, res in st.session_state.all_cands],
                }
                st.download_button("Export results JSON" if L=="EN" else "匯出結果 JSON",
                                   data=json.dumps(out, indent=2).encode(),
                                   file_name="intercept_results.json",
                                   mime="application/json")
    return run_clicked

# ─────────────────────────────────────────────────────────────────────────────
# Main layout
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    L = st.session_state.lang

    # Header
    st.title(_t("app_title"))
    st.caption(_t("app_sub"))

    # Sidebar (returns True if Run button clicked)
    run_clicked = _sidebar()

    # Live info card
    info = _live_info()
    st.code(info, language=None)

    # ── Run search ────────────────────────────────────────────────────────────
    if run_clicked:
        try:
            chaser  = _build_chaser()
            target  = _build_target()
            scoring = _build_scoring()
        except Exception as exc:
            st.error(f"Parameter error: {exc}")
            return

        buf = io.StringIO()
        with st.spinner("Searching intercept plans…" if L=="EN" else "搜尋攔截方案中…"):
            try:
                with redirect_stdout(buf):
                    br, bb, cands = search_plans(
                        chaser, target,
                        time_limit_s=st.session_state.m_tlim * 3600,
                        fuel_cap_kg=st.session_state.m_fuel,
                        capture_radius_km=st.session_state.m_cap,
                        scoring=scoring,
                        perturbed=st.session_state.m_pert,
                        step_s=st.session_state.m_step,
                        verbose=True,
                    )
                st.session_state.last_result = br
                st.session_state.last_burns  = bb
                st.session_state.all_cands   = cands
                st.session_state.search_log  = buf.getvalue()
            except Exception as exc:
                st.error(f"Search error: {exc}")
                return

    # ── Results ───────────────────────────────────────────────────────────────
    result = st.session_state.last_result
    burns  = st.session_state.last_burns
    cands  = st.session_state.all_cands

    if result is not None:
        # Metrics row
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Score" if L=="EN" else "得分",         f"{result.score:.1f}")
        col2.metric("ΔV" if L=="EN" else "總ΔV",           f"{result.total_dv_kms*1000:.1f} m/s")
        col3.metric("Fuel" if L=="EN" else "燃料",          f"{result.fuel_used_kg:.1f} kg")
        col4.metric("Min range" if L=="EN" else "最近距離", f"{result.min_range_km:.2f} km")
        col5.metric("Status" if L=="EN" else "狀態",
                    ("SUCCESS ✓" if L=="EN" else "成功 ✓") if result.success
                    else ("MISS ✗" if L=="EN" else "未命中 ✗"))

        # Best result text
        with st.expander("Best plan detail" if L=="EN" else "最優方案詳情", expanded=True):
            st.code(_result_text(result, burns), language=None)

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab_names = [_t(k) for k in ("tab_orbits","tab_time","tab_compare",
                                  "tab_resonant","tab_leader","tab_summary")]
    tabs = st.tabs(tab_names)

    # Tab 0: Orbits 3-D
    with tabs[0]:
        if result is not None:
            with st.spinner("Rendering…"):
                st.pyplot(_fig_orbits(result, burns), use_container_width=True)
        else:
            st.info("Run a search to see orbital trajectories." if L=="EN"
                    else "執行搜尋後顯示三維軌道。")

    # Tab 1: Time History
    with tabs[1]:
        if result is not None:
            st.pyplot(_fig_time_history(result), use_container_width=True)
        else:
            st.info("Run a search to see time history." if L=="EN"
                    else "執行搜尋後顯示時間歷程圖。")

    # Tab 2: Strategy Comparison
    with tabs[2]:
        if cands:
            st.pyplot(_fig_strategy_bars(cands), use_container_width=True)
        else:
            st.info("Run a search to compare strategies." if L=="EN"
                    else "執行搜尋後顯示策略比較圖。")

    # Tab 3: Resonant Analysis
    with tabs[3]:
        fig_res = _fig_resonant()
        if fig_res:
            st.pyplot(fig_res, use_container_width=True)
        else:
            st.warning("Could not build resonant preview.")

    # Tab 4: Leaderboard
    with tabs[4]:
        if cands:
            ranked = sorted(cands, key=lambda c: c[2].score, reverse=True)
            rows_lb = []
            for rank, (label, _, res2) in enumerate(ranked, 1):
                rows_lb.append({
                    "#" if L=="EN" else "排名": rank,
                    "Strategy" if L=="EN" else "策略": label,
                    "Score" if L=="EN" else "得分": round(res2.score, 1),
                    "ΔV (m/s)": round(res2.total_dv_kms*1000, 1),
                    "Fuel (kg)" if L=="EN" else "燃料 (kg)": round(res2.fuel_used_kg, 1),
                    "Min rng (km)" if L=="EN" else "最近距離 (km)": round(res2.min_range_km, 1),
                    "Result" if L=="EN" else "結果": ("OK" if res2.success else "──"),
                })
            import pandas as pd
            df = pd.DataFrame(rows_lb)
            st.dataframe(df, use_container_width=True, height=600,
                         column_config={
                             "Score" if L=="EN" else "得分":
                                 st.column_config.NumberColumn(format="%.1f"),
                         })
        else:
            st.info("Run a search to populate the leaderboard." if L=="EN"
                    else "執行搜尋後顯示排行榜。")

    # Tab 5: Summary
    with tabs[5]:
        if result is not None:
            st.markdown(_build_summary_md(result, burns, cands))
        else:
            st.markdown(_STRAT_OVERVIEW[L])
            st.info("Run a search to generate the full analysis." if L=="EN"
                    else "請先執行搜尋，以生成完整分析報告。")

    # Search log expander
    if st.session_state.search_log:
        with st.expander("Search log" if L=="EN" else "搜尋日誌"):
            st.code(st.session_state.search_log, language=None)


if __name__ == "__main__":
    main()
