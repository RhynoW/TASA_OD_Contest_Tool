"""
Orbital Intercept STEM Education App — Streamlit GUI
=====================================================
All physics imported from gmat_style_intercept_sim_v3.
This file contains only UI logic, preset definitions, and Plotly charts.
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

from gmat_style_intercept_sim_v3 import (
    MU_EARTH, G0, R_EARTH, J2,
    norm,
    coe_to_rv,
    propagate_universal,
    Spacecraft, BurnEvent, MissionResult,
    InterceptMission,
    search_best_plan_optimized,
    pretty_seconds,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="軌道攔截模擬器",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://api.fontshare.com/v2/css?f[]=satoshi@400,500,700&f[]=cabinet-grotesk@700,800&display=swap');

:root {
  --bg:#0d1117; --surface:#161b22; --surface2:#21262d;
  --border:#30363d; --text:#e6edf3; --muted:#8b949e;
  --faint:#484f58; --primary:#3fb950; --primary-dim:#1f6f2a;
  --accent:#58a6ff; --warn:#d29922; --error:#f85149; --radius:8px;
}
html,body,[class*="css"]{font-family:'Satoshi','Inter',sans-serif!important;
  background-color:var(--bg)!important;color:var(--text)!important;}
.stApp{background-color:var(--bg)!important;}
[data-testid="stSidebar"]{background-color:var(--surface)!important;
  border-right:1px solid var(--border);}
[data-testid="stSidebar"] label,[data-testid="stSidebar"] .stMarkdown p{
  color:var(--muted)!important;font-size:13px!important;font-weight:500!important;
  text-transform:uppercase;letter-spacing:.06em;}
[data-testid="stSidebar"] .stMarkdown h3{color:var(--accent)!important;
  font-family:'Cabinet Grotesk',sans-serif!important;font-size:13px!important;
  font-weight:700;text-transform:uppercase;letter-spacing:.1em;
  border-bottom:1px solid var(--border);padding-bottom:6px;
  margin-top:20px!important;margin-bottom:8px!important;}
[data-testid="stMetric"]{background:var(--surface2)!important;
  border:1px solid var(--border)!important;border-radius:var(--radius)!important;
  padding:16px 20px!important;}
[data-testid="stMetricLabel"]{color:var(--muted)!important;font-size:12px!important;
  text-transform:uppercase;letter-spacing:.05em;}
[data-testid="stMetricValue"]{color:var(--text)!important;font-size:24px!important;
  font-weight:700!important;}
[data-testid="stMetricDelta"]{font-size:12px!important;}
.stButton>button{background:var(--primary-dim)!important;color:var(--primary)!important;
  border:1px solid var(--primary-dim)!important;border-radius:var(--radius)!important;
  font-weight:700!important;font-size:14px!important;padding:10px 20px!important;
  transition:all .2s;}
.stButton>button:hover{background:var(--primary)!important;color:#0d1117!important;
  border-color:var(--primary)!important;}
.stTabs [data-baseweb="tab-list"]{background:var(--surface)!important;
  border-bottom:1px solid var(--border)!important;gap:4px;}
.stTabs [data-baseweb="tab"]{background:transparent!important;
  color:var(--muted)!important;font-weight:600!important;font-size:13px!important;
  border-radius:6px 6px 0 0!important;padding:8px 16px!important;border:none!important;}
.stTabs [aria-selected="true"]{background:var(--surface2)!important;
  color:var(--text)!important;border-bottom:2px solid var(--accent)!important;}
h1{font-family:'Cabinet Grotesk',sans-serif!important;font-size:28px!important;
  font-weight:800!important;color:var(--text)!important;letter-spacing:-.02em;}
h2{font-family:'Cabinet Grotesk',sans-serif!important;font-size:18px!important;
  font-weight:700!important;color:var(--text)!important;}
.info-box{background:#132032;border:1px solid #1f4068;border-radius:var(--radius);
  padding:14px 18px;margin:10px 0;font-size:13px;color:#8ab4f8;line-height:1.6;}
.warn-box{background:#2d1f00;border:1px solid #7a5400;border-radius:var(--radius);
  padding:14px 18px;margin:10px 0;font-size:13px;color:var(--warn);line-height:1.6;}
.success-box{background:#0d2016;border:1px solid #1a5928;border-radius:var(--radius);
  padding:14px 18px;margin:10px 0;font-size:13px;color:var(--primary);line-height:1.6;}
.error-box{background:#2d0f0f;border:1px solid #7a1f1f;border-radius:var(--radius);
  padding:14px 18px;margin:10px 0;font-size:13px;color:var(--error);line-height:1.6;}
.preset-card{background:var(--surface2);border:1px solid var(--border);
  border-radius:var(--radius);padding:12px 16px;margin:4px 0;}
.preset-card h4{font-size:12px;font-weight:700;color:var(--accent);margin-bottom:4px;}
.preset-card p{font-size:11px;color:var(--muted);line-height:1.5;margin:0;}
.concept-card{background:var(--surface2);border:1px solid var(--border);
  border-radius:var(--radius);padding:16px 20px;margin:8px 0;}
.concept-card h4{font-size:13px;font-weight:700;color:var(--accent);margin-bottom:6px;}
.concept-card p{font-size:12px;color:var(--muted);line-height:1.65;margin:0;}
hr{border-color:var(--border)!important;margin:16px 0!important;}
[data-testid="stSelectbox"]>div>div{background:var(--surface2)!important;
  border:1px solid var(--border)!important;color:var(--text)!important;
  border-radius:var(--radius)!important;}
[data-testid="stNumberInput"] input{background:var(--surface2)!important;
  border:1px solid var(--border)!important;color:var(--text)!important;
  border-radius:var(--radius)!important;}
</style>
""", unsafe_allow_html=True)

# ── Preset scenarios ───────────────────────────────────────────────────────────
PRESETS: dict[str, dict] = {
    "ISS 近距相位追尾": {
        # Chaser slightly behind target in an ISS-like orbit; tests phasing manoeuvre
        "ch_alt": 410, "ch_inc": 51.6, "ch_ecc": 0.001,
        "ch_raan": 0.0, "ch_argp": 0.0, "ch_ta": 0.0,
        "ch_mass": 500, "ch_fuel": 120, "ch_isp": 315,
        "tg_alt": 412, "tg_inc": 51.6, "tg_ecc": 0.001,
        "tg_raan": 0.0, "tg_argp": 0.0, "tg_ta": 18.0,
        "time_limit_h": 24, "fuel_cap": 80, "cap_radius": 15,
        "strategy": "lambert", "use_j2": True,
        "description": "ISS 高度（410–412 km, i=51.6°）同平面追尾交會。\n"
                        "目標超前 18° 真近點角（約 2100 km），測試相位調整效率。",
    },
    "高低軌道 Hohmann 型攔截": {
        # 200 km altitude gap + 90° phase offset — Hohmann-like transfer education
        "ch_alt": 450, "ch_inc": 28.5, "ch_ecc": 0.001,
        "ch_raan": 15.0, "ch_argp": 0.0, "ch_ta": 0.0,
        "ch_mass": 600, "ch_fuel": 140, "ch_isp": 315,
        "tg_alt": 650, "tg_inc": 28.5, "tg_ecc": 0.001,
        "tg_raan": 15.0, "tg_argp": 0.0, "tg_ta": 90.0,
        "time_limit_h": 48, "fuel_cap": 80, "cap_radius": 15,
        "strategy": "lambert", "use_j2": True,
        "description": "高低軌道共面場景：高度差 200 km + 相位差 90°。\n"
                        "模擬 Hohmann 轉移型攔截，展示遠距精確 Lambert 求解能力。",
    },
    "CW 近距終端交會": {
        # Close-range terminal rendezvous — CW equations valid only for sep < ~50 km.
        # 0.3° phase gap → initial separation ≈ 35.5 km (well inside CW linear range).
        # CW two-impulse finds the minimum-ΔV rendezvous; ΔV ≈ 140 m/s within budget.
        "ch_alt": 400, "ch_inc": 51.6, "ch_ecc": 0.001,
        "ch_raan": 0.0, "ch_argp": 0.0, "ch_ta": 0.0,
        "ch_mass": 500, "ch_fuel": 120, "ch_isp": 315,
        "tg_alt": 402, "tg_inc": 51.6, "tg_ecc": 0.001,
        "tg_raan": 0.0, "tg_argp": 0.0, "tg_ta": 0.3,
        "time_limit_h": 12, "fuel_cap": 60, "cap_radius": 15,
        "strategy": "cw_two_impulse", "use_j2": False,
        "description": "CW 近距終端交會：高度差 2 km，相位差 0.3°（初始距離 ≈ 35 km）。\n"
                        "驗證 Clohessy-Wiltshire 線性化方程在近距條件下的精度。",
    },
}

DEFAULT_PARAMS = {
    # Mirrors v2 _EXAMPLE_SCENARIO: nearby orbits, small plane diff, 35° phase gap.
    # Small altitude gap (20 km) → Hohmann ΔV ≈ 11 m/s; small plane diff → ≈ 66 m/s.
    # Both well within the 140 kg / 315 s fuel budget.
    "ch_alt": 500, "ch_inc": 28.5, "ch_ecc": 0.001,
    "ch_raan": 45.0, "ch_argp": 0.0, "ch_ta": 0.0,
    "ch_mass": 600, "ch_fuel": 140, "ch_isp": 315,
    "tg_alt": 520, "tg_inc": 29.0, "tg_ecc": 0.003,
    "tg_raan": 45.5, "tg_argp": 0.0, "tg_ta": 35.0,
    "time_limit_h": 24, "fuel_cap": 85, "cap_radius": 15,
    "strategy": "lambert", "use_j2": True,
}

# Initialise session state once
for k, v in DEFAULT_PARAMS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Header ─────────────────────────────────────────────────────────────────────
col_logo, col_title = st.columns([1, 9])
with col_logo:
    st.markdown("""
<svg width="52" height="52" viewBox="0 0 52 52" fill="none"
     xmlns="http://www.w3.org/2000/svg" style="margin-top:8px">
  <circle cx="26" cy="26" r="24" stroke="#3fb950" stroke-width="1.5" opacity="0.3"/>
  <circle cx="26" cy="26" r="14" stroke="#58a6ff" stroke-width="1.5" opacity="0.5"/>
  <ellipse cx="26" cy="26" rx="20" ry="8" stroke="#3fb950" stroke-width="1.5"
           transform="rotate(-25 26 26)" fill="none"/>
  <circle cx="26" cy="26" r="5" fill="#1f6f2a"/>
  <circle cx="40" cy="18" r="3" fill="#58a6ff"/>
  <path d="M38 16 L42 16 M40 14 L40 18" stroke="#58a6ff"
        stroke-width="1.5" stroke-linecap="round"/>
  <circle cx="14" cy="34" r="3" fill="#f0883e"/>
  <path d="M12 32 L16 32 M14 30 L14 34" stroke="#f0883e"
        stroke-width="1.5" stroke-linecap="round"/>
  <path d="M40 18 Q30 10 14 34" stroke="#d29922" stroke-width="1.2"
        stroke-dasharray="3 2" fill="none" opacity="0.8"/>
</svg>""", unsafe_allow_html=True)
with col_title:
    st.markdown("""
<h1 style="margin:0;padding:0">🛰️ 軌道攔截模擬器</h1>
<p style="color:#8b949e;font-size:13px;margin:4px 0 0 2px">
GMAT-style Orbital Intercept Simulator · 高中 STEM 軌道力學教育平台
</p>""", unsafe_allow_html=True)
st.markdown("---")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
<div style="text-align:center;padding:8px 0 12px">
  <span style="font-size:11px;color:#484f58;text-transform:uppercase;
    letter-spacing:0.1em">參數設定面板</span>
</div>""", unsafe_allow_html=True)

    # ── Preset loader ──────────────────────────────────────────────────────────
    st.markdown("### 📋 預設場景")
    for pname, pdata in PRESETS.items():
        st.markdown(f"""
<div class="preset-card">
<h4>{pname}</h4>
<p>{pdata["description"]}</p>
</div>""", unsafe_allow_html=True)
        if st.button(f"載入：{pname}", key=f"load_{pname}",
                     use_container_width=True):
            for k, v in pdata.items():
                if k != "description":
                    st.session_state[k] = v
            st.session_state.pop("last_result", None)
            st.rerun()

    st.markdown("---")

    # ── Chaser parameters ──────────────────────────────────────────────────────
    st.markdown("### 🔵 追蹤星（Chaser）")
    ch_alt  = st.slider("軌道高度 (km)",         300,   1000,  key="ch_alt",  step=10)
    ch_inc  = st.slider("軌道傾角 i (°)",          0.0,  110.0, key="ch_inc",  step=0.5)
    ch_ecc  = st.slider("離心率 e",               0.000,  0.300, key="ch_ecc",  step=0.001, format="%.3f")
    ch_raan = st.slider("升交點赤經 Ω (°)",        0.0,  360.0, key="ch_raan", step=1.0)
    ch_argp = st.slider("近地點幅角 ω (°)",        0.0,  360.0, key="ch_argp", step=1.0)
    ch_ta   = st.slider("真近點角 ν (°)",          0.0,  360.0, key="ch_ta",   step=1.0)

    st.markdown("**質量 & 推進**")
    ch_mass = st.slider("總質量 (kg)",            200,   2000,  key="ch_mass", step=50)
    ch_fuel = st.slider("燃料質量 (kg)",           20,    500,  key="ch_fuel", step=10)
    ch_isp  = st.slider("比衝 Isp (s)",           200,    450,  key="ch_isp",  step=5)

    # ── Target parameters ──────────────────────────────────────────────────────
    st.markdown("### 🟠 目標星（Target）")
    tg_alt  = st.slider("軌道高度 (km)",         300,   1200,  key="tg_alt",  step=10)
    tg_inc  = st.slider("軌道傾角 i (°)",          0.0,  110.0, key="tg_inc",  step=0.5)
    tg_ecc  = st.slider("離心率 e",               0.000,  0.300, key="tg_ecc",  step=0.001, format="%.3f")
    tg_raan = st.slider("升交點赤經 Ω (°)",        0.0,  360.0, key="tg_raan", step=1.0)
    tg_argp = st.slider("近地點幅角 ω (°)",        0.0,  360.0, key="tg_argp", step=1.0)
    tg_ta   = st.slider("真近點角 ν (°)",          0.0,  360.0, key="tg_ta",   step=1.0)

    # ── Mission constraints ────────────────────────────────────────────────────
    st.markdown("### ⚙️ 任務限制")
    time_limit_h = st.slider("時間限制 (小時)",  6,   120, key="time_limit_h", step=6)
    fuel_cap     = st.slider("燃料上限 (kg)",   10,   300, key="fuel_cap",     step=5)
    cap_radius   = st.slider("捕獲半徑 (km)",    1,    50, key="cap_radius",   step=1)
    strategy     = st.selectbox(
        "制導策略", ["lambert", "cw_two_impulse"],
        index=["lambert", "cw_two_impulse"].index(st.session_state["strategy"]),
        format_func=lambda x: (
            "🌐 Lambert（遠距精確）" if x == "lambert"
            else "📐 CW 雙脈衝（近距線性）"),
        key="strategy",
    )
    use_j2 = st.checkbox("啟用 J2 攝動", key="use_j2")

    st.markdown("---")
    run_btn = st.button("🚀 執行最佳化模擬", use_container_width=True)

# ── Helper: build spacecraft from current sidebar state ────────────────────────
def build_spacecraft() -> tuple[Optional[Spacecraft], Optional[Spacecraft], Optional[str]]:
    try:
        if ch_fuel >= ch_mass:
            return None, None, "燃料質量必須小於總質量"
        r1, v1 = coe_to_rv(R_EARTH + ch_alt, ch_ecc, ch_inc, ch_raan, ch_argp, ch_ta)
        r2, v2 = coe_to_rv(R_EARTH + tg_alt, tg_ecc, tg_inc, tg_raan, tg_argp, tg_ta)
        chaser = Spacecraft("Chaser", r1, v1,
                            mass0=float(ch_mass), fuel_mass=float(ch_fuel),
                            isp_s=float(ch_isp))
        target = Spacecraft("Target", r2, v2,
                            mass0=800.0, fuel_mass=0.0, isp_s=1.0)
        return chaser, target, None
    except Exception as ex:
        return None, None, str(ex)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 模擬結果", "🌍 3D 軌道視覺化", "📈 飛行歷程", "📚 軌道力學教室"])

# ══════════════════════════════════════════════════════════════════════════════
# Tab 1 — Simulation results
# ══════════════════════════════════════════════════════════════════════════════
_MAXITER = 60   # differential_evolution generations

with tab1:
    if run_btn:
        chaser, target, err = build_spacecraft()
        if err:
            st.markdown(f'<div class="error-box">⚠️ 參數錯誤：{err}</div>',
                        unsafe_allow_html=True)
        else:
            init_range = norm(target.r - chaser.r)
            c0, c1, c2 = st.columns(3)
            c0.metric("初始距離",   f"{init_range:.1f} km")
            c1.metric("Chaser 高度", f"{ch_alt} km")
            c2.metric("Target 高度", f"{tg_alt} km")

            # ── Progress window ────────────────────────────────────────────────
            st.markdown("#### ⚙️ 計算進度")
            prog_bar   = st.progress(0.0, text="初始化差分演化族群…")
            col_s1, col_s2, col_s3 = st.columns(3)
            iter_metric  = col_s1.empty()
            conv_metric  = col_s2.empty()
            best_metric  = col_s3.empty()
            with st.expander("📋 迭代日誌（最近 15 筆）", expanded=False):
                log_area = st.empty()

            iter_metric.metric("迭代", "0 / " + str(_MAXITER))
            conv_metric.metric("收斂指標", "—")
            best_metric.metric("當前最佳得分", "—")

            # shared state for callback (mutable container avoids nonlocal)
            _cb_state: dict = {"n": 0, "logs": [], "best_score": None}

            def _on_iter(xk, convergence: float) -> bool:
                """Called by scipy after each DE generation."""
                _cb_state["n"] += 1
                n   = _cb_state["n"]
                pct = min(1.0, n / _MAXITER)
                bt_h_cb  = xk[0] / 3600.0
                tof_h_cb = xk[1] / 3600.0

                prog_bar.progress(
                    pct,
                    text=f"差分演化 — 第 {n}/{_MAXITER} 代 | "
                         f"等待 {bt_h_cb:.2f} h · TOF {tof_h_cb:.2f} h")

                iter_metric.metric("迭代", f"{n} / {_MAXITER}")
                conv_metric.metric("收斂指標", f"{convergence:.2e}")

                # approximate score from objective value (polish may not have run yet)
                if _cb_state["best_score"] is not None:
                    best_metric.metric("當前最佳得分",
                                       f"{_cb_state['best_score']:.1f}")

                _cb_state["logs"].append(
                    f"[{n:3d}/{_MAXITER}]  wait={bt_h_cb:6.3f} h  "
                    f"tof={tof_h_cb:6.3f} h  conv={convergence:.2e}")
                if len(_cb_state["logs"]) > 15:
                    _cb_state["logs"].pop(0)
                log_area.code("\n".join(_cb_state["logs"]), language=None)
                return False  # False → do not stop early

            # ── Run optimisation ───────────────────────────────────────────────
            t0 = time.time()
            best, opt_results = search_best_plan_optimized(
                chaser, target,
                time_limit_s=time_limit_h * 3600,
                fuel_cap_kg=fuel_cap,
                capture_radius_km=cap_radius,
                strategy=strategy,
                maxiter=_MAXITER,
                use_j2=use_j2,
                callback=_on_iter,
            )
            elapsed = time.time() - t0

            # Finalize progress bar
            prog_bar.progress(1.0, text=f"完成！耗時 {elapsed:.1f} s")
            iter_metric.metric("迭代", f"{_cb_state['n']} / {_MAXITER}")
            if opt_results:
                final_conv = getattr(opt_results[0], "fun", None)
                if final_conv is not None and abs(final_conv) < 1e8:
                    best_metric.metric("最終最佳得分", f"{-final_conv:.1f}")

            st.markdown("---")

            # ── Results display ────────────────────────────────────────────────
            if best is None:
                st.markdown("""
<div class="error-box">
❌ <strong>未找到可行方案</strong><br>
在目前限制條件下，找不到成功攔截的燃燒計畫。<br>
建議：增加燃料上限 · 放寬時間限制 · 降低軌道面差異 · 增大捕獲半徑
</div>""", unsafe_allow_html=True)
            else:
                bt_h, tof_h, burns, res = best
                st.session_state["last_result"] = (bt_h, tof_h, burns, res)

                if res.success:
                    st.markdown(f"""
<div class="success-box">
✅ <strong>攔截成功！</strong>
於 {pretty_seconds(res.intercept_time_s)} 達成捕獲 ·
最近距離 {res.min_range_km:.2f} km · 最佳化耗時 {elapsed:.1f} s
</div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
<div class="warn-box">
⚠️ <strong>攔截未達捕獲半徑</strong>，
最近距離 {res.min_range_km:.2f} km，請嘗試調整條件。
</div>""", unsafe_allow_html=True)

                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("任務得分",  f"{res.score:.1f}")
                k2.metric("總 ΔV",    f"{res.total_dv_kms * 1000:.1f} m/s")
                k3.metric("燃料消耗",  f"{res.fuel_used_kg:.1f} kg",
                          delta=f"-{res.fuel_used_kg / ch_fuel * 100:.0f}%")
                k4.metric("等待時間",  f"{bt_h:.2f} h")
                k5.metric("轉移時間",  f"{tof_h:.2f} h")

                st.markdown("#### 🔥 燃燒計畫")
                burn_rows = [
                    {
                        "燃燒序號":    f"Burn {i}",
                        "執行時刻 (h)": f"{b.time_s / 3600:.3f}",
                        "參考框架":    b.frame,
                        "|ΔV| (m/s)":  f"{norm(b.dv) * 1000:.2f}",
                        "ΔV_x (m/s)":  f"{b.dv[0] * 1000:.3f}",
                        "ΔV_y (m/s)":  f"{b.dv[1] * 1000:.3f}",
                        "ΔV_z (m/s)":  f"{b.dv[2] * 1000:.3f}",
                        "備註":        b.note,
                    }
                    for i, b in enumerate(burns, 1)
                ]
                st.dataframe(pd.DataFrame(burn_rows),
                             use_container_width=True, hide_index=True)

                st.markdown(f"""
<div class="info-box">
💡 搜尋階段使用 use_j2=False（快速通用變數法）+ 180 s 粗步長；
最終軌跡以 J2 {"啟用" if use_j2 else "關閉"} + 60 s 精步長重算；
策略：{"Lambert 雙脈衝" if strategy == "lambert" else "CW 雙脈衝"}。
</div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div class="info-box" style="text-align:center;padding:40px">
<div style="font-size:48px;margin-bottom:16px">🛰️</div>
<strong style="font-size:16px">
  可直接載入左側「預設場景」，或手動調整參數後按「執行最佳化模擬」
</strong><br><br>
<span style="font-size:13px;color:#6b7280">
  Lambert 問題求解器 · CW 相對運動方程 · 差分演化最佳化 · J2 攝動傳播
</span>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Tab 2 — 3-D orbit visualisation
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("#### 🌍 3D 軌道視覺化")
    chaser0, target0, err = build_spacecraft()
    if err:
        st.markdown(f'<div class="error-box">⚠️ {err}</div>',
                    unsafe_allow_html=True)
    else:
        T_ch = 2 * math.pi * math.sqrt((R_EARTH + ch_alt) ** 3 / MU_EARTH)
        T_tg = 2 * math.pi * math.sqrt((R_EARTH + tg_alt) ** 3 / MU_EARTH)

        def orbit_trace(sc: Spacecraft, period: float, n_pts: int = 200):
            pts, r, v = [], sc.r.copy(), sc.v.copy()
            pts.append(r.copy())
            dt = period / n_pts
            for _ in range(n_pts - 1):
                r, v = propagate_universal(r, v, dt, use_j2=False)
                pts.append(r.copy())
            return np.array(pts)

        ch_pts = orbit_trace(chaser0, T_ch)
        tg_pts = orbit_trace(target0, T_tg)

        u, v_ang = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
        xe = R_EARTH * np.cos(u) * np.sin(v_ang)
        ye = R_EARTH * np.sin(u) * np.sin(v_ang)
        ze = R_EARTH * np.cos(v_ang)

        fig3d = go.Figure()
        fig3d.add_trace(go.Surface(
            x=xe, y=ye, z=ze,
            colorscale=[[0, "#1a3a2a"], [0.5, "#1e4a33"], [1, "#264d38"]],
            showscale=False, opacity=0.9, name="地球"))
        fig3d.add_trace(go.Scatter3d(
            x=ch_pts[:, 0], y=ch_pts[:, 1], z=ch_pts[:, 2],
            mode="lines", line=dict(color="#58a6ff", width=2),
            name="Chaser 軌道"))
        fig3d.add_trace(go.Scatter3d(
            x=tg_pts[:, 0], y=tg_pts[:, 1], z=tg_pts[:, 2],
            mode="lines", line=dict(color="#f0883e", width=2),
            name="Target 軌道"))
        fig3d.add_trace(go.Scatter3d(
            x=[chaser0.r[0]], y=[chaser0.r[1]], z=[chaser0.r[2]],
            mode="markers+text", marker=dict(size=8, color="#58a6ff"),
            text=["Chaser"], textposition="top center", name="Chaser 初始位置"))
        fig3d.add_trace(go.Scatter3d(
            x=[target0.r[0]], y=[target0.r[1]], z=[target0.r[2]],
            mode="markers+text", marker=dict(size=8, color="#f0883e"),
            text=["Target"], textposition="top center", name="Target 初始位置"))

        if "last_result" in st.session_state:
            _, _, _, res = st.session_state["last_result"]
            if res.ch_traj is not None and len(res.ch_traj) > 1:
                step = max(1, len(res.ch_traj) // 150)
                ct = res.ch_traj[::step]
                fig3d.add_trace(go.Scatter3d(
                    x=ct[:, 0], y=ct[:, 1], z=ct[:, 2],
                    mode="lines",
                    line=dict(color="#d29922", width=3, dash="dot"),
                    name="攔截軌跡"))

        fig3d.update_layout(
            paper_bgcolor="#0d1117",
            scene=dict(
                bgcolor="#0d1117",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                zaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                aspectmode="data"),
            legend=dict(font=dict(color="#8b949e", size=11),
                        bgcolor="rgba(22,27,34,0.8)",
                        bordercolor="#30363d", borderwidth=1),
            margin=dict(l=0, r=0, t=20, b=0), height=600)
        st.plotly_chart(fig3d, use_container_width=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown(f"""
<div class="concept-card">
<h4>🔵 Chaser 軌道參數</h4>
<p>
半長軸 a = {R_EARTH + ch_alt:.1f} km · 週期 = {T_ch / 60:.1f} min<br>
速度 ≈ {math.sqrt(MU_EARTH / (R_EARTH + ch_alt)):.3f} km/s · 傾角 = {ch_inc}°
</p>
</div>""", unsafe_allow_html=True)
        with c_right:
            st.markdown(f"""
<div class="concept-card">
<h4>🟠 Target 軌道參數</h4>
<p>
半長軸 a = {R_EARTH + tg_alt:.1f} km · 週期 = {T_tg / 60:.1f} min<br>
速度 ≈ {math.sqrt(MU_EARTH / (R_EARTH + tg_alt)):.3f} km/s · 傾角 = {tg_inc}°
</p>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Tab 3 — Flight history charts
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("#### 📈 飛行歷程分析")
    if "last_result" not in st.session_state:
        st.markdown('<div class="info-box">請先在「模擬結果」頁執行模擬。</div>',
                    unsafe_allow_html=True)
    else:
        bt_h, tof_h, burns, res = st.session_state["last_result"]
        states     = [h for h in res.history if h["event"] == "state"]
        burns_hist = [h for h in res.history if h["event"] == "burn"]
        df = pd.DataFrame(states)

        if not df.empty:
            df["t_h"] = df["t_s"] / 3600.0
            fig_hist = make_subplots(
                rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                subplot_titles=("相對距離 Range (km)", "相對速度 (km/s)", "剩餘燃料 (kg)"))

            fig_hist.add_trace(go.Scatter(
                x=df["t_h"], y=df["range_km"],
                mode="lines", line=dict(color="#58a6ff", width=2), name="距離"),
                row=1, col=1)
            fig_hist.add_hline(
                y=cap_radius, line_dash="dash", line_color="#3fb950",
                annotation_text=f"捕獲半徑 {cap_radius} km", row=1, col=1)

            fig_hist.add_trace(go.Scatter(
                x=df["t_h"], y=df["rel_speed_kms"],
                mode="lines", line=dict(color="#f0883e", width=2), name="相對速度"),
                row=2, col=1)

            fig_hist.add_trace(go.Scatter(
                x=df["t_h"], y=df["fuel_left_kg"],
                mode="lines", line=dict(color="#d29922", width=2),
                fill="tozeroy", fillcolor="rgba(210,153,34,0.1)", name="燃料"),
                row=3, col=1)

            for b in burns_hist:
                xh = b["t_s"] / 3600.0
                for rr in [1, 2, 3]:
                    fig_hist.add_vline(x=xh, line_dash="dot",
                                       line_color="#ff7b72", line_width=1.5,
                                       row=rr, col=1)

            fig_hist.update_layout(
                paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
                font=dict(color="#8b949e"), height=520,
                showlegend=False, margin=dict(l=60, r=20, t=40, b=40))
            for rr in range(1, 4):
                fig_hist.update_xaxes(gridcolor="#21262d", row=rr, col=1)
                fig_hist.update_yaxes(gridcolor="#21262d", row=rr, col=1)
            fig_hist.update_xaxes(title_text="時間 (小時)", row=3, col=1)
            st.plotly_chart(fig_hist, use_container_width=True)

            st.markdown(f"""
<div class="info-box">
🔴 紅色虛線 = 燃燒時刻（共 {len(burns_hist)} 次燃燒）&nbsp;·&nbsp;
🟢 綠色虛線 = 捕獲半徑
</div>""", unsafe_allow_html=True)

            s1, s2, s3 = st.columns(3)
            with s1:
                st.markdown(f"""
<div class="concept-card">
<h4>燃料效率</h4>
<p>消耗：{res.fuel_used_kg:.2f} kg<br>
剩餘：{ch_fuel - res.fuel_used_kg:.2f} kg<br>
總 ΔV：{res.total_dv_kms * 1000:.2f} m/s</p>
</div>""", unsafe_allow_html=True)
            with s2:
                st.markdown(f"""
<div class="concept-card">
<h4>時間效益</h4>
<p>等待燃燒：{bt_h:.2f} h<br>
轉移時間：{tof_h:.2f} h<br>
總任務時間：{bt_h + tof_h:.2f} h</p>
</div>""", unsafe_allow_html=True)
            with s3:
                st.markdown(f"""
<div class="concept-card">
<h4>攔截品質</h4>
<p>最近距離：{res.min_range_km:.3f} km<br>
任務得分：{res.score:.1f} pts<br>
成功：{"✅ 是" if res.success else "❌ 否"}</p>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Tab 4 — Orbital mechanics classroom
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("#### 📚 軌道力學教室")
    edu_topic = st.selectbox("選擇學習主題", [
        "🏛️ 克卜勒軌道六要素",
        "⚡ 齊奧爾科夫斯基火箭方程式",
        "🔁 霍曼轉移軌道",
        "📐 Clohessy-Wiltshire 方程式",
        "🌐 Lambert 問題",
        "🌍 J2 地球扁率攝動",
        "🎯 差分演化最佳化",
    ])
    st.markdown("---")

    if "克卜勒" in edu_topic:
        st.markdown("### 克卜勒軌道六要素")
        st.markdown('<div class="info-box">描述衛星橢圓軌道需要六個獨立參數。</div>',
                    unsafe_allow_html=True)
        cols = st.columns(2)
        for i, (title, desc) in enumerate([
            ("半長軸 a",   "決定軌道大小與能量；圓形軌道中等於軌道半徑。"),
            ("離心率 e",   "決定軌道形狀。e=0 為圓形，0<e<1 為橢圓。"),
            ("軌道傾角 i", "軌道面與赤道面的夾角。SSO 約 97–98°。"),
            ("升交點赤經 Ω", "決定軌道面在慣性空間中的方向。J2 造成 Ω 漂移。"),
            ("近地點幅角 ω", "決定橢圓軌道在軌道面內的朝向。"),
            ("真近點角 ν", "衛星目前在軌道上的位置。"),
        ]):
            with cols[i % 2]:
                st.markdown(f"""
<div class="concept-card">
<h4>{title}</h4><p>{desc}</p>
</div>""", unsafe_allow_html=True)

    elif "齊奧爾科夫斯基" in edu_topic:
        st.markdown("### 齊奧爾科夫斯基火箭方程式")
        st.latex(r"\Delta V = I_{sp}\, g_0 \ln \left(\frac{m_0}{m_f}\right)")
        i1, i2, i3 = st.columns(3)
        isp_c = i1.number_input("Isp (s)",         value=315,   min_value=50,   max_value=5000)
        m0_c  = i2.number_input("初始質量 m₀ (kg)", value=600.0, min_value=10.0)
        dv_c  = i3.number_input("目標 ΔV (m/s)",   value=200.0, min_value=1.0)
        mf_c  = m0_c / math.exp(dv_c / (isp_c * G0))
        st.markdown(f"""
<div class="success-box">
燃料需求 = <strong>{m0_c - mf_c:.2f} kg</strong> ·
燃燒後質量 = {mf_c:.2f} kg · 質量比 = {m0_c / mf_c:.3f}
</div>""", unsafe_allow_html=True)

    elif "霍曼" in edu_topic:
        st.markdown("### 霍曼轉移軌道")
        st.markdown('<div class="info-box">兩個共面圓軌道之間最省燃料的雙脈衝轉移。</div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            r1_h = st.number_input("初始軌道半徑 r₁ (km)",
                                   value=float(R_EARTH + 500), min_value=R_EARTH + 200.0)
            r2_h = st.number_input("目標軌道半徑 r₂ (km)",
                                   value=float(R_EARTH + 800), min_value=R_EARTH + 200.0)
        a_t   = (r1_h + r2_h) / 2
        v1_c  = math.sqrt(MU_EARTH / r1_h)
        v2_c  = math.sqrt(MU_EARTH / r2_h)
        v1_t  = math.sqrt(MU_EARTH * (2 / r1_h - 1 / a_t))
        v2_t  = math.sqrt(MU_EARTH * (2 / r2_h - 1 / a_t))
        T_t   = math.pi * math.sqrt(a_t**3 / MU_EARTH) / 3600
        with c2:
            st.markdown(f"""
<div class="concept-card" style="margin-top:28px">
<h4>計算結果</h4>
<p>轉移橢圓半長軸：{a_t:.1f} km<br>
ΔV₁：{abs(v1_t - v1_c) * 1000:.2f} m/s<br>
ΔV₂：{abs(v2_c - v2_t) * 1000:.2f} m/s<br>
總 ΔV：{(abs(v1_t - v1_c) + abs(v2_c - v2_t)) * 1000:.2f} m/s<br>
轉移時間：{T_t:.2f} h</p>
</div>""", unsafe_allow_html=True)

    elif "Clohessy" in edu_topic:
        st.markdown("### Clohessy-Wiltshire 方程式")
        st.latex(r"\begin{cases}\ddot{x}-2n\dot{y}-3n^2x=0\\"
                 r"\ddot{y}+2n\dot{x}=0\\\ddot{z}+n^2z=0\end{cases}")
        st.markdown("""
<div class="warn-box">
CW 方程式為近圓軌道線性化模型，適合近距交會（&lt;50 km），
不適合大距離或大軌道面差的場景。
</div>""", unsafe_allow_html=True)

    elif "Lambert" in edu_topic:
        st.markdown("### Lambert 問題")
        st.markdown("""
<div class="info-box">
已知起點位置、終點位置與轉移時間，求解所需軌道速度。
是精確交會與攔截問題的核心邊值問題。
</div>""", unsafe_allow_html=True)
        st.latex(r"v_1 = \frac{r_2 - f\,r_1}{g},\qquad v_2 = \frac{\dot{g}\,r_2 - r_1}{g}")

    elif "J2" in edu_topic:
        st.markdown("### J2 地球扁率攝動")
        st.latex(r"a_{J_2}=\frac{3}{2}\frac{J_2\mu R_E^2}{r^5}"
                 r"\begin{pmatrix}x(5z^2/r^2-1)\\y(5z^2/r^2-1)\\z(5z^2/r^2-3)"
                 r"\end{pmatrix}")
        a_orb = R_EARTH + ch_alt
        n_orb = math.sqrt(MU_EARTH / a_orb**3)
        drift = -1.5 * J2 * (R_EARTH / a_orb)**2 * n_orb * math.cos(math.radians(ch_inc))
        st.markdown(f"""
<div class="concept-card">
<h4>目前 Chaser 的 RAAN 漂移</h4>
<p>高度：{ch_alt} km · 傾角：{ch_inc}°<br>
RAAN 漂移率：{math.degrees(drift) * 86400:.4f} °/天<br>
48 h 偏移：約 {abs(math.degrees(drift)) * 86400 * 2:.3f}°</p>
</div>""", unsafe_allow_html=True)

    elif "差分演化" in edu_topic:
        st.markdown("### 差分演化最佳化")
        st.markdown("""
<div class="concept-card">
<h4>演算法流程</h4>
<p>
1. 初始化一群候選解（等待時間, 轉移時間）<br>
2. 差分變異：選三個個體計算擾動向量<br>
3. 交叉：隨機保留原基因或突變基因<br>
4. 選擇：保留評分較高的個體進入下一代<br>
5. 收斂後以 L-BFGS-B 做局部精煉（polish）
</p>
</div>""", unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#484f58;font-size:11px;padding:8px 0">
GMAT-style Orbital Intercept Simulator v3 ·
STEM 軌道力學教育平台 ·
J2 + Lambert + CW + scipy differential evolution ·
Built with Streamlit &amp; Plotly
</div>""", unsafe_allow_html=True)
