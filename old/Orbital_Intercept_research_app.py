"""
Orbital Intercept & RPO Research Platform
==========================================
University / Graduate-level Rendezvous and Proximity Operations simulator.

Theoretical framework:
  - Quasi-nonsingular Relative Orbit Elements (ROE) — D'Amico (2010)
  - Keplerian + J2-secular ROE STM — König, Guffanti, D'Amico (2018)
  - Clohessy-Wiltshire (CW) analytical relative motion
  - Gauss Variational Equations (GVE) B-matrix for impulsive ΔV → ΔROE mapping
  - LVLH / RSW frame dual-view visualization

Physics module: gmat_style_intercept_sim_v4
"""
from __future__ import annotations

import math
import time
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.spatial.transform import Rotation

from gmat_style_intercept_sim_v4 import (
    MU_EARTH, G0, R_EARTH, J2,
    norm,
    coe_to_rv,
    propagate_universal,
    Spacecraft, BurnEvent, MissionResult,
    InterceptMission,
    search_best_plan_optimized,
    pretty_seconds,
    lambert_dual_impulse,
    hill_guidance_two_impulse,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RPO Research Platform",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS (research / dark-accent theme) ────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --bg:#ffffff; --surface:#f6f8fa; --surface2:#eaeef2;
  --border:#d0d7de; --text:#1f2328; --muted:#57606a;
  --primary:#0550ae; --primary-dim:#ddf4ff; --accent:#8250df;
  --green:#1a7f37; --green-dim:#dafbe1; --warn:#9a6700;
  --red:#cf222e; --orange:#bc4c00; --radius:6px;
}
html,body,[class*="css"]{font-family:'Inter',sans-serif!important;
  background:#ffffff!important;color:var(--text)!important;}
.stApp{background:#ffffff!important;}
[data-testid="stSidebar"]{background:var(--surface)!important;
  border-right:1px solid var(--border);}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown p{
  color:var(--muted)!important;font-size:11px!important;font-weight:600!important;
  text-transform:uppercase;letter-spacing:.07em;}
[data-testid="stSidebar"] .stMarkdown h3{color:var(--primary)!important;
  font-size:11px!important;font-weight:700;text-transform:uppercase;letter-spacing:.1em;
  border-bottom:1px solid var(--border);padding-bottom:4px;
  margin-top:16px!important;margin-bottom:5px!important;}
code,pre{font-family:'JetBrains Mono',monospace!important;font-size:12px!important;}
[data-testid="stMetric"]{background:var(--surface)!important;
  border:1px solid var(--border)!important;border-radius:var(--radius)!important;
  padding:12px 16px!important;}
[data-testid="stMetricLabel"]{color:var(--muted)!important;font-size:11px!important;
  text-transform:uppercase;letter-spacing:.05em;font-weight:600!important;}
[data-testid="stMetricValue"]{color:var(--text)!important;font-size:20px!important;
  font-weight:700!important;font-family:'JetBrains Mono',monospace!important;}
.stButton>button{background:var(--primary-dim)!important;color:var(--primary)!important;
  border:1px solid #54aeff!important;border-radius:var(--radius)!important;
  font-weight:700!important;font-size:13px!important;padding:8px 16px!important;}
.stButton>button:hover{background:var(--primary)!important;color:#fff!important;}
.stTabs [data-baseweb="tab-list"]{background:var(--surface)!important;
  border-bottom:2px solid var(--border)!important;}
.stTabs [data-baseweb="tab"]{color:var(--muted)!important;font-weight:600!important;
  font-size:12px!important;padding:8px 14px!important;}
.stTabs [aria-selected="true"]{color:var(--primary)!important;
  border-bottom:2px solid var(--primary)!important;}
h1{font-size:24px!important;font-weight:800!important;letter-spacing:-.02em;}
h2{font-size:16px!important;font-weight:700!important;}
h3{font-size:14px!important;font-weight:700!important;}
.info-box{background:#ddf4ff;border:1px solid #54aeff;border-radius:var(--radius);
  padding:10px 14px;margin:6px 0;font-size:12px;color:#0550ae;line-height:1.6;}
.warn-box{background:#fff8c5;border:1px solid #d4a72c;border-radius:var(--radius);
  padding:10px 14px;margin:6px 0;font-size:12px;color:var(--warn);line-height:1.6;}
.success-box{background:var(--green-dim);border:1px solid #2da44e;
  border-radius:var(--radius);padding:10px 14px;margin:6px 0;
  font-size:12px;color:var(--green);line-height:1.6;}
.error-box{background:#ffebe9;border:1px solid #ff8182;border-radius:var(--radius);
  padding:10px 14px;margin:6px 0;font-size:12px;color:var(--red);line-height:1.6;}
.rpo-card{background:var(--surface);border:1px solid var(--border);
  border-radius:var(--radius);padding:14px 18px;margin:6px 0;}
.rpo-card h4{font-size:12px;font-weight:700;color:var(--primary);
  text-transform:uppercase;letter-spacing:.07em;margin-bottom:6px;}
.rpo-card p{font-size:12px;color:var(--muted);line-height:1.65;margin:2px 0;}
.rpo-card code{color:var(--accent);background:var(--surface2);
  border-radius:3px;padding:1px 4px;}
.phase-badge{display:inline-block;padding:2px 8px;border-radius:12px;
  font-size:11px;font-weight:700;letter-spacing:.05em;}
.phase-far{background:#fff8c5;color:#9a6700;}
.phase-mid{background:#ddf4ff;color:#0550ae;}
.phase-close{background:#dafbe1;color:#1a7f37;}
.phase-terminal{background:#ffebe9;color:#cf222e;}
hr{border-color:var(--border)!important;margin:12px 0!important;}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# RPO Physics Helper Functions
# ══════════════════════════════════════════════════════════════════════════════

def eci_to_rsw_matrix(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """3×3 rotation matrix from ECI to RSW (LVLH) frame.
    Row 0: R̂ (radial outward)
    Row 1: Ŝ (along-track, ≈ velocity for circular)
    Row 2: Ŵ (cross-track = orbit normal)
    """
    R_hat = r / norm(r)
    W_hat = np.cross(r, v); W_hat /= norm(W_hat)
    S_hat = np.cross(W_hat, R_hat)
    return np.array([R_hat, S_hat, W_hat])


def state_to_lvlh(
    r_c: np.ndarray, v_c: np.ndarray,
    r_d: np.ndarray, v_d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Relative position (km) and velocity (km/s) of deputy w.r.t. chief in LVLH."""
    T = eci_to_rsw_matrix(r_c, v_c)
    dr_eci = r_d - r_c
    dv_eci = v_d - v_c
    dr_rsw = T @ dr_eci
    # Velocity in rotating frame: subtract ω × Δr
    h = np.cross(r_c, v_c)
    omega_vec = h / norm(r_c)**2   # for circular: ω = h/r² ≈ h_hat * n
    dv_rot = dv_eci - np.cross(omega_vec, dr_eci)
    dv_rsw = T @ dv_rot
    return dr_rsw, dv_rsw


def compute_rpo_trajectory(
    r0_c: np.ndarray, v0_c: np.ndarray,
    r0_d: np.ndarray, v0_d: np.ndarray,
    t_span_s: float,
    n_pts:    int   = 400,
    use_j2:   bool  = True,
    max_step_s: float = 30.0,
) -> dict:
    """
    Numerically propagate both spacecraft and return LVLH relative motion.

    Returns dict with keys:
      times [s], r_c, v_c, r_d, v_d  (ECI histories, shape [N,3])
      dr_lvlh, dv_lvlh  (LVLH relative state, shape [N,3], columns = R,S,W)
      sep  [km]  separation distance history
    """
    dt = t_span_s / max(n_pts - 1, 1)
    times = np.linspace(0, t_span_s, n_pts)

    r_c = r0_c.copy(); v_c = v0_c.copy()
    r_d = r0_d.copy(); v_d = v0_d.copy()

    rc_h = np.empty((n_pts, 3)); vc_h = np.empty((n_pts, 3))
    rd_h = np.empty((n_pts, 3)); vd_h = np.empty((n_pts, 3))
    rc_h[0] = r_c; vc_h[0] = v_c
    rd_h[0] = r_d; vd_h[0] = v_d

    for i in range(1, n_pts):
        r_c, v_c = propagate_universal(r_c, v_c, dt, use_j2=use_j2, max_step_s=max_step_s)
        r_d, v_d = propagate_universal(r_d, v_d, dt, use_j2=use_j2, max_step_s=max_step_s)
        rc_h[i] = r_c; vc_h[i] = v_c
        rd_h[i] = r_d; vd_h[i] = v_d

    dr_lvlh = np.empty((n_pts, 3))
    dv_lvlh = np.empty((n_pts, 3))
    for i in range(n_pts):
        dr_lvlh[i], dv_lvlh[i] = state_to_lvlh(rc_h[i], vc_h[i], rd_h[i], vd_h[i])

    return {
        'times':   times,
        'r_c': rc_h, 'v_c': vc_h,
        'r_d': rd_h, 'v_d': vd_h,
        'dr_lvlh': dr_lvlh,   # columns: R, S, W
        'dv_lvlh': dv_lvlh,
        'sep':     np.linalg.norm(dr_lvlh, axis=1),
    }


def cw_analytical(
    x0: float, y0: float, z0: float,
    xd0: float, yd0: float, zd0: float,
    n: float, t_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CW closed-form solution.  x=R(radial), y=S(along-track), z=W(cross-track)."""
    nt = n * t_arr
    x = (4 - 3*np.cos(nt))*x0 + np.sin(nt)/n*xd0 + 2/n*(1 - np.cos(nt))*yd0
    y = (6*(np.sin(nt) - nt)*x0
         - 2/n*(1 - np.cos(nt))*xd0
         + (4*np.sin(nt) - 3*nt)/n*yd0 + y0)
    z = z0*np.cos(nt) + zd0/n*np.sin(nt)
    return x, y, z


def nmc_velocity(x0: float, n: float) -> float:
    """Along-track velocity for drift-free Natural Motion Circumnavigation (NMC).
    ẏ₀ = −2n·x₀  (Schaub-Junkins condition for bounded relative orbit in CW)."""
    return -2.0 * n * x0


def compute_roe(
    a_c: float, e_c: float, i_c: float, raan_c: float, argp_c: float, M_c: float,
    a_d: float, e_d: float, i_d: float, raan_d: float, argp_d: float, M_d: float,
) -> np.ndarray:
    """
    Quasi-nonsingular Relative Orbit Elements (D'Amico 2010).
    All angles in radians.
    Returns: δoe = [δa, δλ, δeₓ, δeᵧ, δiₓ, δiᵧ]  (dimensionless, scaled by 1/aₒ)
    """
    u_c = argp_c + M_c  # mean argument of latitude (approximate, valid for e≪1)
    u_d = argp_d + M_d
    da   = (a_d - a_c) / a_c
    dl   = (u_d - u_c) + (raan_d - raan_c) * math.cos(i_c)
    dex  = e_d * math.cos(argp_d) - e_c * math.cos(argp_c)
    dey  = e_d * math.sin(argp_d) - e_c * math.sin(argp_c)
    dix  = i_d - i_c
    diy  = (raan_d - raan_c) * math.sin(i_c)
    return np.array([da, dl, dex, dey, dix, diy])


def roe_geometry(roe: np.ndarray, a_c: float) -> dict:
    """Compute LVLH motion amplitudes from ROE (circular reference orbit approx)."""
    da, dl, dex, dey, dix, diy = roe
    de  = math.sqrt(dex**2 + dey**2)
    di  = math.sqrt(dix**2 + diy**2)
    return {
        'da': da, 'dl': dl,
        'de': de, 'di': di,
        'phase_de_deg': math.degrees(math.atan2(dey, dex)),
        'phase_di_deg': math.degrees(math.atan2(diy, dix)),
        'A_R_km':  a_c * de,          # radial semi-axis [km]
        'A_S_km':  2 * a_c * de,      # along-track semi-axis [km]
        'A_W_km':  a_c * di,          # cross-track semi-axis [km]
        # Along-track drift per orbit [km/orbit] (negative: deputy drifts behind)
        'drift_km_orbit': -3 * math.pi * a_c * da,
    }


def j2_roe_propagate(roe0: np.ndarray, a: float, e: float, i: float,
                     tau: float) -> np.ndarray:
    """
    Propagate ROE under J2 secular effects (simplified König et al. 2018).

    Secular effects modelled:
    1. Along-track drift: δλ → δλ − (3/2)·n·δa·τ  (Keplerian)
       + J2 correction via RAAN/ω drift differential
    2. Eccentricity vector rotation at apsidal precession rate ω̇
    3. Inclination vector: constant (first order)
    """
    da, dl, dex, dey, dix, diy = roe0
    eta = math.sqrt(max(1 - e**2, 1e-12))
    n   = math.sqrt(MU_EARTH / a**3)
    kappa = 3/4 * J2 * R_EARTH**2 * math.sqrt(MU_EARTH) / (a**3.5 * eta**4)

    # Keplerian along-track drift (dominant)
    dl_new  = dl - 1.5 * n * da * tau

    # J2 correction: differential apsidal & nodal precession couples diy → dl
    P       = 5 * math.cos(i)**2 - 1
    Q_fac   = math.sin(2 * i)
    dl_j2   = dl_new + 2 * kappa * Q_fac * diy * tau

    # Apsidal precession: rotate eccentricity vector in (eₓ, eᵧ) plane
    omega_dot = kappa * eta * P           # ω̇  [rad/s]
    dphi      = omega_dot * tau
    cos_d, sin_d = math.cos(dphi), math.sin(dphi)
    dex_new   =  cos_d * dex + sin_d * dey
    dey_new   = -sin_d * dex + cos_d * dey

    # Nodal regression: slowly rotates δi-vector in (δiₓ, δiᵧ) plane
    # Ω̇ = −κ cos i; effect couples back to dl via Q factor (already included above)
    # First-order: δiₓ, δiᵧ approximately constant
    return np.array([da, dl_j2, dex_new, dey_new, dix, diy])


def b_matrix_circular(a: float, u_rad: float) -> np.ndarray:
    """
    6×3 Gauss Variational Equation B-matrix mapping ΔV_RSW [km/s]
    to Δ(a·δoe) [km] for a circular reference orbit at argument of latitude u.

    From D'Amico (2010), eq. (3.47):
    Δ(a·δoe) = (1/n) · B(u) · ΔV_RSW

    Columns: [ΔV_R, ΔV_S, ΔV_W]
    Rows:    [δa, δλ, δeₓ, δeᵧ, δiₓ, δiᵧ]
    """
    c, s = math.cos(u_rad), math.sin(u_rad)
    return np.array([
        [0,      2,      0],
        [-2,     0,      0],
        [s,      2*c,    0],
        [-c,     2*s,    0],
        [0,      0,      c],
        [0,      0,      s],
    ])


def separation_analysis(traj: dict) -> dict:
    """Compute RPO safety metrics from an LVLH trajectory dict."""
    sep  = traj['sep']
    t    = traj['times']
    dv   = traj['dv_lvlh']

    idx_min = int(np.argmin(sep))
    approach_rate = np.diff(sep) / np.diff(t)   # km/s

    # Closing velocity at closest approach
    if idx_min > 0:
        v_approach_at_tca = float(approach_rate[idx_min - 1])
    else:
        v_approach_at_tca = float(approach_rate[0])

    # Relative speed at TCA
    rel_speed_tca = float(norm(dv[idx_min]))

    return {
        'min_sep_km':          float(sep[idx_min]),
        'tca_s':               float(t[idx_min]),
        'approach_rate_kmps':  v_approach_at_tca,
        'rel_speed_tca_ms':    rel_speed_tca * 1000.0,
        'approach_rates':      approach_rate,
        'sep':                 sep,
        'times':               t,
    }


def rpo_phase(sep_km: float) -> Tuple[str, str, str]:
    """Classify RPO phase based on separation distance."""
    if sep_km > 100:
        return "Far Field",   "phase-far",     "phase_far"
    if sep_km > 5:
        return "Mid-range",   "phase-mid",     "phase_mid"
    if sep_km > 0.1:
        return "Close Prox.", "phase-close",   "phase_close"
    return "Terminal",        "phase-terminal","phase_terminal"


def _sphere_surface(r: float, n: int = 25) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (x, y, z) arrays for a sphere of radius r for Plotly Surface."""
    u = np.linspace(0, 2*np.pi, n)
    v = np.linspace(0,   np.pi, n)
    x = r * np.outer(np.cos(u), np.sin(v))
    y = r * np.outer(np.sin(u), np.sin(v))
    z = r * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


# ══════════════════════════════════════════════════════════════════════════════
# Research-grade presets
# ══════════════════════════════════════════════════════════════════════════════
PRESETS: dict[str, dict] = {
    "ISS Proximity Operations": {
        "ch_alt": 410, "ch_inc": 51.6, "ch_ecc": 0.001,
        "ch_raan": 0.0, "ch_argp": 0.0, "ch_ta": 0.0,
        "ch_mass": 12000, "ch_fuel": 300, "ch_isp": 315,
        "tg_alt": 411, "tg_inc": 51.6, "tg_ecc": 0.001,
        "tg_raan": 0.0, "tg_argp": 0.0, "tg_ta": 0.5,
        "time_limit_h": 6, "fuel_cap": 150, "cap_radius": 0.5,
        "strategy": "lambert", "use_j2": True,
        "kos_radius_km": 0.2,
        "description": ("ISS-altitude (410–411 km, i=51.6°) approach. "
                         "Deputy leads chief by 0.5° (~55 km). Near-field V-bar approach scenario."),
    },
    "Debris Characterisation": {
        "ch_alt": 600, "ch_inc": 97.8, "ch_ecc": 0.001,
        "ch_raan": 0.0, "ch_argp": 0.0, "ch_ta": 0.0,
        "ch_mass": 800, "ch_fuel": 200, "ch_isp": 300,
        "tg_alt": 601, "tg_inc": 97.8, "tg_ecc": 0.002,
        "tg_raan": 0.0, "tg_argp": 10.0, "tg_ta": 0.2,
        "time_limit_h": 12, "fuel_cap": 100, "cap_radius": 0.1,
        "strategy": "lambert", "use_j2": True,
        "kos_radius_km": 0.05,
        "description": ("SSO debris characterisation (600 km, i=97.8°). "
                         "Chaser inspects non-cooperative target from ~25 km. "
                         "Tests J2-perturbed relative motion accuracy."),
    },
    "Formation Flying — PCO": {
        "ch_alt": 550, "ch_inc": 28.5, "ch_ecc": 0.001,
        "ch_raan": 0.0, "ch_argp": 0.0, "ch_ta": 0.0,
        "ch_mass": 500, "ch_fuel": 100, "ch_isp": 315,
        "tg_alt": 550, "tg_inc": 28.5, "tg_ecc": 0.001,
        "tg_raan": 0.0, "tg_argp": 90.0, "tg_ta": 1.0,
        "time_limit_h": 24, "fuel_cap": 60, "cap_radius": 5.0,
        "strategy": "cw_two_impulse", "use_j2": False,
        "kos_radius_km": 0.5,
        "description": ("Projected Circular Orbit (PCO) formation at 550 km. "
                         "Demonstrates bounded relative orbit and drift-free NMC conditions. "
                         "Same altitude (δa=0) ensures no along-track drift."),
    },
    "High-Altitude Rendezvous (GTO)": {
        "ch_alt": 800, "ch_inc": 45.0, "ch_ecc": 0.001,
        "ch_raan": 30.0, "ch_argp": 0.0, "ch_ta": 0.0,
        "ch_mass": 2000, "ch_fuel": 500, "ch_isp": 320,
        "tg_alt": 850, "tg_inc": 45.5, "tg_ecc": 0.002,
        "tg_raan": 30.2, "tg_argp": 5.0, "tg_ta": 20.0,
        "time_limit_h": 36, "fuel_cap": 300, "cap_radius": 10.0,
        "strategy": "lambert", "use_j2": True,
        "kos_radius_km": 2.0,
        "description": ("Mid-LEO rendezvous (800–850 km) with non-negligible "
                         "inclination and RAAN differences. Lambert guidance; "
                         "J2 secular drift analysis is important for long-duration approach."),
    },
}

DEFAULT_PARAMS = {
    "ch_alt": 411, "ch_inc": 51.6, "ch_ecc": 0.001,
    "ch_raan": 0.0, "ch_argp": 0.0, "ch_ta": 0.0,
    "ch_mass": 12000, "ch_fuel": 300, "ch_isp": 315,
    "tg_alt": 411, "tg_inc": 51.6, "tg_ecc": 0.001,
    "tg_raan": 0.0, "tg_argp": 0.0, "tg_ta": 0.5,
    "time_limit_h": 6, "fuel_cap": 150, "cap_radius": 0.5,
    "strategy": "lambert", "use_j2": True,
    "kos_radius_km": 0.2,
}

for k, v in DEFAULT_PARAMS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
<div style="text-align:center;padding:6px 0 12px">
  <span style="font-size:11px;color:#8c959f;font-weight:700;
    text-transform:uppercase;letter-spacing:.12em">RPO Research Platform</span>
</div>""", unsafe_allow_html=True)

    st.markdown("### 📋 Scenarios")
    for pname, pdata in PRESETS.items():
        with st.expander(f"📌 {pname}"):
            st.caption(pdata["description"])
            if st.button(f"Load: {pname}", key=f"load_{pname}", width='stretch'):
                for k, v in pdata.items():
                    if k != "description":
                        st.session_state[k] = v
                st.session_state.pop("last_result", None)
                st.session_state.pop("rpo_traj", None)
                st.rerun()

    st.markdown("---")
    st.markdown("### 🔵 Chief (Target)")
    ch_alt  = st.slider("Altitude (km)",        300,  2000, key="ch_alt",  step=10)
    ch_inc  = st.slider("Inclination i (°)",      0.0, 110.0, key="ch_inc",  step=0.5)
    ch_ecc  = st.slider("Eccentricity e",        0.000, 0.30, key="ch_ecc",  step=0.001, format="%.3f")
    ch_raan = st.slider("RAAN Ω (°)",             0.0, 360.0, key="ch_raan", step=1.0)
    ch_argp = st.slider("Arg. perigee ω (°)",     0.0, 360.0, key="ch_argp", step=1.0)
    ch_ta   = st.slider("True anomaly ν (°)",     0.0, 360.0, key="ch_ta",   step=1.0)
    ch_mass = st.slider("Total mass (kg)",        200,  20000, key="ch_mass", step=100)
    ch_fuel = st.slider("Fuel mass (kg)",          20,   5000, key="ch_fuel", step=50)
    ch_isp  = st.slider("Isp (s)",               200,    500, key="ch_isp",  step=5)

    st.markdown("### 🟠 Deputy (Chaser)")
    tg_alt  = st.slider("Altitude (km)",        300,  2000, key="tg_alt",  step=10)
    tg_inc  = st.slider("Inclination i (°)",      0.0, 110.0, key="tg_inc",  step=0.5)
    tg_ecc  = st.slider("Eccentricity e",        0.000, 0.30, key="tg_ecc",  step=0.001, format="%.3f")
    tg_raan = st.slider("RAAN Ω (°)",             0.0, 360.0, key="tg_raan", step=1.0)
    tg_argp = st.slider("Arg. perigee ω (°)",     0.0, 360.0, key="tg_argp", step=1.0)
    tg_ta   = st.slider("True anomaly ν (°)",     0.0, 360.0, key="tg_ta",   step=1.0)

    st.markdown("### ⚙️ Mission")
    time_limit_h = st.slider("Time limit (h)",   1,   120, key="time_limit_h", step=1)
    fuel_cap     = st.slider("Fuel cap (kg)",    10,  2000, key="fuel_cap",     step=10)
    cap_radius   = st.slider("Capture radius (km)", 0.05, 20.0,
                              key="cap_radius", step=0.05, format="%.2f")
    kos_radius   = st.slider("Keep-out sphere (km)", 0.05, 10.0,
                              key="kos_radius_km", step=0.05, format="%.2f")

    strategy = st.radio("Guidance strategy",
                        ["lambert", "cw_two_impulse"],
                        format_func=lambda x: ("Lambert (long-range)"
                                               if x == "lambert"
                                               else "CW two-impulse (near-field)"),
                        key="strategy")
    use_j2 = st.checkbox("Enable J2 perturbation", key="use_j2")

    st.markdown("### 🔭 LVLH Propagation")
    lvlh_periods = st.slider("Propagation (orbital periods)", 0.5, 5.0,
                              value=2.0, step=0.5, key="lvlh_periods")
    lvlh_pts     = st.slider("Resolution (data points)", 200, 600, value=350, step=50,
                              key="lvlh_pts")

    st.markdown("---")
    run_btn   = st.button("🚀 Run Mission Optimiser", width='stretch')
    run_lvlh  = st.button("🔭 Compute LVLH Trajectory", width='stretch')

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<h1 style="margin:0;padding:0">🛸 RPO Research Platform</h1>
<p style="color:#57606a;font-size:12px;margin:3px 0 0 2px">
Orbital Rendezvous &amp; Proximity Operations · CW / Lambert / ROE / LVLH Analysis ·
<span style="color:#8250df;font-weight:700">University &amp; Graduate Level</span>
</p>
""", unsafe_allow_html=True)
st.markdown("---")

# ── Helper ─────────────────────────────────────────────────────────────────────
def build_spacecraft() -> Tuple[Optional[Spacecraft], Optional[Spacecraft], Optional[str]]:
    try:
        if ch_fuel >= ch_mass:
            return None, None, "Fuel mass must be < total mass"
        r1, v1 = coe_to_rv(R_EARTH + ch_alt, ch_ecc, ch_inc, ch_raan, ch_argp, ch_ta)
        r2, v2 = coe_to_rv(R_EARTH + tg_alt, tg_ecc, tg_inc, tg_raan, tg_argp, tg_ta)
        # In research app: deputy (chaser) is the maneuvering spacecraft
        deputy = Spacecraft.from_mass0("Deputy", r1, v1,
                                       mass0=float(ch_mass), fuel_mass=float(ch_fuel),
                                       isp_s=float(ch_isp))
        chief  = Spacecraft.from_mass0("Chief",  r2, v2,
                                       mass0=800.0, fuel_mass=0.0, isp_s=1.0)
        return deputy, chief, None
    except Exception as ex:
        return None, None, str(ex)

# ── Computation ─────────────────────────────────────────────────────────────────
_MAXITER = 80

if run_btn:
    dep, chf, err0 = build_spacecraft()
    if err0:
        st.error(f"Parameter error: {err0}")
    else:
        _prog  = st.progress(0.0, text="Initialising differential evolution…")
        _c1, _c2, _c3 = st.columns(3)
        _im = _c1.empty(); _cm = _c2.empty(); _bm = _c3.empty()
        with st.expander("Iteration log (last 15)", expanded=False):
            _log = st.empty()
        _im.metric("Iteration", f"0 / {_MAXITER}")
        _cm.metric("Convergence", "—")
        _bm.metric("Best score", "—")
        _cb: dict = {"n": 0, "logs": []}

        def _iter_cb(xk, convergence: float) -> bool:
            _cb["n"] += 1; n = _cb["n"]
            _prog.progress(min(1.0, n / _MAXITER),
                           text=f"DE Gen {n}/{_MAXITER} | "
                                f"bt={xk[0]/3600:.3f}h  TOF={xk[1]/3600:.3f}h")
            _im.metric("Iteration", f"{n} / {_MAXITER}")
            _cm.metric("Convergence", f"{convergence:.2e}")
            _cb["logs"].append(f"[{n:3d}] bt={xk[0]/3600:6.3f}h  "
                               f"tof={xk[1]/3600:6.3f}h  Δ={convergence:.2e}")
            if len(_cb["logs"]) > 15: _cb["logs"].pop(0)
            _log.code("\n".join(_cb["logs"]))
            return False

        t0 = time.time()
        best, _ = search_best_plan_optimized(
            dep, chf,
            time_limit_s=time_limit_h * 3600,
            fuel_cap_kg=float(fuel_cap),
            capture_radius_km=float(cap_radius),
            strategy=strategy,
            maxiter=_MAXITER,
            use_j2=use_j2,
            callback=_iter_cb,
        )
        elapsed = time.time() - t0
        _prog.progress(1.0, text=f"Done in {elapsed:.1f} s")
        st.session_state["last_result"]  = best
        st.session_state["last_elapsed"] = elapsed

if run_lvlh:
    dep, chf, err0 = build_spacecraft()
    if err0:
        st.error(f"Parameter error: {err0}")
    else:
        a_chief = R_EARTH + ch_alt
        T_orbit = 2 * math.pi * math.sqrt(a_chief**3 / MU_EARTH)
        t_span  = float(lvlh_periods) * T_orbit
        with st.spinner(f"Propagating {lvlh_pts} pts over {lvlh_periods:.1f} periods…"):
            traj = compute_rpo_trajectory(
                dep.r, dep.v, chf.r, chf.v,
                t_span_s=t_span,
                n_pts=int(lvlh_pts),
                use_j2=use_j2,
                max_step_s=30.0,
            )
        st.session_state["rpo_traj"]    = traj
        st.session_state["rpo_T_orbit"] = T_orbit

# ── Main tabs ─────────────────────────────────────────────────────────────────
(tab_opt, tab_lvlh, tab_roe, tab_safety, tab_form) = st.tabs([
    "🚀 Mission Optimiser",
    "🔭 LVLH / RPO Visualization",
    "📐 Relative Orbit Elements",
    "🛡️ Safety & Conjunction",
    "🌀 Formation Design",
])

# ══════════════════════════════════════════════════════════════════════════════
# Tab 1 — Mission Optimiser
# ══════════════════════════════════════════════════════════════════════════════
with tab_opt:
    dep0, chf0, _err = build_spacecraft()
    if _err:
        st.error(_err)
    else:
        init_sep = float(norm(chf0.r - dep0.r))
        phase, badge_cls, _ = rpo_phase(init_sep)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Initial separation", f"{init_sep:.2f} km")
        c2.metric("Deputy altitude",    f"{ch_alt} km")
        c3.metric("Chief altitude",     f"{tg_alt} km")
        c4.metric("RPO phase",
                  f"{phase}",
                  delta=f"Δalt={abs(tg_alt-ch_alt)} km")

    last = st.session_state.get("last_result")
    elapsed_r = st.session_state.get("last_elapsed", 0.0)

    if last is None:
        st.markdown("""
<div class="info-box" style="text-align:center;padding:30px">
<span style="font-size:32px">🛸</span><br><br>
<strong>Load a scenario and click "🚀 Run Mission Optimiser" in the sidebar.</strong><br>
<span style="font-size:11px;color:#57606a">
Differential evolution optimises (burn-time, TOF) over the selected guidance law.
Lambert uses Izzo's Lancaster–Blanchard solver; CW uses Hill STM back-propagation.
</span>
</div>""", unsafe_allow_html=True)
    else:
        bt_h, tof_h, burns, res = last

        if res.success:
            st.markdown(f"""
<div class="success-box">
✅ <strong>Rendezvous achieved</strong> at {pretty_seconds(res.intercept_time_s)}
· min range {res.min_range_km:.4f} km · ΔV {res.total_dv_kms*1000:.1f} m/s
· elapsed {elapsed_r:.1f} s
</div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="warn-box">
⚠️ <strong>Closest approach {res.min_range_km:.3f} km</strong>
— outside {cap_radius} km capture radius. Relax constraints or adjust scenario.
</div>""", unsafe_allow_html=True)

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Score",        f"{res.score:.1f}")
        m2.metric("Total ΔV",     f"{res.total_dv_kms*1000:.1f} m/s")
        m3.metric("Fuel used",    f"{res.fuel_used_kg:.2f} kg")
        m4.metric("Fuel left",    f"{ch_fuel - res.fuel_used_kg:.2f} kg")
        m5.metric("Wait time",    f"{bt_h:.4f} h")
        m6.metric("TOF",          f"{tof_h:.4f} h")

        st.markdown("#### Burn Sequence")
        rows = []
        for i, b in enumerate(burns, 1):
            dv_rsw_str = (f"R={b.dv[0]*1000:.2f} S={b.dv[1]*1000:.2f} W={b.dv[2]*1000:.2f} m/s"
                          if b.frame in ("RSW", "LVLH", "RTN", "VNB")
                          else f"X={b.dv[0]*1000:.2f} Y={b.dv[1]*1000:.2f} Z={b.dv[2]*1000:.2f} m/s")
            rows.append({
                "Burn": f"#{i}", "t (h)": f"{b.time_s/3600:.4f}",
                "Frame": b.frame, "|ΔV| (m/s)": f"{norm(b.dv)*1000:.3f}",
                "Components": dv_rsw_str, "Note": b.note,
            })
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

        # ECI 3D overview
        if dep0 and chf0:
            T_dep = 2*math.pi*math.sqrt((R_EARTH+ch_alt)**3/MU_EARTH)
            T_chf = 2*math.pi*math.sqrt((R_EARTH+tg_alt)**3/MU_EARTH)

            def _orbit_pts(sc, T, n=180):
                pts, r, v = [], sc.r.copy(), sc.v.copy()
                for _ in range(n):
                    pts.append(r.copy())
                    r, v = propagate_universal(r, v, T/n, use_j2=False)
                return np.array(pts)

            dp_pts = _orbit_pts(dep0, T_dep)
            cf_pts = _orbit_pts(chf0, T_chf)
            u3, v3 = np.mgrid[0:2*np.pi:30j, 0:np.pi:15j]
            xe = R_EARTH*np.cos(u3)*np.sin(v3)
            ye = R_EARTH*np.sin(u3)*np.sin(v3)
            ze = R_EARTH*np.cos(v3)

            fig_eci = go.Figure()
            fig_eci.add_trace(go.Surface(x=xe, y=ye, z=ze,
                colorscale=[[0,"#c8e6c9"],[1,"#81c784"]],
                showscale=False, opacity=0.7, hoverinfo="skip", name="Earth"))
            fig_eci.add_trace(go.Scatter3d(
                x=dp_pts[:,0], y=dp_pts[:,1], z=dp_pts[:,2],
                mode="lines", line=dict(color="#0969da",width=2), name="Deputy orbit"))
            fig_eci.add_trace(go.Scatter3d(
                x=cf_pts[:,0], y=cf_pts[:,1], z=cf_pts[:,2],
                mode="lines", line=dict(color="#f0883e",width=2), name="Chief orbit"))
            fig_eci.add_trace(go.Scatter3d(
                x=[dep0.r[0]], y=[dep0.r[1]], z=[dep0.r[2]],
                mode="markers+text", marker=dict(size=9, color="#0969da"),
                text=["Deputy t₀"], name="Deputy t₀"))
            fig_eci.add_trace(go.Scatter3d(
                x=[chf0.r[0]], y=[chf0.r[1]], z=[chf0.r[2]],
                mode="markers+text", marker=dict(size=9, color="#f0883e"),
                text=["Chief t₀"], name="Chief t₀"))
            if res.ch_traj is not None:
                ct = res.ch_traj[::max(1, len(res.ch_traj)//100)]
                fig_eci.add_trace(go.Scatter3d(
                    x=ct[:,0], y=ct[:,1], z=ct[:,2],
                    mode="lines", line=dict(color="#8250df",width=2,dash="dot"),
                    name="Transfer arc"))
            fig_eci.update_layout(
                scene=dict(bgcolor="#f6f8fa",
                           xaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                           yaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                           zaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                           aspectmode="data"),
                paper_bgcolor="#ffffff",
                legend=dict(font=dict(color="#57606a",size=11),
                            bgcolor="rgba(246,248,250,0.9)"),
                margin=dict(l=0,r=0,t=30,b=10), height=500,
                title=dict(text="ECI Frame — Orbital Overview", font=dict(size=13)))
            st.plotly_chart(fig_eci, width='stretch')

# ══════════════════════════════════════════════════════════════════════════════
# Tab 2 — LVLH / RPO Visualization
# ══════════════════════════════════════════════════════════════════════════════
with tab_lvlh:
    traj = st.session_state.get("rpo_traj")
    T_orb = st.session_state.get("rpo_T_orbit",
                                  2*math.pi*math.sqrt((R_EARTH+ch_alt)**3/MU_EARTH))

    if traj is None:
        st.markdown("""
<div class="info-box" style="padding:30px;text-align:center">
<strong>Click "🔭 Compute LVLH Trajectory" in the sidebar to generate the LVLH plots.</strong><br>
<span style="font-size:11px">
The LVLH (Local Vertical / Local Horizontal) frame is centred on the chief spacecraft.
It reveals the relative orbit geometry hidden by ECI representation.
</span>
</div>""", unsafe_allow_html=True)
    else:
        dr   = traj['dr_lvlh']   # [N,3]  columns: R, S, W
        dv   = traj['dv_lvlh']
        sep  = traj['sep']
        times = traj['times']
        t_h  = times / 3600.0

        n_orb = math.sqrt(MU_EARTH / (R_EARTH + ch_alt)**3)

        # ── CW analytical overlay ──────────────────────────────────────────
        x0_cw, y0_cw, z0_cw   = float(dr[0,0]), float(dr[0,1]), float(dr[0,2])
        xd0_cw, yd0_cw, zd0_cw = float(dv[0,0]), float(dv[0,1]), float(dv[0,2])
        x_cw, y_cw, z_cw = cw_analytical(x0_cw, y0_cw, z0_cw,
                                          xd0_cw, yd0_cw, zd0_cw,
                                          n_orb, times)

        # ── NMC reference orbit ────────────────────────────────────────────
        yd0_nmc = nmc_velocity(x0_cw, n_orb)
        x_nmc, y_nmc, z_nmc = cw_analytical(x0_cw, 0.0, z0_cw,
                                             0.0, yd0_nmc, 0.0,
                                             n_orb, times)

        # ── Phase classification ───────────────────────────────────────────
        init_sep_lv = float(sep[0])
        min_sep_lv  = float(np.min(sep))
        phase_now   = rpo_phase(init_sep_lv)[0]

        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("Initial sep. (LVLH)", f"{init_sep_lv:.3f} km")
        pm2.metric("Min separation",       f"{min_sep_lv:.4f} km")
        pm3.metric("RPO phase",            phase_now)
        pm4.metric("Prop. duration",       f"{float(lvlh_periods):.1f} periods")

        # ── 3D LVLH plot ───────────────────────────────────────────────────
        kos_km = float(kos_radius)
        xs_kos, ys_kos, zs_kos = _sphere_surface(kos_km, n=30)

        fig_3d = go.Figure()

        # Keep-out sphere (centred at chief = origin of LVLH)
        fig_3d.add_trace(go.Surface(
            x=ys_kos, y=xs_kos, z=zs_kos,   # S, R, W axes
            colorscale=[[0,"#ffebe9"],[1,"#ff8182"]],
            opacity=0.25, showscale=False, hoverinfo="skip",
            name="Keep-out sphere"))

        # True numerical relative motion
        fig_3d.add_trace(go.Scatter3d(
            x=dr[:,1], y=dr[:,0], z=dr[:,2],   # S, R, W
            mode="lines",
            line=dict(color=t_h, colorscale="Viridis", width=4,
                      cmin=t_h[0], cmax=t_h[-1]),
            name="True relative motion",
            hovertemplate="S=%{x:.2f} km<br>R=%{y:.2f} km<br>W=%{z:.2f} km<extra></extra>",
        ))

        # CW analytical solution
        fig_3d.add_trace(go.Scatter3d(
            x=y_cw, y=x_cw, z=z_cw,
            mode="lines",
            line=dict(color="#cf222e", width=2, dash="dash"),
            name="CW analytical (linear approx.)",
            opacity=0.7))

        # NMC reference orbit
        fig_3d.add_trace(go.Scatter3d(
            x=y_nmc, y=x_nmc, z=z_nmc,
            mode="lines",
            line=dict(color="#9a6700", width=2, dash="dot"),
            name="NMC reference (drift-free)",
            opacity=0.7))

        # Initial position marker
        fig_3d.add_trace(go.Scatter3d(
            x=[dr[0,1]], y=[dr[0,0]], z=[dr[0,2]],
            mode="markers+text",
            marker=dict(size=10, color="#0969da",
                        line=dict(color="#ffffff",width=2)),
            text=["Deputy t₀"], textposition="top center",
            name="Deputy initial pos."))

        # Chief at origin
        fig_3d.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[0],
            mode="markers+text",
            marker=dict(size=12, color="#f0883e", symbol="diamond"),
            text=["Chief (origin)"], textposition="bottom center",
            name="Chief"))

        fig_3d.update_layout(
            scene=dict(
                xaxis=dict(title="Along-track S (km)", gridcolor="#eaeef2"),
                yaxis=dict(title="Radial R (km)",      gridcolor="#eaeef2"),
                zaxis=dict(title="Cross-track W (km)", gridcolor="#eaeef2"),
                bgcolor="#f6f8fa",
                aspectmode="data",
            ),
            paper_bgcolor="#ffffff",
            legend=dict(font=dict(color="#57606a",size=11),
                        bgcolor="rgba(246,248,250,0.9)"),
            margin=dict(l=0,r=0,t=50,b=10), height=580,
            title=dict(
                text="LVLH Frame — Relative Motion (colour = mission time, red sphere = keep-out zone)",
                font=dict(size=13)),
        )
        st.plotly_chart(fig_3d, width='stretch')
        st.caption("LVLH convention: +S = along-track (prograde), +R = radial outward, +W = cross-track (orbit normal). Chief at origin.")

        # ── 2D LVLH projections ────────────────────────────────────────────
        fig_2d = make_subplots(
            rows=1, cols=3, shared_yaxes=False,
            subplot_titles=("R–S Plane (radial vs along-track)",
                            "S–W Plane (along-track vs cross-track)",
                            "R–W Plane (radial vs cross-track)"))

        plot_cfg = [
            (dr[:,1], dr[:,0], y_cw, x_cw, y_nmc, x_nmc, "Along-track S (km)", "Radial R (km)"),
            (dr[:,1], dr[:,2], y_cw, z_cw, y_nmc, z_nmc, "Along-track S (km)", "Cross-track W (km)"),
            (dr[:,0], dr[:,2], x_cw, z_cw, x_nmc, z_nmc, "Radial R (km)",      "Cross-track W (km)"),
        ]
        for ci, (xx, yy, xc, yc, xn, yn, xl, yl) in enumerate(plot_cfg, 1):
            # True motion
            fig_2d.add_trace(go.Scatter(
                x=xx, y=yy, mode="lines",
                line=dict(color="#0969da", width=2), name="True" if ci==1 else None,
                showlegend=(ci==1)), row=1, col=ci)
            # CW
            fig_2d.add_trace(go.Scatter(
                x=xc, y=yc, mode="lines",
                line=dict(color="#cf222e", width=1.5, dash="dash"),
                name="CW" if ci==1 else None, showlegend=(ci==1)), row=1, col=ci)
            # NMC
            fig_2d.add_trace(go.Scatter(
                x=xn, y=yn, mode="lines",
                line=dict(color="#9a6700", width=1.5, dash="dot"),
                name="NMC" if ci==1 else None, showlegend=(ci==1)), row=1, col=ci)
            # Initial position
            fig_2d.add_trace(go.Scatter(
                x=[xx[0]], y=[yy[0]], mode="markers",
                marker=dict(size=8, color="#0969da"), showlegend=False), row=1, col=ci)
            # Chief at origin
            fig_2d.add_trace(go.Scatter(
                x=[0], y=[0], mode="markers",
                marker=dict(size=10, color="#f0883e", symbol="diamond"),
                showlegend=False), row=1, col=ci)
            fig_2d.update_xaxes(title_text=xl, gridcolor="#eaeef2",
                                 zeroline=True, zerolinecolor="#d0d7de", row=1, col=ci)
            fig_2d.update_yaxes(title_text=yl, gridcolor="#eaeef2",
                                 zeroline=True, zerolinecolor="#d0d7de", row=1, col=ci)

        fig_2d.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#f6f8fa",
            font=dict(color="#57606a"), height=350,
            legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.1),
            margin=dict(l=60,r=20,t=50,b=60))
        st.plotly_chart(fig_2d, width='stretch')
        st.caption("Blue = true (J2-perturbed) · Red dashed = CW linear · Gold dotted = NMC drift-free reference")

        # ── Separation & approach rate time series ─────────────────────────
        fig_ts = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                               subplot_titles=("Separation distance (km)",
                                               "Approach rate (km/s)  [negative = closing]"))

        fig_ts.add_trace(go.Scatter(x=t_h, y=sep, mode="lines",
                                    line=dict(color="#0969da",width=2), name="Sep."),
                         row=1, col=1)
        fig_ts.add_hline(y=float(kos_radius), line_dash="dash", line_color="#cf222e",
                         annotation_text=f"KOS {kos_radius:.2f} km", row=1, col=1)

        dt_ts = times[1] - times[0]
        app_rate = np.concatenate([[0.0], np.diff(sep) / dt_ts])
        fig_ts.add_trace(go.Scatter(x=t_h, y=app_rate, mode="lines",
                                    line=dict(color="#f0883e",width=2), name="Approach rate"),
                         row=2, col=1)
        fig_ts.add_hline(y=0, line_dash="solid", line_color="#d0d7de", row=2, col=1)

        fig_ts.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#f6f8fa",
                             font=dict(color="#57606a"), height=380,
                             showlegend=False, margin=dict(l=70,r=20,t=50,b=40))
        fig_ts.update_xaxes(title_text="Time (h)", gridcolor="#eaeef2", row=2, col=1)
        for r in [1, 2]:
            fig_ts.update_yaxes(gridcolor="#eaeef2", row=r, col=1)
        st.plotly_chart(fig_ts, width='stretch')

# ══════════════════════════════════════════════════════════════════════════════
# Tab 3 — Relative Orbit Elements (ROE)
# ══════════════════════════════════════════════════════════════════════════════
with tab_roe:
    dep_r, chf_r, _err_r = build_spacecraft()
    if _err_r:
        st.error(_err_r)
    else:
        a_c = R_EARTH + ch_alt
        n_r = math.sqrt(MU_EARTH / a_c**3)
        T_r = 2 * math.pi / n_r

        # Compute ROE
        roe0 = compute_roe(
            a_c, ch_ecc,
            math.radians(ch_inc), math.radians(ch_raan),
            math.radians(ch_argp), math.radians(ch_ta),
            R_EARTH + tg_alt, tg_ecc,
            math.radians(tg_inc), math.radians(tg_raan),
            math.radians(tg_argp), math.radians(tg_ta),
        )
        geo = roe_geometry(roe0, a_c)

        st.markdown("### Quasi-Nonsingular Relative Orbit Elements (D'Amico 2010)")
        st.markdown("""<div class="info-box">
ROE parameterise relative motion as corrections to chief orbital elements.
They are particularly powerful because they linearise naturally under J2 and separate
the relative orbit geometry from the chief's absolute orbit.
</div>""", unsafe_allow_html=True)

        # ROE display
        r1, r2, r3 = st.columns(3)
        r1.metric("δa (rel. semi-major axis)", f"{roe0[0]:.6f}",
                  help="δa = (a_d − a_c)/a_c. Non-zero → along-track drift.")
        r2.metric("δλ (rel. mean longitude)", f"{roe0[1]:.6f}",
                  help="Along-track phase offset + RAAN·cos(i) correction.")
        r3.metric("Drift/orbit",
                  f"{geo['drift_km_orbit']*1000:.2f} m/orbit" if abs(geo['drift_km_orbit']) < 10
                  else f"{geo['drift_km_orbit']:.3f} km/orbit")

        r4, r5, r6 = st.columns(3)
        r4.metric("δeₓ  (eccentricity x)",  f"{roe0[2]:.6f}")
        r5.metric("δeᵧ  (eccentricity y)",  f"{roe0[3]:.6f}")
        r6.metric("|δe| (rel. ecc. vector)", f"{geo['de']:.6f}")

        r7, r8, r9 = st.columns(3)
        r7.metric("δiₓ  (inclination x)",   f"{roe0[4]:.6f}")
        r8.metric("δiᵧ  (inclination y)",   f"{roe0[5]:.6f}")
        r9.metric("|δi| (rel. inc. vector)", f"{geo['di']:.6f}")

        st.markdown("---")
        st.markdown("#### LVLH Motion Amplitudes (circular orbit approximation)")
        ga1, ga2, ga3 = st.columns(3)
        ga1.metric("Radial amplitude A_R",       f"{geo['A_R_km']*1000:.1f} m")
        ga2.metric("Along-track amplitude A_S",  f"{geo['A_S_km']*1000:.1f} m")
        ga3.metric("Cross-track amplitude A_W",  f"{geo['A_W_km']*1000:.1f} m")

        ga4, ga5 = st.columns(2)
        ga4.metric("Phase angle of δe (argp offset)", f"{geo['phase_de_deg']:.2f}°")
        ga5.metric("Phase angle of δi (RAAN/inc)",    f"{geo['phase_di_deg']:.2f}°")

        st.markdown(f"""
<div class="rpo-card">
<h4>Relative orbit geometry interpretation</h4>
<p>
• <code>|δe| = {geo['de']:.6f}</code> → radial semi-axis ≈ <strong>{geo['A_R_km']*1000:.1f} m</strong>,
  along-track semi-axis ≈ <strong>{geo['A_S_km']*1000:.1f} m</strong> (2× radial for drift-free CW ellipse)<br>
• <code>|δi| = {geo['di']:.6f}</code> → cross-track amplitude ≈ <strong>{geo['A_W_km']*1000:.1f} m</strong><br>
• Along-track drift: <strong>{geo['drift_km_orbit']*1000:.2f} m/orbit</strong>
  {'⚠️ non-zero δa — formation will drift' if abs(roe0[0]) > 1e-6 else '✅ δa ≈ 0 — no secular drift'}<br>
• Phase between δe and δi: <strong>{abs(geo['phase_de_deg'] - geo['phase_di_deg']):.1f}°</strong>
  {'(orthogonal → PCO geometry)' if abs(abs(geo['phase_de_deg'] - geo['phase_di_deg']) - 90) < 20 else ''}
</p>
</div>""", unsafe_allow_html=True)

        # ── J2 secular ROE propagation ─────────────────────────────────────
        st.markdown("---")
        st.markdown("#### J2 Secular ROE Propagation (König 2018)")
        tau_max_h = st.slider("Propagation horizon (h)", 1, 120, value=24, step=1)
        tau_arr   = np.linspace(0, tau_max_h * 3600, 200)
        roe_hist  = np.array([j2_roe_propagate(roe0, a_c, ch_ecc,
                                                math.radians(ch_inc), t)
                               for t in tau_arr])

        fig_roe = make_subplots(
            rows=2, cols=2,
            subplot_titles=("Along-track δλ (phase drift)",
                            "Eccentricity vector (δeₓ, δeᵧ) — apsidal precession",
                            "Inclination vector (δiₓ, δiᵧ)",
                            "Eccentricity vector magnitude |δe|"),
        )
        t_roe_h = tau_arr / 3600

        fig_roe.add_trace(go.Scatter(x=t_roe_h, y=roe_hist[:,1],
                                     mode="lines", line=dict(color="#0969da",width=2),
                                     name="δλ"), row=1, col=1)
        fig_roe.add_trace(go.Scatter(x=roe_hist[:,2], y=roe_hist[:,3],
                                     mode="lines",
                                     line=dict(color="#8250df",width=2),
                                     name="δe vector",
                                     hovertemplate="δeₓ=%{x:.5f}<br>δeᵧ=%{y:.5f}"),
                          row=1, col=2)
        # Marker at t=0
        fig_roe.add_trace(go.Scatter(x=[roe_hist[0,2]], y=[roe_hist[0,3]],
                                     mode="markers",
                                     marker=dict(size=10,color="#cf222e"),
                                     name="t=0", showlegend=False), row=1, col=2)
        fig_roe.add_trace(go.Scatter(x=roe_hist[:,4], y=roe_hist[:,5],
                                     mode="lines",
                                     line=dict(color="#1a7f37",width=2),
                                     name="δi vector"), row=2, col=1)
        de_hist = np.sqrt(roe_hist[:,2]**2 + roe_hist[:,3]**2)
        fig_roe.add_trace(go.Scatter(x=t_roe_h, y=de_hist,
                                     mode="lines", line=dict(color="#f0883e",width=2),
                                     name="|δe|"), row=2, col=2)
        fig_roe.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#f6f8fa",
                              font=dict(color="#57606a"), height=520,
                              legend=dict(orientation="h", y=-0.05),
                              margin=dict(l=60,r=20,t=50,b=50))
        for r, c in [(1,1),(1,2),(2,1),(2,2)]:
            fig_roe.update_xaxes(gridcolor="#eaeef2", row=r, col=c)
            fig_roe.update_yaxes(gridcolor="#eaeef2", row=r, col=c)
        fig_roe.update_xaxes(title_text="Time (h)", row=2, col=1)
        fig_roe.update_xaxes(title_text="Time (h)", row=2, col=2)
        fig_roe.update_xaxes(title_text="δeₓ", row=1, col=2)
        fig_roe.update_xaxes(title_text="δiₓ", row=2, col=1)
        st.plotly_chart(fig_roe, width='stretch')

        # ── GVE B-matrix ───────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### GVE B-matrix — Impulsive ΔV → ΔROE Mapping")
        st.markdown("""
<div class="rpo-card">
<h4>Gauss Variational Equations (circular orbit)</h4>
<p>
For a circular reference orbit at mean argument of latitude <code>u</code>,
an impulsive burn <code>ΔV = [ΔV_R, ΔV_S, ΔV_W]</code> changes the scaled ROE by:
</p>
<p style="font-family:'JetBrains Mono',monospace;font-size:12px">
Δ(a·δoe) = (1/n) · B(u) · ΔV
</p>
</div>""", unsafe_allow_html=True)

        u_burn_deg = st.slider("Maneuver arg. of latitude u (°)", 0.0, 360.0, 90.0, step=5.0)
        dv_r = st.number_input("ΔV_R (m/s)", value=0.0, step=0.1)
        dv_s = st.number_input("ΔV_S (m/s)", value=1.0, step=0.1)
        dv_w = st.number_input("ΔV_W (m/s)", value=0.0, step=0.1)

        B = b_matrix_circular(a_c, math.radians(u_burn_deg))
        dv_vec_kms = np.array([dv_r, dv_s, dv_w]) / 1000.0  # m/s → km/s
        delta_aroe = B @ dv_vec_kms / n_r               # Δ(a·δoe) in km
        delta_roe  = delta_aroe / a_c                   # dimensionless ΔROE

        lbl = ["δa", "δλ", "δeₓ", "δeᵧ", "δiₓ", "δiᵧ"]
        rows_b = [{"ROE element": lbl[i],
                   "Δ(a·δoe) [m]": f"{delta_aroe[i]*1000:.4f}",
                   "Δ(δoe) [1e-6]": f"{delta_roe[i]*1e6:.3f}"}
                  for i in range(6)]
        st.dataframe(pd.DataFrame(rows_b), width='stretch', hide_index=True)
        st.caption(f"B-matrix at u = {u_burn_deg:.0f}°.  Impulse: "
                   f"ΔV_R={dv_r:.1f} ΔV_S={dv_s:.1f} ΔV_W={dv_w:.1f} m/s")

# ══════════════════════════════════════════════════════════════════════════════
# Tab 4 — Safety & Conjunction Analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab_safety:
    st.markdown("### RPO Safety & Conjunction Analysis")

    traj_s = st.session_state.get("rpo_traj")
    dep_s, chf_s, _err_s = build_spacecraft()

    if _err_s:
        st.error(_err_s)
    elif traj_s is None:
        st.markdown('<div class="info-box">Click "🔭 Compute LVLH Trajectory" first.</div>',
                    unsafe_allow_html=True)
    else:
        metrics = separation_analysis(traj_s)
        sep_s   = traj_s['sep']
        times_s = traj_s['times']
        t_h_s   = times_s / 3600.0

        kos_km_s = float(kos_radius)
        in_kos = sep_s < kos_km_s
        kos_enters = int(np.sum(np.diff(in_kos.astype(int)) > 0))
        kos_time_s = float(np.sum(in_kos)) * float(times_s[1] - times_s[0])

        # ── Safety summary ─────────────────────────────────────────────────
        col_s = "success-box" if metrics['min_sep_km'] > kos_km_s else "error-box"
        safe  = metrics['min_sep_km'] > kos_km_s
        st.markdown(f"""
<div class="{col_s}">
{'✅ KOS not violated — passively safe trajectory' if safe else
 f'🚨 KOS violated! Min separation {metrics["min_sep_km"]*1000:.0f} m < keep-out {kos_km_s*1000:.0f} m'}
· Time inside KOS: {kos_time_s:.0f} s · Entries into KOS: {kos_enters}
</div>""", unsafe_allow_html=True)

        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("Min separation",      f"{metrics['min_sep_km']*1000:.1f} m")
        sm2.metric("TCA (time of CA)",    f"{metrics['tca_s']/3600:.4f} h")
        sm3.metric("Approach rate at TCA",f"{metrics['approach_rate_kmps']*1000:.3f} m/s")
        sm4.metric("Rel. speed at TCA",   f"{metrics['rel_speed_tca_ms']:.3f} m/s")

        # ── Minimum separation over time ───────────────────────────────────
        fig_safe = go.Figure()
        fig_safe.add_trace(go.Scatter(
            x=t_h_s, y=sep_s * 1000,   # convert to metres
            mode="lines", line=dict(color="#0969da",width=2), name="Separation"))
        fig_safe.add_hline(y=kos_km_s * 1000,
                           line_dash="dash", line_color="#cf222e",
                           annotation_text=f"Keep-out {kos_km_s*1000:.0f} m")
        # Shade KOS violations
        if np.any(in_kos):
            idx_kos = np.where(in_kos)[0]
            for start_i in idx_kos[np.concatenate([[True], np.diff(idx_kos) > 1])]:
                end_i = start_i
                while end_i < len(idx_kos)-1 and idx_kos[list(idx_kos).index(end_i)+1] == end_i+1:
                    end_i += 1
                fig_safe.add_vrect(
                    x0=t_h_s[start_i], x1=t_h_s[min(end_i, len(t_h_s)-1)],
                    fillcolor="#ffebe9", opacity=0.5, line_width=0)
        fig_safe.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#f6f8fa",
            xaxis=dict(title="Time (h)", gridcolor="#eaeef2"),
            yaxis=dict(title="Separation (m)", gridcolor="#eaeef2"),
            height=320, font=dict(color="#57606a"),
            margin=dict(l=70,r=20,t=40,b=50),
            title=dict(text="Separation distance vs time — red zone = KOS violation",
                       font=dict(size=12)))
        st.plotly_chart(fig_safe, width='stretch')

        # ── Approach rate ──────────────────────────────────────────────────
        fig_rate = go.Figure()
        fig_rate.add_trace(go.Scatter(
            x=t_h_s, y=metrics['approach_rates'] * 1000,  # km/s → m/s
            mode="lines", line=dict(color="#f0883e",width=2),
            name="Approach rate (m/s)"))
        fig_rate.add_hline(y=0, line_color="#d0d7de")
        fig_rate.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#f6f8fa",
            xaxis=dict(title="Time (h)", gridcolor="#eaeef2"),
            yaxis=dict(title="Approach rate (m/s)  [negative = closing]",
                       gridcolor="#eaeef2"),
            height=260, font=dict(color="#57606a"),
            margin=dict(l=70,r=20,t=30,b=50),
            title=dict(text="Approach rate (negative = closing)", font=dict(size=12)))
        st.plotly_chart(fig_rate, width='stretch')

        # ── Phase analysis ─────────────────────────────────────────────────
        st.markdown("#### RPO Phase Characterisation")
        phase_boundaries = [100.0, 5.0, 0.1, 0.0]
        phase_names = ["Far Field (>100 km)", "Mid-range (5–100 km)",
                       "Close Proximity (100 m–5 km)", "Terminal (<100 m)"]
        phase_colors = ["#fff8c5", "#ddf4ff", "#dafbe1", "#ffebe9"]
        rows_phase = []
        for pn, pb_lo, pb_hi, pc in zip(
                phase_names,
                [100, 5, 0.1, 0],
                [1e9, 100, 5, 0.1],
                ["Far Field", "Mid-range", "Close Prox.", "Terminal"]):
            mask  = (sep_s >= pb_lo) & (sep_s < pb_hi)
            t_pct = float(np.sum(mask)) / max(len(sep_s), 1) * 100
            rows_phase.append({
                "Phase": pc,
                "Range": f"{pb_lo}–{pb_hi if pb_hi < 1e9 else '∞'} km",
                "Time in phase (%)": f"{t_pct:.1f}%",
                "Min sep in phase (m)": (f"{np.min(sep_s[mask])*1000:.1f}"
                                          if np.any(mask) else "—"),
            })
        st.dataframe(pd.DataFrame(rows_phase), width='stretch', hide_index=True)

        # ── Safety recommendations ─────────────────────────────────────────
        st.markdown("#### Safety Assessment")
        min_s_m = metrics['min_sep_km'] * 1000
        recs = []
        if not safe:
            recs.append(f"🚨 **KOS violation detected** — minimum separation {min_s_m:.0f} m. "
                        "Consider increasing approach TOF, re-planning trajectory, or enlarging approach corridor.")
        if abs(metrics['approach_rate_kmps']) * 1000 > 1.0:
            recs.append(f"⚠️ **High approach rate** at TCA: "
                        f"{abs(metrics['approach_rate_kmps'])*1000:.2f} m/s. "
                        "Terminal guidance recommended for final approach phase.")
        if roe0[0] > 1e-5:
            recs.append("⚠️ **Non-zero δa** — along-track drift detected. "
                        "Formation will drift unless δa is corrected.")
        if not recs:
            recs.append("✅ No safety concerns identified for this trajectory segment.")
        for r in recs:
            st.markdown(f'<div class="{"error-box" if "🚨" in r else "warn-box" if "⚠️" in r else "success-box"}">'
                        f'{r}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Tab 5 — Formation Design
# ══════════════════════════════════════════════════════════════════════════════
with tab_form:
    st.markdown("### Formation Design — ROE-based Relative Orbit Configuration")
    st.markdown("""<div class="info-box">
Design a target relative orbit geometry by specifying the desired ROE,
then compute the required deputy orbital elements and the initial LVLH state.
The simulator uses a circular reference orbit approximation valid for e ≲ 0.01.
</div>""", unsafe_allow_html=True)

    dep_f, chf_f, _err_f = build_spacecraft()
    if _err_f:
        st.error(_err_f)
    else:
        a_c_f = R_EARTH + ch_alt
        n_c_f = math.sqrt(MU_EARTH / a_c_f**3)
        T_c_f = 2 * math.pi / n_c_f

        st.markdown("#### Target ROE Configuration")
        fcol1, fcol2 = st.columns(2)
        with fcol1:
            target_da     = st.number_input("δa (rel. semi-major axis, ×10⁻⁶)",
                                            value=0.0, step=0.1,
                                            help="Non-zero → along-track drift. Set to 0 for formation keeping.") * 1e-6
            target_de     = st.number_input("Rel. eccentricity |δe| (×10⁻⁶)",
                                            value=100.0, step=10.0,
                                            help="Controls radial amplitude = a·|δe|") * 1e-6
            target_phase_e = st.slider("Phase angle of δe (°)", 0, 360, 0, step=5,
                                       help="Orientation of relative eccentricity vector")
        with fcol2:
            target_dl     = st.number_input("δλ (mean longitude offset, ×10⁻³)",
                                            value=1.0, step=0.1,
                                            help="Along-track phase offset") * 1e-3
            target_di     = st.number_input("Rel. inclination |δi| (×10⁻⁶)",
                                            value=80.0, step=10.0,
                                            help="Controls cross-track amplitude = a·|δi|") * 1e-6
            target_phase_i = st.slider("Phase angle of δi (°)", 0, 360, 90, step=5,
                                       help="Orientation of relative inclination vector")

        target_dex = target_de * math.cos(math.radians(target_phase_e))
        target_dey = target_de * math.sin(math.radians(target_phase_e))
        target_dix = target_di * math.cos(math.radians(target_phase_i))
        target_diy = target_di * math.sin(math.radians(target_phase_i))
        target_roe = np.array([target_da, target_dl,
                                target_dex, target_dey, target_dix, target_diy])

        geo_f = roe_geometry(target_roe, a_c_f)

        st.markdown("---")
        st.markdown("#### Resulting Relative Orbit Geometry")
        fg1, fg2, fg3, fg4 = st.columns(4)
        fg1.metric("Radial amplitude A_R",      f"{geo_f['A_R_km']*1000:.1f} m")
        fg2.metric("Along-track amplitude A_S", f"{geo_f['A_S_km']*1000:.1f} m")
        fg3.metric("Cross-track amplitude A_W", f"{geo_f['A_W_km']*1000:.1f} m")
        fg4.metric("Drift/orbit",
                   f"{geo_f['drift_km_orbit']*1000:.2f} m/orbit")

        # Classify formation type
        pc_check = abs(abs(target_phase_e - target_phase_i) - 90) < 20
        drift_ok = abs(target_da) < 1e-7
        if drift_ok and pc_check and abs(target_de - target_di) < target_de * 0.1:
            form_type = "Projected Circular Orbit (PCO)"
            form_desc = ("|δe| ≈ |δi| with 90° phase separation → circular projection "
                         "in R-S and W-S planes. Passively safe bounding ellipse.")
        elif drift_ok and target_di < 1e-7:
            form_type = "In-Plane Formation (no cross-track)"
            form_desc = "δi ≈ 0 → motion confined to R-S plane. Classic CW ellipse."
        elif drift_ok:
            form_type = "General Bounded Elliptic Formation"
            form_desc = "δa = 0 (no drift), arbitrary δe and δi orientation."
        else:
            form_type = "Drifting Formation (δa ≠ 0)"
            form_desc = "Along-track drift present. Station-keeping manoeuvres required."

        st.markdown(f"""
<div class="rpo-card">
<h4>Formation type: {form_type}</h4>
<p>{form_desc}</p>
<p>
J2 invariance: {'⚠️ Additional δa correction needed for J2-invariant formation.' if not drift_ok else '✅ δa = 0 (Keplerian drift-free). J2 apsidal precession will rotate δe-vector.'}
</p>
</div>""", unsafe_allow_html=True)

        # ── Synthetic LVLH visualization of target formation ───────────────
        st.markdown("#### Formation Orbit Preview (CW analytical, 3 periods)")
        t_form = np.linspace(0, 3 * T_c_f, 400)

        # Initial conditions from ROE
        # For circular reference: x = R = a·|δe|·cos(θ), y = S = -2a·|δe|·sin(θ) + a·δλ
        # At t=0, θ = phase_e
        phase_e_rad = math.radians(target_phase_e)
        x0_f = a_c_f * target_de * math.cos(phase_e_rad)
        y0_f = a_c_f * target_dl - 2 * a_c_f * target_de * math.sin(phase_e_rad)
        z0_f = a_c_f * target_di * math.cos(math.radians(target_phase_i))
        # Drift-free velocities (NMC condition + eccentricity terms)
        xd0_f = a_c_f * target_de * n_c_f * math.sin(phase_e_rad)
        yd0_f = -2 * a_c_f * target_de * n_c_f * math.cos(phase_e_rad) - 1.5 * n_c_f * a_c_f * target_da
        zd0_f = -a_c_f * target_di * n_c_f * math.sin(math.radians(target_phase_i))

        xf, yf, zf = cw_analytical(x0_f, y0_f, z0_f, xd0_f, yd0_f, zd0_f, n_c_f, t_form)

        fig_form = make_subplots(
            rows=1, cols=2,
            specs=[[{"type":"scatter3d"}, {"type":"scatter"}]],
            subplot_titles=("3D LVLH Formation Orbit", "R–S Projection (V-bar / R-bar)"))

        fig_form.add_trace(go.Scatter3d(
            x=yf, y=xf, z=zf,  # S, R, W
            mode="lines",
            line=dict(color="#8250df", width=4),
            name="Formation orbit"),
            row=1, col=1)
        fig_form.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[0],
            mode="markers",
            marker=dict(size=12, color="#f0883e", symbol="diamond"),
            name="Chief"), row=1, col=1)
        fig_form.add_trace(go.Scatter3d(
            x=[yf[0]], y=[xf[0]], z=[zf[0]],
            mode="markers",
            marker=dict(size=8, color="#0969da"), name="t₀"),
            row=1, col=1)

        fig_form.add_trace(go.Scatter(
            x=yf, y=xf, mode="lines",
            line=dict(color="#8250df", width=2), name="R-S plane"),
            row=1, col=2)
        fig_form.add_trace(go.Scatter(
            x=[0], y=[0], mode="markers",
            marker=dict(size=10, color="#f0883e", symbol="diamond"),
            showlegend=False), row=1, col=2)

        fig_form.update_layout(
            paper_bgcolor="#ffffff", height=420,
            font=dict(color="#57606a"),
            margin=dict(l=20,r=20,t=50,b=20))
        fig_form.update_scenes(
            xaxis_title="S (km)", yaxis_title="R (km)", zaxis_title="W (km)",
            bgcolor="#f6f8fa")
        fig_form.update_xaxes(title_text="Along-track S (km)",
                               gridcolor="#eaeef2", row=1, col=2)
        fig_form.update_yaxes(title_text="Radial R (km)",
                               gridcolor="#eaeef2", row=1, col=2)
        st.plotly_chart(fig_form, width='stretch')

        # ── Required maneuver to reach target ROE ─────────────────────────
        st.markdown("---")
        st.markdown("#### Required Maneuver: Current → Target ROE")
        roe_curr = compute_roe(
            a_c_f, ch_ecc,
            math.radians(ch_inc), math.radians(ch_raan),
            math.radians(ch_argp), math.radians(ch_ta),
            R_EARTH + tg_alt, tg_ecc,
            math.radians(tg_inc), math.radians(tg_raan),
            math.radians(tg_argp), math.radians(tg_ta),
        )
        delta_roe_req = target_roe - roe_curr

        u_man_deg = st.slider("Maneuver arg. of latitude u (°)", 0, 360, 0, step=5)
        B_man = b_matrix_circular(a_c_f, math.radians(u_man_deg))
        # Minimum-norm ΔV solution: ΔV = B^+ · n · Δ(a·δoe)
        delta_aroe_req = delta_roe_req * a_c_f   # [km]
        dv_required_kms = np.linalg.lstsq(B_man / n_c_f, delta_aroe_req, rcond=None)[0]

        mbc1, mbc2 = st.columns(2)
        with mbc1:
            lbl = ["δa", "δλ", "δeₓ", "δeᵧ", "δiₓ", "δiᵧ"]
            rows_d = [{"ROE": lbl[i],
                       "Current": f"{roe_curr[i]*1e6:.3f} ×10⁻⁶",
                       "Target":  f"{target_roe[i]*1e6:.3f} ×10⁻⁶",
                       "Δ(δoe)":  f"{delta_roe_req[i]*1e6:.3f} ×10⁻⁶"}
                      for i in range(6)]
            st.dataframe(pd.DataFrame(rows_d), width='stretch', hide_index=True)
        with mbc2:
            st.markdown(f"""
<div class="rpo-card">
<h4>Single-impulse ΔV estimate</h4>
<p>
Minimum-norm solution at u = {u_man_deg}°:<br>
ΔV_R = <code>{dv_required_kms[0]*1000:.3f} m/s</code><br>
ΔV_S = <code>{dv_required_kms[1]*1000:.3f} m/s</code><br>
ΔV_W = <code>{dv_required_kms[2]*1000:.3f} m/s</code><br>
|ΔV| = <code>{norm(dv_required_kms)*1000:.3f} m/s</code><br>
<br>
<em>Note: this is a linearised estimate valid for circular reference orbits.
A full two-impulse reconfiguration requires optimisation of the
maneuver times and angles (König 2018, Sec. 4).</em>
</p>
</div>""", unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#8c959f;font-size:11px;padding:6px 0">
RPO Research Platform · Quasi-nonsingular ROE (D'Amico 2010) ·
J2 secular STM (König, Guffanti, D'Amico 2018) ·
CW / Lambert / GVE · scipy DE optimisation ·
Built with Streamlit &amp; Plotly
</div>""", unsafe_allow_html=True)
