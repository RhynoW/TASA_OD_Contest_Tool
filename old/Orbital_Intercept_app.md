# Orbital_Intercept_app.py — Bilingual STEM Education App

**Audience:** High-school physics / STEM courses  
**Language:** 中文 ↔ English (runtime toggle)  
**Framework:** Streamlit  
**Physics engine:** `gmat_style_intercept_sim_v4.py`

---

## Launch

```bash
streamlit run Orbital_Intercept_app.py
```

---

## Interface overview

The app opens on five sub-tabs sharing a single sidebar. Run the optimiser once from the sidebar; all tabs update automatically.

```
Sidebar
  ├── Language toggle (中文 / English)
  ├── Preset scenarios
  ├── Chaser parameters
  ├── Target parameters
  ├── Mission constraints
  ├── Guidance strategy
  └── 🚀 Run Optimisation button

Main area
  ├── 📊 Full Results
  ├── 🌍 3D Orbit
  ├── 📈 Flight History
  ├── 📋 Mission Analysis
  └── 📚 Classroom
```

---

## Sidebar controls

### Preset scenarios

Four one-click presets load a physically meaningful configuration. The sidebar also accepts manual parameter entry.

### Chaser (追蹤星) parameters

| Control | Range | Description |
|---|---|---|
| Altitude | 300 – 1000 km | Circular orbit altitude |
| Fuel mass | 20 – 500 kg | Initial propellant load |
| Total mass | 200 – 2000 kg | Wet mass at mission start |
| Isp | 200 – 450 s | Specific impulse |
| *(Advanced expander)* | | Inclination, eccentricity, RAAN, Arg. of perigee, True anomaly |

### Target (目標星) parameters

| Control | Range | Description |
|---|---|---|
| Altitude | 300 – 1200 km | Circular orbit altitude |
| Phase angle | 0 – 360 ° | True anomaly offset from chaser |
| *(Advanced expander)* | | Inclination, eccentricity, RAAN, Arg. of perigee |

### Mission constraints

| Control | Range | Description |
|---|---|---|
| Time limit | 6 – 120 h | Maximum mission duration |
| Fuel budget | 10 – 300 kg | Optimiser fuel cap (separate from physical limit) |
| Capture radius | 1 – 50 km | Success sphere radius |

### Guidance strategy

| Option | Description |
|---|---|
| 🌐 Lambert | Long-range precise two-impulse transfer (Izzo solver) |
| 📐 CW two-impulse | Near-field linear CW rendezvous (RSW frame) |

Optionally enable **J2 perturbation** for higher-fidelity trajectory display.

---

## Sub-tab details

### 📊 Full Results

Displays key mission metrics as styled cards:

- Total ΔV (km/s)
- Fuel consumed (kg)
- Intercept time
- Minimum separation (km)
- Optimiser score

Shows the burn sequence table (time, ΔV magnitude, RSW components for each burn).

### 🌍 3D Orbit

**ECI 3D view (top)**

Interactive Plotly globe showing:
- Earth sphere
- Full chaser and target orbital rings
- Intercept trajectory path (dotted amber)
- Animated spacecraft markers with trail + real-time separation line
- Play / Pause button and timeline slider

**LVLH relative motion view (bottom)**

Centred on the chaser; shows the target's relative trajectory:

- **R-S plane** (left): radial vs along-track — the "football orbit" shape characteristic of CW motion. Equal-axis scaling preserves the ellipse geometry.
- **Separation vs time** (right top): `|Δr|` km over the mission.
- **Cross-track W vs time** (right bottom): out-of-plane component.

> The RSW basis is computed from the chaser's state at t = 0 (frozen-frame). This is accurate when the chaser orbit changes slowly compared to the mission duration — a valid approximation for HS educational purposes.

Axis convention: R = radial (+away from Earth), S = along-track (prograde), W = cross-track (orbit normal).

### 📈 Flight History

Three stacked time-series charts:
- Separation distance (km) with capture radius line
- Relative speed (km/s)
- Fuel remaining (kg)

Burn times are marked with annotated vertical lines.

### 📋 Mission Analysis

Three analysis cards:
1. **Orbital geometry** — plane separation, semi-major axis difference, Hohmann ΔV estimate
2. **ΔV budget** — physical Tsiolkovsky limit vs actual expenditure
3. **Strategy rationale** — guidance method selection guidance based on current orbital parameters

Burn sequence explanation with per-burn descriptions.

### 📚 Classroom

Bilingual educational content. Select a topic from the dropdown:

| Topic | Content |
|---|---|
| 🏛️ Keplerian Elements | Six classical orbital elements with interactive visualiser |
| ⚡ Rocket Equation | Tsiolkovsky equation with live ΔV calculator |
| 🔁 Hohmann Transfer | Two-impulse coplanar transfer; calculator with Δa input |
| 📐 CW Relative Motion | Clohessy-Wiltshire equations; NMC drift-free condition |
| 🌐 Lambert's Problem | Boundary-value problem statement; connection to this app |
| 🌍 J2 Perturbation | Nodal regression and apsidal precession rates; live calculator |
| 🎯 Differential Evolution | Metaheuristic global optimisation; why it suits this problem |

Each topic has a bilingual main explanation and an **Advanced Content** expander for teachers or gifted students with derivations and deeper context.

---

## Bilingual architecture

```python
TEXT = {
    "中文": { "key": "中文字串", ... },
    "English": { "key": "English string", ... },
}

lang = st.session_state.get("lang", "中文")   # set by sidebar radio
L = TEXT[lang]                                 # use L["key"] everywhere
```

All user-facing strings are in `TEXT`. Adding a third language requires only one new sub-dict.

---

## Session state keys

| Key | Type | Description |
|---|---|---|
| `last_result` | 4-tuple | `(chaser, target, burns, MissionResult)` from last run |
| `lambert_result` | 4-tuple | Last Lambert run (Challenge 2 comparison) |
| `cw_result` | 4-tuple | Last CW run (Challenge 2 comparison) |
| `lang` | str | Current UI language |
| `ch_alt`, `tg_alt`, … | various | Widget state for all sliders |
