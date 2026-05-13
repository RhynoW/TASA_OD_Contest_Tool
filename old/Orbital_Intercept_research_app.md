# Orbital_Intercept_research_app.py — RPO Research Platform

**Audience:** Mechanical engineering / aerospace graduate students and researchers  
**Topic:** Rendezvous and Proximity Operations (RPO)  
**Framework:** Streamlit  
**Physics engine:** `gmat_style_intercept_sim_v4.py`

---

## Launch

```bash
streamlit run Orbital_Intercept_research_app.py
```

---

## Theoretical framework

| Method | Source |
|---|---|
| Quasi-nonsingular ROE | D'Amico (2010), DLR-FB 2010-09 |
| J2-secular ROE STM | König, Guffanti, D'Amico (2018), AAS 17-562 |
| CW analytical solution | Clohessy & Wiltshire (1960) |
| NMC drift-free condition | Schaub & Junkins (2018) |
| GVE B-matrix | Gauss Variational Equations for circular orbit |
| Lambert / Izzo | Izzo (2015), Celest. Mech. Dyn. Astr. 121(1) |

---

## Interface overview

```
Sidebar
  ├── Preset scenarios (4 research cases)
  ├── Chaser orbital elements
  ├── Deputy/Target orbital elements
  ├── Mission constraints
  ├── RPO analysis parameters (KOS radius, manoeuvre argument of latitude)
  ├── 🚀 Run Mission Optimiser
  └── 🛸 Run LVLH Trajectory

Main area (5 tabs)
  ├── 🚀 Mission Optimiser
  ├── 🛸 LVLH / RPO Visualisation  ← primary RPO view
  ├── 📐 ROE Analysis
  ├── 🛡️ Safety & Conjunction
  └── 🔧 Formation Design
```

---

## Preset scenarios

| Name | Orbit | Strategy | Use case |
|---|---|---|---|
| ISS Proximity Operations | 410 km / 51.6° | Lambert | Terminal approach & capture |
| Debris Characterisation | 600 km / 97.8° SSO | Lambert | Close-proximity inspection |
| Formation Flying — PCO | 550 km / 28.5° | CW two-impulse | Passive circumnavigation orbit |
| High-Altitude Rendezvous (GTO) | 800–850 km / 45° | Lambert | Extended phasing |

---

## Tab details

### 🚀 Mission Optimiser

Runs Differential Evolution optimisation over the burn sequence (same engine as the education app). Displays:

- ECI 3D trajectory with Earth sphere, orbital rings, intercept path, animated markers
- Burn sequence table: time, ΔV magnitude, RSW components
- Mission metrics: total ΔV, fuel consumed, intercept time, min separation

### 🛸 LVLH / RPO Visualisation

The core RPO analysis tab. Requires clicking **"🛸 Run LVLH Trajectory"** in the sidebar (independent of the mission optimiser).

**3D LVLH plot**

Plotly 3D scatter with:

| Trace | Meaning |
|---|---|
| Colour-coded trajectory | True numerical relative motion; colour = elapsed time (Viridis scale) |
| Keep-Out Sphere (KOS) | Semi-transparent red sphere centred on the chief; radius user-configurable |
| CW analytical overlay | Dashed red — linearised CW solution from same initial conditions |
| NMC reference | Dotted amber — Natural Motion Circumnavigation (Schaub-Junkins drift-free) |
| Start / end markers | Orange star = t₀, red ✕ = t_f |

Axis convention: X = S (along-track), Y = R (radial), Z = W (cross-track).  
This matches the standard RPO engineering diagram orientation.

**2D projections**

Three additional panels below the 3D view:

| Panel | Axes | Insight |
|---|---|---|
| R-S plane | Radial vs Along-track | Ellipse shape; 2:1 A_S:A_R ratio for NMC |
| S-W plane | Along-track vs Cross-track | In-plane vs out-of-plane coupling |
| R-W plane | Radial vs Cross-track | Orbital inclination effect |

**Time series**

- Separation distance `|Δr|` (km) — with KOS radius reference line
- Approach rate `d|Δr|/dt` (km/s) — negative = closing

**LVLH computation notes**

Numerical propagation (`compute_rpo_trajectory`) calls `propagate_universal` at each time step for both chief and deputy, then transforms relative position and velocity to RSW each step:

```python
T = eci_to_rsw_matrix(r_c, v_c)          # instantaneous basis
dr_rsw = T @ (r_d - r_c)
dv_rot = (v_d - v_c) - ω × (r_d - r_c)  # subtract Coriolis
dv_rsw = T @ dv_rot
```

### 📐 ROE Analysis

**Quasi-nonsingular ROE vector**

```
δoe = [δa, δλ, δeₓ, δeᵧ, δiₓ, δiᵧ]   (dimensionless, scaled by 1/aₒ)
```

| Component | Definition | Geometric meaning |
|---|---|---|
| δa | (a_d − a_c) / a_c | Differential semi-major axis → along-track drift |
| δλ | (u_d − u_c) + (Ω_d − Ω_c)cos i | Relative mean longitude → along-track offset |
| δeₓ | e_d cos ω_d − e_c cos ω_c | Eccentricity vector x-component |
| δeᵧ | e_d sin ω_d − e_c sin ω_c | Eccentricity vector y-component |
| δiₓ | i_d − i_c | Differential inclination |
| δiᵧ | (Ω_d − Ω_c) sin i | Differential RAAN projected onto orbit plane |

**ROE geometric interpretation**

| Quantity | Formula | Physical meaning |
|---|---|---|
| Relative eccentricity | `δe = √(δeₓ² + δeᵧ²)` | Radial oscillation amplitude / a_c |
| Relative inclination | `δi = √(δiₓ² + δiᵧ²)` | Cross-track oscillation amplitude / a_c |
| Radial semi-axis | `A_R = a_c · δe` (km) | Peak radial excursion |
| Along-track semi-axis | `A_S = 2 a_c · δe` (km) | 2:1 ellipse ratio (CW) |
| Cross-track amplitude | `A_W = a_c · δi` (km) | Peak cross-track excursion |
| Along-track drift | `−3π a_c δa` km/orbit | Drift per orbit if δa ≠ 0 |

**J2-secular ROE propagation**

Implements the König-Guffanti-D'Amico (2018) closed-form STM over time τ:

```
κ = (3/4) J₂ Rₑ² √μ / (a^3.5 η⁴)        # J2 precession rate coefficient
η = √(1 − e²)                              # eccentricity factor

Along-track secular drift:
  δλ(τ) = δλ₀ − (3/2) n δa · τ + 2κ sin(2i) δiᵧ · τ

Apsidal precession (rotation of δe vector):
  φ(τ) = κ η (5cos²i − 1) · τ
  δeₓ(τ) =  cos φ · δeₓ₀ + sin φ · δeᵧ₀
  δeᵧ(τ) = −sin φ · δeₓ₀ + cos φ · δeᵧ₀

δa, δiₓ, δiᵧ are J2-invariant at first order.
```

Plots show δoe components vs propagation time (0 – 30 days) with and without J2.

**GVE B-matrix (circular orbit)**

Maps impulsive ΔV_RSW → Δ(a · δoe):

```
Δ(a · δoe) = (1/n) B(u) · ΔV_RSW

B(u) = [ 0    2    0  ]
        [−2    0    0  ]
        [ sin u  2cos u  0  ]
        [−cos u  2sin u  0  ]
        [ 0    0    cos u ]
        [ 0    0    sin u ]
```

where u = argument of latitude (ω + M) at burn time.  
Displayed as a 6×3 numerical matrix for the user-selected manoeuvre location.

### 🛡️ Safety & Conjunction

**RPO phase classification**

Each trajectory point is tagged by separation distance:

| Phase | Range | Risk level |
|---|---|---|
| Far Field | > 100 km | Low |
| Mid-range | 5 – 100 km | Moderate |
| Close Proximity | 0.1 – 5 km | High |
| Terminal | < 100 m | Critical |

**Keep-Out Sphere (KOS) analysis**

- Detects all time intervals where `|Δr| < r_KOS`
- Reports: number of violations, total dwell time inside KOS, minimum approach distance
- Displays a KOS violation timeline with highlighted segments

**Safety recommendations**

Rule-based guidance generated from KOS analysis results:
- If minimum approach < 0.05 km → critical alert
- If any KOS violation → burn recommendation
- Drift-free NMC condition check (δa ≈ 0)

### 🔧 Formation Design

**ROE-based formation specification**

User specifies a target relative orbit geometry via δoe sliders. The app computes:

- Geometric parameters: A_R, A_S, A_W, along-track drift
- CW analytical preview plot (R-S plane) for the specified ROE
- J2-secular evolution over 30 days (apsidal precession of δe vector)

**Minimum-norm single-impulse ΔV**

Solves the GVE B-matrix least-squares problem for a manoeuvre at argument of latitude u:

```python
dv = lstsq(B(u) / n, Δ(a · δoe))
```

Displays required ΔV_RSW components and magnitude. Note: this is a first-order linearised estimate assuming a circular chief orbit and a single impulsive burn.

---

## Key functions (RPO module)

| Function | Description |
|---|---|
| `eci_to_rsw_matrix(r, v)` | 3×3 ECI → RSW rotation matrix |
| `state_to_lvlh(r_c, v_c, r_d, v_d)` | Relative state in RSW with Coriolis correction |
| `compute_rpo_trajectory(...)` | Numerical LVLH trajectory propagation |
| `cw_analytical(x0,y0,z0,xd0,yd0,zd0,n,t)` | CW closed-form solution |
| `nmc_velocity(x0, n)` | Drift-free initial ẏ₀ = −2n x₀ |
| `compute_roe(...)` | COE → quasi-nonsingular ROE vector |
| `roe_geometry(roe, a_c)` | ROE → geometric dimensions (km) |
| `j2_roe_propagate(roe0, a, e, i, tau)` | J2-secular STM propagation |
| `b_matrix_circular(a, u_rad)` | GVE 6×3 B-matrix at argument of latitude u |
| `separation_analysis(traj)` | KOS violation detection and metrics |
| `rpo_phase(sep_km)` | Phase classification string |

---

## Session state keys

| Key | Description |
|---|---|
| `rpo_traj` | Output dict from `compute_rpo_trajectory` |
| `last_result` | `(chaser, target, burns, MissionResult)` from mission optimiser |
