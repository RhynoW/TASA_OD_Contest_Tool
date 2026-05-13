# gmat_style_intercept_sim_v4.py — Physics Engine Reference

**Version:** 4.1  
**Role:** Shared core astrodynamics module. No UI. Imported by both Streamlit apps.

---

## Overview

Implements a GMAT-style two-spacecraft orbital intercept simulation pipeline:

1. Convert classical orbital elements → ECI state vectors
2. Propagate each spacecraft under two-body + J2 gravity
3. Solve the intercept burn sequence (Lambert or CW guidance)
4. Run the global optimiser (Differential Evolution) to minimise ΔV and flight time
5. Return trajectories and mission metrics

---

## Constants

| Name | Value | Description |
|---|---|---|
| `MU_EARTH` | 398600.4418 km³/s² | Earth gravitational parameter |
| `R_EARTH` | 6371.0 km | Earth mean radius |
| `J2` | 1.08263×10⁻³ | Earth oblateness coefficient |
| `G0` | 9.80665×10⁻³ km/s² | Standard gravity |

---

## Public API

### Coordinate conversions

#### `coe_to_rv(a, e, inc_deg, raan_deg, argp_deg, ta_deg, mu=MU_EARTH)`

Convert classical orbital elements to ECI position and velocity.

| Parameter | Unit | Description |
|---|---|---|
| `a` | km | Semi-major axis |
| `e` | — | Eccentricity |
| `inc_deg` | ° | Inclination |
| `raan_deg` | ° | Right ascension of ascending node (Ω) |
| `argp_deg` | ° | Argument of perigee (ω) |
| `ta_deg` | ° | True anomaly (ν) |

Returns `(r, v)` — NumPy arrays of shape `(3,)` in km and km/s.

#### `eci_to_rsw_basis(r, v)`

Return the 3×3 RSW rotation matrix (rows = R̂, Ŝ, Ŵ unit vectors).  
R = radial outward, S = along-track (prograde), W = cross-track (R×S ≈ orbit normal).

---

### Propagation

#### `propagate_universal(r, v, dt, use_j2=False, max_step_s=60.0)`

Propagate a state vector by `dt` seconds using the universal-variable method (Stumpff functions, Newton iteration).

- When `use_j2=True`: integrates the full J2 acceleration with RK4, using `max_step_s` as the maximum substep size.
- Raises `RuntimeError` if the Newton loop fails to converge (prevents silent garbage propagation).

Returns `(r_new, v_new)`.

---

### Data classes

#### `Spacecraft`

```python
Spacecraft(r, v, mass, dry_mass, isp)
```

| Field | Description |
|---|---|
| `r` | ECI position (km) |
| `v` | ECI velocity (km/s) |
| `mass` | Current wet mass (kg) |
| `dry_mass` | Structural + payload mass — never changes (kg) |
| `isp` | Specific impulse (s) |

Key methods:

- `copy()` — deep copy preserving current mass state
- `apply_burn(dv_vec_kms)` — apply impulsive ΔV; updates mass via Tsiolkovsky equation; raises `ValueError` if propellant is exhausted
- `propagate(dt, use_j2, max_step_s)` — in-place propagation
- `from_mass0(r, v, mass0, fuel_mass, isp)` — classmethod; constructs from total mass + fuel mass (backwards-compatible call site)

#### `BurnEvent`

```python
BurnEvent(time_s, dv_vec)
```

Records a single impulsive burn: time from mission start (s) and ΔV vector in RSW frame (km/s).

#### `MissionResult`

```python
MissionResult(success, intercept_time_s, min_range_km,
              total_dv_kms, fuel_used_kg, score, history,
              ch_traj, tg_traj)
```

| Field | Description |
|---|---|
| `success` | `True` if chaser entered capture sphere |
| `intercept_time_s` | Time of first capture (s), or `None` |
| `min_range_km` | Minimum separation achieved (km) |
| `total_dv_kms` | Sum of all burn magnitudes (km/s) |
| `fuel_used_kg` | Propellant consumed (kg) |
| `score` | Optimiser objective value |
| `history` | List of per-step dicts with `t_s`, `range_km`, `rel_speed_kms` |
| `ch_traj` | Chaser ECI position array, shape `(N, 3)` km |
| `tg_traj` | Target ECI position array, shape `(N, 3)` km |

#### `InterceptMission`

```python
InterceptMission(chaser, target,
                 capture_radius_km=10.0,
                 time_limit_s=172800,
                 use_j2=True,
                 max_step_s=60.0)
```

Runs the mission simulation given a list of `BurnEvent` objects.

- `run(burns, step_s=60.0)` → `MissionResult`
- Internally copies `chaser` and `target`; caller's objects are not modified.

---

### Guidance solvers

#### `hill_guidance_two_impulse(r_c, v_c, dr0, dv0, tof_s, dv_limit_kms=0.5)`

Two-impulse Clohessy-Wiltshire rendezvous in the RSW frame.

- `dr0`, `dv0` — initial relative position (km) and relative velocity (km/s) in RSW
- `tof_s` — time of flight (s)
- `dv_limit_kms` — per-impulse advisory cap; guards against near-singular B-matrix blow-up (solver guard, **not** a propellant ceiling)

Returns `(dv1_rsw, dv2_rsw)` in km/s.

> **Note on the two ΔV limits:**  
> `dv_limit_kms` (inside this function) is a numerical guard.  
> The physical propellant ceiling is enforced separately in `_objective` via the Tsiolkovsky `max_dv_kms` computed from the actual fuel load.

#### `lambert_izzo(r1, r2, tof, mu, prograde=True, max_iter=50, tol=1e-12)`

Izzo's universal-variable Lambert solver.  
Returns `(v1, v2)` — departure and arrival velocity vectors in km/s.  
Raises `RuntimeError` on non-convergence.

#### `lambert_dual_impulse(r_ch, v_ch, r_tg, tof, mu=MU_EARTH)`

Convenience wrapper: tries prograde arc first; falls back to retrograde.  
Returns `(dv1, dv2)` in km/s.

---

### Optimiser

#### `search_best_plan_optimized(chaser, target, time_limit_s, fuel_cap_kg, capture_radius_km, strategy, use_j2, on_iter=None, max_step_s=60.0)`

Global optimisation via SciPy Differential Evolution.

**Decision variables:**

| Variable | Meaning | Bounds |
|---|---|---|
| `bt` | Burn time (coast before first burn) | [0, time_limit × 0.7] s |
| `tof` | Time of flight (first → second burn) | [600, time_limit × 0.9] s |
| `dv_r`, `dv_s`, `dv_w` | First burn ΔV in RSW (Lambert strategy only) | ±2 km/s |

**Penalty structure (soft):**
- Time constraint violation: linearly growing (not flat), preserving gradient for DE
- Propellant exhaustion: Tsiolkovsky ceiling computed from current fuel load
- No-solution flag from Lambert/CW solver: large additive penalty

**Hohmann seed:** A circular coplanar transfer is used as one of the initial population members to give DE a physically reasonable starting point.

Returns a 4-tuple: `(chaser, target, burns, result)`.

---

### Utilities

#### `pretty_seconds(s)` → `str`

Format a duration: `"2 h 14 min 07 s"`.

#### `example_scenario()` → `(Spacecraft, Spacecraft)`

Returns a default ISS-altitude chaser/target pair for quick testing.

---

## Version history

| Version | Key changes |
|---|---|
| v4.1 | Fix 6: `max_step_s` threaded into `InterceptMission` and `_objective`; Fix 7: dead code `ch0j`/`tg0j` removed; `dv_limit_kms` vs `max_dv_kms` distinction documented |
| v4.0 | Fix 1–5: mass conservation, universal-variable convergence guard, parametric J2 substep, smooth time-constraint penalty, correct `max_dv` formula |
| v3 | Lambert dual-arc, CW two-impulse, DE optimiser |
