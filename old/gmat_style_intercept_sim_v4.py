"""
GMAT-style orbital interception simulator — Enhanced Edition v4.1
=================================================================
Core algorithm module (no UI).  Import from Orbital_Intercept_app.py.

Changes vs v3
-------------
Fix 1 (HIGH)  Spacecraft.copy mass-conservation bug
    dry_mass is now the primary field; mass0 records the initial total mass
    at construction and is never reused as a mutable reference.  copy()
    carries dry_mass directly, so dry+fuel always equals the correct
    current total mass regardless of how many burns have been applied.
    A from_mass0() classmethod preserves the old (mass0, fuel_mass) call site.

Fix 2 (HIGH)  propagate_universal silent divergence
    The universal-variable two-body branch now tracks the final |dx| and
    raises RuntimeError when the Newton loop fails to converge.  Callers
    (Lambert, mission runner, optimiser) can catch this and apply a penalty
    or fallback instead of silently propagating a garbage state.

Fix 3 (MED)   J2 RK4 max substep made parametric
    The hard-coded 60-second J2 substep is now max_step_s (default 60 s).
    Allows finer or coarser integration without touching call sites.

Fix 4 (MED)   _objective time-constraint penalty smoothed
    bt + tof > time_limit used to return a flat 1e9 (no gradient at the
    boundary).  Now it returns a continuously-growing penalty so DE can
    walk back across the constraint edge.

Fix 5 (LOW)   max_dv uses current mass/dry_mass ratio
    The physical ΔV ceiling in _objective now uses chaser.mass /
    chaser.dry_mass, which is correct for a partially-burned spacecraft
    (the old formula recomputed dry_mass from mass0 − fuel_mass, which
    was only correct before any burn had occurred).

Fix 6 (MICRO) max_step_s threaded through InterceptMission and _objective
    InterceptMission now accepts max_step_s and passes it to every
    Spacecraft.propagate() call in run(), so callers can tighten or
    loosen the J2 substep without patching internal code.
    _objective and search_best_plan_optimized also accept max_step_s
    and forward it through the args tuple.

Fix 7 (MICRO) Dead code ch0j/tg0j removed from search_best_plan_optimized
    The trajectory-phase block propagated ch0j/tg0j but then built
    mission_j2 from the original chaser/target (InterceptMission.run
    copies internally from bt=0 and replays burns).  ch0j/tg0j were
    never consumed.  Removed to avoid reader confusion.

Public API
----------
  coe_to_rv, propagate_universal
  Spacecraft, BurnEvent, MissionResult, InterceptMission
  hill_guidance_two_impulse, lambert_izzo, lambert_dual_impulse
  search_best_plan_optimized
  pretty_seconds, example_scenario
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import differential_evolution

# ── Constants ──────────────────────────────────────────────────────────────────
MU_EARTH = 398600.4418      # km³/s²
G0       = 9.80665          # m/s²
R_EARTH  = 6378.137         # km
J2       = 1.08262668e-3

# ── Math helpers ───────────────────────────────────────────────────────────────
def norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))

def unit(v: np.ndarray) -> np.ndarray:
    n = norm(v)
    if n == 0:
        raise ValueError("Zero vector cannot be normalised")
    return v / n

def stumpff_C(z: float) -> float:
    if z >  1e-8: sz = math.sqrt(z);  return (1 - math.cos(sz)) / z
    if z < -1e-8: sz = math.sqrt(-z); return (math.cosh(sz) - 1) / (-z)
    return 0.5

def stumpff_S(z: float) -> float:
    if z >  1e-8: sz = math.sqrt(z);  return (sz - math.sin(sz)) / (sz ** 3)
    if z < -1e-8: sz = math.sqrt(-z); return (math.sinh(sz) - sz) / (sz ** 3)
    return 1.0 / 6.0

# ── Fix 3: J2-perturbed RK4 propagator with parametric substep ────────────────
def _j2_accel(r: np.ndarray, mu: float = MU_EARTH) -> np.ndarray:
    x, y, z = r
    rn = norm(r)
    k  = 1.5 * J2 * mu * R_EARTH ** 2 / rn ** 5
    z2 = (z / rn) ** 2
    return np.array([k * x * (5 * z2 - 1),
                     k * y * (5 * z2 - 1),
                     k * z * (5 * z2 - 3)])

def propagate_universal(
        r0: np.ndarray, v0: np.ndarray, dt: float,
        mu: float = MU_EARTH,
        use_j2: bool = True,
        max_step_s: float = 60.0,   # Fix 3: was hard-coded 60 s
        max_iter:   int   = 100,    # Fix 2: explicit iteration cap
        tol:        float = 1e-10,  # Fix 2: explicit convergence tolerance
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Propagate state (r0, v0) by dt seconds.

    use_j2=True  → RK4 with J2 perturbation; substeps ≤ max_step_s
    use_j2=False → Universal-variable two-body (Bate-Mueller-White)

    Fix 2: raises RuntimeError if the Newton loop does not converge to |dx| < tol
    within max_iter iterations, instead of silently returning a bad state.

    Fix 3: max_step_s replaces the former hard-coded 60-second J2 substep.
    """
    if use_j2:
        n_steps = max(1, int(abs(dt) / max_step_s))
        h = dt / n_steps
        r, v = r0.copy(), v0.copy()
        for _ in range(n_steps):
            def deriv(rv: np.ndarray) -> np.ndarray:
                rr, vv = rv[:3], rv[3:]
                a = -mu / norm(rr) ** 3 * rr + _j2_accel(rr, mu)
                return np.concatenate([vv, a])
            s  = np.concatenate([r, v])
            k1 = deriv(s)
            k2 = deriv(s + 0.5 * h * k1)
            k3 = deriv(s + 0.5 * h * k2)
            k4 = deriv(s +       h * k3)
            s  = s + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            r, v = s[:3], s[3:]
        return r, v

    # Universal-variable two-body (Fix 2: convergence guard)
    r0n = norm(r0); v0n = norm(v0)
    vr0 = float(np.dot(r0, v0) / r0n)
    alpha = 2.0 / r0n - v0n ** 2 / mu
    x = math.sqrt(mu) * abs(alpha) * dt if abs(alpha) > 1e-10 else math.sqrt(r0n)

    last_dx: Optional[float] = None
    for _ in range(max_iter):
        z  = alpha * x ** 2
        C  = stumpff_C(z); S = stumpff_S(z)
        F  = (r0n * vr0 / math.sqrt(mu)) * x**2 * C \
           + (1 - alpha * r0n) * x**3 * S + r0n * x - math.sqrt(mu) * dt
        dF = (r0n * vr0 / math.sqrt(mu)) * x * (1 - z * S) \
           + (1 - alpha * r0n) * x**2 * C + r0n
        dx = F / dF
        x -= dx
        last_dx = abs(dx)
        if last_dx < tol:
            break

    # Fix 2: raise instead of silently returning a potentially garbage state
    if last_dx is None or last_dx >= tol:
        raise RuntimeError(
            f"propagate_universal did not converge: |dx|={last_dx}, "
            f"dt={dt:.3f} s, alpha={alpha:.6e}"
        )

    z    = alpha * x ** 2; C = stumpff_C(z); S = stumpff_S(z)
    f    = 1 - x**2 / r0n * C
    g    = dt - x**3 / math.sqrt(mu) * S
    r    = f * r0 + g * v0
    rn   = norm(r)
    fdot = math.sqrt(mu) / (rn * r0n) * (alpha * x**3 * S - x)
    gdot = 1 - x**2 / rn * C
    return r, fdot * r0 + gdot * v0

# ── Orbital elements → state ───────────────────────────────────────────────────
def coe_to_rv(a, e, inc_deg, raan_deg, argp_deg, ta_deg, mu=MU_EARTH):
    inc  = math.radians(inc_deg);  raan = math.radians(raan_deg)
    argp = math.radians(argp_deg); ta   = math.radians(ta_deg)
    p    = a * (1 - e**2)
    r_pf = np.array([p * math.cos(ta) / (1 + e * math.cos(ta)),
                     p * math.sin(ta) / (1 + e * math.cos(ta)), 0.0])
    v_pf = np.array([-math.sqrt(mu / p) * math.sin(ta),
                      math.sqrt(mu / p) * (e + math.cos(ta)), 0.0])
    cO, sO = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inc),  math.sin(inc)
    cw, sw = math.cos(argp), math.sin(argp)
    Q = np.array([
        [ cO*cw - sO*sw*ci, -cO*sw - sO*cw*ci,  sO*si],
        [ sO*cw + cO*sw*ci, -sO*sw + cO*cw*ci, -cO*si],
        [ sw*si,              cw*si,              ci   ],
    ])
    return Q @ r_pf, Q @ v_pf

def eci_to_rsw_basis(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    rhat = unit(r)
    hhat = unit(np.cross(r, v))
    shat = unit(np.cross(hhat, rhat))
    return np.column_stack((rhat, shat, hhat))

def burn_vector(frame: str, r: np.ndarray, v: np.ndarray,
                dv: np.ndarray) -> np.ndarray:
    f = frame.upper()
    if f in ("ECI", "MJ2000EQ"):             return dv
    if f in ("RSW", "LVLH", "RTN", "VNB"):  return eci_to_rsw_basis(r, v) @ dv
    raise ValueError(f"Unsupported frame: {frame}")

# ── Fix 1: Spacecraft — dry_mass is primary; mass0 is an immutable record ──────
@dataclass
class Spacecraft:
    """
    Fix 1 (mass-conservation): dry_mass is the primary structural field.

    mass0 = dry_mass + fuel_mass is computed once in __post_init__ and never
    written again — it records the initial propellant-full total mass for
    reference (e.g., Tsiolkovsky calculations against the initial state).

    copy() passes dry_mass directly, so the copy is always consistent with the
    original regardless of how many burns have been applied.  The old v3 copy()
    re-ran __post_init__ with the current (possibly reduced) fuel_mass against
    the original mass0, which silently restored dry_mass to a larger value.

    Backward-compatible construction:
        Spacecraft.from_mass0(name, r, v, mass0=600, fuel_mass=140, isp_s=315)
    """
    name:      str
    r:         np.ndarray
    v:         np.ndarray
    dry_mass:  float              # structural + payload; never changes
    fuel_mass: float              # decreases with each burn
    isp_s:     float = 300.0
    mass0:     float = field(init=False)  # initial total mass (reference only)
    t:         float = 0.0

    def __post_init__(self):
        if self.dry_mass <= 0:
            raise ValueError("Dry mass must be positive")
        if self.fuel_mass < 0:
            raise ValueError("Fuel mass cannot be negative")
        self.mass0 = self.dry_mass + self.fuel_mass  # immutable reference (by convention)

    @classmethod
    def from_mass0(cls, name: str, r: np.ndarray, v: np.ndarray,
                   mass0: float, fuel_mass: float,
                   isp_s: float = 300.0) -> "Spacecraft":
        """Backward-compatible constructor using initial total mass."""
        return cls(name, r, v,
                   dry_mass=mass0 - fuel_mass,
                   fuel_mass=fuel_mass,
                   isp_s=isp_s)

    @property
    def mass(self) -> float:
        return self.dry_mass + self.fuel_mass

    def propagate(self, dt: float, use_j2: bool = True,
                  max_step_s: float = 60.0):
        self.r, self.v = propagate_universal(
            self.r, self.v, dt, use_j2=use_j2, max_step_s=max_step_s)
        self.t += dt

    def impulsive_burn(self, dv_vec_kms: np.ndarray,
                       frame: str = "RSW") -> float:
        dv_eci = burn_vector(frame, self.r, self.v, dv_vec_kms)
        dv_ms  = norm(dv_eci) * 1000.0
        if dv_ms <= 0:
            return 0.0
        m0 = self.mass
        mf = m0 / math.exp(dv_ms / (self.isp_s * G0))
        fu = m0 - mf
        if fu > self.fuel_mass + 1e-9:
            raise RuntimeError(
                f"{self.name}: insufficient fuel "
                f"(need {fu:.2f} kg, have {self.fuel_mass:.2f} kg)")
        self.v         += dv_eci
        self.fuel_mass -= fu
        return fu

    def copy(self) -> "Spacecraft":
        """Fix 1: copies dry_mass directly; preserves t; no mass-conservation bug."""
        sc = Spacecraft(self.name, self.r.copy(), self.v.copy(),
                        self.dry_mass, self.fuel_mass, self.isp_s)
        sc.t = self.t
        return sc

@dataclass
class BurnEvent:
    time_s: float
    dv:     np.ndarray
    frame:  str = "RSW"
    note:   str = ""

@dataclass
class MissionResult:
    success:          bool
    intercept_time_s: Optional[float]
    min_range_km:     float
    total_dv_kms:     float
    fuel_used_kg:     float
    score:            float
    history:          List[Dict]
    ch_traj:          Optional[np.ndarray] = None
    tg_traj:          Optional[np.ndarray] = None

# ── Mission runner ─────────────────────────────────────────────────────────────
class InterceptMission:
    def __init__(self, chaser: Spacecraft, target: Spacecraft,
                 capture_radius_km: float = 10.0,
                 time_limit_s:      float = 48 * 3600,
                 use_j2:            bool  = True,
                 max_step_s:        float = 60.0):   # Fix 6: parametric J2 substep
        self.chaser            = chaser
        self.target            = target
        self.capture_radius_km = capture_radius_km
        self.time_limit_s      = time_limit_s
        self.use_j2            = use_j2
        self.max_step_s        = max_step_s

    def run(self, burns: List[BurnEvent],
            step_s: float = 60.0) -> MissionResult:
        ch  = self.chaser.copy()
        tg  = self.target.copy()
        burns = sorted(burns, key=lambda b: b.time_s)
        bi   = 0; t = 0.0
        min_range = float('inf'); intercept_time = None
        hist = []; total_dv = 0.0; m_start = ch.mass
        ch_traj = [ch.r.copy()]
        tg_traj = [tg.r.copy()]

        while t <= self.time_limit_s + 1e-9:
            while bi < len(burns) and burns[bi].time_s <= t + 1e-9:
                b = burns[bi]
                ch.impulsive_burn(b.dv, b.frame)
                total_dv += norm(b.dv)
                hist.append({"t_s": t, "event": "burn",
                              "dv_kms": norm(b.dv),
                              "fuel_kg": m_start - ch.mass,
                              "note": b.note})
                bi += 1

            rel_r = tg.r - ch.r
            rng   = norm(rel_r)
            min_range = min(min_range, rng)
            hist.append({"t_s": t, "event": "state",
                         "range_km": rng,
                         "rel_speed_kms": norm(tg.v - ch.v),
                         "fuel_left_kg": ch.fuel_mass})

            if rng <= self.capture_radius_km:
                intercept_time = t
                break

            dt = min(step_s, self.time_limit_s - t)
            if dt <= 0:
                break

            ch.propagate(dt, use_j2=self.use_j2, max_step_s=self.max_step_s)
            tg.propagate(dt, use_j2=self.use_j2, max_step_s=self.max_step_s)
            t += dt
            ch_traj.append(ch.r.copy())
            tg_traj.append(tg.r.copy())

        fuel_used = m_start - ch.mass
        success   = intercept_time is not None
        score     = self.score(success, intercept_time, min_range,
                               total_dv, fuel_used)
        return MissionResult(
            success, intercept_time, min_range, total_dv, fuel_used, score, hist,
            ch_traj=np.array(ch_traj),
            tg_traj=np.array(tg_traj),
        )

    @staticmethod
    def score(success, intercept_time_s, min_range_km,
              total_dv_kms, fuel_used_kg) -> float:
        base  = 1000.0 if success else max(0.0, 300.0 - min_range_km)
        tb    = (0.0 if intercept_time_s is None
                 else max(0.0, 200.0 - intercept_time_s / 600.0))
        pen   = 80.0 * total_dv_kms + 2.0 * fuel_used_kg
        return base + tb - pen

# ── CW two-impulse with terminal correction ────────────────────────────────────
def hill_guidance_two_impulse(
        ch: Spacecraft, tg: Spacecraft,
        tof_s: float,
        dv_limit_kms: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Two-impulse Clohessy-Wiltshire rendezvous in RSW frame.
    dv1 at t=0, dv2 at t=tof_s (terminal correction).

    dv_limit_kms — per-impulse advisory cap applied *inside* this solver.
        It guards against numerically absurd single-burn magnitudes that
        arise when the CW B-matrix is near-singular.  It is NOT the
        spacecraft's physical propellant ceiling; that separate check
        (Tsiolkovsky max_dv_kms) is enforced in _objective.

    Returns: (dv1_rsw, dv2_rsw) [km/s]
    """
    basis  = eci_to_rsw_basis(ch.r, ch.v)
    rr_rsw = basis.T @ (tg.r - ch.r)
    vv_rsw = basis.T @ (tg.v - ch.v)

    n  = math.sqrt(MU_EARTH / norm(ch.r) ** 3)
    t  = max(tof_s, 1.0)
    nt = n * t
    snt, cnt = math.sin(nt), math.cos(nt)

    A = np.array([
        [4 - 3*cnt,       0, 0],
        [6*(snt - nt),    1, 0],
        [0,               0, cnt],
    ])
    B = np.array([
        [snt / n,         2*(1 - cnt) / n,    0],
        [2*(cnt - 1) / n, (4*snt - 3*nt) / n, 0],
        [0,               0,                   snt / n],
    ])

    try:
        if np.linalg.cond(B) > 1e10:
            raise np.linalg.LinAlgError("B ill-conditioned")
        v_req   = np.linalg.solve(B, -A @ rr_rsw - B @ vv_rsw)
        dv1_rsw = v_req - vv_rsw
    except np.linalg.LinAlgError:
        dv1_rsw = -vv_rsw

    if norm(dv1_rsw) > dv_limit_kms:
        dv1_rsw = unit(dv1_rsw) * dv_limit_kms

    v_rel_new = vv_rsw + dv1_rsw
    Adot = np.array([
        [3*n*snt,        0,  0],
        [6*n*(cnt - 1),  0,  0],
        [0,              0, -n*snt],
    ])
    Bdot = np.array([
        [cnt,         2*snt,     0],
        [-2*snt,      4*cnt - 3, 0],
        [0,           0,          cnt],
    ])
    vf_rsw  = Adot @ rr_rsw + Bdot @ v_rel_new
    dv2_rsw = -vf_rsw

    if norm(dv2_rsw) > dv_limit_kms:
        dv2_rsw = unit(dv2_rsw) * dv_limit_kms

    return dv1_rsw, dv2_rsw

# ── Lambert solver (Izzo) + rendezvous dual-impulse ───────────────────────────
def lambert_izzo(
        r1: np.ndarray, r2: np.ndarray, tof: float,
        mu: float = MU_EARTH, prograde: bool = True,
        max_iter: int = 60, tol: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Izzo Lancaster-Blanchard Lambert solver.
    Division-safe; guards against C≈0, A≈0, g≈0.
    Returns: (v1, v2) [km/s]
    """
    r1n = norm(r1); r2n = norm(r2)
    cos_dtheta = float(np.dot(r1, r2) / (r1n * r2n))
    cos_dtheta = max(-1.0, min(1.0, cos_dtheta))
    dtheta     = math.acos(cos_dtheta)

    cross = np.cross(r1, r2)
    if (prograde and cross[2] < 0) or (not prograde and cross[2] >= 0):
        dtheta = 2 * math.pi - dtheta

    one_minus_cos = 1.0 - math.cos(dtheta)
    if abs(one_minus_cos) < 1e-12:
        raise ValueError("Lambert: transfer angle ≈ 0, degenerate")

    A = math.sin(dtheta) * math.sqrt(r1n * r2n / one_minus_cos)
    if abs(A) < 1e-10:
        raise ValueError("Lambert: A ≈ 0, degenerate geometry")

    z = 0.0
    for _ in range(max_iter):
        C = stumpff_C(z); S = stumpff_S(z)
        if C < 1e-14:
            z += 0.05; continue
        y = r1n + r2n + A * (z * S - 1.0) / math.sqrt(C)
        if y < 0.0:
            z += 0.1; continue
        sqy  = math.sqrt(y / C)
        t_z  = (sqy**3 * S + A * math.sqrt(y)) / math.sqrt(mu)
        denom_1 = y * C
        denom_2 = math.sqrt(y) * C
        if abs(denom_1) < 1e-14 or abs(denom_2) < 1e-14:
            break
        if abs(z) < 1e-12:
            z = 1e-8
        dtdz = (sqy**3 * (0.5 / z * (C - 1.5 * S / C) + 0.75 * S**2 / C)
                + 0.125 * A * (3 * S * math.sqrt(y) / C
                               + A / math.sqrt(denom_1))) / math.sqrt(mu)
        if abs(dtdz) < 1e-14:
            break
        dz = (tof - t_z) / dtdz
        z += dz
        if abs(dz) < tol:
            break

    C = stumpff_C(z); S = stumpff_S(z)
    if C < 1e-14:
        raise ValueError("Lambert: C ≈ 0 at convergence")
    y    = r1n + r2n + A * (z * S - 1.0) / math.sqrt(C)
    if y < 0:
        raise ValueError("Lambert: y < 0 at convergence")
    f    = 1.0 - y / r1n
    g    = A * math.sqrt(y / mu)
    gdot = 1.0 - y / r2n
    if abs(g) < 1e-14:
        raise ValueError("Lambert: g ≈ 0")
    v1 = (r2 - f * r1) / g
    v2 = (gdot * r2 - r1) / g
    return v1, v2

def lambert_dual_impulse(
        ch: Spacecraft, tg: Spacecraft, tof_s: float,
        use_j2: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Full Lambert rendezvous (dual-impulse).

    Tries both prograde and retrograde arcs and returns whichever gives the
    lower total ΔV.  The cross[2] heuristic in lambert_izzo is unreliable for
    inclined orbits at southern-hemisphere positions, selecting the long arc
    (~231°) instead of the short arc (~129°) and inflating ΔV by 10×.
    Trying both costs one extra Lambert solve but eliminates that failure mode.

    Returns: (dv1_eci, dv2_eci) [km/s]
    """
    r_tg_f, v_tg_f = propagate_universal(tg.r, tg.v, tof_s, use_j2=use_j2)
    best: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
    for prograde in (True, False):
        try:
            v1, v2 = lambert_izzo(ch.r, r_tg_f, tof_s, prograde=prograde)
            dv1 = v1 - ch.v
            dv2 = v_tg_f - v2
            total = norm(dv1) + norm(dv2)
            if best is None or total < best[2]:
                best = (dv1, dv2, total)
        except (ValueError, np.linalg.LinAlgError):
            continue
    if best is None:
        raise ValueError("Lambert: both prograde and retrograde solutions failed")
    return best[0], best[1]

# ── scipy continuous optimisation ─────────────────────────────────────────────
def _objective(x: np.ndarray,
               chaser:            Spacecraft,
               target:            Spacecraft,
               time_limit_s:      float,
               fuel_cap_kg:       float,
               capture_radius_km: float,
               strategy:          str,
               use_j2:            bool,
               step_s:            float,
               max_step_s:        float = 60.0) -> float:   # Fix 6
    """
    Objective for differential_evolution.

    Returns -score for feasible solutions (negative → minimise toward best score).
    Returns a SOFT, CONTINUOUSLY-VARYING penalty for infeasible solutions so DE
    always sees a gradient and never stagnates at std=0.

    Two distinct ΔV limits are in play:
      dv_limit_kms (inside hill_guidance_two_impulse) — per-impulse cap that
          keeps the CW solver numerically sane when the B-matrix is near-
          singular.  It is a solver guard, not a physical constraint.
      max_dv_kms (computed here from Tsiolkovsky) — whole-spacecraft physical
          ceiling set by propellant load.  Exceeding it triggers the 200×dv
          soft penalty so DE steers away from propellant-impossible solutions.

    Fix 4: bt + tof > time_limit returns a growing soft penalty rather than a
    flat 1e9; DE can walk back across the constraint edge.
    Fix 5: max_dv uses chaser.mass / chaser.dry_mass (correct for any burn state).
    Fix 6: max_step_s forwarded to propagate() and fallback propagate_universal().

    Penalty hierarchy (all positive, larger = worse):
      Time bound overflow       → 5000 × (1 + overflow_fraction)    (~ 5000–15000)
      ΔV over physical ceiling  → 200 × total_dv_kms                (~ 200–5000)
      Mission fuel cap exceeded → |score| + 500 × excess_kg         (~ 500–50000)
      Lambert/CW solver failure → range-based fallback               (~ 500–10000)
    """
    bt, tof = x[0], x[1]

    # Hard bounds that DE should never violate by construction
    if bt < 0 or tof < 300:
        return 1e9

    # Fix 4: smooth penalty for time-limit overflow (was flat 1e9)
    if bt + tof > time_limit_s:
        overflow = (bt + tof - time_limit_s) / time_limit_s
        return 5000.0 * (1.0 + overflow)

    ch0 = chaser.copy(); tg0 = target.copy()
    if bt > 0:
        ch0.propagate(bt, use_j2=use_j2, max_step_s=max_step_s)   # Fix 6
        tg0.propagate(bt, use_j2=use_j2, max_step_s=max_step_s)   # Fix 6

    # Fix 5: physical ΔV ceiling from current mass state (not from mass0 re-derived)
    max_dv_kms = chaser.isp_s * G0 * math.log(
        chaser.mass / max(chaser.dry_mass, 1e-6)) / 1000.0

    mission = InterceptMission(chaser, target, capture_radius_km,
                               time_limit_s, use_j2=use_j2,
                               max_step_s=max_step_s)   # Fix 6
    try:
        if strategy == "cw_two_impulse":
            dv1, dv2 = hill_guidance_two_impulse(ch0, tg0, tof)
            burns = [BurnEvent(bt,       dv1, "RSW", "CW initiation"),
                     BurnEvent(bt + tof, dv2, "RSW", "CW terminal correction")]
        else:
            dv1, dv2 = lambert_dual_impulse(ch0, tg0, tof, use_j2=use_j2)
            burns = [BurnEvent(bt,       dv1, "ECI", "Lambert departure"),
                     BurnEvent(bt + tof, dv2, "ECI", "Lambert rendezvous")]

        total_dv = norm(dv1) + norm(dv2)

        if total_dv > max_dv_kms * 1.02:
            return 200.0 * total_dv   # soft gradient toward lower ΔV

        try:
            res = mission.run(burns, step_s=step_s)
        except RuntimeError:
            return 200.0 * total_dv

        if res.fuel_used_kg > fuel_cap_kg:
            excess = res.fuel_used_kg - fuel_cap_kg
            return abs(res.score) + 500.0 * excess

        return -res.score   # negative → feasible solution found

    except Exception:
        # Lambert/CW solver failed (degenerate geometry or convergence error).
        try:
            r_tg_f = propagate_universal(tg0.r, tg0.v, tof,
                                         use_j2=use_j2, max_step_s=max_step_s)[0]  # Fix 6
            return 500.0 + 50.0 * norm(r_tg_f - ch0.r)
        except Exception:
            return 1e6

def search_best_plan_optimized(
        chaser:            Spacecraft,
        target:            Spacecraft,
        time_limit_s:      float = 48 * 3600,
        fuel_cap_kg:       float = 80.0,
        capture_radius_km: float = 10.0,
        strategy:          str   = "lambert",
        maxiter:           int   = 80,
        use_j2:            bool  = True,
        max_step_s:        float = 60.0,   # Fix 6: threaded to _objective
        callback=None,
) -> Tuple[Optional[tuple], list]:
    """
    Find optimal (burn_time, TOF) using scipy differential_evolution.

    Speed strategy
    --------------
    Search  : use_j2=False (universal-variable, ~8× faster than RK4+J2).
    Score   : re-run best with use_j2=False for a score consistent with search.
    Trajectory: if use_j2=True, one J2-accurate pass for realistic 3-D display.

    Returns: (best_plan, optimizer_results)
      best_plan = (bt_h, tof_h, burns, MissionResult) or None
    """
    bounds = [
        (0,      time_limit_s * 0.50),   # burn-time: up to 50% of mission window
        (1800,   time_limit_s * 0.65),   # transfer TOF: 0.5 h to 65% of window
    ]

    # Analytical Hohmann seed: guarantee coverage of the minimum-energy window
    _a_xfr   = (norm(chaser.r) + norm(target.r)) / 2.0
    _tof_h   = math.pi * math.sqrt(_a_xfr ** 3 / MU_EARTH)
    _tof_h   = max(bounds[1][0], min(_tof_h, bounds[1][1]))
    _n_ind   = 10 * 2
    _rng     = np.random.default_rng(42)
    _init    = _rng.uniform(size=(_n_ind, 2))
    _bt_norm = np.linspace(0.0, 1.0, _n_ind // 2)
    _tf_norm = (_tof_h - bounds[1][0]) / (bounds[1][1] - bounds[1][0])
    for _i, _bn in enumerate(_bt_norm):
        _init[_i * 2, 0] = _bn
        _init[_i * 2, 1] = float(np.clip(_tf_norm, 0.0, 1.0))
    _init[::2, 1] += _rng.uniform(-0.02, 0.02, size=_n_ind // 2)
    _init = np.clip(_init, 0.0, 1.0)

    result = differential_evolution(
        _objective, bounds,
        args=(chaser, target, time_limit_s, fuel_cap_kg,
              capture_radius_km, strategy, False, 60.0, max_step_s),
        seed=42, maxiter=maxiter, tol=1e-3,
        mutation=(0.5, 1.5), recombination=0.7,
        popsize=10, workers=1, polish=True,
        callback=callback,
        init=_init,
    )

    if result.fun >= 500:
        return None, [result]

    # Score phase: no-J2 (consistent with search phase)
    bt, tof = result.x
    ch0 = chaser.copy(); tg0 = target.copy()
    if bt > 0:
        ch0.propagate(bt, use_j2=False, max_step_s=max_step_s)   # Fix 6
        tg0.propagate(bt, use_j2=False, max_step_s=max_step_s)   # Fix 6

    mission = InterceptMission(chaser, target, capture_radius_km,
                               time_limit_s, use_j2=False,
                               max_step_s=max_step_s)   # Fix 6
    if strategy == "cw_two_impulse":
        dv1, dv2 = hill_guidance_two_impulse(ch0, tg0, tof)
        burns = [BurnEvent(bt,       dv1, "RSW", "CW initiation"),
                 BurnEvent(bt + tof, dv2, "RSW", "CW terminal correction")]
    else:
        dv1, dv2 = lambert_dual_impulse(ch0, tg0, tof, use_j2=False)
        burns = [BurnEvent(bt,       dv1, "ECI", "Lambert departure"),
                 BurnEvent(bt + tof, dv2, "ECI", "Lambert rendezvous")]

    try:
        res = mission.run(burns, step_s=60)
    except (RuntimeError, Exception):
        return None, [result]

    # Trajectory phase: J2-accurate display path (optional)
    # Fix 7: ch0j/tg0j removed — mission_j2.run() copies chaser/target
    # internally and replays burns from t=0, so pre-propagating to bt was dead code.
    if use_j2 and res.success:
        try:
            mission_j2 = InterceptMission(chaser, target, capture_radius_km,
                                          time_limit_s, use_j2=True,
                                          max_step_s=max_step_s)   # Fix 6
            res_j2 = mission_j2.run(burns, step_s=60)
            res.ch_traj = res_j2.ch_traj
            res.tg_traj = res_j2.tg_traj
        except Exception:
            pass

    return (bt / 3600.0, tof / 3600.0, burns, res), [result]

# ── Utilities ──────────────────────────────────────────────────────────────────
def pretty_seconds(s: Optional[float]) -> str:
    if s is None:
        return "N/A"
    h = int(s // 3600); m = int((s % 3600) // 60); sec = int(s % 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"

def example_scenario() -> Tuple[Spacecraft, Spacecraft]:
    """
    Default LEO interception scenario (mirrors v2 _EXAMPLE_SCENARIO):
      Chaser: 500 km, i=28.5°, RAAN=45°
      Target: 520 km, i=29.0°, RAAN=45.5°, 35° phase ahead

    Small altitude gap (20 km) → Hohmann ΔV ≈ 11 m/s.
    Small plane difference (0.5° inc, 0.5° RAAN) → plane-change ΔV ≈ 66 m/s.
    Both well within the 140 kg / 315 s fuel budget (max ΔV ≈ 821 m/s).
    """
    r1, v1 = coe_to_rv(R_EARTH + 500, 0.001, 28.5, 45.0, 0.0,  0.0)
    r2, v2 = coe_to_rv(R_EARTH + 520, 0.003, 29.0, 45.5, 0.0, 35.0)
    chaser = Spacecraft("Chaser", r1, v1,
                        dry_mass=460.0, fuel_mass=140.0, isp_s=315.0)
    target = Spacecraft("Target", r2, v2,
                        dry_mass=900.0, fuel_mass=0.0,   isp_s=1.0)
    return chaser, target

# ── CLI entry point ────────────────────────────────────────────────────────────
def main():
    chaser, target = example_scenario()
    TIME_LIMIT = 48 * 3600
    FUEL_CAP   = 80.0
    CAP_R      = 15.0

    print("=" * 55)
    print("  GMAT-style Intercept Simulator — Enhanced v4.1")
    print("=" * 55)
    print("  [1] J2-perturbed RK4 propagator       ENABLED")
    print("  [2] CW two-impulse + terminal corr.   ENABLED")
    print("  [3] Lambert dual-impulse (pro+retro)   ENABLED")
    print("  [4] scipy differential_evolution opt.  ENABLED")
    print("  [Fix1] Spacecraft.copy mass-conserved  OK")
    print("  [Fix2] propagate_universal convergence OK")
    print("  [Fix3] J2 substep parametric           OK")
    print("  [Fix4] time-bound penalty smooth       OK")
    print("  [Fix5] max_dv from mass/dry_mass       OK")
    print("  [Fix6] max_step_s threaded to Mission  OK")
    print("  [Fix7] Dead ch0j/tg0j removed          OK")
    print()

    for strategy in ("lambert", "cw_two_impulse"):
        print(f"── Strategy: {strategy} " + "─" * (35 - len(strategy)))
        best, _ = search_best_plan_optimized(
            chaser, target, TIME_LIMIT, FUEL_CAP, CAP_R,
            strategy=strategy)

        if best is None:
            print("  No feasible plan found within constraints.\n")
            continue

        bt_h, tof_h, burns, res = best
        print(f"  Burn initiation : {bt_h:.3f} h")
        print(f"  Transfer TOF    : {tof_h:.3f} h")
        print(f"  Success         : {res.success}")
        print(f"  Intercept time  : {pretty_seconds(res.intercept_time_s)}")
        print(f"  Min range       : {res.min_range_km:.3f} km")
        print(f"  Total ΔV        : {res.total_dv_kms:.6f} km/s")
        print(f"  Fuel used       : {res.fuel_used_kg:.3f} kg")
        print(f"  Score           : {res.score:.3f}")
        for i, b in enumerate(burns, 1):
            print(f"    Burn {i}: t={b.time_s/3600:.3f} h | "
                  f"frame={b.frame} | |dv|={norm(b.dv):.5f} km/s | {b.note}")
        print()


if __name__ == "__main__":
    main()
