# Orbital Intercept & RPO Simulator

A GMAT-style orbital mechanics simulator built for education and research.  
Two Streamlit web applications share a common physics engine and target different audiences.

---

## Applications

| File | Target Audience | Description |
|---|---|---|
| `Orbital_Intercept_app.py` | High-school / STEM education | Bilingual (中文 ↔ English) interactive orbit intercept simulator with 5 analysis tabs |
| `Orbital_Intercept_research_app.py` | University / Graduate research | Full RPO platform with LVLH visualisation, ROE analysis, J2 secular STM, GVE B-matrix, and formation design |
| `gmat_style_intercept_sim_v4.py` | — (shared physics engine) | Core astrodynamics module; no UI. Imported by both apps. |

---

## Features

### Physics Engine (`gmat_style_intercept_sim_v4.py`)
- Universal-variable two-body propagation (Stumpff functions, Newton iteration)
- J2 oblateness perturbation via RK4 with parametric substep control
- Lambert solver — Izzo algorithm, dual prograde/retrograde arc
- Clohessy-Wiltshire (CW) two-impulse rendezvous (RSW frame)
- Differential Evolution global optimiser with Hohmann seed and soft penalties
- Tsiolkovsky rocket equation for propellant accounting

### Education App (`Orbital_Intercept_app.py`)
- 中文 / English language toggle
- 5 sub-tabs: Full Results · 3D Orbit (ECI animation + LVLH relative motion) · Flight History · Mission Analysis · Classroom
- Classroom module: Keplerian elements, rocket equation, Hohmann transfer, CW motion, Lambert's problem, J2 perturbation, differential evolution
- Preset scenarios for one-click setup

### Research App (`Orbital_Intercept_research_app.py`)
- LVLH / RSW 3D relative trajectory with colour-coded time, keep-out sphere, CW analytical overlay, NMC reference
- Quasi-nonsingular Relative Orbit Elements (ROE) — D'Amico (2010)
- J2-secular ROE State Transition Matrix — König, Guffanti, D'Amico (2018)
- Gauss Variational Equations (GVE) B-matrix for impulsive ΔV → ΔROE mapping
- RPO phase classification (Far Field · Mid-range · Close Proximity · Terminal)
- Keep-Out Sphere (KOS) violation detection and dwell-time metrics
- Formation design: ROE target specification, minimum-norm single-impulse ΔV

---

## Installation

### Requirements
- Python ≥ 3.10 (tested on 3.13)
- pip

### Quick install

```bash
git clone https://github.com/<your-org>/TASA_OD_Contest.git
cd TASA_OD_Contest/output
pip install -r requirements.txt
```

If `requirements.txt` is not present, install manually:

```bash
pip install streamlit numpy scipy pandas plotly
```

Tested package versions:

| Package | Tested version |
|---|---|
| streamlit | 1.54.0 |
| numpy | 2.2.4 |
| scipy | 1.16.3 |
| pandas | 2.2.3 |
| plotly | 6.5.2 |

### Run the education app

```bash
streamlit run Orbital_Intercept_app.py
```

Opens at `http://localhost:8501`

### Run the research app

```bash
streamlit run Orbital_Intercept_research_app.py
```

Opens at `http://localhost:8501`

> Both apps import `gmat_style_intercept_sim_v4.py` automatically — keep all three files in the same directory.

---

## File Structure

```
output/
├── gmat_style_intercept_sim_v4.py          # Core physics engine
├── Orbital_Intercept_app.py                # HS / STEM education app
├── Orbital_Intercept_research_app.py       # University / RPO research app
├── gmat_style_intercept_sim_v4.md          # Physics module reference
├── Orbital_Intercept_app.md                # Education app documentation
├── Orbital_Intercept_research_app.md       # Research app documentation
└── README.md                               # This file
```

---

## Theoretical Background

| Topic | Reference |
|---|---|
| Quasi-nonsingular ROE | D'Amico, S. (2010). *Autonomous Formation Flying in Low Earth Orbit*. DLR-FB 2010-09 |
| J2-secular ROE STM | König, Guffanti, D'Amico (2018). *Relative Orbit Elements for Satellites in Elliptical Orbits*, AAS 17-562 |
| Lambert / Izzo solver | Izzo, D. (2015). *Revisiting Lambert's Problem*. Celestial Mechanics and Dynamical Astronomy, 121(1) |
| CW equations | Clohessy & Wiltshire (1960). *Terminal Guidance System for Satellite Rendezvous*, J. Aerosp. Sci. 27(9) |
| NMC condition | Schaub & Junkins (2018). *Analytical Mechanics of Space Systems*, 3rd ed., AIAA |

---

## License

MIT License. See `LICENSE` for details.
