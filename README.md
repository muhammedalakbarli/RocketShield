# RocketShield

**Physics-accurate, multi-layer air defense simulation framework.**

RocketShield models how layered air defense networks detect, track, and intercept incoming missile threats. The project implements the core algorithms found in real-world systems — Proportional Navigation Guidance, Kalman filtering, and radar signal modeling — entirely from publicly available sources (CSIS Missile Threat, Jane's, Army Recognition, Wikipedia).

> **Educational use only.** All weapon specifications are sourced from open, public-domain references.

---

## Key Algorithms

| Component | Algorithm | Details |
|---|---|---|
| Interceptor guidance | Proportional Navigation (PNG) | Navigation constant N=4.0, same as Patriot PAC-3 / Iron Dome |
| Target tracking | 9-state Kalman Filter | State: position + velocity + acceleration in 3D |
| Radar model | Range-dependent Gaussian noise | Detection probability, Doppler estimation, ground clutter |
| Threat prioritization | Weighted scoring AI | Time-to-impact + zone priority + altitude score |

---

## Architecture

```
Radar Detection
      │
      ▼
Kalman Filter Tracker  ──→  Predict future impact point
      │
      ▼
Threat AI  ──→  Score and prioritize all active tracks
      │
      ▼
Battery Manager  ──→  Assign interceptors to threats
      │
      ▼
Proportional Navigation  ──→  Guide interceptor to intercept point
      │
      ▼
Continuous Collision Detection  ──→  Detonation within kill radius
```

---

## Scenarios

### Scenario 1 — Israel vs Turkey (`scenario_israel_turkey.py`)

Multi-wave precision strike campaign against Turkish military infrastructure in the Adana/Incirlik region.

**Attack (Israel) — 17 missiles across 4 waves:**
| Wave | Time | Weapons | Purpose |
|---|---|---|---|
| 1 | T+0s | 4× IAI Harop UCAV | SEAD — suppress Turkish radar |
| 2 | T+30s | 6× Delilah cruise missile | Low-altitude stealth penetration |
| 3 | T+90s | 4× LORA ballistic (Mach 4.5) | High-speed deep strike |
| 4 | T+150s | 3× Spike-NLOS | Precision mopping-up |

**Defense (Turkey) — 6-layer network:**
| Layer | System | Role |
|---|---|---|
| 1 | KORAL EW Jammer | Disrupt GPS guidance at launch |
| 2 | HISAR-A | Short-range (15 km) |
| 3 | HISAR-O+ | Medium-range (25 km) |
| 4 | SiPER Block-1 | Long-range ballistic intercept (100 km) |
| 5 | S-400 | Extreme-range backstop (400 km) |
| 6 | HAWK | Legacy coverage gap fill |

**Output:** Interactive Folium map + Plotly 3D scene

---

### Scenario 2 — Coastal City Defense (`scenario_realworld.py`)

Three-wave saturation attack on a defended coastal city with 8 protected zones.

- 13 incoming threats (Qassam, Grad, decoys, Fajr-5, ballistic)
- 4 Iron Dome-style batteries
- Threat AI prioritizes city center and naval base over open-field impacts
- Shoot-look-shoot tactic for ballistic missiles

**Output:** Matplotlib 3D visualization + after-action statistical report

---

### Scenario 3 — Simple 2D (`simulation.py`)

Single Qassam rocket vs one defense battery. Minimal setup for understanding the core intercept mechanic.

---

## Visualizations

The simulations generate three output types:

**Interactive map (Folium)**
- Satellite/dark tile backgrounds
- Color-coded missile trajectories
- Battery coverage rings
- Protected zone overlays
- Kill/impact event markers with popups

**3D scene (Plotly)**
- Full altitude dimension
- Missile and interceptor flight paths
- Battery and zone positions
- Kill events as 3D markers

**After-action report (Matplotlib)**
- 3D battle theater view
- Top-down 2D map
- Statistics: kill rate, ammo expenditure, zone survival status

---

## Project Structure

```
RocketShield/
├── scenario_israel_turkey.py   # Main scenario: 17 missiles, 10 batteries, geo-referenced
├── scenario_realworld.py       # Coastal city defense, matplotlib visualization
├── simulation.py               # Simple 2D learning scenario
├── simulation3d.py             # 3D version of the simple scenario
│
├── rocket3d.py                 # 3D missile physics (ballistic + cruise flight modes)
├── trajectory.py               # 2D trajectory (simple scenario)
│
├── tracker3d.py                # 9-state Kalman Filter tracker
├── tracker.py                  # 2D Kalman Filter
│
├── interceptor3d.py            # PNG-guided interceptor + Battery3D manager
├── interceptor.py              # 2D interceptor
│
├── radar.py                    # Radar detection model with noise and clutter
├── threat_ai.py                # Threat scoring and engagement assignment
├── terrain.py                  # Protected zones and impact detection
├── threat_types.py             # Threat profile definitions
├── weapons_database.py         # Public-source weapon specifications
└── geo_utils.py                # Geographic coordinate utilities
```

---

## Installation

```bash
git clone https://github.com/muhammedalakbarli/RocketShield.git
cd RocketShield
pip install numpy filterpy matplotlib plotly folium scipy
```

---

## Usage

```bash
# Complex geo-referenced scenario (Israel vs Turkey)
python scenario_israel_turkey.py

# Coastal city defense with after-action report
python scenario_realworld.py

# Simple 2D scenario
python simulation.py
```

---

## Data Sources

All weapon and system specifications are from publicly available sources:

- [CSIS Missile Threat](https://missilethreat.csis.org/)
- Jane's Defence Weekly
- Army Recognition
- Wikipedia — missile and SAM system articles
