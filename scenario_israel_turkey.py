"""
RocketShield -- Israel vs Turkey Air Defense Scenario
=====================================================
EDUCATIONAL SIMULATION ONLY
Based entirely on publicly available data (CSIS, Jane's, Wikipedia, Army Recognition)

Scenario:
  Israel launches a precision strike campaign from the Mediterranean
  against Turkish military infrastructure in southern Turkey.
  Turkey activates its full layered air defense network.

Attack Waves (Israel):
  Wave 1  T+0s    : 4x Harop UCAV (SEAD - suppress Turkish radar)
  Wave 2  T+30s   : 6x Delilah cruise missiles (low-altitude stealth)
  Wave 3  T+90s   : 4x LORA ballistic missiles (high-speed, high-altitude)
  Wave 4  T+150s  : 3x Spike-NLOS (precision, short-range mopping up)

Turkey Defense Layers:
  Layer 1 -- KORAL EW jammer (disrupts GPS guidance at launch)
  Layer 2 -- HISAR-A batteries (short range, 15km)
  Layer 3 -- HISAR-O+ batteries (medium range, 25km)
  Layer 4 -- SiPER Block-1 (long range, 100km, intercepts ballistic)
  Layer 5 -- S-400 (extreme range backstop, 400km)
  Layer 6 -- HAWK (legacy coverage gaps)

Location: Adana/Incirlik region, southern Turkey
          Origin: 37.000N, 35.400E
"""

import numpy as np
import json
import webbrowser
import folium
from folium import plugins
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from rocket3d      import Rocket3D
from tracker3d     import RocketTracker3D
from interceptor3d import Interceptor3D
from threat_ai     import ThreatAI
from radar         import RadarSystem
from terrain       import Terrain, ProtectedZone
from weapons_database import (ISRAEL_WEAPONS, TURKEY_DEFENSE,
                               PROTECTED_ZONES_TR)

# ── Geographic reference ──────────────────────────────────────────────────────
ORIGIN_LAT = 37.000
ORIGIN_LON = 35.400
M_PER_LAT  = 111320.0
M_PER_LON  = 111320.0 * np.cos(np.radians(ORIGIN_LAT))

def sim_to_geo(x, z):
    lat = ORIGIN_LAT + z / M_PER_LAT
    lon = ORIGIN_LON + x / M_PER_LON
    return lat, lon

# ── Simulation constants ──────────────────────────────────────────────────────
DT             = 0.1
TRACKER_WARMUP = 20

# ── Defense battery layout ────────────────────────────────────────────────────
# Attacks come from west/southwest (Mediterranean Sea)
DEFENSE_LAYOUT = [
    # (pos_xyz,  system_type,  battery_id,  name)
    ([-8000,  0,  0],     "SIPER",   0, "SiPER-Alpha"),    # Extreme forward
    ([-6000,  0,  2000],  "HISAR_O", 1, "HISAR-O Bravo"),
    ([-6000,  0, -2000],  "HISAR_O", 2, "HISAR-O Charlie"),
    ([-4000,  0,  0],     "HISAR_A", 3, "HISAR-A Delta"),
    ([-3000,  0,  3000],  "HISAR_A", 4, "HISAR-A Echo"),
    ([-3000,  0, -3000],  "HISAR_A", 5, "HISAR-A Foxtrot"),
    ([-10000, 0,  0],     "S400",    6, "S-400 Golf"),     # Backstop
    ([-5000,  0,  1000],  "HAWK",    7, "HAWK Hotel"),
    ([-5000,  0, -1000],  "HAWK",    8, "HAWK India"),
    ([-2000,  0,  0],     "SIPER",   9, "SiPER-Juliet"),   # City defense
]

# KORAL EW positions
KORAL_POSITIONS = [
    [-7000, 100,  1500],
    [-7000, 100, -1500],
]

# Radar network
RADAR_POSITIONS = [
    [-12000, 200,    0],
    [-10000, 200,  3000],
    [-10000, 200, -3000],
    [-8000,  200,  1500],
    [-8000,  200, -1500],
    [-6000,  150,    0],
]


class DefenseBattery:
    """Represents a single Turkish air defense battery."""

    def __init__(self, pos, system_type, battery_id, name):
        self.pos      = np.array(pos, dtype=float)
        self.sysname  = system_type
        self.id       = battery_id
        self.name     = name
        self.spec     = TURKEY_DEFENSE[system_type]
        self.ammo     = self.spec["ammo"]
        self.active   = True
        self.kills    = 0
        self.fired    = 0
        self.disabled = False   # can be disabled by Harop

        # Interceptor pool
        self.interceptors = []
        for i in range(self.ammo):
            intcpt = Interceptor3D(pos,
                                   speed=self.spec["interceptor_speed"],
                                   kill_radius=self.spec["kill_radius_m"],
                                   ammo_id=i)
            self.interceptors.append(intcpt)

    def can_engage(self, threat_pos, threat_type):
        if self.disabled or self.ammo <= 0:
            return False
        spec = self.spec
        dist = np.linalg.norm(np.array(threat_pos) - self.pos)
        alt  = threat_pos[1]

        # Range check
        if dist > spec["range_m"]:
            return False
        # Altitude check
        if alt > spec["max_altitude_m"]:
            return False
        # Type capability check
        if threat_type == "BALLISTIC" and not spec["can_counter_ballistic"]:
            return False
        if threat_type in ("CRUISE","LOITERING") and not spec["can_counter_cruise"]:
            return False
        return True

    def fire(self, aim_point, target_id):
        available = [i for i in self.interceptors if i.is_available()]
        if not available:
            return None
        intcpt = available[0]
        intcpt.target_id = target_id
        intcpt.launch_toward(aim_point)
        self.ammo  -= 1
        self.fired += 1
        return intcpt

    def status(self):
        state = "DISABLED" if self.disabled else f"{self.ammo} rds"
        return f"{self.name} [{self.spec['label']}]: {state}, kills={self.kills}"


class KORALJammer:
    """Electronic warfare -- disrupts GPS guidance of incoming missiles."""
    def __init__(self, pos, spec):
        self.pos  = np.array(pos, dtype=float)
        self.spec = spec
        self.active = True
        self.jams   = 0

    def try_jam(self, missile_pos, missile_type):
        if not self.active:
            return False
        dist = np.linalg.norm(np.array(missile_pos) - self.pos)
        if dist > self.spec["jam_radius_m"]:
            return False
        # Higher chance vs GPS-guided (cruise/loitering), lower vs INS (ballistic)
        eff = self.spec["jam_effectiveness"]
        if missile_type == "BALLISTIC":
            eff *= 0.2   # ballistic uses INS, harder to jam
        if np.random.rand() < eff:
            self.jams += 1
            return True
        return False


def compute_intercept_point(tracker, battery_pos, i_speed, steps=4000):
    p  = tracker.get_position().copy()
    v  = tracker.get_velocity().copy()
    g  = 9.81; dt = 0.1
    bp = np.array(battery_pos)
    for t in range(1, steps):
        v[1] -= g * dt
        p    += v * dt
        if p[1] < 0:
            break
        if i_speed * t * dt >= np.linalg.norm(p - bp):
            return p.copy()
    p[1] = max(p[1], 0)
    return p.copy()


def build_attack_waves():
    """Build Israel's attack wave plan with real weapon parameters."""
    np.random.seed(99)
    waves = []

    # Target positions (Turkish military assets)
    targets = {
        "INCIRLIK":  [0,    0,    0],
        "ADANA":     [2000, 0,  1500],
        "CEYHAN":    [4000, 0,  -500],
        "RADAR_N":   [-2000,0,  2000],
        "LOGISTICS": [-1000,0,   500],
        "POWER":     [1500, 0, -1000],
    }

    # ── Wave 1: T+0s -- 4x Harop UCAV (SEAD -- kill radar & air defense) ──
    harop_targets = [
        targets["RADAR_N"],
        [-8000, 0, 0],     # SiPER battery position
        [-6000, 0, 2000],  # HISAR battery
        [-6000, 0,-2000],  # HISAR battery
    ]
    for i, tgt in enumerate(harop_targets):
        lp = [-25000 + i*500, 0, -8000 + i*1500]
        waves.append((0, "HAROP", lp, tgt))

    # ── Wave 2: T+30s -- 6x Delilah cruise missiles (stealth, low altitude) ──
    delilah_targets = [
        targets["INCIRLIK"],
        targets["LOGISTICS"],
        targets["INCIRLIK"],
        targets["ADANA"],
        targets["POWER"],
        targets["LOGISTICS"],
    ]
    for i, tgt in enumerate(delilah_targets):
        lp = [-22000 + i*300, 0, -6000 + i*1200]
        waves.append((300, "DELILAH", lp, tgt))

    # ── Wave 3: T+90s -- 4x LORA ballistic missiles ──
    # Launched from ~200km standoff (Mediterranean / Israeli naval vessels)
    # Max range at 1530m/s = v^2/g = 238km, so 200km gives realistic lofted arc
    lora_targets = [
        targets["INCIRLIK"],
        targets["ADANA"],
        targets["CEYHAN"],
        targets["POWER"],
    ]
    for i, tgt in enumerate(lora_targets):
        lp = [-195000 + i*3000, 0, -18000 + i*6000]
        waves.append((900, "LORA", lp, tgt))

    # ── Wave 4: T+150s -- 3x Spike-NLOS (mopping up) ──
    spike_targets = [
        targets["ADANA"],
        targets["CEYHAN"],
        targets["ADANA"],
    ]
    for i, tgt in enumerate(spike_targets):
        lp = [-8000 + i*200, 0, -4000 + i*1000]
        waves.append((1500, "SPIKE_NLOS", lp, tgt))

    return waves


# ── Main Simulation ───────────────────────────────────────────────────────────

def run():
    np.random.seed(99)

    print("=" * 70)
    print("  ROCKETSHIELD -- ISRAEL VS TURKEY AIR DEFENSE SCENARIO")
    print("  Educational simulation | Public data only")
    print("  Location: Adana/Incirlik region, southern Turkey")
    print("=" * 70)

    # Terrain
    terrain = Terrain(width=20000, depth=12000)
    for name, pos, prio, rad in PROTECTED_ZONES_TR:
        terrain.add_zone(ProtectedZone(pos, name, prio, rad))

    # Defense batteries
    batteries = [DefenseBattery(pos, stype, bid, name)
                 for pos, stype, bid, name in DEFENSE_LAYOUT]

    # KORAL jammers
    korals = [KORALJammer(kp, TURKEY_DEFENSE["KORAL"])
              for kp in KORAL_POSITIONS]

    # Radar network
    radars = [RadarSystem(rp, max_range=150000, clutter_rate=0.01)
              for rp in RADAR_POSITIONS]

    # Threat AI
    zone_tuples = [(z.pos, z.priority, z.radius) for z in terrain.zones]
    ai = ThreatAI(protected_zones=zone_tuples)

    # Build missiles from waves
    wave_data   = build_attack_waves()
    all_missiles = []
    missile_meta = {}

    for mid, (delay, wtype, lpos, tgt) in enumerate(wave_data):
        spec       = ISRAEL_WEAPONS[wtype]
        spd        = spec["speed"]
        noise      = spec["noise"]
        cruise_alt = spec.get("altitude_m")   # None -> ballistic
        m = Rocket3D(lpos, tgt, speed=spd, noise=noise, rocket_id=mid,
                     cruise_altitude=cruise_alt)
        m.wave_delay = delay
        m.wtype      = wtype
        m.is_decoy   = False
        all_missiles.append(m)
        missile_meta[mid] = spec

    # Simulation state
    trackers        = {}
    engaged         = {}
    destroyed       = set()
    jammed          = set()
    koral_rolled    = set()   # missiles that have had their one KORAL jam attempt
    impacted        = {}
    harop_kills     = []    # harop kills disable batteries
    disabled_bats   = set()

    missile_paths    = {m.id: [m.pos.copy()] for m in all_missiles}
    intcpt_paths     = {}
    intercept_events = []
    active_missiles  = []
    pending_missiles = list(all_missiles)

    TOTAL_STEPS = 4000
    step        = 0

    wave_names = {
        0:    "WAVE 1 -- IAI Harop UCAV (SEAD -- Suppress Air Defenses)",
        300:  "WAVE 2 -- IAI Delilah Cruise Missiles (Stealth Low-Alt)",
        900:  "WAVE 3 -- IAI LORA Ballistic Missiles (Mach 4.5)",
        1500: "WAVE 4 -- Rafael Spike-NLOS (Precision Strike)",
    }

    print(f"\n  {'Time':>7}  Event")
    print(f"  {'-'*7}  {'-'*62}")

    def log(s, msg, prefix=""):
        t = s * DT
        print(f"  {t:>6.1f}s  {prefix}{msg}")

    while step < TOTAL_STEPS:

        # Activate missiles
        for m in list(pending_missiles):
            if step >= m.wave_delay:
                if step == m.wave_delay and m.wave_delay in wave_names:
                    print(f"\n  {'='*70}")
                    print(f"  T+{m.wave_delay*DT:.0f}s  {wave_names[m.wave_delay]}")
                    print(f"  {'='*70}")
                active_missiles.append(m)
                pending_missiles.remove(m)

        if not active_missiles and not pending_missiles:
            break

        still_active = []

        for missile in active_missiles:
            if missile.id in destroyed:
                continue

            true_pos = missile.step()
            if true_pos is None:
                impact = missile.pos.copy()
                impacted[missile.id] = impact
                hit, zone = terrain.check_impact(impact)
                spec = missile_meta[missile.id]

                # Harop kills disable the battery it hits
                if spec.get("anti_radar") and missile.id not in destroyed:
                    # Find nearest battery to impact
                    nearest = None
                    min_dist = 2000
                    for bat in batteries:
                        d = np.linalg.norm(bat.pos - np.array(impact))
                        if d < min_dist and not bat.disabled:
                            min_dist = d
                            nearest  = bat
                    if nearest:
                        nearest.disabled = True
                        disabled_bats.add(nearest.id)
                        log(step,
                            f"[HAROP] {spec['label']}-{missile.id} hit"
                            f" {nearest.name} -- BATTERY DISABLED",
                            prefix="!!! ")
                        harop_kills.append((impact.copy(), missile.id, nearest.name))
                    else:
                        log(step, f"[HAROP] {spec['label']}-{missile.id}"
                            f" missed battery, impacted ground")
                elif hit:
                    log(step,
                        f"!!! {spec['label']}-{missile.id}"
                        f" STRUCK {zone.name} !!!",
                        prefix=">>> ")
                else:
                    log(step,
                        f"{spec['label']}-{missile.id} impacted open ground")
                continue

            missile_paths[missile.id].append(true_pos.copy())
            spec  = missile_meta[missile.id]
            wtype = missile.wtype

            # KORAL jamming -- one-time attempt when missile enters ~20km zone
            # HAROP uses radar homing (no GPS to jam), skip entirely
            if (missile.id not in jammed
                    and missile.id not in koral_rolled
                    and spec.get("type") != "LOITERING"):
                for koral in korals:
                    dist_to_koral = np.linalg.norm(
                        np.array(true_pos) - koral.pos)
                    if dist_to_koral < 20000:
                        koral_rolled.add(missile.id)
                        mtype = spec.get("type", "CRUISE")
                        # Base effectiveness: 30% cruise, 5% ballistic (INS)
                        eff = 0.05 if mtype == "BALLISTIC" else 0.30
                        # Delilah has INS backup (can_jam=True) -> halve chance
                        if spec.get("can_jam"):
                            eff *= 0.5
                        if koral.active and np.random.rand() < eff:
                            jammed.add(missile.id)
                            koral.jams += 1
                            log(step,
                                f"KORAL jammed {spec['label']}-{missile.id}"
                                f" -- guidance disrupted (eff={eff:.0%})")
                            missile.vx += np.random.randn() * 60
                            missile.vz += np.random.randn() * 60
                        break

            # Radar detection
            detected, noisy_pos = False, None
            for radar in radars:
                # Harop is very stealthy, harder to detect
                rcs_factor = spec.get("rcs", 0.1)
                pd_mod     = min(1.0, rcs_factor / 0.1)
                ok, np_, _ = radar.detect(true_pos, missile.velocity())
                if ok and np.random.rand() < pd_mod:
                    noisy_pos = np_
                    detected  = True
                    break

            if not detected:
                still_active.append(missile)
                continue

            # Kalman tracking
            if missile.id not in trackers:
                trackers[missile.id] = RocketTracker3D(noisy_pos)
            else:
                trackers[missile.id].update(noisy_pos)

            tracker = trackers[missile.id]

            # Engagement decision
            if (tracker.initialized
                    and missile.id not in engaged
                    and missile.id not in destroyed
                    and step >= missile.wave_delay + TRACKER_WARMUP):

                impact_pred = tracker.predict_impact()
                tti         = tracker.time_to_impact()

                # Find best battery
                best_bat = None
                best_score = -1
                for bat in batteries:
                    if not bat.can_engage(true_pos, spec.get("type","CRUISE")):
                        continue
                    dist  = np.linalg.norm(bat.pos - np.array(true_pos))
                    ammo  = bat.ammo
                    score = ammo * 10 - dist / 1000
                    if score > best_score:
                        best_score = score
                        best_bat   = bat

                if best_bat:
                    pk   = best_bat.spec["pk"]
                    aim  = compute_intercept_point(
                        tracker, best_bat.pos,
                        best_bat.spec["interceptor_speed"])
                    intcpt = best_bat.fire(aim, missile.id)
                    if intcpt:
                        engaged[missile.id] = (intcpt, best_bat)
                        key = f"{best_bat.id}_{intcpt.id}"
                        intcpt_paths[key] = intcpt.path
                        log(step,
                            f"{best_bat.name} engages"
                            f" {spec['label']}-{missile.id}"
                            f" [TTI={tti:.0f}s, Pk={pk:.0%}]")

                        # Shoot-look-shoot for LORA and Delilah
                        if spec.get("type") in ("BALLISTIC","CRUISE"):
                            intcpt2 = best_bat.fire(aim, missile.id)
                            if intcpt2:
                                key2 = f"{best_bat.id}_{intcpt2.id}"
                                intcpt_paths[key2] = intcpt2.path
                                log(step, f"  2nd interceptor fired"
                                    f" (shoot-look-shoot)")

            still_active.append(missile)

        active_missiles = [m for m in still_active
                           if m.active and m.id not in destroyed]

        # Step interceptors
        for mid in list(engaged.keys()):
            if mid in destroyed:
                continue
            intcpt, battery = engaged[mid]
            if intcpt.destroyed or mid not in trackers:
                continue
            tracker = trackers[mid]
            intcpt.guide(tracker.get_position(), tracker.get_velocity())
            intcpt.step()

            true_missile = next((m for m in all_missiles if m.id == mid), None)
            if true_missile and true_missile.active and mid not in destroyed:
                spec = missile_meta[mid]
                pk = battery.spec["pk"]
                if intcpt.check_intercept(true_missile.pos,
                                          true_missile.velocity()):
                    if np.random.rand() < pk:
                        destroyed.add(mid)
                        terrain.register_intercept(true_missile.pos)
                        p = true_missile.pos
                        battery.kills += 1
                        log(step,
                            f"KILL: {spec['label']}-{mid}"
                            f" [{battery.spec['label']}]"
                            f" alt={p[1]:.0f}m miss={intcpt.miss_dist:.1f}m")
                        intercept_events.append((p.copy(), mid, spec, battery))
                        ai.record_engagement(mid, intcpt.id, True)
                        active_missiles = [m for m in active_missiles
                                           if m.id != mid]
                    else:
                        log(step,
                            f"MISS: {battery.spec['label']} hit"
                            f" {spec['label']}-{mid} but failed to kill"
                            f" (Pk={pk:.0%})")

        step += 1

    # ── After-Action Report ──────────────────────────────────────────────────
    total_missiles = len(all_missiles)
    n_destroyed    = len(destroyed)
    n_impacted     = len(impacted)
    n_jammed       = len(jammed)
    n_harop_kills  = len(harop_kills)
    city_hits      = sum(z.hits for z in terrain.zones if z.priority == 1)

    print(f"\n{'='*70}")
    print("  BATTLE OUTCOME")
    print(f"{'='*70}")
    print(f"\n  ISRAEL ATTACK SUMMARY")
    print(f"  Missiles launched : {total_missiles}")
    print(f"  Intercepted       : {n_destroyed}")
    hit_count = len([m for m in impacted if not missile_meta[m].get("is_decoy")])
    print(f"  Reached targets   : {hit_count}")
    print(f"  Jammed by KORAL   : {n_jammed}")
    print(f"  Batteries disabled: {n_harop_kills}"
          f" ({', '.join(h[2] for h in harop_kills) if harop_kills else 'none'})")

    print(f"\n  TURKEY DEFENSE SUMMARY")
    total_ammo_used = sum(b.fired for b in batteries)
    total_ammo_left = sum(b.ammo for b in batteries)
    print(f"  Interceptors fired: {total_ammo_used}")
    print(f"  Interceptors left : {total_ammo_left}")
    for bat in batteries:
        print(f"    {bat.status()}")

    print(f"\n  PROTECTED ZONE STATUS")
    for zone in terrain.zones:
        if zone.priority <= 2:
            st = "INTACT" if zone.hits == 0 else f"STRUCK x{zone.hits}"
            sv = f" ({zone.saved} intercepted)" if zone.saved > 0 else ""
            col = "[OK]" if zone.hits == 0 else "[HIT]"
            print(f"  {col} {zone.name:<30} {st}{sv}")

    print(f"\n  Kill rate   : {100*n_destroyed/max(total_missiles,1):.0f}%")
    print(f"  City hits   : {city_hits}")
    print(f"{'='*70}\n")

    return (all_missiles, missile_paths, batteries, terrain,
            intercept_events, impacted, missile_meta, intcpt_paths,
            harop_kills, jammed, korals)


# ── Interactive Map ───────────────────────────────────────────────────────────

def build_map(all_missiles, missile_paths, batteries, terrain,
              intercept_events, impacted, missile_meta, intcpt_paths,
              harop_kills, jammed, korals):

    print("  Building real map...")
    m = folium.Map(location=[ORIGIN_LAT, ORIGIN_LON],
                   zoom_start=9, tiles=None)

    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/'
              'World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='ESRI', name='Satellite', overlay=False
    ).add_to(m)
    folium.TileLayer('CartoDB dark_matter',
                     name='Dark Map', overlay=False).add_to(m)

    weapon_colors = {
        "HAROP":      "#ff9900",
        "DELILAH":    "#ff4400",
        "LORA":       "#ff0000",
        "SPIKE_NLOS": "#cc3300",
    }

    # Protected zones
    prio_colors = {1:"#ff4466", 2:"#ffaa00", 3:"#4488ff"}
    for zone in terrain.zones:
        lat, lon = sim_to_geo(zone.pos[0], zone.pos[2])
        col = prio_colors[zone.priority]
        status = "INTACT" if zone.hits == 0 else f"STRUCK x{zone.hits}"
        folium.Circle([lat, lon], radius=zone.radius,
                      color=col, fill=True, fill_opacity=0.12, weight=2,
                      tooltip=f"<b>{zone.name}</b><br>{zone.priority_label()}<br>{status}"
                      ).add_to(m)
        folium.Marker([lat, lon],
                      icon=folium.DivIcon(
                          html=f'<div style="font-size:8px;color:{col};'
                               f'font-weight:bold;white-space:nowrap;'
                               f'text-shadow:1px 1px 3px black">{zone.name}</div>',
                          icon_size=(160, 18), icon_anchor=(80, 9)
                      )).add_to(m)

    # Defense batteries
    for bat in batteries:
        lat, lon = sim_to_geo(bat.pos[0], bat.pos[2])
        col  = bat.spec["color"]
        icon = "times" if bat.disabled else "shield"
        icolor = "red" if bat.disabled else "green"
        label = bat.spec["label"]
        rng   = bat.spec["range_m"]
        folium.Circle([lat, lon], radius=rng,
                      color=col, fill=False, weight=1,
                      opacity=0.3, dash_array="5 5").add_to(m)
        folium.Marker([lat, lon],
                      icon=folium.Icon(color=icolor, icon=icon, prefix='fa'),
                      tooltip=f"<b>{bat.name}</b><br>{label}<br>"
                              f"Range: {rng/1000:.0f}km<br>"
                              f"Ammo: {bat.ammo}/{bat.spec['ammo']}<br>"
                              f"{'DISABLED by Harop!' if bat.disabled else 'ACTIVE'}"
                      ).add_to(m)

    # KORAL jammers
    for koral in korals:
        lat, lon = sim_to_geo(koral.pos[0], koral.pos[2])
        folium.Circle([lat, lon], radius=koral.spec["jam_radius_m"],
                      color="#ffff44", fill=True, fill_opacity=0.04,
                      weight=1, dash_array="3 5",
                      tooltip=f"KORAL EW Jammer<br>Jams: {koral.jams}").add_to(m)
        folium.Marker([lat, lon],
                      icon=folium.DivIcon(
                          html='<div style="font-size:9px;color:#ffff44;'
                               'font-weight:bold">KORAL EW</div>',
                          icon_size=(80,16), icon_anchor=(40,8)
                      )).add_to(m)

    # Missile trajectories
    for missile in all_missiles:
        path = missile_paths.get(missile.id, [])
        if len(path) < 2:
            continue
        spec   = missile_meta[missile.id]
        wtype  = missile.wtype
        col    = weapon_colors.get(wtype, "#ff4444")
        latlon = [[sim_to_geo(p[0], p[2])[0],
                   sim_to_geo(p[0], p[2])[1]] for p in path]
        status = "INTERCEPTED" if missile.id in [e[1] for e in intercept_events] \
                 else ("JAMMED" if missile.id in jammed else "HIT TARGET")
        folium.PolyLine(
            latlon, color=col, weight=2.5, opacity=0.8,
            tooltip=f"<b>{spec['label']}-{missile.id}</b><br>"
                    f"Type: {wtype}<br>Speed: {spec['speed']}m/s<br>"
                    f"Warhead: {spec['warhead_kg']}kg<br>"
                    f"CEP: {spec['cep_m']}m<br>Status: {status}"
        ).add_to(m)
        if latlon:
            folium.CircleMarker(
                latlon[0], radius=5, color=col,
                fill=True, fill_color=col, fill_opacity=0.9,
                tooltip=f"Launch: {spec['label']}-{missile.id}"
            ).add_to(m)

    # Interceptor paths
    for key, path in intcpt_paths.items():
        if len(path) < 2:
            continue
        latlon = [[sim_to_geo(p[0], p[2])[0],
                   sim_to_geo(p[0], p[2])[1]] for p in path]
        folium.PolyLine(
            latlon, color='#00ff88', weight=1.5,
            opacity=0.6, dash_array="4 4",
            tooltip="Turkish interceptor"
        ).add_to(m)

    # Kill events
    for pos, mid, spec, bat in intercept_events:
        lat, lon = sim_to_geo(pos[0], pos[2])
        folium.Marker([lat, lon],
                      icon=folium.DivIcon(
                          html='<div style="font-size:18px">&#128165;</div>',
                          icon_size=(24,24), icon_anchor=(12,12)),
                      tooltip=f"KILL: {spec['label']}-{mid}<br>"
                              f"By: {bat.name}<br>Alt: {pos[1]:.0f}m"
                      ).add_to(m)

    # Impact events
    for mid, pos in impacted.items():
        spec = missile_meta[mid]
        if spec.get("anti_radar"):
            continue   # Harop handled separately
        lat, lon = sim_to_geo(pos[0], pos[2])
        folium.Marker([lat, lon],
                      icon=folium.DivIcon(
                          html='<div style="font-size:20px">&#128308;</div>',
                          icon_size=(24,24), icon_anchor=(12,12)),
                      tooltip=f"IMPACT: {spec['label']}-{mid}<br>"
                              f"Warhead: {spec['warhead_kg']}kg"
                      ).add_to(m)

    # Harop kills (battery disabled)
    for pos, mid, bat_name in harop_kills:
        lat, lon = sim_to_geo(pos[0], pos[2])
        folium.Marker([lat, lon],
                      icon=folium.DivIcon(
                          html='<div style="font-size:16px">&#9889;</div>',
                          icon_size=(20,20), icon_anchor=(10,10)),
                      tooltip=f"HAROP strike: {bat_name} DISABLED"
                      ).add_to(m)

    # Title + Legend
    title = """
    <div style="position:fixed;top:15px;left:50%;transform:translateX(-50%);
                z-index:1000;background:rgba(4,4,12,0.92);
                border:1px solid #ff4444;border-radius:8px;
                padding:10px 20px;font-family:monospace;text-align:center">
        <div style="color:#ff4444;font-size:14px;font-weight:bold">
            ISRAEL vs TURKEY -- AIR DEFENSE SIMULATION
        </div>
        <div style="color:#aaaaaa;font-size:10px;margin-top:3px">
            Educational scenario | Adana/Incirlik region, southern Turkey
        </div>
    </div>"""

    legend = """
    <div style="position:fixed;bottom:30px;right:15px;z-index:1000;
                background:rgba(4,4,12,0.90);border:1px solid #333;
                border-radius:6px;padding:10px 14px;
                font-family:monospace;font-size:10px;color:#ccc">
        <b style="color:#aaa">ISRAEL WEAPONS</b><br>
        <span style="color:#ff9900">--</span> IAI Harop (anti-radar UCAV)<br>
        <span style="color:#ff4400">--</span> IAI Delilah (cruise missile)<br>
        <span style="color:#ff0000">--</span> IAI LORA (ballistic, Mach 4.5)<br>
        <span style="color:#cc3300">--</span> Spike-NLOS (precision)<br>
        <br><b style="color:#aaa">TURKEY DEFENSE</b><br>
        <span style="color:#00ff88">--</span> Interceptors<br>
        <span style="color:#ffff44">&#9675;</span> KORAL EW jammer zone<br>
        &#128165; Kill &nbsp; &#128308; Impact &nbsp; &#9889; Battery disabled
    </div>"""

    m.get_root().html.add_child(folium.Element(title))
    m.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl(collapsed=False).add_to(m)

    out = 'C:/Users/Mehemmed0102/Desktop/layiheler/RocketShield/israel_turkey_map.html'
    m.save(out)
    print(f"  Map saved: {out}")
    return out


# ── Plotly 3D ─────────────────────────────────────────────────────────────────

def build_3d(all_missiles, missile_paths, batteries, terrain,
             intercept_events, impacted, missile_meta, intcpt_paths,
             harop_kills, jammed=None, korals=None):

    print("  Building 3D visualization...")
    fig = make_subplots(
        rows=1, cols=1,
        specs=[[{"type":"scene"}]]
    )

    wcolors = {
        "HAROP":      "#ff9900",
        "DELILAH":    "#ff4400",
        "LORA":       "#ff0000",
        "SPIKE_NLOS": "#cc3300",
    }
    plotted = set()

    # Missile paths
    for missile in all_missiles:
        path = missile_paths.get(missile.id, [])
        if len(path) < 2:
            continue
        pts  = np.array(path)
        spec = missile_meta[missile.id]
        wt   = missile.wtype
        col  = wcolors.get(wt, "#ff4444")
        lats = [sim_to_geo(p[0], p[2])[0] for p in path]
        lons = [sim_to_geo(p[0], p[2])[1] for p in path]
        alts = [float(p[1]) for p in path]
        show = wt not in plotted
        plotted.add(wt)
        fig.add_trace(go.Scatter3d(
            x=lons, y=lats, z=alts,
            mode='lines',
            line=dict(color=col, width=3),
            opacity=0.85,
            name=spec["label"] if show else "",
            showlegend=show,
            hovertemplate=f"<b>{spec['label']}-{missile.id}</b><br>"
                          "Lon:%{x:.4f} Lat:%{y:.4f}<br>"
                          "Alt:%{z:.0f}m<extra></extra>"
        ))

    # Interceptor paths
    first = True
    for key, path in intcpt_paths.items():
        if len(path) < 2:
            continue
        lats = [sim_to_geo(p[0], p[2])[0] for p in path]
        lons = [sim_to_geo(p[0], p[2])[1] for p in path]
        alts = [float(p[1]) for p in path]
        fig.add_trace(go.Scatter3d(
            x=lons, y=lats, z=alts,
            mode='lines',
            line=dict(color='#00ff88', width=1.5),
            opacity=0.5,
            name='Turkish Interceptor' if first else "",
            showlegend=first,
            hovertemplate="Interceptor Alt:%{z:.0f}m<extra></extra>"
        ))
        first = False

    # Kill markers
    if intercept_events:
        kl = [(sim_to_geo(p[0], p[2])[0],
               sim_to_geo(p[0], p[2])[1],
               float(p[1]),
               f"KILL: {sp['label']}-{mid}<br>{bat.name}<br>Alt:{p[1]:.0f}m")
              for p, mid, sp, bat in intercept_events]
        fig.add_trace(go.Scatter3d(
            x=[k[1] for k in kl], y=[k[0] for k in kl],
            z=[k[2] for k in kl],
            mode='markers',
            marker=dict(size=10, color='#ffff00', symbol='diamond'),
            name='Intercept Kill',
            hovertext=[k[3] for k in kl], hoverinfo='text'
        ))

    # Impact markers
    imp_data = [(sim_to_geo(pos[0], pos[2])[0],
                 sim_to_geo(pos[0], pos[2])[1],
                 f"IMPACT: {missile_meta[mid]['label']}-{mid}")
                for mid, pos in impacted.items()]
    if imp_data:
        fig.add_trace(go.Scatter3d(
            x=[d[1] for d in imp_data],
            y=[d[0] for d in imp_data],
            z=[0]*len(imp_data),
            mode='markers',
            marker=dict(size=10, color='#ff0000', symbol='x'),
            name='Impact', hovertext=[d[2] for d in imp_data],
            hoverinfo='text'
        ))

    # Battery positions
    for bat in batteries:
        lat, lon = sim_to_geo(bat.pos[0], bat.pos[2])
        col = "#ff4444" if bat.disabled else bat.spec["color"]
        fig.add_trace(go.Scatter3d(
            x=[lon], y=[lat], z=[0],
            mode='markers+text',
            marker=dict(size=7, color=col,
                        symbol='diamond',
                        opacity=0.4 if bat.disabled else 1.0),
            text=[bat.name],
            textfont=dict(size=8, color=col),
            textposition='top center',
            name=bat.name,
            showlegend=False,
            hovertemplate=f"<b>{bat.name}</b><br>{bat.spec['label']}<br>"
                          f"{'DISABLED' if bat.disabled else 'ACTIVE'}"
                          f"<extra></extra>"
        ))

    # Protected zones
    prio_colors = {1:'#ff4466', 2:'#ffaa00', 3:'#4488ff'}
    for zone in terrain.zones:
        if zone.priority > 2:
            continue
        lat0, lon0 = sim_to_geo(zone.pos[0], zone.pos[2])
        angles     = np.linspace(0, 2*np.pi, 40)
        dlat = zone.radius / M_PER_LAT
        dlon = zone.radius / M_PER_LON
        col  = prio_colors[zone.priority]
        fig.add_trace(go.Scatter3d(
            x=list(lon0 + dlon * np.cos(angles)) + [lon0 + dlon],
            y=list(lat0 + dlat * np.sin(angles)) + [lat0 + dlat],
            z=[0]*41,
            mode='lines',
            line=dict(color=col, width=2),
            opacity=0.5,
            name=zone.name,
            showlegend=True,
            hovertemplate=f"<b>{zone.name}</b><br>"
                          f"{'STRUCK' if zone.hits>0 else 'INTACT'}"
                          f"<extra></extra>"
        ))

    # Ground plane
    lon_r = np.linspace(34.9, 36.0, 15)
    lat_r = np.linspace(36.4, 37.6, 15)
    lg, latg = np.meshgrid(lon_r, lat_r)
    fig.add_trace(go.Surface(
        x=lg, y=latg, z=np.zeros_like(lg),
        colorscale=[[0,'rgba(20,40,80,0.2)'],[1,'rgba(30,60,120,0.2)']],
        showscale=False, opacity=0.2,
        hoverinfo='skip', name='Ground'
    ))

    fig.update_layout(
        title=dict(
            text='<b>Israel vs Turkey -- 3D Air Defense Simulation</b><br>'
                 '<sub>Adana/Incirlik region | Educational scenario | '
                 'Public data only</sub>',
            font=dict(size=15, color='#ff4444'),
            x=0.5, xanchor='center'
        ),
        paper_bgcolor='#06060f',
        scene=dict(
            xaxis=dict(title='Longitude', backgroundcolor='#080818',
                       gridcolor='#1a1a3a', showbackground=True,
                       color='#888888'),
            yaxis=dict(title='Latitude',  backgroundcolor='#080818',
                       gridcolor='#1a1a3a', showbackground=True,
                       color='#888888'),
            zaxis=dict(title='Altitude (m)', backgroundcolor='#0a0a20',
                       gridcolor='#1a1a3a', showbackground=True,
                       color='#888888'),
            bgcolor='#06060f',
            camera=dict(eye=dict(x=0.4, y=-2.0, z=0.9)),
            aspectratio=dict(x=3, y=2.5, z=0.9),
            aspectmode='manual'
        ),
        legend=dict(bgcolor='rgba(6,6,15,0.85)', bordercolor='#333355',
                    borderwidth=1, font=dict(color='#cccccc', size=9),
                    x=0.01, y=0.99),
        margin=dict(l=0, r=0, t=70, b=0),
        height=820
    )

    out = 'C:/Users/Mehemmed0102/Desktop/layiheler/RocketShield/israel_turkey_3d.html'
    fig.write_html(out)
    print(f"  3D view saved: {out}")
    return out


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import webbrowser

    results = run()
    map_path  = build_map(*results)
    plot_path = build_3d(*results)

    print("  Opening in browser...")
    webbrowser.open('file:///' + map_path.replace('\\', '/'))
    webbrowser.open('file:///' + plot_path.replace('\\', '/'))
    print("  Done.")
