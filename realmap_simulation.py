"""
RocketShield -- Real Map Visualization
=======================================
Runs the full defensive simulation and renders it on:
  1. Interactive HTML map (Folium + OpenStreetMap satellite)
     -- Animated rocket & interceptor trajectories
     -- Real geographic coordinates (Izmir, Turkey scenario)
     -- Protected zones, battery positions, kill/impact markers

  2. Plotly 3D visualization
     -- 3D trajectories over real terrain elevation
     -- Interactive rotation, zoom, hover info
     -- Battle timeline color-coded by threat type
"""

import numpy as np
import json
import webbrowser
import os
import folium
from folium import plugins
import plotly.graph_objects as go
import plotly.io as pio

from rocket3d      import Rocket3D
from tracker3d     import RocketTracker3D
from interceptor3d import Battery3D
from threat_ai     import ThreatAI
from radar         import RadarSystem
from terrain       import Terrain, ProtectedZone
from threat_types  import THREAT_PROFILES
from geo_utils     import sim_to_geo, path_to_geo, pos_to_geo, ORIGIN_LAT, ORIGIN_LON


# ── Scenario (same as realworld but mapped to real coordinates) ───────────────
DT             = 0.1
TRACKER_WARMUP = 15
INTCPT_SPEED   = 750

# City at origin = Izmir (38.42N, 27.13E)
# Simulation x = east, z = north (meters from origin)
ZONES = [
    ("IZMIR CITY CENTER", [0,    0,  0],      1, 700),
    ("IZMIR PORT",        [-800, 0,  600],    1, 400),
    ("ADNAN AIRPORT",     [-1500,0, -800],    1, 600),
    ("POWER PLANT",       [800,  0, -1000],   2, 350),
    ("MILITARY BASE",     [1200, 0,  800],    1, 500),
    ("HOSPITAL ZONE",     [500,  0,  400],    1, 300),
    ("INDUSTRIAL ZONE",   [1500, 0,    0],    2, 400),
    ("OPEN HILLS",        [3000, 0,  2000],   3, 1000),
]

# Batteries placed west of city (toward threat direction)
BATTERIES_CONFIG = [
    ([-3000, 0,    0], 10, 40000, 0),   # Forward center (coastal)
    ([-2500, 0,  1500], 10, 40000, 1),  # Forward north
    ([-2500, 0, -1500], 10, 40000, 2),  # Forward south
    ([-1000, 0,    0],  10, 40000, 3),  # Rear center
]

RADAR_POSITIONS = [
    [-4000, 80,    0],
    [-3500, 80,  2000],
    [-3500, 80, -2000],
    [-5000, 80,  1000],
    [-5000, 80, -1000],
]


def build_waves():
    """Three attack waves from the west (Aegean Sea direction)."""
    np.random.seed(42)
    waves = []

    # Wave 1 (T+0): 6 Qassam from far west
    for i in range(6):
        lp  = [-12000, 0, (i-2.5)*1000]
        aim = [np.random.uniform(-600, 600), 0,
               np.random.uniform(-600, 600)]
        waves.append((0, "QASSAM", lp, aim))

    # Wave 2 (T+30s): 4 Grad + 3 decoys from northwest
    for i in range(4):
        lp  = [-11000 - i*200, 0, 2000 + i*300]
        aim = [np.random.uniform(-400, 400), 0,
               np.random.uniform(-400, 400)]
        waves.append((300, "GRAD", lp, aim))
    for i in range(3):
        lp  = [-10000, 0, 2500 + i*400]
        aim = [np.random.uniform(-1200, 1200), 0,
               np.random.uniform(-1200, 1200)]
        waves.append((300, "DECOY", lp, aim))

    # Wave 3 (T+90s): 3 Fajr + 2 ballistic from southwest (sea)
    fajr_targets = [
        [-800, 0,  600],   # Port
        [-1500, 0,-800],   # Airport
        [1200,  0, 800],   # Military base
    ]
    for i, tgt in enumerate(fajr_targets):
        lp = [-9000, 0, -3500 - i*500]
        waves.append((900, "FAJR", lp, tgt))

    ballistic_targets = [
        [0, 0, 0],         # City center
        [800, 0, -1000],   # Power plant
    ]
    for i, tgt in enumerate(ballistic_targets):
        lp = [-8000, 0, -4000 - i*600]
        waves.append((900, "BALLISTIC_JAMMED", lp, tgt))

    return waves


def compute_intercept_point(tracker, battery, i_speed=INTCPT_SPEED):
    p = tracker.get_position().copy()
    v = tracker.get_velocity().copy()
    g = 9.81; dt = 0.1
    for t in range(1, 4000):
        v[1] -= g * dt
        p    += v * dt
        if p[1] < 20:
            break
        if i_speed * t * dt >= np.linalg.norm(p - battery.pos):
            return p.copy()
    return p.copy()


def should_engage(tracker, terrain):
    impact = tracker.predict_impact()
    for zone in terrain.zones:
        if zone.priority <= 2 and zone.was_hit(impact):
            return True
    return False


# ── Run Simulation ────────────────────────────────────────────────────────────

def run_simulation():
    print("=" * 65)
    print("  ROCKETSHIELD -- REAL MAP SIMULATION")
    print("  Location: Izmir, Turkey (38.42N, 27.13E)")
    print("=" * 65)

    terrain = Terrain(width=15000, depth=10000)
    for name, pos, prio, rad in ZONES:
        terrain.add_zone(ProtectedZone(pos, name, prio, rad))

    batteries = [
        Battery3D(bp, n_interceptors=ni, speed=INTCPT_SPEED,
                  coverage_radius=cr, battery_id=bid)
        for bp, ni, cr, bid in BATTERIES_CONFIG
    ]

    radars = [RadarSystem(rp, max_range=120000, clutter_rate=0.02)
              for rp in RADAR_POSITIONS]

    zone_tuples = [(z.pos, z.priority, z.radius) for z in terrain.zones]
    ai = ThreatAI(protected_zones=zone_tuples)

    wave_data   = build_waves()
    all_rockets = []
    rocket_meta = {}

    for wid, (delay, ttype, lpos, aim) in enumerate(wave_data):
        prof = THREAT_PROFILES[ttype]
        r    = Rocket3D(lpos, aim, speed=prof["speed"],
                        noise=prof["noise"], rocket_id=wid)
        r.wave_delay = delay
        r.ttype      = ttype
        all_rockets.append(r)
        rocket_meta[wid] = prof

    # Collect full paths for visualization
    rocket_paths     = {r.id: [r.pos.copy()] for r in all_rockets}
    intcpt_paths     = {}   # battery_id_ammo_id -> path
    intercept_events = []
    impacted         = {}
    trackers         = {}
    engaged          = {}
    fired_two        = set()
    destroyed        = set()
    active_rockets   = []
    pending_rockets  = list(all_rockets)

    TOTAL_STEPS = 2500
    step = 0

    wave_labels = {0: "WAVE 1 -- Qassam",
                   300: "WAVE 2 -- Grad + Decoys",
                   900: "WAVE 3 -- Fajr + Ballistic"}

    print(f"\n  {'Time':>7}  Event")
    print(f"  {'-'*7}  {'-'*55}")

    def log(s, msg):
        print(f"  {s*DT:>6.1f}s  {msg}")

    while step < TOTAL_STEPS:

        for r in list(pending_rockets):
            if step >= r.wave_delay:
                if step == r.wave_delay and r.wave_delay in wave_labels:
                    print(f"\n  -- {wave_labels[r.wave_delay]} --")
                active_rockets.append(r)
                pending_rockets.remove(r)

        if not active_rockets and not pending_rockets:
            break

        still_active = []

        for rocket in active_rockets:
            if rocket.id in destroyed:
                continue
            true_pos = rocket.step()
            if true_pos is None:
                impact = rocket.pos.copy()
                impacted[rocket.id] = impact
                hit, zone = terrain.check_impact(impact)
                prof = rocket_meta[rocket.id]
                if prof["is_decoy"]:
                    log(step, f"Decoy-{rocket.id} self-destructed")
                elif hit:
                    log(step, f"!!! {prof['label']}-{rocket.id} HIT {zone.name} !!!")
                else:
                    log(step, f"{prof['label']}-{rocket.id} impacted open ground")
                continue

            rocket_paths[rocket.id].append(true_pos.copy())

            detected, noisy_pos = False, None
            prof = rocket_meta[rocket.id]
            for radar in radars:
                ok, np_, _ = radar.detect(true_pos, rocket.velocity())
                if ok:
                    noisy_pos = true_pos + np.random.randn(3) * (18.0 if prof["can_jam"] else 0)
                    if not prof["can_jam"]:
                        noisy_pos = np_
                    detected = True
                    break

            if not detected:
                still_active.append(rocket)
                continue

            if rocket.id not in trackers:
                trackers[rocket.id] = RocketTracker3D(noisy_pos)
            else:
                trackers[rocket.id].update(noisy_pos)

            tracker = trackers[rocket.id]

            if (tracker.initialized and rocket.id not in engaged
                    and rocket.id not in destroyed
                    and step >= rocket.wave_delay + TRACKER_WARMUP):

                if prof["is_decoy"] or not should_engage(tracker, terrain):
                    still_active.append(rocket)
                    continue

                priorities = ai.prioritize({rocket.id: tracker})
                if priorities:
                    rid, score, impact_pt, tti = priorities[0]
                    battery = ai.assign_battery(true_pos, impact_pt, batteries)
                    if battery:
                        aim    = compute_intercept_point(tracker, battery)
                        intcpt = battery.fire(aim, target_id=rid)
                        if intcpt:
                            engaged[rocket.id] = (intcpt, battery)
                            key = f"{battery.id}_{intcpt.id}"
                            intcpt_paths[key] = intcpt.path
                            log(step, f"{battery.name} fires at "
                                f"{prof['label']}-{rid} [TTI={tti:.0f}s]")

                            if prof["priority"] == 1 and rocket.id not in fired_two:
                                intcpt2 = battery.fire(aim, target_id=rid)
                                if intcpt2:
                                    fired_two.add(rocket.id)
                                    key2 = f"{battery.id}_{intcpt2.id}"
                                    intcpt_paths[key2] = intcpt2.path
                                    log(step, f"{battery.name} fires 2nd interceptor"
                                        f" (shoot-look-shoot)")

            still_active.append(rocket)

        active_rockets = [r for r in still_active
                          if r.active and r.id not in destroyed]

        for rid in list(engaged.keys()):
            if rid in destroyed:
                continue
            intcpt, battery = engaged[rid]
            if intcpt.destroyed or rid not in trackers:
                continue
            tracker = trackers[rid]
            intcpt.guide(tracker.get_position(), tracker.get_velocity())
            intcpt.step()

            true_rocket = next((r for r in all_rockets if r.id == rid), None)
            if true_rocket and true_rocket.active and rid not in destroyed:
                if intcpt.check_intercept(true_rocket.pos):
                    destroyed.add(rid)
                    terrain.register_intercept(true_rocket.pos)
                    p    = true_rocket.pos
                    prof = rocket_meta[rid]
                    log(step, f"KILL: {prof['label']}-{rid} "
                        f"alt={p[1]:.0f}m miss={intcpt.miss_dist:.1f}m")
                    intercept_events.append((p.copy(), rid, prof))
                    ai.record_engagement(rid, intcpt.id, True)
                    active_rockets = [r for r in active_rockets if r.id != rid]

        step += 1

    # Summary
    total = len([r for r in all_rockets if not rocket_meta[r.id]["is_decoy"]])
    kills = len(destroyed)
    print(f"\n  {'='*55}")
    print(f"  Threats: {total} | Intercepted: {kills} | "
          f"Kill rate: {100*kills/max(total,1):.0f}%")
    for zone in terrain.zones:
        if zone.priority <= 2:
            st = "INTACT" if zone.hits == 0 else f"HIT x{zone.hits}"
            print(f"  {zone.name:<22} {st}")
    print(f"  {'='*55}\n")

    return (all_rockets, rocket_paths, batteries, terrain,
            intercept_events, impacted, rocket_meta, intcpt_paths)


# ── Folium Interactive Map ────────────────────────────────────────────────────

def build_folium_map(all_rockets, rocket_paths, batteries, terrain,
                     intercept_events, impacted, rocket_meta, intcpt_paths):

    print("  Building interactive map...")

    # Center on Izmir
    m = folium.Map(
        location=[ORIGIN_LAT, ORIGIN_LON],
        zoom_start=10,
        tiles=None
    )

    # Satellite tile layer
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/'
              'World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='ESRI World Imagery',
        name='Satellite',
        overlay=False,
        control=True
    ).add_to(m)

    # Street overlay
    folium.TileLayer(
        tiles='CartoDB dark_matter',
        name='Dark Map',
        overlay=False,
        control=True
    ).add_to(m)

    threat_colors = {
        "QASSAM":           "#ff6600",
        "GRAD":             "#ff2200",
        "FAJR":             "#ff0044",
        "BALLISTIC_JAMMED": "#cc0000",
        "DECOY":            "#ffcc00",
    }

    # Protected zones
    zone_priority_colors = {1: "#ff4466", 2: "#ffaa00", 3: "#4488ff"}
    zone_layer = folium.FeatureGroup(name="Protected Zones", show=True)
    for zone in terrain.zones:
        lat, lon, _ = sim_to_geo(zone.pos[0], zone.pos[2])
        col = zone_priority_colors[zone.priority]
        folium.Circle(
            location=[lat, lon],
            radius=zone.radius,
            color=col,
            fill=True,
            fill_opacity=0.15,
            weight=2,
            tooltip=folium.Tooltip(
                f"<b>{zone.name}</b><br>"
                f"Priority: {zone.priority_label()}<br>"
                f"Radius: {zone.radius}m"
            )
        ).add_to(zone_layer)
        folium.Marker(
            location=[lat, lon],
            icon=folium.DivIcon(
                html=f'<div style="font-size:8px;color:{col};'
                     f'font-weight:bold;white-space:nowrap;'
                     f'text-shadow:1px 1px 2px black">{zone.name}</div>',
                icon_size=(120, 20),
                icon_anchor=(60, 10)
            )
        ).add_to(zone_layer)
    zone_layer.add_to(m)

    # Battery positions
    bat_layer = folium.FeatureGroup(name="Defense Batteries", show=True)
    for bat in batteries:
        lat, lon, _ = sim_to_geo(bat.pos[0], bat.pos[2])
        avail = len(bat.get_available())
        folium.Marker(
            location=[lat, lon],
            icon=folium.Icon(color='green', icon='shield', prefix='fa'),
            tooltip=folium.Tooltip(
                f"<b>{bat.name}</b><br>"
                f"Rounds remaining: {avail}/{len(bat.stock)}<br>"
                f"Fired: {bat.fired}"
            )
        ).add_to(bat_layer)
    bat_layer.add_to(m)

    # Rocket trajectories
    for rocket in all_rockets:
        path = rocket_paths.get(rocket.id, [])
        if len(path) < 2:
            continue
        prof  = rocket_meta[rocket.id]
        ttype = rocket.ttype
        col   = threat_colors.get(ttype, "#ff4444")
        geo   = [[p[0], p[2]] for p in path]   # x, z
        latlon = [[sim_to_geo(p[0], p[2])[0],
                   sim_to_geo(p[0], p[2])[1]] for p in path]

        alpha = 0.4 if prof["is_decoy"] else 0.85
        weight = 2 if not prof["is_decoy"] else 1
        dash   = "5 5" if prof["is_decoy"] else None

        layer_name = f"Rockets Wave {1 if rocket.wave_delay==0 else 2 if rocket.wave_delay==300 else 3}"
        rocket_layer = folium.FeatureGroup(name=layer_name, show=True)

        line = folium.PolyLine(
            locations=latlon,
            color=col,
            weight=weight,
            opacity=alpha,
            dash_array=dash,
            tooltip=folium.Tooltip(
                f"<b>{prof['label']}-{rocket.id}</b><br>"
                f"Type: {ttype}<br>"
                f"Speed: {prof['speed']} m/s<br>"
                f"{'[JAMMER ACTIVE]' if prof['can_jam'] else ''}"
                f"{'[DECOY]' if prof['is_decoy'] else ''}"
            )
        )
        line.add_to(m)

        # Launch marker
        if latlon:
            folium.CircleMarker(
                location=latlon[0],
                radius=5,
                color=col,
                fill=True,
                fill_color=col,
                fill_opacity=0.8,
                tooltip=f"Launch: {prof['label']}-{rocket.id}"
            ).add_to(m)

    # Interceptor paths
    intcpt_layer = folium.FeatureGroup(name="Interceptors", show=True)
    for key, path in intcpt_paths.items():
        if len(path) < 2:
            continue
        latlon = [[sim_to_geo(p[0], p[2])[0],
                   sim_to_geo(p[0], p[2])[1]] for p in path]
        folium.PolyLine(
            locations=latlon,
            color='#00ff88',
            weight=1.5,
            opacity=0.6,
            tooltip="Interceptor path"
        ).add_to(intcpt_layer)
    intcpt_layer.add_to(m)

    # Kill events
    kill_layer = folium.FeatureGroup(name="Intercept Events", show=True)
    for pos, rid, prof in intercept_events:
        lat, lon, _ = sim_to_geo(pos[0], pos[2])
        folium.Marker(
            location=[lat, lon],
            icon=folium.DivIcon(
                html='<div style="font-size:18px">&#128165;</div>',
                icon_size=(24, 24),
                icon_anchor=(12, 12)
            ),
            tooltip=folium.Tooltip(
                f"<b>INTERCEPT: {prof['label']}-{rid}</b><br>"
                f"Altitude: {pos[1]:.0f}m"
            )
        ).add_to(kill_layer)
    kill_layer.add_to(m)

    # Impact events
    impact_layer = folium.FeatureGroup(name="Impacts", show=True)
    for rid, pos in impacted.items():
        prof = rocket_meta[rid]
        if prof["is_decoy"]:
            continue
        lat, lon, _ = sim_to_geo(pos[0], pos[2])
        folium.Marker(
            location=[lat, lon],
            icon=folium.DivIcon(
                html='<div style="font-size:18px">&#128308;</div>',
                icon_size=(24, 24),
                icon_anchor=(12, 12)
            ),
            tooltip=folium.Tooltip(
                f"<b>IMPACT: {prof['label']}-{rid}</b><br>"
                f"Location: ({lat:.4f}, {lon:.4f})"
            )
        ).add_to(impact_layer)
    impact_layer.add_to(m)

    # Title overlay
    title_html = """
    <div style="position: fixed; top: 15px; left: 50%; transform: translateX(-50%);
                z-index: 1000; background: rgba(6,6,15,0.88);
                border: 1px solid #00ff88; border-radius: 8px;
                padding: 10px 22px; font-family: monospace;">
        <span style="color:#00ff88; font-size:15px; font-weight:bold;">
            ROCKETSHIELD -- REAL MAP SIMULATION
        </span><br>
        <span style="color:#aaaaaa; font-size:11px;">
            Izmir Defense Scenario | 15 Threats | 3 Waves
        </span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(title_html))

    # Legend
    legend_html = """
    <div style="position: fixed; bottom: 30px; right: 15px;
                z-index: 1000; background: rgba(6,6,15,0.88);
                border: 1px solid #333355; border-radius: 6px;
                padding: 10px 14px; font-family: monospace; font-size: 11px;">
        <div style="color:#aaaaaa; font-weight:bold; margin-bottom:6px;">LEGEND</div>
        <div><span style="color:#ff6600">&#9644;</span> Qassam</div>
        <div><span style="color:#ff2200">&#9644;</span> Grad/BM-21</div>
        <div><span style="color:#ff0044">&#9644;</span> Fajr-5</div>
        <div><span style="color:#cc0000">&#9644;</span> Ballistic + Jammer</div>
        <div><span style="color:#ffcc00">&#9644;</span> Decoy</div>
        <div><span style="color:#00ff88">&#9644;</span> Interceptor</div>
        <div style="margin-top:5px;">
            &#128165; = Kill &nbsp; &#128308; = Impact
        </div>
        <div style="margin-top:5px; color:#888;">
            <span style="color:#ff4466">&#9711;</span> Critical zone &nbsp;
            <span style="color:#ffaa00">&#9711;</span> Important
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    folium.LayerControl(collapsed=False).add_to(m)

    out_html = 'C:/Users/Mehemmed0102/Desktop/layiheler/RocketShield/battle_map.html'
    m.save(out_html)
    print(f"  Interactive map saved: {out_html}")
    return out_html


# ── Plotly 3D Visualization ───────────────────────────────────────────────────

def build_plotly_3d(all_rockets, rocket_paths, batteries, terrain,
                    intercept_events, impacted, rocket_meta, intcpt_paths):

    print("  Building 3D visualization...")

    fig = go.Figure()

    threat_colors = {
        "QASSAM":           "#ff6600",
        "GRAD":             "#ff3300",
        "FAJR":             "#ff0044",
        "BALLISTIC_JAMMED": "#cc0000",
        "DECOY":            "#ffcc44",
    }

    plotted_types = set()

    # Rocket paths
    for rocket in all_rockets:
        path = rocket_paths.get(rocket.id, [])
        if len(path) < 2:
            continue
        pts  = np.array(path)
        prof = rocket_meta[rocket.id]
        tt   = rocket.ttype
        col  = threat_colors.get(tt, "#ff4444")
        geo  = path_to_geo(path)
        lats = [g[0] for g in geo]
        lons = [g[1] for g in geo]
        alts = [g[2] for g in geo]

        show = tt not in plotted_types
        plotted_types.add(tt)

        fig.add_trace(go.Scatter3d(
            x=lons, y=lats, z=alts,
            mode='lines',
            line=dict(color=col,
                      width=3 if not prof["is_decoy"] else 1,
                      dash='dash' if prof["is_decoy"] else 'solid'),
            opacity=0.4 if prof["is_decoy"] else 0.85,
            name=prof["label"] if show else "",
            showlegend=show,
            hovertemplate=(
                f"<b>{prof['label']}-{rocket.id}</b><br>"
                "Lat: %{y:.4f}<br>Lon: %{x:.4f}<br>"
                "Alt: %{z:.0f}m<extra></extra>"
            )
        ))

    # Interceptor paths
    first_intcpt = True
    for key, path in intcpt_paths.items():
        if len(path) < 2:
            continue
        geo  = path_to_geo(path)
        lats = [g[0] for g in geo]
        lons = [g[1] for g in geo]
        alts = [g[2] for g in geo]
        fig.add_trace(go.Scatter3d(
            x=lons, y=lats, z=alts,
            mode='lines',
            line=dict(color='#00ff88', width=2),
            opacity=0.6,
            name='Interceptor' if first_intcpt else "",
            showlegend=first_intcpt,
            hovertemplate="Interceptor<br>Alt: %{z:.0f}m<extra></extra>"
        ))
        first_intcpt = False

    # Kill events
    if intercept_events:
        kill_lats, kill_lons, kill_alts, kill_text = [], [], [], []
        for pos, rid, prof in intercept_events:
            lat, lon, _ = sim_to_geo(pos[0], pos[2])
            kill_lats.append(lat)
            kill_lons.append(lon)
            kill_alts.append(float(pos[1]))
            kill_text.append(f"KILL: {prof['label']}-{rid}<br>Alt: {pos[1]:.0f}m")
        fig.add_trace(go.Scatter3d(
            x=kill_lons, y=kill_lats, z=kill_alts,
            mode='markers',
            marker=dict(size=10, color='#ffff00',
                        symbol='diamond', opacity=1.0,
                        line=dict(color='#ff8800', width=1)),
            name='Intercept Kill',
            hovertext=kill_text,
            hoverinfo='text'
        ))

    # Impact events
    imp_lats, imp_lons, imp_text = [], [], []
    for rid, pos in impacted.items():
        if rocket_meta[rid]["is_decoy"]:
            continue
        lat, lon, _ = sim_to_geo(pos[0], pos[2])
        imp_lats.append(lat)
        imp_lons.append(lon)
        imp_text.append(f"IMPACT: {rocket_meta[rid]['label']}-{rid}")
    if imp_lats:
        fig.add_trace(go.Scatter3d(
            x=imp_lons, y=imp_lats, z=[0]*len(imp_lats),
            mode='markers',
            marker=dict(size=10, color='#ff0000',
                        symbol='x', opacity=1.0),
            name='Impact',
            hovertext=imp_text,
            hoverinfo='text'
        ))

    # Battery positions
    bat_lats, bat_lons, bat_text = [], [], []
    for bat in batteries:
        lat, lon, _ = sim_to_geo(bat.pos[0], bat.pos[2])
        bat_lats.append(lat)
        bat_lons.append(lon)
        bat_text.append(f"{bat.name}<br>{len(bat.get_available())}/{len(bat.stock)} rounds")
    fig.add_trace(go.Scatter3d(
        x=bat_lons, y=bat_lats, z=[0]*len(bat_lats),
        mode='markers+text',
        marker=dict(size=8, color='#00ff88', symbol='diamond'),
        text=[b.name for b in batteries],
        textfont=dict(size=9, color='#00ff88'),
        textposition='top center',
        name='Defense Battery',
        hovertext=bat_text,
        hoverinfo='text'
    ))

    # Protected zone circles (as scatter rings)
    zone_colors = {1: '#ff4466', 2: '#ffaa00', 3: '#4488ff'}
    for zone in terrain.zones:
        if zone.priority > 2:
            continue
        lat0, lon0, _ = sim_to_geo(zone.pos[0], zone.pos[2])
        # Approximate circle in lat/lon
        angles = np.linspace(0, 2*np.pi, 40)
        dlat   = (zone.radius / 111320.0)
        dlon   = (zone.radius / (111320.0 * np.cos(np.radians(lat0))))
        ring_lats = lat0 + dlat * np.sin(angles)
        ring_lons = lon0 + dlon * np.cos(angles)
        col = zone_colors[zone.priority]
        fig.add_trace(go.Scatter3d(
            x=list(ring_lons) + [ring_lons[0]],
            y=list(ring_lats) + [ring_lats[0]],
            z=[0] * 41,
            mode='lines',
            line=dict(color=col, width=2),
            opacity=0.6,
            name=zone.name,
            showlegend=True,
            hovertemplate=f"<b>{zone.name}</b><extra></extra>"
        ))

    # Ground plane (sea/terrain reference)
    lon_range = np.linspace(26.9, 27.4, 20)
    lat_range = np.linspace(38.2, 38.65, 20)
    lon_grid, lat_grid = np.meshgrid(lon_range, lat_range)
    fig.add_trace(go.Surface(
        x=lon_grid, y=lat_grid,
        z=np.zeros_like(lon_grid),
        colorscale=[[0, 'rgba(0,30,60,0.3)'], [1, 'rgba(0,50,100,0.3)']],
        showscale=False,
        opacity=0.25,
        name='Ground',
        hoverinfo='skip'
    ))

    fig.update_layout(
        title=dict(
            text='<b>RocketShield -- 3D Real Map Simulation</b><br>'
                 '<sub>Izmir, Turkey | Multi-Wave Defense Scenario</sub>',
            font=dict(size=16, color='#00ff88'),
            x=0.5, xanchor='center'
        ),
        paper_bgcolor='#06060f',
        plot_bgcolor='#06060f',
        scene=dict(
            xaxis=dict(
                title='Longitude',
                backgroundcolor='#080818',
                gridcolor='#1a1a3a',
                showbackground=True,
                color='#888888'
            ),
            yaxis=dict(
                title='Latitude',
                backgroundcolor='#080818',
                gridcolor='#1a1a3a',
                showbackground=True,
                color='#888888'
            ),
            zaxis=dict(
                title='Altitude (m)',
                backgroundcolor='#0a0a20',
                gridcolor='#1a1a3a',
                showbackground=True,
                color='#888888'
            ),
            bgcolor='#06060f',
            camera=dict(
                eye=dict(x=0.3, y=-1.8, z=0.8),
                center=dict(x=0, y=0, z=-0.1)
            ),
            aspectmode='manual',
            aspectratio=dict(x=2.5, y=2.5, z=0.8)
        ),
        legend=dict(
            bgcolor='rgba(6,6,15,0.85)',
            bordercolor='#333355',
            borderwidth=1,
            font=dict(color='#cccccc', size=10),
            x=0.01, y=0.99,
            xanchor='left', yanchor='top'
        ),
        margin=dict(l=0, r=0, t=60, b=0),
        height=800
    )

    out_html = 'C:/Users/Mehemmed0102/Desktop/layiheler/RocketShield/battle_3d.html'
    fig.write_html(out_html)
    print(f"  3D visualization saved: {out_html}")
    return out_html


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    results = run_simulation()
    (all_rockets, rocket_paths, batteries, terrain,
     intercept_events, impacted, rocket_meta, intcpt_paths) = results

    map_path  = build_folium_map(*results)
    plot_path = build_plotly_3d(*results)

    print("\n  Opening visualizations in browser...")
    webbrowser.open('file:///' + map_path.replace('\\', '/'))
    webbrowser.open('file:///' + plot_path.replace('\\', '/'))
    print("\n  Done. Both files saved to RocketShield folder.")
