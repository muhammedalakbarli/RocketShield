"""
RocketShield -- Real World Scenario
===================================
Multi-wave attack on a defended coastal city.

Wave 1  (T+0s)   : 6 Qassam rockets -- saturation attack
Wave 2  (T+30s)  : 4 Grad rockets + 3 decoys -- mixed salvo
Wave 3  (T+90s)  : 3 Fajr-5 + 2 jammed ballistic missiles -- critical strike

Defense:
  4 Iron Dome-style batteries (10 interceptors each)
  Threat AI: skip open-field impacts, engage city threats only
  Shoot-look-shoot for ballistic missiles (fire 2 per target)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.lines import Line2D
import time

from rocket3d      import Rocket3D
from tracker3d     import RocketTracker3D
from interceptor3d import Battery3D
from threat_ai     import ThreatAI
from radar         import RadarSystem
from terrain       import Terrain, ProtectedZone
from threat_types  import THREAT_PROFILES


# -- Theater Configuration -----------------------------------------------------
DT             = 0.1
TRACKER_WARMUP = 15
INTCPT_SPEED   = 750

# Protected zones -- coastal city layout
ZONES = [
    # name,            pos (x,y,z),        priority, radius
    ("CITY CENTER",   [6000, 0,    0],      1,        700),
    ("NAVAL BASE",    [5000, 0,  900],      1,        400),
    ("AIRPORT",       [4500, 0, -800],      1,        600),
    ("POWER PLANT",   [5500, 0, -1200],     2,        350),
    ("HOSPITAL",      [6200, 0,  400],      1,        300),
    ("FUEL DEPOT",    [4000, 0,  600],      2,        250),
    ("OPEN FIELD 1",  [3000, 0, 1500],      3,        800),
    ("OPEN FIELD 2",  [3500, 0,-1500],      3,        800),
]

# Battery positions -- layered defense
BATTERIES = [
    # pos,              interceptors, coverage, id
    ([1500, 0,    0],   10, 35000, 0),   # Forward center
    ([2500, 0,  1200],  10, 35000, 1),   # Forward right
    ([2500, 0, -1200],  10, 35000, 2),   # Forward left
    ([3500, 0,    0],   10, 35000, 3),   # Rear center
]

# Radar network
RADAR_POSITIONS = [
    [500,  80,    0],
    [1000, 80,  1000],
    [1000, 80, -1000],
    [2000, 80,  1500],
    [2000, 80, -1500],
]

# -- Attack Waves --------------------------------------------------------------
# Each entry: (delay_steps, threat_type, launch_pos, aim_offset_xz)
# aim_offset adds scatter -- not all rockets aim perfectly at city center

def build_waves():
    c = [6000, 0, 0]   # city center

    def spread(base, n, z_spread=600):
        return [[base[0], base[1], base[2] + (i-(n-1)/2)*z_spread/max(n-1,1)]
                for i in range(n)]

    waves = []

    # Wave 1: T+0 -- 6 Qassam from the west
    for i, lp in enumerate(spread([0, 0, 0], 6, z_spread=1200)):
        aim = [c[0] + np.random.uniform(-400, 400),
               c[1],
               c[2] + np.random.uniform(-500, 500)]
        waves.append((0, "QASSAM", lp, aim))

    # Wave 2: T+30s (300 steps) -- 4 Grad + 3 decoys from northwest
    for i, lp in enumerate(spread([-500, 0, -2000], 4, z_spread=800)):
        aim = [c[0] + np.random.uniform(-200, 200),
               c[1],
               c[2] + np.random.uniform(-300, 300)]
        waves.append((300, "GRAD", lp, aim))
    for i, lp in enumerate(spread([-200, 0, -2500], 3, z_spread=600)):
        aim = [c[0] + np.random.uniform(-800, 800),
               c[1],
               c[2] + np.random.uniform(-800, 800)]
        waves.append((300, "DECOY", lp, aim))

    # Wave 3: T+90s (900 steps) -- 3 Fajr + 2 jammed ballistic from south
    south_launches = [
        [1000, 0, -4000],
        [500,  0, -3500],
        [1500, 0, -4500],
    ]
    precise_aims = [
        [5000, 0,  900],    # Naval base
        [4500, 0, -800],    # Airport
        [6200, 0,  400],    # Hospital
    ]
    for lp, aim in zip(south_launches, precise_aims):
        waves.append((900, "FAJR", lp, aim))

    ballistic_launches = [
        [0, 0, -3000],
        [0, 0, -4500],
    ]
    ballistic_aims = [
        [6000, 0, 0],       # City center
        [5500, 0, -1200],   # Power plant
    ]
    for lp, aim in zip(ballistic_launches, ballistic_aims):
        waves.append((900, "BALLISTIC_JAMMED", lp, aim))

    return waves


# -- Utility -------------------------------------------------------------------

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
    """
    Threat AI decision: only engage if rocket threatens a protected zone.
    Saves interceptors by ignoring open-field impacts.
    """
    impact = tracker.predict_impact()
    for zone in terrain.zones:
        if zone.priority <= 2 and zone.was_hit(impact):
            return True
    return False


# -- Main Simulation -----------------------------------------------------------

def run():
    np.random.seed(42)

    print("=" * 70)
    print("  ROCKETSHIELD -- REAL WORLD SCENARIO")
    print("  Multi-Wave Attack on Defended Coastal City")
    print("=" * 70)

    # Build terrain
    terrain = Terrain(width=9000, depth=6000)
    for name, pos, prio, rad in ZONES:
        terrain.add_zone(ProtectedZone(pos, name, prio, rad))

    # Build batteries
    batteries = [
        Battery3D(bp, n_interceptors=ni, speed=INTCPT_SPEED,
                  coverage_radius=cr, battery_id=bid)
        for bp, ni, cr, bid in BATTERIES
    ]

    # Radar network
    radars = [RadarSystem(rp, max_range=90000, clutter_rate=0.02)
              for rp in RADAR_POSITIONS]

    # Threat AI
    zone_tuples = [(z.pos, z.priority, z.radius) for z in terrain.zones]
    ai = ThreatAI(protected_zones=zone_tuples)

    # Build all rockets from waves
    wave_data    = build_waves()
    all_rockets  = []
    rocket_meta  = {}   # id -> threat profile

    for wid, (delay, ttype, lpos, aim) in enumerate(wave_data):
        prof  = THREAT_PROFILES[ttype]
        speed = prof["speed"]
        noise = prof["noise"]
        r     = Rocket3D(lpos, aim, speed=speed, noise=noise, rocket_id=wid)
        r.wave_delay = delay
        r.ttype      = ttype
        all_rockets.append(r)
        rocket_meta[wid] = prof

    # State
    trackers    = {}
    engaged     = {}     # rid -> (interceptor, battery)
    fired_two   = set()  # rids where we used shoot-look-shoot
    destroyed   = set()
    impacted    = {}

    rocket_paths     = {r.id: [r.pos.copy()] for r in all_rockets}
    intercept_events = []
    active_rockets   = []
    pending_rockets  = list(all_rockets)

    # Log
    event_log = []

    total_steps = 2500
    step        = 0

    wave_labels = {0: "WAVE 1 -- Qassam Salvo",
                   300: "WAVE 2 -- Grad + Decoys",
                   900: "WAVE 3 -- Fajr + Ballistic (CRITICAL)"}

    print()
    # Header
    print(f"  {'Time':>6}  {'Event':<55}  {'Ammo':>6}")
    print(f"  {'-'*6}  {'-'*55}  {'-'*6}")

    def ammo_left():
        return sum(len(b.get_available()) for b in batteries)

    def log(step, msg):
        t = step * DT
        ammo = ammo_left()
        print(f"  {t:>5.1f}s  {msg:<55}  {ammo:>4} rds")
        event_log.append((t, msg))

    while step < total_steps:

        # Activate rockets whose delay has passed
        for r in list(pending_rockets):
            if step >= r.wave_delay:
                if step == r.wave_delay and r.wave_delay in wave_labels:
                    print(f"\n  {'-'*70}")
                    print(f"  T+{r.wave_delay*DT:.0f}s  {wave_labels[r.wave_delay]}")
                    print(f"  {'-'*70}")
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
                    log(step, f"Decoy-{rocket.id} self-destructed (harmless)")
                elif hit:
                    log(step, f"!!! {prof['label']}-{rocket.id} IMPACTED {zone.name} !!!")
                else:
                    log(step, f"{prof['label']}-{rocket.id} impacted open ground")
                continue

            rocket_paths[rocket.id].append(true_pos.copy())

            # Radar detection with jamming support
            detected, noisy_pos = False, None
            prof = rocket_meta[rocket.id]
            for radar in radars:
                ok, np_, _ = radar.detect(true_pos, rocket.velocity())
                if ok:
                    if prof["can_jam"]:
                        # Jamming adds extra noise
                        noisy_pos = true_pos + np.random.randn(3) * 18.0
                    else:
                        noisy_pos = np_
                    detected = True
                    break

            if not detected:
                still_active.append(rocket)
                continue

            # Kalman tracking
            if rocket.id not in trackers:
                trackers[rocket.id] = RocketTracker3D(noisy_pos)
            else:
                trackers[rocket.id].update(noisy_pos)

            tracker = trackers[rocket.id]

            # Engagement decision
            if (tracker.initialized
                    and rocket.id not in engaged
                    and rocket.id not in destroyed
                    and step >= rocket.wave_delay + TRACKER_WARMUP):

                # Skip decoys and open-field impacts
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
                            prio_str = "CRITICAL" if prof["priority"] == 1 else "STANDARD"
                            jam_str  = " [JAMMED]" if prof["can_jam"] else ""
                            log(step,
                                f"{battery.name} -> {prof['label']}-{rid}"
                                f" [{prio_str}]{jam_str} TTI={tti:.0f}s")

                            # Shoot-look-shoot for ballistic missiles
                            if prof["priority"] == 1 and rocket.id not in fired_two:
                                intcpt2 = battery.fire(aim, target_id=rid)
                                if intcpt2:
                                    fired_two.add(rocket.id)
                                    log(step,
                                        f"{battery.name} -> 2nd interceptor"
                                        f" (shoot-look-shoot)")

            still_active.append(rocket)

        active_rockets = [r for r in still_active
                          if r.active and r.id not in destroyed]

        # Step all interceptors
        for rid in list(engaged.keys()):
            if rid in destroyed:
                continue
            intcpt, battery = engaged[rid]
            if intcpt.destroyed:
                continue
            if rid not in trackers:
                continue

            tracker = trackers[rid]
            rvel    = tracker.get_velocity()
            rpos    = tracker.get_position()
            intcpt.guide(rpos, rvel)
            intcpt.step()

            true_rocket = next((r for r in all_rockets if r.id == rid), None)
            if true_rocket and true_rocket.active and rid not in destroyed:
                if intcpt.check_intercept(true_rocket.pos):
                    destroyed.add(rid)
                    terrain.register_intercept(true_rocket.pos)
                    p    = true_rocket.pos
                    prof = rocket_meta[rid]
                    log(step,
                        f"KILL: {prof['label']}-{rid} at alt={p[1]:.0f}m"
                        f" miss={intcpt.miss_dist:.1f}m")
                    intercept_events.append((p.copy(), rid, prof))
                    ai.record_engagement(rid, intcpt.id, True)
                    active_rockets = [r for r in active_rockets if r.id != rid]

        step += 1

    # -- After-Action Report --------------------------------------------------
    print(f"\n{'='*70}")
    print("  AFTER-ACTION REPORT")
    print(f"{'='*70}")

    total_threats = len([r for r in all_rockets
                         if not rocket_meta[r.id]["is_decoy"]])
    decoys        = len([r for r in all_rockets
                         if rocket_meta[r.id]["is_decoy"]])
    n_destroyed   = len(destroyed)
    n_impacted    = len([r for r in impacted
                         if not rocket_meta[r]["is_decoy"]])
    city_hits     = sum(z.hits for z in terrain.zones if z.priority == 1)
    city_saves    = sum(z.saved for z in terrain.zones if z.priority == 1)
    ammo_used     = sum(b.fired for b in batteries)
    ammo_remain   = ammo_left()

    print(f"\n  THREAT SUMMARY")
    print(f"  {'-'*40}")
    print(f"  Real threats launched : {total_threats}")
    print(f"  Decoys launched       : {decoys}")
    print(f"  Intercepted           : {n_destroyed}")
    success = 100*n_destroyed/max(total_threats,1)
    print(f"  Reached ground        : {n_impacted}")
    print(f"  Kill rate             : {success:.0f}%")

    print(f"\n  PROTECTED ZONE STATUS")
    print(f"  {'-'*40}")
    for zone in terrain.zones:
        status = "INTACT" if zone.hits == 0 else f"HIT x{zone.hits}"
        saved  = f"  ({zone.saved} saved)" if zone.saved > 0 else ""
        print(f"  [{zone.priority_label():<9}] {zone.name:<20} {status}{saved}")

    print(f"\n  BATTERY STATUS")
    print(f"  {'-'*40}")
    for b in batteries:
        avail = len(b.get_available())
        used  = b.fired
        print(f"  {b.name}: {avail}/{len(b.stock)} remaining  ({used} fired)")

    print(f"\n  AMMO USED: {ammo_used}  |  REMAINING: {ammo_remain}")
    print(f"  {ai.engagement_stats()}")
    print(f"{'='*70}\n")

    plot_battle(all_rockets, rocket_paths, batteries, terrain,
                intercept_events, impacted, rocket_meta, event_log)


# -- Visualization -------------------------------------------------------------

def plot_battle(rockets, rocket_paths, batteries, terrain,
                intercept_events, impacted, rocket_meta, event_log):

    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor('#06060f')
    gs  = gridspec.GridSpec(2, 3, figure=fig,
                            left=0.05, right=0.97,
                            top=0.93, bottom=0.05,
                            wspace=0.3, hspace=0.35)

    # Main 3D view
    ax3d = fig.add_subplot(gs[:, :2], projection='3d')
    ax3d.set_facecolor('#090918')

    threat_colors = {
        "QASSAM":           "#ff6600",
        "GRAD":             "#ff3300",
        "FAJR":             "#ff0044",
        "BALLISTIC_JAMMED": "#cc0022",
        "DECOY":            "#ffcc00",
    }

    plotted_labels = set()

    for rocket in rockets:
        path = rocket_paths.get(rocket.id, [])
        if len(path) < 2:
            continue
        pts  = np.array(path)
        tt   = rocket.ttype
        col  = threat_colors.get(tt, "#ff4444")
        lbl  = THREAT_PROFILES[tt]["label"] if tt not in plotted_labels else ""
        plotted_labels.add(tt)
        alpha = 0.4 if THREAT_PROFILES[tt]["is_decoy"] else 0.85
        ax3d.plot(pts[:,0], pts[:,2], pts[:,1],
                  color=col, linewidth=1.6, alpha=alpha, label=lbl)
        ax3d.scatter(*rocket.launch[[0,2,1]], color=col, s=30, marker='^')

    # Interceptor paths
    int_plotted = False
    for bat in batteries:
        for intcpt in bat.stock:
            if len(intcpt.path) < 2:
                continue
            pts = np.array(intcpt.path)
            ax3d.plot(pts[:,0], pts[:,2], pts[:,1],
                      color='#00ff88', linewidth=1.2, alpha=0.6,
                      label='Interceptor' if not int_plotted else '')
            int_plotted = True

    # Kill markers
    for pos, rid, prof in intercept_events:
        ax3d.scatter(pos[0], pos[2], pos[1],
                     color='#ffff44', s=180, marker='*', zorder=8)

    # Impact markers
    for rid, pos in impacted.items():
        if rocket_meta[rid]["is_decoy"]:
            continue
        ax3d.scatter(pos[0], pos[2], 0,
                     color='#ff0000', s=120, marker='X', zorder=8)

    # Protected zones
    prio_colors = {1: '#ff4466', 2: '#ffaa00', 3: '#4488ff'}
    for zone in terrain.zones:
        zp  = zone.pos
        col = prio_colors[zone.priority]
        u   = np.linspace(0, 2*np.pi, 40)
        cx  = zp[0] + zone.radius * np.cos(u)
        cz  = zp[2] + zone.radius * np.sin(u)
        ax3d.plot(cx, cz, np.zeros_like(u), color=col, linewidth=1.5, alpha=0.5)
        ax3d.text(zp[0], zp[2], 120, zone.name,
                  color=col, fontsize=6, ha='center', fontweight='bold')

    # Batteries
    for bat in batteries:
        ax3d.scatter(bat.pos[0], bat.pos[2], 0,
                     color='#00ff88', s=100, marker='D', zorder=7)

    ax3d.set_xlabel('Range (m)', color='#888888', fontsize=8, labelpad=6)
    ax3d.set_ylabel('Lateral (m)', color='#888888', fontsize=8, labelpad=6)
    ax3d.set_zlabel('Altitude (m)', color='#888888', fontsize=8, labelpad=6)
    ax3d.tick_params(colors='#555555', labelsize=6)
    for pane in [ax3d.xaxis.pane, ax3d.yaxis.pane, ax3d.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor('#111133')
    ax3d.grid(True, color='#0d0d22', linewidth=0.3)

    legend_elements = [
        Line2D([0],[0], color='#ff6600', lw=2, label='Qassam'),
        Line2D([0],[0], color='#ff3300', lw=2, label='Grad/BM-21'),
        Line2D([0],[0], color='#ff0044', lw=2, label='Fajr-5'),
        Line2D([0],[0], color='#cc0022', lw=2, label='Ballistic+Jam'),
        Line2D([0],[0], color='#ffcc00', lw=2, label='Decoy', alpha=0.5),
        Line2D([0],[0], color='#00ff88', lw=2, label='Interceptor'),
        Line2D([0],[0], color='#ffff44', marker='*', lw=0, ms=10, label='KILL'),
        Line2D([0],[0], color='#ff0000', marker='X', lw=0, ms=8,  label='IMPACT'),
    ]
    ax3d.legend(handles=legend_elements, facecolor='#0a0a1e',
                edgecolor='#222244', labelcolor='#cccccc',
                fontsize=7, loc='upper left')
    ax3d.set_title('3D Battle Theater -- Multi-Wave Attack',
                   color='#00ff88', fontsize=11, fontweight='bold', pad=10)

    # -- Top-down 2D map (right top) ------------------------------------------
    ax2d = fig.add_subplot(gs[0, 2])
    ax2d.set_facecolor('#0a0a20')

    for rocket in rockets:
        path = rocket_paths.get(rocket.id, [])
        if len(path) < 2:
            continue
        pts  = np.array(path)
        tt   = rocket.ttype
        col  = threat_colors.get(tt, "#ff4444")
        alpha = 0.3 if THREAT_PROFILES[tt]["is_decoy"] else 0.7
        ax2d.plot(pts[:,0], pts[:,2], color=col, linewidth=0.9, alpha=alpha)

    for bat in batteries:
        for intcpt in bat.stock:
            if len(intcpt.path) < 2:
                continue
            pts = np.array(intcpt.path)
            ax2d.plot(pts[:,0], pts[:,2],
                      color='#00ff88', linewidth=0.7, alpha=0.5)

    for zone in terrain.zones:
        zp  = zone.pos
        col = prio_colors[zone.priority]
        cir = Circle((zp[0], zp[2]), zone.radius,
                     color=col, fill=True, alpha=0.15, linewidth=1)
        ax2d.add_patch(cir)
        ax2d.text(zp[0], zp[2], zone.name, color=col,
                  fontsize=5, ha='center', va='center')

    for bat in batteries:
        ax2d.scatter(bat.pos[0], bat.pos[2],
                     color='#00ff88', s=40, marker='D', zorder=5)

    for pos, rid, prof in intercept_events:
        ax2d.scatter(pos[0], pos[2], color='#ffff44',
                     s=60, marker='*', zorder=6)

    for rid, pos in impacted.items():
        if not rocket_meta[rid]["is_decoy"]:
            ax2d.scatter(pos[0], pos[2], color='#ff0000',
                         s=60, marker='X', zorder=6)

    ax2d.set_xlabel('Range (m)', color='#777777', fontsize=7)
    ax2d.set_ylabel('Lateral (m)', color='#777777', fontsize=7)
    ax2d.tick_params(colors='#555555', labelsize=6)
    ax2d.set_title('Top-Down Map', color='#aaaaaa', fontsize=8)
    ax2d.grid(True, color='#111133', linewidth=0.3)
    ax2d.set_facecolor('#080818')

    # -- After-action stats (right bottom) ------------------------------------
    ax_stats = fig.add_subplot(gs[1, 2])
    ax_stats.set_facecolor('#06060f')
    ax_stats.axis('off')

    total_threats = len([r for r in rockets
                         if not rocket_meta[r.id]["is_decoy"]])
    n_killed  = len([e for e in intercept_events])
    n_hit     = len([r for r, p in impacted.items()
                     if not rocket_meta[r]["is_decoy"]])
    ammo_used = sum(b.fired for b in batteries)
    ammo_rem  = sum(len(b.get_available()) for b in batteries)

    zone_lines = []
    for zone in terrain.zones:
        if zone.priority <= 2:
            status = "INTACT" if zone.hits == 0 else f"HIT x{zone.hits}"
            col    = "#00ff88" if zone.hits == 0 else "#ff4444"
            zone_lines.append((zone.name, status, col))

    y = 0.98
    ax_stats.text(0.5, y, "AFTER-ACTION REPORT",
                  color='#00ff88', fontsize=9, fontweight='bold',
                  ha='center', va='top', transform=ax_stats.transAxes)
    y -= 0.08
    ax_stats.plot([0.05, 0.95], [y, y], color='#222244',
                  linewidth=0.5, transform=ax_stats.transAxes)
    y -= 0.04

    def stat(label, value, col='#cccccc', ax=ax_stats, yref=[y]):
        ax.text(0.05, yref[0], label, color='#888888', fontsize=7.5,
                va='top', transform=ax.transAxes)
        ax.text(0.95, yref[0], str(value), color=col, fontsize=7.5,
                va='top', ha='right', transform=ax.transAxes)
        yref[0] -= 0.07

    yref = [y]
    stat("Threats launched",  total_threats,    yref=yref)
    kill_col = '#00ff88' if n_killed == total_threats else '#ffaa00'
    stat("Intercepted",       n_killed,    kill_col, yref=yref)
    hit_col  = '#ff4444' if n_hit > 0 else '#00ff88'
    stat("Reached ground",    n_hit,       hit_col,  yref=yref)
    rate = f"{100*n_killed/max(total_threats,1):.0f}%"
    rate_col = '#00ff88' if n_killed==total_threats else '#ffaa00'
    stat("Kill rate",         rate,        rate_col, yref=yref)
    stat("Ammo expended",     ammo_used,             yref=yref)
    stat("Ammo remaining",    ammo_rem,    '#44aaff', yref=yref)

    yref[0] -= 0.04
    ax_stats.text(0.05, yref[0], "ZONE STATUS",
                  color='#aaaaaa', fontsize=8, fontweight='bold',
                  va='top', transform=ax_stats.transAxes)
    yref[0] -= 0.07

    for zname, zstatus, zcol in zone_lines[:8]:
        ax_stats.text(0.05, yref[0], zname[:16], color='#777777',
                      fontsize=6.5, va='top', transform=ax_stats.transAxes)
        ax_stats.text(0.95, yref[0], zstatus, color=zcol,
                      fontsize=6.5, va='top', ha='right',
                      transform=ax_stats.transAxes)
        yref[0] -= 0.065

    ax_stats.set_xlim(0, 1)
    ax_stats.set_ylim(0, 1)

    fig.suptitle(
        'RocketShield -- Real World Scenario: Multi-Wave Coastal City Defense',
        color='#ffffff', fontsize=13, fontweight='bold', y=0.97
    )

    out = 'C:/Users/Mehemmed0102/Desktop/layiheler/RocketShield/scenario_realworld.png'
    plt.savefig(out, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print(f"  Plot saved: {out}")
    plt.show()


if __name__ == '__main__':
    run()
