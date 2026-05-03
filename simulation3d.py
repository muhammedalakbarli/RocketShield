"""
RocketShield 3D — Full defensive simulation
Levels 2-7: salvo attack, multiple batteries, threat AI,
            Doppler radar, terrain map, 3D visualization
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from rocket3d      import Rocket3D
from tracker3d     import RocketTracker3D
from interceptor3d import Battery3D
from threat_ai     import ThreatAI
from radar         import RadarSystem
from terrain       import Terrain, ProtectedZone


# ── Scenario Configuration ───────────────────────────────────────────────────
LAUNCH_POINTS = [
    [0,    0,  -400],    # Rocket 1 — left flank
    [0,    0,     0],    # Rocket 2 — center (direct attack)
    [0,    0,   400],    # Rocket 3 — right flank
    [200,  0,  -200],    # Rocket 4 — staggered launch
    [200,  0,   200],    # Rocket 5 — staggered launch
]
ROCKET_SPEED   = 320     # m/s
INTCPT_SPEED   = 750     # m/s
KILL_RADIUS    = 40      # m
TRACKER_WARMUP = 18      # steps before engaging
DT             = 0.1

# Targets — all aimed at the capital city
CAPITAL = [5000, 0, 0]


def build_scenario():
    """Build all scenario objects."""

    # Terrain
    terrain = Terrain(width=8000, depth=4000)

    # Protected zones (Level 6)
    capital    = ProtectedZone([5000, 0,    0], "CAPITAL",      priority=1, radius=600)
    air_base   = ProtectedZone([4000, 0,  800], "AIRBASE",      priority=1, radius=400)
    power_grid = ProtectedZone([3500, 0, -600], "POWER PLANT",  priority=2, radius=350)
    city_south = ProtectedZone([5500, 0,  500], "CITY SOUTH",   priority=2, radius=500)
    depot      = ProtectedZone([2500, 0,    0], "SUPPLY DEPOT", priority=3, radius=300)
    for z in [capital, air_base, power_grid, city_south, depot]:
        terrain.add_zone(z)

    # Radar network (Level 5)
    radars = [
        RadarSystem([1000, 50,  0],   max_range=70000, clutter_rate=0.03),
        RadarSystem([2000, 50,  800], max_range=70000, clutter_rate=0.03),
        RadarSystem([2000, 50, -800], max_range=70000, clutter_rate=0.03),
    ]

    # Interceptor batteries (Level 3)
    batteries = [
        Battery3D([1500, 0,    0], n_interceptors=8, speed=INTCPT_SPEED,
                  coverage_radius=30000, battery_id=0),
        Battery3D([3000, 0,  900], n_interceptors=8, speed=INTCPT_SPEED,
                  coverage_radius=30000, battery_id=1),
        Battery3D([3000, 0, -900], n_interceptors=8, speed=INTCPT_SPEED,
                  coverage_radius=30000, battery_id=2),
    ]

    # Threat AI (Level 4)
    zone_tuples = [(z.pos, z.priority, z.radius) for z in terrain.zones]
    ai = ThreatAI(protected_zones=zone_tuples)

    # Rockets (Level 2 — salvo)
    rockets = []
    for i, lp in enumerate(LAUNCH_POINTS):
        r = Rocket3D(lp, CAPITAL, speed=ROCKET_SPEED, noise=4.0, rocket_id=i)
        rockets.append(r)

    return rockets, batteries, radars, terrain, ai


def compute_intercept_point(tracker, battery, i_speed=INTCPT_SPEED):
    """Find 3D point where interceptor can physically meet the rocket."""
    p  = tracker.get_position().copy()
    v  = tracker.get_velocity().copy()
    g  = 9.81
    dt = 0.1

    for t in range(1, 3000):
        v[1] -= g * dt
        p    += v * dt
        if p[1] < 20:
            break
        dist = np.linalg.norm(p - battery.pos)
        if i_speed * t * dt >= dist:
            return p.copy()
    return p.copy()


def run():
    np.random.seed(7)

    print("=" * 65)
    print("  ROCKETSHIELD 3D — Multi-Threat Defensive Simulation")
    print("=" * 65)

    rockets, batteries, radars, terrain, ai = build_scenario()

    print(f"\n  Salvo size     : {len(rockets)} rockets")
    print(f"  Batteries      : {len(batteries)} (total {sum(len(b.stock) for b in batteries)} interceptors)")
    print(f"  Protected zones: {len(terrain.zones)}")
    print(f"  Radar stations : {len(radars)}\n")

    # State tracking
    trackers   = {}         # rocket_id -> RocketTracker3D
    engaged    = {}         # rocket_id -> interceptor
    destroyed  = set()      # rocket ids killed by interceptor
    impacted   = {}         # rocket_id -> impact_pos

    rocket_paths     = {r.id: [r.pos.copy()] for r in rockets}
    intercept_events = []

    step = 0
    active_rockets = list(rockets)

    while active_rockets:
        still_active = []

        # ── Step all rockets ─────────────────────────────────────────────────
        for rocket in active_rockets:
            true_pos = rocket.step()
            if true_pos is None:
                impact = rocket.pos.copy()
                impacted[rocket.id] = impact
                hit, zone = terrain.check_impact(impact)
                if hit:
                    print(f"  [STEP {step:>4}] Rocket-{rocket.id} IMPACTED {zone.name}!")
                else:
                    print(f"  [STEP {step:>4}] Rocket-{rocket.id} impacted open ground "
                          f"({impact[0]:.0f}, {impact[1]:.0f}, {impact[2]:.0f})")
                continue

            rocket_paths[rocket.id].append(true_pos.copy())

            # Radar detection
            detected, noisy_pos = False, None
            for radar in radars:
                ok, np_, _ = radar.detect(true_pos, rocket.velocity())
                if ok:
                    detected, noisy_pos = True, np_
                    break
            if not detected:
                still_active.append(rocket)
                continue

            # Kalman update
            if rocket.id not in trackers:
                trackers[rocket.id] = RocketTracker3D(noisy_pos)
            else:
                trackers[rocket.id].update(noisy_pos)
            tracker = trackers[rocket.id]

            # Launch decision
            if (tracker.initialized
                    and rocket.id not in engaged
                    and rocket.id not in destroyed
                    and step >= TRACKER_WARMUP):

                priorities = ai.prioritize({rocket.id: tracker})
                if priorities:
                    rid, score, impact_pt, tti = priorities[0]
                    battery = ai.assign_battery(true_pos, impact_pt, batteries)
                    if battery:
                        aim    = compute_intercept_point(tracker, battery)
                        intcpt = battery.fire(aim, target_id=rid)
                        if intcpt:
                            engaged[rocket.id] = (intcpt, battery)
                            print(f"  [STEP {step:>4}] Rocket-{rid}"
                                  f" | Score:{score:.0f} | TTI:{tti:.1f}s"
                                  f" | {battery.name} FIRES"
                                  f" -> ({aim[0]:.0f},{aim[1]:.0f},{aim[2]:.0f})")

            still_active.append(rocket)

        active_rockets = [r for r in still_active if r.active]

        # ── Step ALL active interceptors (separate from rocket loop) ─────────
        for rid in list(engaged.keys()):
            if rid in destroyed:
                continue
            intcpt, battery = engaged[rid]
            if intcpt.destroyed:
                continue
            if rid not in trackers:
                continue

            tracker  = trackers[rid]
            rpos     = tracker.get_position()
            rvel     = tracker.get_velocity()

            # Continuously update aim point and guide
            aim = compute_intercept_point(tracker, battery)
            intcpt.guide(rpos, rvel)
            intcpt.step()

            # Find the true rocket position for intercept check
            true_rocket = next((r for r in rockets if r.id == rid), None)
            if true_rocket and true_rocket.active:
                if intcpt.check_intercept(true_rocket.pos):
                    destroyed.add(rid)
                    terrain.register_intercept(true_rocket.pos)
                    p = true_rocket.pos
                    print(f"  [STEP {step:>4}] *** KILL *** Rocket-{rid} "
                          f"destroyed at ({p[0]:.0f},{p[1]:.0f},{p[2]:.0f})m"
                          f"  miss={intcpt.miss_dist:.1f}m")
                    intercept_events.append((p.copy(), rid))
                    ai.record_engagement(rid, intcpt.id, True)
                    # Remove from active
                    active_rockets = [r for r in active_rockets if r.id != rid]

        step += 1

    # ── Results ──────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  BATTLE SUMMARY")
    print(f"{'='*65}")
    print(f"  Rockets launched : {len(rockets)}")
    print(f"  Intercepted      : {len(destroyed)}")
    print(f"  Reached ground   : {len(impacted)}")
    print(f"  {ai.engagement_stats()}")
    print()
    print(terrain.summary())
    for b in batteries:
        print(f"  {b.status()}")
    print(f"{'='*65}\n")

    plot3d(rockets, rocket_paths, batteries, terrain,
           intercept_events, impacted, trackers)


def plot3d(rockets, rocket_paths, batteries, terrain,
           intercept_events, impacted, trackers):

    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor('#080818')
    ax  = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('#0b0b22')

    colors = ['#ff4444','#ff8844','#ffcc44','#ff44cc','#ff4488']

    # Rocket paths
    for rocket in rockets:
        path = rocket_paths[rocket.id]
        if len(path) < 2:
            continue
        pts  = np.array(path)
        col  = colors[rocket.id % len(colors)]
        ax.plot(pts[:,0], pts[:,2], pts[:,1],
                color=col, linewidth=1.8, alpha=0.85,
                label=f'Rocket-{rocket.id}')
        ax.scatter(*rocket.launch[[0,2,1]], color=col, s=60, marker='^', zorder=5)

    # Interceptor paths
    int_plotted = set()
    for bat in batteries:
        for intcpt in bat.stock:
            if len(intcpt.path) < 2 and intcpt.id not in int_plotted:
                continue
            pts = np.array(intcpt.path)
            ax.plot(pts[:,0], pts[:,2], pts[:,1],
                    color='#00ff88', linewidth=1.5, alpha=0.7,
                    label='Interceptor' if not int_plotted else '')
            int_plotted.add(intcpt.id)

    # Intercept events (explosions)
    for pos, rid in intercept_events:
        ax.scatter(pos[0], pos[2], pos[1],
                   color='#ffff00', s=300, marker='*', zorder=8)
        ax.text(pos[0], pos[2], pos[1]+150, 'KILL', color='#ffff00',
                fontsize=7, ha='center')

    # Impact points
    for rid, pos in impacted.items():
        ax.scatter(pos[0], pos[2], 0,
                   color='#ff0000', s=200, marker='X', zorder=8)

    # Protected zones
    zone_colors = {1: '#ff4444', 2: '#ffaa00', 3: '#44aaff'}
    for zone in terrain.zones:
        zp  = zone.pos
        col = zone_colors[zone.priority]
        u   = np.linspace(0, 2*np.pi, 30)
        cx  = zp[0] + zone.radius * np.cos(u)
        cz  = zp[2] + zone.radius * np.sin(u)
        cy  = np.zeros_like(u)
        ax.plot(cx, cz, cy, color=col, linewidth=1.5, alpha=0.6)
        ax.text(zp[0], zp[2], 80, zone.name, color=col,
                fontsize=7, ha='center', fontweight='bold')

    # Battery positions
    for bat in batteries:
        ax.scatter(bat.pos[0], bat.pos[2], bat.pos[1],
                   color='#00ff88', s=150, marker='D', zorder=7)
        ax.text(bat.pos[0], bat.pos[2], 200, bat.name,
                color='#00ff88', fontsize=7, ha='center')

    # Radar positions
    ax.scatter([1000,2000,2000], [0,800,-800], [50,50,50],
               color='#44aaff', s=80, marker='o', alpha=0.8, label='Radar')

    # Axes
    ax.set_xlabel('X — Range (m)', color='#aaaaaa', labelpad=8)
    ax.set_ylabel('Z — Lateral (m)', color='#aaaaaa', labelpad=8)
    ax.set_zlabel('Y — Altitude (m)', color='#aaaaaa', labelpad=8)
    ax.tick_params(colors='#666666', labelsize=7)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('#1a1a3a')
    ax.yaxis.pane.set_edgecolor('#1a1a3a')
    ax.zaxis.pane.set_edgecolor('#1a1a3a')
    ax.grid(True, color='#111133', linewidth=0.4)

    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    uh, ul = [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = True
            uh.append(h); ul.append(l)
    ax.legend(uh, ul, facecolor='#0d0d25', edgecolor='#333355',
              labelcolor='#cccccc', fontsize=8, loc='upper left')

    ax.set_title('RocketShield 3D — Multi-Threat Defense Simulation\n'
                 'Levels 2-7: Salvo | Multi-Battery | Threat AI | Doppler Radar | Terrain | 3D',
                 color='#00ff88', fontsize=12, fontweight='bold', pad=15)

    plt.tight_layout()
    out = 'C:/Users/Mehemmed0102/Desktop/layiheler/RocketShield/result3d.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"  3D plot saved: {out}")
    plt.show()


if __name__ == '__main__':
    run()
