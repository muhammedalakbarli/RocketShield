import numpy as np
import matplotlib.pyplot as plt

from trajectory import Rocket
from tracker import RocketTracker
from interceptor import Interceptor


# ── Scenario Setup ───────────────────────────────────────────────────────────
# Short-range rocket scenario (like Qassam / Grad)
CITY_X     = 3000   # protected city (meters)
CITY_Y     = 0
LAUNCH_X   = 0      # hostile launch point
LAUNCH_Y   = 0
DEFENSE_X  = 1500   # our interceptor battery (midpoint)
DEFENSE_Y  = 0
ROCKET_SPD = 300    # m/s  (short-range rocket)
INTCPT_SPD = 700    # m/s  (interceptor much faster)
KILL_RADIUS = 25    # meters — kill radius of warhead


def compute_intercept_point(rx, ry, rvx, rvy, ix, iy, i_speed, dt=0.1, steps=2000):
    """
    Predict where the interceptor can meet the rocket.
    Iterate forward and find earliest feasible collision point.
    """
    px, py = rx, ry
    pvx, pvy = rvx, rvy
    g = 9.81

    for t in range(1, steps):
        pvy -= g * dt
        px  += pvx * dt
        py  += pvy * dt
        if py < 0:
            break
        # Can the interceptor reach (px, py) in time t*dt?
        dist_to_point = np.sqrt((px - ix)**2 + (py - iy)**2)
        reachable_dist = i_speed * t * dt
        if reachable_dist >= dist_to_point:
            return (px, py)

    return (px, max(py, 0))


def run_simulation():
    print("=" * 60)
    print("  ROCKETSHIELD — Defensive Interception Simulation v2")
    print("=" * 60)
    print(f"\n  Rocket target  : ({CITY_X}, {CITY_Y}) m")
    print(f"  Defense battery: ({DEFENSE_X}, {DEFENSE_Y}) m")
    print(f"  Rocket speed   : {ROCKET_SPD} m/s")
    print(f"  Interceptor spd: {INTCPT_SPD} m/s")
    print(f"  Kill radius    : {KILL_RADIUS} m\n")

    rocket = Rocket(LAUNCH_X, LAUNCH_Y, CITY_X, CITY_Y,
                    speed=ROCKET_SPD, noise=3.0)

    # Seed tracker with first detection
    rocket.step()
    m = rocket.measure()
    tracker = RocketTracker(m)

    interceptor    = Interceptor(DEFENSE_X, DEFENSE_Y, speed=INTCPT_SPD)
    launched       = False
    launch_step    = 20   # stabilize tracker before launching

    rocket_true    = [(LAUNCH_X, LAUNCH_Y)]
    radar_track    = [m]
    min_dist       = float('inf')
    step           = 0

    while rocket.active:
        true_pos = rocket.step()
        if true_pos is None:
            break

        meas = rocket.measure()
        if meas is None:
            break

        est_x, est_y = tracker.update(meas)
        rvx, rvy     = tracker.get_velocity()
        rocket_true.append(true_pos)
        radar_track.append((est_x, est_y))

        # ── Launch decision ─────────────────────────────────────────────────
        if not launched and step >= launch_step:
            aim = compute_intercept_point(
                est_x, est_y, rvx, rvy,
                interceptor.x, interceptor.y, INTCPT_SPD
            )
            interceptor.launch(aim[0], aim[1])
            launched = True
            impact   = tracker.predict_impact()
            print(f"  Step {step:>4} | RADAR LOCK — Threat confirmed")
            print(f"           | Predicted impact  : ({impact[0]:.0f}, {impact[1]:.1f}) m")
            print(f"           | Intercept aim point: ({aim[0]:.0f}, {aim[1]:.0f}) m")
            print(f"           | INTERCEPTOR LAUNCHED\n")

        # ── Guidance loop ────────────────────────────────────────────────────
        if launched:
            # Continuously recompute intercept point for precision guidance
            aim = compute_intercept_point(
                est_x, est_y, rvx, rvy,
                interceptor.x, interceptor.y, INTCPT_SPD
            )
            # Steer interceptor toward updated aim point
            interceptor.launch(aim[0], aim[1])   # updates velocity direction
            interceptor.guide(est_x, est_y, rvx, rvy)
            interceptor.step()

            dist = interceptor.distance_to(true_pos[0], true_pos[1])
            min_dist = min(min_dist, dist)

            if step % 20 == 0:
                altitude = true_pos[1]
                print(f"  Step {step:>4} | Rocket ({true_pos[0]:.0f}, {altitude:.0f})m"
                      f"  Interceptor ({interceptor.x:.0f}, {interceptor.y:.0f})m"
                      f"  Gap: {dist:.0f}m")

            if interceptor.check_intercept(true_pos[0], true_pos[1], KILL_RADIUS):
                print(f"\n{'='*60}")
                print(f"  [SUCCESS] INTERCEPT SUCCESSFUL  (step {step})")
                print(f"    Position : ({true_pos[0]:.0f}, {true_pos[1]:.0f}) m altitude")
                print(f"    Miss dist: {interceptor.miss_distance:.1f} m  (kill radius {KILL_RADIUS}m)")
                print(f"    City at {CITY_X}m => PROTECTED")
                print(f"{'='*60}\n")
                plot_result(rocket, rocket_true, radar_track,
                            interceptor, tracker, true_pos, True)
                return

        step += 1

    # Rocket hit the ground
    last = rocket_true[-1]
    dist_city = abs(last[0] - CITY_X)
    print(f"\n{'='*60}")
    print(f"  [FAILED] INTERCEPTION FAILED")
    print(f"    Impact at x={last[0]:.0f}m  (city at {CITY_X}m, gap={dist_city:.0f}m)")
    print(f"    Closest interceptor approach: {min_dist:.0f}m")
    print(f"{'='*60}\n")
    plot_result(rocket, rocket_true, radar_track,
                interceptor, tracker, last, False)


def plot_result(rocket, rocket_pos, tracked_pos, interceptor,
                tracker, event_pos, success):

    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor('#080818')
    ax.set_facecolor('#0b0b22')

    # True rocket path
    if len(rocket_pos) > 1:
        rx, ry = zip(*rocket_pos)
        ax.plot(rx, ry, color='#ff3333', linewidth=2.5,
                label='Rocket (true path)', zorder=3)
        ax.scatter(rx[0], ry[0], color='#ff3333', s=100, zorder=6, marker='^')

    # Radar track
    if len(tracked_pos) > 1:
        tx, ty = zip(*tracked_pos)
        ax.plot(tx, ty, color='#ffaa00', linewidth=1.5, linestyle='--',
                alpha=0.8, label='Radar track (Kalman filter)', zorder=4)

    # Predicted future path
    if tracker.predictions:
        px, py = zip(*tracker.predictions)
        ax.plot(px, py, color='#ff6600', linewidth=1, linestyle=':',
                alpha=0.4, label='Predicted path', zorder=2)

    # Interceptor path
    if len(interceptor.path) > 1:
        ix, iy = zip(*interceptor.path)
        ax.plot(ix, iy, color='#00ff88', linewidth=2.5,
                label='Interceptor', zorder=5)
        ax.scatter(ix[0], iy[0], color='#00ff88', s=150,
                   zorder=6, marker='D')

    # Protected city
    city_circle = plt.Circle((CITY_X, 0), 150,
                              color='#00ccff', alpha=0.15, zorder=1)
    ax.add_patch(city_circle)
    ax.scatter(CITY_X, 0, color='#00ccff', s=250, zorder=6,
               marker='*', label='Protected city')

    # Defense battery
    ax.scatter(DEFENSE_X, 0, color='#00ff88', s=180, zorder=6,
               marker='D', label='Defense battery')

    # Event (intercept or impact)
    if success:
        ax.scatter(*event_pos, color='#00ff44', s=500, zorder=8,
                   marker='*', label=f'INTERCEPTED at ({event_pos[0]:.0f}, {event_pos[1]:.0f})m')
        # Explosion circle
        boom = plt.Circle(event_pos, KILL_RADIUS * 3,
                          color='#ffff00', alpha=0.3, zorder=7)
        ax.add_patch(boom)
    else:
        ax.scatter(*event_pos, color='#ff0000', s=400, zorder=8,
                   marker='X', label=f'IMPACT at ({event_pos[0]:.0f}, 0)m')

    # Styling
    status     = 'INTERCEPTION SUCCESSFUL — City Protected' if success \
                 else 'INTERCEPTION FAILED — City Hit'
    title_col  = '#00ff88' if success else '#ff4444'

    ax.set_title(f'RocketShield Simulation\n{status}',
                 color=title_col, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Horizontal Distance (m)', color='#aaaaaa', fontsize=11)
    ax.set_ylabel('Altitude (m)', color='#aaaaaa', fontsize=11)
    ax.tick_params(colors='#888888')
    for spine in ax.spines.values():
        spine.set_color('#333355')
    ax.grid(True, color='#111133', linewidth=0.6)
    ax.set_ylim(bottom=-100)

    legend = ax.legend(facecolor='#12122a', edgecolor='#333355',
                       labelcolor='#cccccc', fontsize=9, loc='upper left')

    # Info box
    info = (f"Rocket speed: {ROCKET_SPD} m/s\n"
            f"Interceptor: {INTCPT_SPD} m/s\n"
            f"Kill radius: {KILL_RADIUS} m")
    ax.text(0.98, 0.97, info, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', horizontalalignment='right',
            color='#aaaaaa',
            bbox=dict(boxstyle='round', facecolor='#0d0d25',
                      edgecolor='#333355', alpha=0.8))

    plt.tight_layout()
    out = 'C:/Users/Mehemmed0102/Desktop/layiheler/RocketShield/result.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"  Plot saved: {out}")
    plt.show()


if __name__ == '__main__':
    np.random.seed(42)
    run_simulation()
