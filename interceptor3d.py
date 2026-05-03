import numpy as np


class Interceptor3D:
    """
    3D Proportional Navigation Guided interceptor.
    Same algorithm used in Patriot PAC-3 and Iron Dome.
    """

    def __init__(self, base_pos, speed=700, kill_radius=30.0, ammo_id=0):
        self.base      = np.array(base_pos, dtype=float)
        self.pos       = np.array(base_pos, dtype=float)
        self.speed     = speed
        self.kill_r    = kill_radius
        self.id        = ammo_id
        self.vel       = np.zeros(3)
        self.launched  = False
        self.destroyed = False
        self.path      = [self.pos.copy()]
        self.dt        = 0.1
        self.N         = 4.0      # navigation constant
        self.target_id = None
        self.miss_dist = None

    def launch_toward(self, aim_point):
        """Launch toward a 3D aim point."""
        direction = np.array(aim_point) - self.pos
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            return
        self.vel     = (direction / norm) * self.speed
        self.launched = True

    def guide(self, rocket_pos, rocket_vel):
        """
        Predictive guidance: steer toward where the rocket will be
        in (time-to-intercept) seconds. Recalculated every step.
        """
        if not self.launched or self.destroyed:
            return

        rp = np.array(rocket_pos, dtype=float)
        rv = np.array(rocket_vel, dtype=float)

        # Estimate time to intercept via iterative convergence
        t_est = np.linalg.norm(rp - self.pos) / max(self.speed, 1.0)
        for _ in range(6):
            # Predict rocket position at t_est
            pred = rp + rv * t_est
            pred[1] -= 0.5 * 9.81 * t_est**2
            pred[1]  = max(pred[1], 0.0)
            dist_to_pred = np.linalg.norm(pred - self.pos)
            t_est = dist_to_pred / max(self.speed, 1.0)

        # Steer toward predicted intercept point
        direction = pred - self.pos
        d_norm    = np.linalg.norm(direction)
        if d_norm < 1.0:
            return

        desired_vel = (direction / d_norm) * self.speed
        # Smooth turn — limit angular change per step
        delta     = desired_vel - self.vel
        max_dv    = 80.0   # m/s per step (high maneuverability)
        if np.linalg.norm(delta) > max_dv:
            delta = delta / np.linalg.norm(delta) * max_dv
        self.vel += delta
        spd = np.linalg.norm(self.vel)
        if spd > 0:
            self.vel = (self.vel / spd) * self.speed

    def step(self):
        if not self.launched or self.destroyed:
            return
        self.pos  += self.vel * self.dt
        self.path.append(self.pos.copy())

    def check_intercept(self, rocket_pos, rocket_vel=None):
        """
        Continuous collision detection: compute minimum approach distance
        over the current time step, not just at the end-of-step point.
        This prevents fast ballistic targets (LORA Mach 4.5) from skipping
        past the kill radius between steps.
        """
        rp = np.array(rocket_pos, dtype=float)
        if rocket_vel is not None:
            rv = np.array(rocket_vel, dtype=float)
            rel_pos = rp - self.pos
            rel_vel = rv - self.vel
            rvv = np.dot(rel_vel, rel_vel)
            if rvv > 1e-6:
                t_min = -np.dot(rel_pos, rel_vel) / rvv
                t_min = max(0.0, min(t_min, self.dt))
                closest = rel_pos + rel_vel * t_min
                dist = np.linalg.norm(closest)
            else:
                dist = np.linalg.norm(rel_pos)
        else:
            dist = np.linalg.norm(self.pos - rp)
        self.miss_dist = dist
        if dist < self.kill_r:
            self.destroyed = True
            return True
        return False

    def distance_to(self, point):
        return np.linalg.norm(self.pos - np.array(point))

    def is_available(self):
        return not self.launched and not self.destroyed


class Battery3D:
    """
    Level 3 — Interceptor battery with multiple interceptors and a coverage zone.
    """

    def __init__(self, pos, n_interceptors=8, speed=700,
                 coverage_radius=25000, battery_id=0):
        self.pos      = np.array(pos, dtype=float)
        self.radius   = coverage_radius
        self.id       = battery_id
        self.name     = f"Battery-{battery_id}"
        self.stock    = [
            Interceptor3D(pos, speed=speed, ammo_id=i)
            for i in range(n_interceptors)
        ]
        self.fired    = 0
        self.kills    = 0

    def can_engage(self, rocket_pos):
        """Check if rocket is within this battery's coverage zone."""
        horiz = np.array([rocket_pos[0], 0, rocket_pos[2]])
        base  = np.array([self.pos[0],   0, self.pos[2]])
        return np.linalg.norm(horiz - base) <= self.radius

    def get_available(self):
        return [i for i in self.stock if i.is_available()]

    def fire(self, aim_point, target_id=None):
        available = self.get_available()
        if not available:
            return None
        intcpt         = available[0]
        intcpt.target_id = target_id
        intcpt.launch_toward(aim_point)
        self.fired    += 1
        return intcpt

    def status(self):
        avail = len(self.get_available())
        return f"{self.name}: {avail}/{len(self.stock)} rounds, {self.kills} kills"
