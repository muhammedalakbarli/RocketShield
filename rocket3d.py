import numpy as np


class Rocket3D:
    """
    3D rocket with realistic physics.
    Supports two flight modes:
      - Ballistic (cruise_altitude=None): lofted arc with gravity
      - Cruise/Level (cruise_altitude=float): constant-altitude powered flight
    """

    def __init__(self, launch, target, speed=350, noise=4.0, rocket_id=0,
                 cruise_altitude=None):
        self.id       = rocket_id
        self.launch   = np.array(launch, dtype=float)
        self.target   = np.array(target, dtype=float)
        self.speed    = speed
        self.noise    = noise
        self.g        = 9.81
        self.dt       = 0.1
        self.active   = True
        self.t        = 0.0
        self.cruise_altitude = cruise_altitude

        dx = target[0] - launch[0]
        dz = target[2] - launch[2]
        horiz_dist = max(np.sqrt(dx**2 + dz**2), 0.01)

        if cruise_altitude is not None:
            # Level flight: constant altitude, direct vector to target
            self.vx = speed * dx / horiz_dist
            self.vy = 0.0
            self.vz = speed * dz / horiz_dist
            self.pos = self.launch.copy()
            self.pos[1] = float(cruise_altitude)
        else:
            # Ballistic arc (lofted angle)
            dy   = target[1] - launch[1]
            disc = max(0.0, speed**4 - self.g * (self.g * horiz_dist**2
                                                  + 2 * dy * speed**2))
            elev = np.arctan2(speed**2 + np.sqrt(disc), self.g * horiz_dist)
            azim = np.arctan2(dz, dx)
            vh       = speed * np.cos(elev)
            self.vx  = vh * np.cos(azim)
            self.vy  = speed * np.sin(elev)
            self.vz  = vh * np.sin(azim)
            self.pos = self.launch.copy()

    def step(self):
        if not self.active:
            return None

        if self.cruise_altitude is not None:
            # Powered level flight — no gravity drop
            self.pos[0] += self.vx * self.dt
            self.pos[2] += self.vz * self.dt
            self.pos[1]  = float(self.cruise_altitude)  # hold altitude
            self.t      += self.dt

            # Reached target? (within 1 step horizontally)
            dx = self.target[0] - self.pos[0]
            dz = self.target[2] - self.pos[2]
            if np.sqrt(dx**2 + dz**2) <= self.speed * self.dt * 1.5:
                self.pos[0] = self.target[0]
                self.pos[2] = self.target[2]
                self.active = False
                return None
        else:
            # Ballistic arc
            self.vy     -= self.g * self.dt
            self.pos[0] += self.vx * self.dt
            self.pos[1] += self.vy * self.dt
            self.pos[2] += self.vz * self.dt
            self.t      += self.dt
            if self.pos[1] <= 0:
                self.pos[1] = 0
                self.active = False
                return None

        return self.pos.copy()

    def measure(self):
        """Noisy radar return (range-dependent noise)."""
        if not self.active:
            return None
        noise = self.noise * (1.0 + np.linalg.norm(self.pos) / 10000.0)
        return self.pos + np.random.randn(3) * noise

    def velocity(self):
        return np.array([self.vx, self.vy, self.vz])
