import numpy as np


class Rocket:
    """Simulates an incoming ballistic rocket with realistic physics."""

    def __init__(self, launch_x, launch_y, target_x, target_y, speed=800, noise=3.0):
        self.launch = np.array([launch_x, launch_y], dtype=float)
        self.target = np.array([target_x, target_y], dtype=float)
        self.speed = speed  # m/s
        self.noise = noise  # radar measurement noise (meters)
        self.g = 9.81

        # Solve proper ballistic angle to hit target
        dx = target_x - launch_x
        dy = target_y - launch_y
        g  = self.g
        # Range equation: dx = vx*T, dy = vy*T - 0.5*g*T^2
        # Use lofted (high arc) solution for realism
        discriminant = speed**4 - g * (g * dx**2 + 2 * dy * speed**2)
        if discriminant < 0:
            discriminant = 0
        # Lofted angle (high arc solution)
        angle = np.arctan2(speed**2 + np.sqrt(discriminant), g * dx)

        self.vx = speed * np.cos(angle)
        self.vy = speed * np.sin(angle)
        self.x = float(launch_x)
        self.y = float(launch_y)
        self.t = 0.0
        self.dt = 0.1  # time step seconds
        self.active = True

    def step(self):
        """Advance rocket one time step."""
        if not self.active:
            return None
        self.vy -= self.g * self.dt
        self.x += self.vx * self.dt
        self.y += self.vy * self.dt
        self.t += self.dt
        if self.y <= 0:
            self.active = False
            return None
        return (self.x, self.y)

    def measure(self):
        """Return noisy radar measurement of current position."""
        if not self.active:
            return None
        nx = self.x + np.random.randn() * self.noise
        ny = self.y + np.random.randn() * self.noise
        return (nx, ny)

    def simulate_full_path(self):
        """Return complete true trajectory for visualization."""
        positions = []
        x, y = float(self.launch[0]), float(self.launch[1])
        vx, vy = self.vx, self.vy
        while y >= 0:
            positions.append((x, y))
            vy -= self.g * self.dt
            x += vx * self.dt
            y += vy * self.dt
        positions.append((x, 0))
        return positions
