import numpy as np


class Interceptor:
    """
    Simulates a defensive interceptor missile.
    Uses proportional navigation guidance — same method used in Patriot/Iron Dome.
    """

    def __init__(self, base_x, base_y, speed=600):
        self.x = float(base_x)
        self.y = float(base_y)
        self.base = (base_x, base_y)
        self.speed = speed  # m/s — interceptor is slower than rocket
        self.vx = 0.0
        self.vy = 0.0
        self.dt = 0.1
        self.launched = False
        self.path = [(self.x, self.y)]
        self.intercepted = False
        self.miss_distance = None

    def launch(self, target_x, target_y):
        """Launch toward initial predicted impact point."""
        dx = target_x - self.x
        dy = target_y - self.y
        dist = np.sqrt(dx**2 + dy**2)
        if dist == 0:
            return
        self.vx = (dx / dist) * self.speed
        self.vy = (dy / dist) * self.speed
        self.launched = True

    def guide(self, rocket_x, rocket_y, rocket_vx, rocket_vy):
        """
        Proportional Navigation Guidance (PNG).
        Steers interceptor toward predicted collision point.
        N = navigation constant (3-5 is typical for real systems)
        """
        if not self.launched:
            return

        N = 4.0  # navigation constant

        # Line-of-sight vector
        los_x = rocket_x - self.x
        los_y = rocket_y - self.y
        los_dist = np.sqrt(los_x**2 + los_y**2)

        if los_dist < 1.0:
            return

        # Closing velocity
        vc_x = rocket_vx - self.vx
        vc_y = rocket_vy - self.vy

        # LOS rate (rotation speed of line of sight)
        los_rate = (los_x * vc_y - los_y * vc_x) / (los_dist**2)

        # Closing speed
        closing_speed = -(los_x * vc_x + los_y * vc_y) / los_dist

        # Acceleration command (perpendicular to LOS)
        acc = N * closing_speed * los_rate
        perp_x = -los_y / los_dist
        perp_y =  los_x / los_dist

        ax = acc * perp_x
        ay = acc * perp_y - 9.81  # gravity compensation

        # Clamp acceleration (real interceptors have limits)
        max_acc = 300.0
        ax = np.clip(ax, -max_acc, max_acc)
        ay = np.clip(ay, -max_acc, max_acc)

        self.vx += ax * self.dt
        self.vy += ay * self.dt

        # Normalize to maintain speed
        current_speed = np.sqrt(self.vx**2 + self.vy**2)
        if current_speed > 0:
            self.vx = (self.vx / current_speed) * self.speed
            self.vy = (self.vy / current_speed) * self.speed

    def step(self):
        """Move interceptor one time step."""
        if not self.launched:
            return
        self.x += self.vx * self.dt
        self.y += self.vy * self.dt
        self.path.append((self.x, self.y))

    def check_intercept(self, rocket_x, rocket_y, kill_radius=30.0):
        """Check if interceptor is within kill radius of rocket."""
        dist = np.sqrt((self.x - rocket_x)**2 + (self.y - rocket_y)**2)
        self.miss_distance = dist
        if dist < kill_radius:
            self.intercepted = True
            return True
        return False

    def distance_to(self, rx, ry):
        return np.sqrt((self.x - rx)**2 + (self.y - ry)**2)
