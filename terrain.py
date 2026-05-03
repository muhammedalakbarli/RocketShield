import numpy as np


class ProtectedZone:
    def __init__(self, pos, name, priority=1, radius=500):
        self.pos      = np.array(pos, dtype=float)
        self.name     = name
        self.priority = priority   # 1=critical, 2=important, 3=minor
        self.radius   = radius
        self.hits     = 0
        self.saved    = 0

    def was_hit(self, impact_pos):
        ip = np.array([impact_pos[0], 0, impact_pos[2]])
        zp = np.array([self.pos[0],   0, self.pos[2]])
        return np.linalg.norm(ip - zp) < self.radius

    def priority_label(self):
        return {1: "CRITICAL", 2: "IMPORTANT", 3: "MINOR"}[self.priority]


class Terrain:
    """
    Level 6 — Terrain map with protected zones and elevation data.
    Provides elevation lookup and checks if impact hits a protected zone.
    """

    def __init__(self, width=10000, depth=10000, resolution=100):
        self.w    = width
        self.d    = depth
        self.res  = resolution
        nx        = width  // resolution
        nz        = depth  // resolution
        self.zones = []

        # Simple elevation model: hills in the terrain
        x_grid = np.linspace(0, width, nx)
        z_grid = np.linspace(0, depth, nz)
        XX, ZZ = np.meshgrid(x_grid, z_grid)
        # Rolling hills
        self.elevation = (
            100 * np.sin(XX / 2000) * np.cos(ZZ / 1500) +
            50  * np.sin(XX / 800 + ZZ / 1200) +
            30
        )
        self.x_grid = x_grid
        self.z_grid = z_grid

    def add_zone(self, zone: ProtectedZone):
        self.zones.append(zone)

    def get_elevation(self, x, z):
        xi = int(np.clip(x / self.res, 0, len(self.x_grid) - 1))
        zi = int(np.clip(z / self.res, 0, len(self.z_grid) - 1))
        return float(self.elevation[zi, xi])

    def check_impact(self, impact_pos):
        """Returns (zone_hit, zone) or (False, None)."""
        for zone in self.zones:
            if zone.was_hit(impact_pos):
                zone.hits += 1
                return True, zone
        return False, None

    def register_intercept(self, impact_pos):
        """Mark which zone was saved by an interception."""
        for zone in self.zones:
            if zone.was_hit(impact_pos):
                zone.saved += 1

    def summary(self):
        lines = ["Protected Zone Status:"]
        for z in self.zones:
            lines.append(
                f"  {z.name} [{z.priority_label()}] — "
                f"Hits: {z.hits} | Saves: {z.saved}"
            )
        return "\n".join(lines)
