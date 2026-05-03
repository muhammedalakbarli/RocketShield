import numpy as np


class RadarSystem:
    """
    Level 5 — Realistic radar model with:
    - Range-dependent noise
    - Doppler velocity noise
    - Ground clutter (false detections near ground)
    - Detection probability based on range and RCS
    """

    def __init__(self, position, max_range=80000, clutter_rate=0.05):
        self.pos         = np.array(position, dtype=float)
        self.max_range   = max_range
        self.clutter_rate = clutter_rate
        self.false_tracks = []

    def detect(self, rocket_pos, rocket_vel):
        """
        Returns (detected, noisy_position, noisy_velocity) or (False, None, None).
        """
        rel  = np.array(rocket_pos) - self.pos
        rng  = np.linalg.norm(rel)

        if rng > self.max_range:
            return False, None, None

        # Detection probability: degrades with range
        pd = 1.0 - (rng / self.max_range) ** 2
        if np.random.rand() > pd:
            return False, None, None

        # Range-dependent position noise (sigma grows with range)
        pos_sigma = 3.0 + rng / 5000.0
        noisy_pos = np.array(rocket_pos) + np.random.randn(3) * pos_sigma

        # Doppler noise (velocity estimation error)
        vel_sigma = 2.0 + rng / 20000.0
        noisy_vel = np.array(rocket_vel) + np.random.randn(3) * vel_sigma

        # Ground clutter: near-ground detections are noisier
        if rocket_pos[1] < 500:
            noisy_pos += np.random.randn(3) * 10.0

        return True, noisy_pos, noisy_vel

    def generate_clutter(self, protected_zone_center, zone_radius=3000):
        """Occasional false detections (clutter) near protected area."""
        self.false_tracks = []
        if np.random.rand() < self.clutter_rate:
            angle = np.random.uniform(0, 2 * np.pi)
            r     = np.random.uniform(0, zone_radius)
            cx, cz = protected_zone_center[0], protected_zone_center[2]
            false_pos = np.array([
                cx + r * np.cos(angle),
                np.random.uniform(100, 800),
                cz + r * np.sin(angle)
            ])
            self.false_tracks.append(false_pos)
        return self.false_tracks
