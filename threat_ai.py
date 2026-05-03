import numpy as np


class ThreatAI:
    """
    Level 4 — AI threat prioritization engine.

    Scores each active rocket threat and decides:
    1. Which rockets to engage first
    2. Which battery should engage each rocket
    3. Whether to fire 1 or 2 interceptors at a target (shoot-look-shoot)
    """

    def __init__(self, protected_zones):
        # protected_zones: list of (position, priority, radius)
        # priority: 1=critical (capital), 2=important, 3=minor
        self.zones     = protected_zones
        self.engaged   = {}   # rocket_id -> [interceptor_ids]
        self.history   = []

    def score_threat(self, tracker, rocket_id):
        """
        Threat score = higher means more dangerous.
        Factors:
        - Time to impact (lower TTI = higher score)
        - Distance to highest-priority zone (lower = higher score)
        - Probability the current engagement will succeed
        """
        impact = tracker.predict_impact()
        tti    = tracker.time_to_impact()
        pos    = tracker.get_position()

        zone_score = 0.0
        for zone_pos, priority, zone_radius in self.zones:
            zp   = np.array(zone_pos)
            ip   = np.array([impact[0], 0, impact[2]])
            dist = np.linalg.norm(ip - np.array([zp[0], 0, zp[2]]))
            if dist < zone_radius:
                # Will hit this zone — priority 1 is most dangerous
                zone_score = max(zone_score, (4 - priority) * 100)
            else:
                # Nearby but not direct hit still scores
                zone_score = max(zone_score,
                                 (4 - priority) * 100 * (1 - dist / (zone_radius * 3)))

        tti_score  = max(0, 300 - tti)   # low TTI = high score
        alt_score  = max(0, 500 - pos[1])  # low altitude = more urgent

        total = tti_score + zone_score + alt_score
        return total, impact, tti

    def prioritize(self, active_trackers):
        """
        Returns sorted list of (rocket_id, score, impact_point, tti).
        Highest score = engage first.
        """
        scored = []
        for rid, tracker in active_trackers.items():
            if not tracker.initialized:
                continue
            score, impact, tti = self.score_threat(tracker, rid)
            scored.append((rid, score, impact, tti))

        scored.sort(key=lambda x: -x[1])
        return scored

    def assign_battery(self, rocket_pos, impact_point, batteries):
        """
        Choose the best battery to engage this threat.
        Prefers: closest battery that can engage, most ammo available.
        """
        candidates = []
        for bat in batteries:
            if not bat.can_engage(rocket_pos):
                continue
            avail = len(bat.get_available())
            if avail == 0:
                continue
            dist  = np.linalg.norm(bat.pos - np.array(rocket_pos))
            candidates.append((bat, avail, dist))

        if not candidates:
            return None

        # Score: most ammo and closest
        candidates.sort(key=lambda x: (-x[1], x[2]))
        return candidates[0][0]

    def compute_aim_point(self, tracker, battery, interceptor_speed, steps=3000):
        """
        Compute 3D intercept point where interceptor can meet the rocket.
        """
        p  = tracker.get_position().copy()
        v  = tracker.get_velocity().copy()
        g  = 9.81
        dt = 0.1
        bpos = battery.pos

        for t in range(1, steps):
            v[1] -= g * dt
            p    += v * dt
            if p[1] < 0:
                break
            dist_to_aim = np.linalg.norm(p - bpos)
            reachable   = interceptor_speed * t * dt
            if reachable >= dist_to_aim and p[1] > 50:
                return p.copy()

        return p.copy()

    def record_engagement(self, rocket_id, interceptor_id, success):
        self.history.append({
            'rocket': rocket_id,
            'interceptor': interceptor_id,
            'success': success
        })

    def engagement_stats(self):
        if not self.history:
            return "No engagements recorded."
        total   = len(self.history)
        success = sum(1 for h in self.history if h['success'])
        return f"Engagements: {total} | Kills: {success} | Success rate: {100*success/total:.0f}%"
