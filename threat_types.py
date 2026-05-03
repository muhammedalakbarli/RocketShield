"""
Real-world threat parameters based on documented weapon systems.
"""

THREAT_PROFILES = {
    # Short-range unguided rockets (Gaza / Lebanon)
    "QASSAM": {
        "speed":        200,    # m/s
        "noise":        8.0,    # radar noise (m) — primitive metal tube
        "kill_radius":  45,     # m — Iron Dome Tamir warhead
        "rcs":          0.05,   # m² radar cross section (small)
        "priority":     2,
        "label":        "Qassam",
        "color":        "#ff6600",
        "can_jam":      False,
        "is_decoy":     False,
    },
    # Medium-range artillery rockets
    "GRAD": {
        "speed":        300,
        "noise":        5.0,
        "kill_radius":  40,
        "rcs":          0.12,
        "priority":     2,
        "label":        "Grad/BM-21",
        "color":        "#ff3300",
        "can_jam":      False,
        "is_decoy":     False,
    },
    # Long-range rocket (Fajr-5 type)
    "FAJR": {
        "speed":        420,
        "noise":        4.0,
        "kill_radius":  35,
        "rcs":          0.20,
        "priority":     1,
        "label":        "Fajr-5",
        "color":        "#ff0000",
        "can_jam":      False,
        "is_decoy":     False,
    },
    # Ballistic missile with radar jammer
    "BALLISTIC_JAMMED": {
        "speed":        550,
        "noise":        15.0,   # jamming degrades tracking
        "kill_radius":  35,
        "rcs":          0.30,
        "priority":     1,
        "label":        "Ballistic+Jam",
        "color":        "#cc0000",
        "can_jam":      True,
        "is_decoy":     False,
    },
    # Decoy rocket — mimics real threat on radar
    "DECOY": {
        "speed":        180,
        "noise":        6.0,
        "kill_radius":  40,
        "rcs":          0.04,
        "priority":     3,
        "label":        "Decoy",
        "color":        "#ffaa00",
        "can_jam":      False,
        "is_decoy":     True,
    },
}
