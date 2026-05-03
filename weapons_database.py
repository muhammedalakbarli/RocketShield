"""
Real Military Weapons Database
Sources: CSIS Missile Threat, Jane's, Army Recognition, Wikipedia (public data)
Educational simulation use only.
"""

# ── ISRAEL OFFENSIVE WEAPONS ─────────────────────────────────────────────────
ISRAEL_WEAPONS = {

    # Harop loitering munition (anti-radiation, SEAD)
    # Homes on radar emissions, destroys air defense radars first
    "HAROP": {
        "label":        "IAI Harop UCAV",
        "speed":        116,         # m/s (420 km/h)
        "range_km":     1000,
        "warhead_kg":   23,
        "cep_m":        1,
        "rcs":          0.01,        # m2 -- very small, difficult to detect
        "noise":        2.0,         # radar return noise
        "altitude_m":   2000,        # low cruise altitude
        "type":         "LOITERING",
        "can_jam":      False,
        "anti_radar":   True,        # homes on radar emissions
        "color":        "#ff9900",
        "priority":     1,           # highest priority for defender
        "description":  "Loitering munition. Targets active radar systems.",
    },

    # Delilah cruise missile -- stealth, loitering, precision
    "DELILAH": {
        "label":        "IAI Delilah",
        "speed":        250,         # m/s (subsonic cruise)
        "range_km":     300,
        "warhead_kg":   54,
        "cep_m":        1,
        "rcs":          0.05,        # low RCS
        "noise":        3.0,
        "altitude_m":   50,          # terrain-hugging, low altitude
        "type":         "CRUISE",
        "can_jam":      True,        # GPS-jammer resistant INS backup
        "anti_radar":   False,
        "color":        "#ff4400",
        "priority":     2,
        "description":  "Cruise missile. Loiters, can be redirected mid-flight.",
    },

    # LORA ballistic missile -- fast, high trajectory, precision
    "LORA": {
        "label":        "IAI LORA",
        "speed":        1530,        # m/s (Mach 4.5 at reentry)
        "range_km":     400,
        "warhead_kg":   600,
        "cep_m":        10,
        "rcs":          0.30,
        "noise":        8.0,         # fast = harder tracking
        "altitude_m":   None,        # ballistic trajectory
        "type":         "BALLISTIC",
        "can_jam":      False,
        "anti_radar":   False,
        "color":        "#ff0000",
        "priority":     1,
        "description":  "Ballistic missile. Mach 4.5 reentry, 600kg warhead.",
    },

    # Spike NLOS -- long-range anti-infrastructure missile
    "SPIKE_NLOS": {
        "label":        "Rafael Spike-NLOS",
        "speed":        180,
        "range_km":     32,
        "warhead_kg":   30,
        "cep_m":        0.3,
        "rcs":          0.02,
        "noise":        2.5,
        "altitude_m":   150,
        "type":         "GUIDED",
        "can_jam":      False,
        "anti_radar":   False,
        "color":        "#cc3300",
        "priority":     3,
        "description":  "Precision anti-infrastructure missile, man-in-loop.",
    },
}

# ── TURKEY AIR DEFENSE SYSTEMS ────────────────────────────────────────────────
TURKEY_DEFENSE = {

    # HISAR-A -- Short range (15km), mobile, domestic
    "HISAR_A": {
        "label":            "HISAR-A",
        "range_m":          15000,
        "max_altitude_m":   5000,
        "interceptor_speed": 900,     # m/s
        "kill_radius_m":    20,
        "reaction_time_s":  4,
        "pk":               0.70,     # probability of kill per shot
        "can_counter_ballistic": False,
        "can_counter_cruise":    True,
        "can_counter_loitering": True,
        "color":            "#00ff88",
        "ammo":             12,
        "description":      "Domestic short-range SAM. Mobile. Counters aircraft/cruise.",
    },

    # HISAR-O+ -- Medium range (25km), mobile, domestic
    "HISAR_O": {
        "label":            "HISAR-O+",
        "range_m":          25000,
        "max_altitude_m":   15000,
        "interceptor_speed": 1000,
        "kill_radius_m":    25,
        "reaction_time_s":  6,
        "pk":               0.75,
        "can_counter_ballistic": False,
        "can_counter_cruise":    True,
        "can_counter_loitering": True,
        "color":            "#00ddaa",
        "ammo":             8,
        "description":      "Domestic medium-range SAM. Counters aircraft/cruise/UAV.",
    },

    # SIPER Block-1 -- Long range (100km), domestic, newly operational
    "SIPER": {
        "label":            "SiPER Block-1",
        "range_m":          100000,
        "max_altitude_m":   30000,
        "interceptor_speed": 1500,
        "kill_radius_m":    30,
        "reaction_time_s":  10,
        "pk":               0.80,
        "can_counter_ballistic": True,
        "can_counter_cruise":    True,
        "can_counter_loitering": False,
        "color":            "#44aaff",
        "ammo":             6,
        "description":      "Domestic long-range SAM. 100km range. Counters ballistic/cruise.",
    },

    # S-400 -- Russian, long range (400km), controversial
    "S400": {
        "label":            "S-400 Triumf",
        "range_m":          400000,
        "max_altitude_m":   30000,
        "interceptor_speed": 2000,
        "kill_radius_m":    35,
        "reaction_time_s":  15,
        "pk":               0.85,
        "can_counter_ballistic": True,
        "can_counter_cruise":    True,
        "can_counter_loitering": False,
        "color":            "#ff44ff",
        "ammo":             8,
        "description":      "Russian-made. Longest range. Capable vs ballistic missiles.",
    },

    # MIM-23 HAWK -- Legacy NATO system, medium range
    "HAWK": {
        "label":            "MIM-23 HAWK",
        "range_m":          45000,
        "max_altitude_m":   18000,
        "interceptor_speed": 850,
        "kill_radius_m":    22,
        "reaction_time_s":  8,
        "pk":               0.65,
        "can_counter_ballistic": False,
        "can_counter_cruise":    True,
        "can_counter_loitering": True,
        "color":            "#aaffaa",
        "ammo":             10,
        "description":      "Legacy NATO SAM. Moderate effectiveness vs modern threats.",
    },

    # KORAL EW -- Electronic warfare jammer, disrupts missile guidance
    "KORAL": {
        "label":            "KORAL EW System",
        "range_m":          100000,
        "jam_radius_m":     80000,
        "jam_effectiveness": 0.60,    # 60% chance to disrupt GPS guidance
        "color":            "#ffff44",
        "description":      "Electronic warfare. Jams GPS/radar guidance of incoming missiles.",
    },
}

# ── PROTECTED ZONES (Turkey southern coast) ───────────────────────────────────
# Origin: Adana, Turkey (37.0N, 35.4E)
PROTECTED_ZONES_TR = [
    # name,                  sim_pos (x,y,z m),   priority, radius_m
    ("INCIRLIK AIR BASE",    [0,    0,    0],      1,  800),
    ("ADANA CITY CENTER",    [2000, 0,  1500],     1,  1200),
    ("CEYHAN PORT",          [4000, 0,  -500],     1,  600),
    ("ISKENDERUN PORT",      [6000, 0, -2000],     2,  700),
    ("POWER PLANT ADANA",    [1500, 0, -1000],     2,  400),
    ("ARMY LOGISTICS BASE",  [-1000,0,  500],      1,  500),
    ("RADAR STATION NORTH",  [-2000,0,  2000],     1,  300),
    ("FUEL STORAGE",         [3000, 0,  500],      2,  350),
    ("HOSPITAL ADANA",       [2200, 0,  1800],     2,  300),
    ("OPEN COUNTRYSIDE",     [8000, 0,  3000],     3,  2000),
]
