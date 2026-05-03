"""
Converts simulation coordinates (meters) to real geographic coordinates (lat/lon).
Uses a reference origin point and flat-earth approximation (valid for <500km).
"""
import numpy as np

# Reference origin — center of the defended city
# Using Izmir, Turkey as the defended coastal city
ORIGIN_LAT = 38.4192
ORIGIN_LON = 27.1287

METERS_PER_LAT = 111320.0
METERS_PER_LON = 111320.0 * np.cos(np.radians(ORIGIN_LAT))


def sim_to_geo(x, z, altitude_m=0):
    """
    Convert simulation (x, z) meters to (lat, lon, alt).
    x = east/west distance from origin (east = positive)
    z = north/south distance from origin (north = positive)
    """
    lat = ORIGIN_LAT + (z / METERS_PER_LAT)
    lon = ORIGIN_LON + (x / METERS_PER_LON)
    return lat, lon, altitude_m


def geo_to_sim(lat, lon):
    """Convert lat/lon back to simulation x, z meters."""
    z = (lat - ORIGIN_LAT) * METERS_PER_LAT
    x = (lon - ORIGIN_LON) * METERS_PER_LON
    return x, z


def path_to_geo(path_3d):
    """Convert list of [x,y,z] sim points to list of [lat, lon, alt]."""
    result = []
    for p in path_3d:
        lat, lon, _ = sim_to_geo(p[0], p[2], p[1])
        result.append([lat, lon, float(p[1])])
    return result


def pos_to_geo(pos_3d):
    """Convert single [x,y,z] to [lat, lon, alt]."""
    lat, lon, _ = sim_to_geo(pos_3d[0], pos_3d[2], pos_3d[1])
    return [lat, lon, float(pos_3d[1])]
