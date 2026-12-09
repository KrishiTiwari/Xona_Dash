"""SGP4 ground tracks and geometric visibility using approximate Earth rotation."""
from datetime import timedelta

import numpy as np
from sgp4.api import SGP4_ERRORS, jday

from orbit import satellite_model

EARTH_RADIUS_KM = 6378.137
FLATTENING = 1 / 298.257223563
POLAR_RADIUS_KM = EARTH_RADIUS_KM * (1 - FLATTENING)
ECCENTRICITY_SQUARED = FLATTENING * (2 - FLATTENING)
STEP_SECONDS = 30


def sidereal_angle(days_since_j2000):
    centuries = days_since_j2000 / 36525
    sidereal_seconds = (67310.54841 + (876600 * 3600 + 8640184.812866) * centuries
                        + 0.093104 * centuries**2 - 0.0000062 * centuries**3)
    return np.remainder(sidereal_seconds, 86400) * (2 * np.pi / 86400)


def rotate_about_pole(position, angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    x, y, z = position.T
    return np.column_stack((cosine * x + sine * y, -sine * x + cosine * y, z))


def teme_to_earth(position, days_since_j2000):
    """Rotate TEME positions to pseudo-Earth-fixed using GMST82 and UTC as UT1."""
    return rotate_about_pole(position, sidereal_angle(days_since_j2000))


def orbit_view_positions(earth_position, start, seconds):
    """Express the trajectory in one frame aligned to Earth at the window start."""
    jd, fraction = jday(start.year, start.month, start.day, start.hour, start.minute,
                        start.second + start.microsecond / 1e6)
    start_days = (jd - 2451545) + fraction
    change = sidereal_angle(start_days) - sidereal_angle(start_days + np.asarray(seconds) / 86400)
    return rotate_about_pole(earth_position, change)


def ground_latlon(earth_position):
    """Return WGS84 geodetic latitude and longitude in degrees."""
    x, y, z = earth_position.T
    radius = np.hypot(x, y)
    angle = np.arctan2(z * EARTH_RADIUS_KM, radius * POLAR_RADIUS_KM)
    second_eccentricity_squared = ECCENTRICITY_SQUARED / (1 - ECCENTRICITY_SQUARED)
    latitude = np.arctan2(z + second_eccentricity_squared * POLAR_RADIUS_KM * np.sin(angle)**3,
                          radius - ECCENTRICITY_SQUARED * EARTH_RADIUS_KM * np.cos(angle)**3)
    return np.degrees(latitude), np.degrees(np.arctan2(y, x))


def observer_frame(latitude, longitude, altitude_km):
    """Return the observer position and local east, north, up axes."""
    latitude, longitude = np.radians([latitude, longitude])
    sin_lat, cos_lat = np.sin(latitude), np.cos(latitude)
    cos_lon, sin_lon = np.cos(longitude), np.sin(longitude)
    up = np.stack([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat], axis=-1)
    east = np.stack([-sin_lon, cos_lon, np.zeros_like(sin_lon)], axis=-1)
    north = np.cross(up, east)
    prime_vertical = EARTH_RADIUS_KM / np.sqrt(1 - ECCENTRICITY_SQUARED * sin_lat**2)
    observer = (prime_vertical + altitude_km)[..., None] * up
    observer[..., 2] -= prime_vertical * ECCENTRICITY_SQUARED * sin_lat
    return observer, np.stack([east, north, up], axis=-2)


def observer_geometry(earth_position, latitude, longitude, altitude_km):
    """Return east, north, up line-of-sight unit vectors and range in kilometres."""
    observer, axes = observer_frame(latitude, longitude, altitude_km)
    delta = earth_position - observer
    distance = np.linalg.norm(delta, axis=1)
    local = (delta @ axes.T) / distance[:, None]
    return local, distance


def observer_elevation(earth_position, latitude, longitude, altitude_km):
    """Return elevation in degrees and geometric slant range in kilometres."""
    local, distance = observer_geometry(earth_position, latitude, longitude, altitude_km)
    return np.degrees(np.arcsin(np.clip(local[:, 2], -1, 1))), distance


DOP_NAMES = ("PDOP", "HDOP", "VDOP", "TDOP", "GDOP")


def visibility_dop(directions, minimum_elevation):
    """Solve equal-weight DOP for each time sample with usable 3D and clock geometry."""
    visible = directions[:, :, 2] >= np.sin(np.radians(minimum_elevation)) - 1e-12
    counts = visible.sum(axis=1)
    results = np.full((len(counts), len(DOP_NAMES)), np.nan)
    for index in np.flatnonzero(counts >= 4):
        lines = directions[index, visible[index]]
        geometry = np.column_stack((lines, np.ones(len(lines))))
        _, singular, axes = np.linalg.svd(geometry, full_matrices=False)
        # Reject rank loss and near-singular geometry before inverting the fit.
        if singular[-1] <= singular[0] / 1e6:
            continue
        east, north, up, clock = np.sum((axes.T / singular)**2, axis=1)
        position = east + north + up
        results[index] = np.sqrt([position, east + north, up, clock, position + clock])
    return counts, results


def sample_track(catalog_id, epoch, record, start, hours):
    model = satellite_model(catalog_id, epoch, record)
    seconds = np.arange(0, hours * 3600 + 1, STEP_SECONDS)
    jd, fraction = jday(start.year, start.month, start.day, start.hour, start.minute,
                        start.second + start.microsecond / 1e6)
    elapsed_days = fraction + seconds / 86400
    days = jd + np.floor(elapsed_days)
    fractions = np.remainder(elapsed_days, 1)
    errors, positions, _ = model.sgp4_array(days, fractions)
    if np.any(errors):
        code = int(errors[errors != 0][0])
        raise ValueError(SGP4_ERRORS.get(code, f"SGP4 error {code}"))
    return seconds, teme_to_earth(positions, (days - 2451545) + fractions)


def find_passes(start, seconds, elevation, distance, minimum):
    """Estimate threshold crossings by interpolation between adjacent samples."""
    visible = elevation >= minimum
    edges = np.diff(np.r_[False, visible, False].astype(int))
    passes = []

    def crossing(left, right):
        ratio = (minimum - elevation[left]) / (elevation[right] - elevation[left])
        return seconds[left] + ratio * (seconds[right] - seconds[left])

    for first, last in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1):
        is_clipped = first == 0 or last == len(seconds) - 1
        rise = crossing(first - 1, first) if first else seconds[0]
        setting = crossing(last, last + 1) if last + 1 < len(seconds) else seconds[-1]
        peak = first + int(np.argmax(elevation[first:last + 1]))
        passes.append({
            "Start (UTC)": start + timedelta(seconds=float(rise)),
            "Peak (UTC)": start + timedelta(seconds=int(seconds[peak])),
            "End (UTC)": start + timedelta(seconds=float(setting)),
            "Duration (min)": round((setting - rise) / 60, 1),
            "Peak elevation (°)": round(float(elevation[peak]), 1),
            "Range at peak (km)": round(float(distance[peak])),
            "Window clipped": is_clipped,
        })
    return passes
