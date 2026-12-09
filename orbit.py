"""Mean-element analysis in kilometres, seconds, and degrees."""
import math
from datetime import datetime

from sgp4 import omm
from sgp4.api import SGP4_ERRORS, Satrec, jday

MU = 398600.8  # WGS-72, km^3/s^2
RADIUS = 6378.135  # WGS-72 equatorial radius, km
J2 = 0.001082616


def satellite_model(catalog_id, epoch, record):
    """Initialize an SGP4 model from a stored OMM record."""
    satellite = Satrec()
    fields = {**record, "NORAD_CAT_ID": str(catalog_id),
              "EPOCH": datetime.fromisoformat(epoch).strftime("%Y-%m-%dT%H:%M:%S.%f"),
              "CLASSIFICATION_TYPE": record.get("CLASSIFICATION_TYPE", "U"),
              "OBJECT_ID": record.get("OBJECT_ID", ""), "EPHEMERIS_TYPE": record.get("EPHEMERIS_TYPE", 0),
              "ELEMENT_SET_NO": record.get("ELEMENT_SET_NO", 0), "REV_AT_EPOCH": record.get("REV_AT_EPOCH", 0)}
    omm.initialize(satellite, fields)
    return satellite


def propagate(catalog_id, epoch, record, at):
    """Return TEME position in km and velocity in km/s at a UTC datetime."""
    if at.utcoffset() is None or at.utcoffset().total_seconds() != 0:
        raise ValueError("Propagation requires UTC")
    satellite = satellite_model(catalog_id, epoch, record)
    jd, fraction = jday(at.year, at.month, at.day, at.hour, at.minute,
                        at.second + at.microsecond / 1e6)
    error, position, velocity = satellite.sgp4(jd, fraction)
    if error:
        raise ValueError(SGP4_ERRORS[error])
    return position, velocity


def metrics(record):
    motion = record["MEAN_MOTION"]
    angular_rate = motion * math.tau / 86400
    eccentricity = record["ECCENTRICITY"]
    sma = (MU / angular_rate ** 2) ** (1 / 3)
    inclination = record["INCLINATION"]
    drift = (-1.5 * J2 * angular_rate * (RADIUS / sma) ** 2
             * math.cos(math.radians(inclination)) / (1 - eccentricity ** 2) ** 2)
    return {
        "Semi-major axis (km)": sma,
        "Mean altitude (km)": sma - RADIUS,
        "Perigee altitude (km)": sma * (1 - eccentricity) - RADIUS,
        "Apogee altitude (km)": sma * (1 + eccentricity) - RADIUS,
        "Inclination (°)": inclination,
        "RAAN (°)": record["RA_OF_ASC_NODE"],
        "Eccentricity": eccentricity,
        "Period (min)": 1440 / motion,
        "Mean motion (rev/day)": motion,
        "BSTAR": record["BSTAR"],
        "Mean argument of latitude (°)": (record["ARG_OF_PERICENTER"] + record["MEAN_ANOMALY"]) % 360,
        "J2 RAAN drift (°/day)": math.degrees(drift) * 86400,
    }


def wrapped_difference(left, right):
    return (left - right + 180) % 360 - 180


def plane_separation(inclination_a, raan_a, inclination_b, raan_b):
    """Angle between the oriented orbit normals in degrees."""
    i, j, delta = map(math.radians, (inclination_a, inclination_b, raan_a - raan_b))
    cosine = math.cos(i) * math.cos(j) + math.sin(i) * math.sin(j) * math.cos(delta)
    return math.degrees(math.acos(min(1.0, max(-1.0, cosine))))
