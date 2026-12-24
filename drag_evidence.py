"""Shared orbit-rise screening and observed space-weather context."""
from io import BytesIO

import pandas as pd
import requests

SPACE_WEATHER_URL = "https://celestrak.org/SpaceData/SW-Last5Years.csv"
HISTORICAL_WEATHER_URL = "https://celestrak.org/SpaceData/SW-All.csv"
WEATHER_FORMAT_URL = "https://celestrak.org/SpaceData/SpaceWx-format.php"
MIN_STEP_KM = 0.05
KP_STORM_THRESHOLD = 5.0

# A dated operations report is the evidence for each confirmed label.
DOCUMENTED_EVENTS = {
    39084: (
        pd.Timestamp("2023-10-05 18:26", tz="UTC"),
        "Confirmed drag compensation",
        "USGS reported a drag make-up burn.",
        "https://www.usgs.gov/landsat-missions/news/one-hundredth-drag-make-maneuver-landsat-8",
    ),
    25544: (
        pd.Timestamp("2016-06-08 14:00", tz="UTC"),
        "Confirmed reboost",
        "NASA reported a reboost to prepare for a Soyuz landing and rendezvous.",
        "https://www.nasa.gov/blogs/stationreport/2016/06/08/iss-daily-summary-report-06-08-16/",
    ),
}


def orbit_raise_evidence(values):
    """Screen consecutive UTC daily medians for small, persistent upward steps."""
    daily = values.sort_index().resample("D").median()
    step = daily.diff()
    prior_steps = step.shift(1)
    prior_level = daily.shift(1).rolling(3).max()
    later_level = daily.rolling(3).min().shift(-2)
    persistent_gain = later_level - prior_level

    baseline = prior_steps.shift(7).rolling(21, min_periods=14)
    baseline_rate = baseline.median()
    noise = baseline.apply(lambda samples: (samples - samples.median()).abs().median() / 0.67449)
    minimum = (6 * noise).fillna(MIN_STEP_KM).clip(lower=MIN_STEP_KM)
    recent_rate = prior_steps.rolling(7).median()
    faster_decay = (recent_rate < 0) & (recent_rate < baseline_rate - (3 * noise).clip(lower=0.005))
    result = pd.DataFrame({
        "Daily orbit rise (km)": step,
        "Prior 7 days (km/day)": recent_rate,
        "Baseline (km/day)": baseline_rate,
        "Faster decay": faster_decay,
    })
    # Allow normal decay after the step while requiring at least half the gain to persist.
    return result.loc[step.ge(minimum) & persistent_gain.ge(step / 2)]


def fetch_observed_weather(historical=False):
    """Fetch the public archive on demand, without including forecast rows."""
    url = HISTORICAL_WEATHER_URL if historical else SPACE_WEATHER_URL
    response = requests.get(url, timeout=(3, 8))
    response.raise_for_status()
    return parse_observed_weather(response.content)


def parse_observed_weather(content):
    kp_columns = [f"KP{period}" for period in range(1, 9)]
    columns = ["DATE", "AP_AVG", "F10.7_OBS", "F10.7_DATA_TYPE", *kp_columns]
    raw = pd.read_csv(BytesIO(content), usecols=columns)
    observed = raw.loc[raw["F10.7_DATA_TYPE"].eq("OBS")].copy()
    observed.index = pd.to_datetime(observed["DATE"], utc=True)
    kp = observed[kp_columns].apply(pd.to_numeric, errors="coerce")
    kp = kp.where(kp.ge(0) & kp.le(90))
    # Archive integers use 3 and 7 for one third and two thirds of a Kp unit.
    peak = kp.max(axis=1, skipna=False)
    return pd.DataFrame({
        "Peak Kp": (peak / 10 * 3).round() / 3,
        "Mean Ap": pd.to_numeric(observed["AP_AVG"], errors="coerce"),
        "Mean F10.7 (sfu)": pd.to_numeric(observed["F10.7_OBS"], errors="coerce"),
    }).sort_index()


def preceding_weather(weather, day):
    """Summarize the seven full UTC days before the first higher daily fit."""
    days = pd.date_range(end=day - pd.Timedelta(days=1), periods=7, freq="D")
    window = weather.reindex(days)
    result = window.mean().where(window.count().eq(len(days)))
    result["Peak Kp"] = window["Peak Kp"].max() if window["Peak Kp"].notna().all() else float("nan")
    return result
