"""Shared orbit-rise screening and observed space-weather context."""
import pandas as pd

from space_weather import ARCHIVE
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


def read_observed_weather():
    columns = ["Date", "Peak Kp", "Mean Ap", "Mean F10.7 (sfu)"]
    weather = pd.read_csv(ARCHIVE, usecols=columns, index_col="Date")
    weather.index = pd.to_datetime(weather.index, utc=True)
    return weather.sort_index()


def preceding_weather(weather, day):
    """Summarize the seven full UTC days before the first higher daily fit."""
    days = pd.date_range(end=day - pd.Timedelta(days=1), periods=7, freq="D")
    window = weather.reindex(days)
    result = window.mean().where(window.count().eq(len(days)))
    result["Peak Kp"] = window["Peak Kp"].max() if window["Peak Kp"].notna().all() else float("nan")
    return result
