"""Screen GP element steps and compare orbital fits at a shared epoch."""
from statistics import median

import numpy as np
import pandas as pd

from orbit import propagate

MEDIAN_WINDOW = 5
MIN_BASELINE = 8
SPARSE_INTERVAL = pd.Timedelta(hours=24)
DEFAULT_SCORE = 6.0
MIN_AXIS_RISE_KM = 0.15
COMPARISON_TOLERANCE = pd.Timedelta(hours=6)
SUSTAINED_MIN_RISE_KM = 0.5
FIT_WINDOW = 5
MIN_FIT_POINTS = 4


def sustained_rises(values, minimum_rise=SUSTAINED_MIN_RISE_KM):
    """Find persistent increases in daily semi-major axis medians."""
    events = []
    gaps = values.index.to_series().diff().gt(pd.Timedelta(days=3)).cumsum()
    for _, segment in values.groupby(gaps):
        if len(segment) < 5:
            continue
        daily = segment.resample("D").median().dropna()
        steps = daily.diff()
        positive = steps.clip(lower=0).rolling(4)
        initial = daily.rolling(2).median().shift(3)
        final = daily.rolling(2).median()
        candidates = ((steps.gt(0).rolling(4).sum() >= 3)
                      & (final - initial >= minimum_rise)
                      & (positive.max() <= 0.65 * positive.sum()))
        segment_events = []
        for end in np.flatnonzero(candidates.to_numpy()):
            start_day, end_day = daily.index[[end - 4, end]]
            if end_day - start_day > pd.Timedelta(days=8):
                continue
            start_level, end_level = initial.iloc[end], final.iloc[end]
            sparse = end_day - start_day > pd.Timedelta(days=4)
            if segment_events and start_day <= segment_events[-1]["end"]:
                event = segment_events[-1]
                if end_level - event["initial"] >= minimum_rise:
                    event["end"] = end_day
                    event["rise"] = end_level - event["initial"]
                    event["low_confidence"] |= sparse
                    continue
            segment_events.append({"start": start_day, "end": end_day, "initial": start_level,
                                   "rise": end_level - start_level, "low_confidence": sparse})
        events.extend(segment_events)
    return events


def screen_series(values, minimum_change, threshold=DEFAULT_SCORE, minimum_rise=None):
    """Return the smoothed series, scored differences and cadence diagnostics."""
    intervals = values.index.to_series().diff()
    cadence = intervals.median()
    # Use the typical cadence to identify breaks, with bounds for irregular records.
    gap_limit = pd.Timedelta(hours=6)
    if pd.notna(cadence):
        gap_limit = min(max(3 * cadence, gap_limit), pd.Timedelta(hours=72))
    gaps = intervals.gt(gap_limit)
    segment = gaps.cumsum()
    groups = values.groupby(segment)
    smoothed = groups.transform(lambda group: group.rolling(MEDIAN_WINDOW, center=True).median())
    differences = smoothed.groupby(segment).diff()
    difference_groups = differences.groupby(segment)
    center = difference_groups.transform("median")
    deviations = differences - center
    mad = deviations.abs().groupby(segment).transform("median")
    # Floor the robust scale so a flat or rounded baseline never gives infinite scores.
    scale = (mad / 0.67448975).clip(lower=minimum_change / threshold)
    supported = difference_groups.transform("count") >= MIN_BASELINE
    score = (deviations / scale).where(supported)
    local_cadence = intervals.mask(gaps).groupby(segment).transform("median")
    weak = local_cadence.gt(SPARSE_INTERVAL) | intervals.gt(SPARSE_INTERVAL)
    candidates = score.abs().ge(threshold) & differences.abs().ge(minimum_change)
    if minimum_rise is not None:
        # Round away subtraction noise at the exact rise threshold.
        rises = differences.round(9).gt(minimum_rise)
        candidates = (candidates & differences.lt(0)) | rises
        weak = weak | (rises & ~supported)

    result = pd.DataFrame({
        "Observed": values, "Rolling median": smoothed, "Change": differences,
        "MAD score": score, "Segment": segment, "Earlier epoch (UTC)": values.index.to_series().shift(),
        "Low confidence": weak, "Candidate": candidates,
    })
    diagnostics = {
        "cadence": cadence, "gap_limit": gap_limit, "gaps": int(gaps.sum()),
        "short_segments": int((difference_groups.count() < MIN_BASELINE).sum()),
        "has_sparse_cadence": bool(intervals.mask(gaps).gt(SPARSE_INTERVAL).any()),
    }
    return result, diagnostics


def group_candidates(screened):
    """Group consecutive changes in the same direction for one indicator."""
    events = []
    for epoch, row in screened[screened["Candidate"]].iterrows():
        earlier = row["Earlier epoch (UTC)"]
        change = row["Change"]
        if events and events[-1]["end"] == earlier and events[-1]["change"] * change > 0:
            event = events[-1]
            event["end"] = epoch
            event["change"] += change
            event["low_confidence"] |= row["Low confidence"]
            event["epochs"].append(epoch)
        else:
            events.append({"start": earlier, "end": epoch, "change": change,
                           "low_confidence": row["Low confidence"], "epochs": [epoch]})
    return events


def fit_local_trend(observations, reference):
    """Estimate a trend and its scatter with medians of pairwise slopes and residuals."""
    hours = (observations.index - reference).total_seconds().to_numpy() / 3600
    values = observations.to_numpy()
    left, right = np.triu_indices(len(values), k=1)
    slope = np.median((values[right] - values[left]) / (hours[right] - hours[left]))
    offsets = values - slope * hours
    level = np.median(offsets)
    scatter = np.median(np.abs(offsets - level)) / 0.67449
    return level, scatter


def assess_candidate(screened, event):
    """Check whether a candidate separates two local trends in the raw GP history."""
    start, end = event["start"], event["end"]
    segment = screened.at[end, "Segment"]
    before = screened.loc[:start].tail(FIT_WINDOW)
    after = screened.loc[end:].head(FIT_WINDOW)
    before = before.loc[before["Segment"].eq(segment), "Observed"].dropna()
    after = after.loc[after["Segment"].eq(segment), "Observed"].dropna()
    if min(len(before), len(after)) < MIN_FIT_POINTS:
        return None, "Insufficient nearby fits"

    reference = start + (end - start) / 2
    old_level, old_scatter = fit_local_trend(before, reference)
    new_level, new_scatter = fit_local_trend(after, reference)
    step = float(new_level - old_level)
    support_floor = max(abs(event["change"]) / 2, 3 * max(old_scatter, new_scatter))
    if step * event["change"] <= 0 or abs(step) < support_floor:
        return step, "Step not sustained"
    return step, "Persistent change"


def rtn_residual(reference, velocity, position):
    """Resolve a position difference into radial, along-track and cross-track km."""
    reference = np.asarray(reference, dtype=float)
    radial = reference / np.linalg.norm(reference)
    cross = np.cross(reference, velocity)
    cross /= np.linalg.norm(cross)
    along = np.cross(cross, radial)
    return np.array([radial, along, cross]) @ (np.asarray(position) - reference)


def compare_orbital_fits(catalog_id, records, flagged_epochs, scored_epochs):
    """Compare candidates with unflagged pairs from the same satellite at similar epoch spacing."""
    comparisons = {epoch: {"Orbit check": "Unavailable"} for epoch in flagged_epochs}
    residuals = {}
    epochs = list(records)
    pairs = list(zip(epochs, epochs[1:]))
    flagged_spacing = [later - earlier for earlier, later in pairs if later in flagged_epochs]
    for earlier, later in pairs:
        spacing = later - earlier
        if later not in flagged_epochs and (
            later not in scored_epochs
            or not any(abs(spacing - target) <= COMPARISON_TOLERANCE for target in flagged_spacing)
        ):
            continue
        at = later.to_pydatetime()
        try:
            old_position, old_velocity = propagate(catalog_id, earlier.isoformat(), records[earlier], at)
            new_position, _ = propagate(catalog_id, later.isoformat(), records[later], at)
        except ValueError:
            continue
        components = rtn_residual(old_position, old_velocity, new_position)
        residuals[later] = (spacing, components, float(np.linalg.norm(components)))
    for epoch in flagged_epochs & residuals.keys():
        spacing, components, total = residuals[epoch]
        baseline = [distance for other, (interval, _, distance) in residuals.items()
                    if other not in flagged_epochs and abs(interval - spacing) <= COMPARISON_TOLERANCE]
        check = "Limited comparison data"
        typical = median(baseline) if baseline else None
        if len(baseline) >= MIN_BASELINE:
            mad = median(abs(distance - typical) for distance in baseline)
            limit = max(max(baseline), typical + DEFAULT_SCORE * mad / 0.67448975)
            check = "Unusual orbit mismatch" if total > limit else "Within comparison range"
        comparisons[epoch] = {
            "Orbit check": check,
            "Gap (h)": round(spacing.total_seconds() / 3600, 2),
            "Radial (km)": round(float(components[0]), 2),
            "Along orbit (km)": round(float(components[1]), 2),
            "Across plane (km)": round(float(components[2]), 2),
            "Total mismatch (km)": round(total, 2),
            "Typical mismatch (km)": round(typical, 2) if typical is not None else None,
            "Comparison intervals": len(baseline),
        }
    return comparisons
