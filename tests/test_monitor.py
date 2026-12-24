"""Synthetic orbital fixtures and mocked provider tests."""
import json
import math
import subprocess
from datetime import date, datetime, UTC, timedelta
from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

import worker
from coverage_search import search_coverage
from ground import (EARTH_RADIUS_KM, find_passes, ground_latlon, observer_elevation,
                    observer_geometry, orbit_view_positions, sample_track, teme_to_earth,
                    visibility_dop)
from manoeuvres import (MIN_AXIS_RISE_KM, assess_candidate, compare_orbital_fits, group_candidates, rtn_residual,
                        screen_series, sustained_rises)
from orbit import RADIUS, metrics, plane_separation, propagate, wrapped_difference
from store import ROOT, database, initialize, normalize, utc


def test_sustained_rise_distinguishes_gradual_climb_from_one_jump():
    epochs = pd.date_range("2026-01-01", periods=14, tz="UTC")
    gradual, _ = screen_series(pd.Series([7000 + i * 0.2 for i in range(14)], index=epochs), 0.25)
    assert not gradual["Candidate"].any()
    assert len(sustained_rises(gradual["Observed"])) == 1
    jump, _ = screen_series(pd.Series([7000] * 7 + [7002] * 7, index=epochs), 0.25)
    assert not sustained_rises(jump["Observed"])
    assert not sustained_rises(pd.Series([7000 - i * 0.2 for i in range(14)], index=epochs))
    interrupted = pd.Series([7000, 7000.3, 7000.6, 7001.8, 7002.1],
                            index=epochs[[0, 1, 2, 7, 8]])
    assert not sustained_rises(interrupted)


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "test.sqlite3"
    monkeypatch.setenv("XONA_DB", str(path))
    monkeypatch.setenv("XONA_PUBLIC", "0")
    return path


@pytest.fixture
def gp():
    return dict(NORAD_CAT_ID="64541", OBJECT_NAME="PULSAR-0", OBJECT_ID="2025-135P",
                EPOCH=utc(datetime.now(UTC) - timedelta(hours=1)), MEAN_MOTION="15",
                ECCENTRICITY=".001", INCLINATION="97", RA_OF_ASC_NODE="359",
                ARG_OF_PERICENTER="120", MEAN_ANOMALY="260", BSTAR=".00001",
                MEAN_MOTION_DOT="0", MEAN_MOTION_DDOT="0")


def test_revision_and_provenance(db_path, gp):
    with database(db_path) as db:
        initialize(db)
        with db:
            assert worker.ingest(db, [gp, gp], "Space-Track", {64541}) == 1
            assert worker.ingest(db, [gp], "CelesTrak", {64541}) == 0
            assert worker.ingest(db, [{**gp, "MEAN_MOTION": 15.1}], "Space-Track", {64541}) == 1
        assert db.execute("SELECT count(*) FROM provenance").fetchone()[0] == 3
        assert db.execute("SELECT count(DISTINCT epoch) FROM elements").fetchone()[0] == 1


@pytest.mark.parametrize("code", [401, 403, 404, 429, 503])
def test_celestrak_pauses_after_http_error(db_path, code):
    def failure():
        raise worker.ProviderError(f"HTTP {code}", 10000)

    with database(db_path) as db:
        initialize(db)
        worker.acquire(db, "CelesTrak:64541", 7200, failure, Mock())
        with db:
            db.execute("UPDATE provider_state SET next=0")
    with database(db_path) as db:
        run = Mock()
        worker.acquire(db, "CelesTrak:101111", 7200, run, Mock())
        run.assert_not_called()


def test_timeout_preserves_valid_data(db_path, gp):
    with database(db_path) as db:
        initialize(db)
        with db:
            worker.ingest(db, [gp], "Space-Track", {64541})
        worker.acquire(db, "Space-Track:current", 3600,
                       Mock(side_effect=requests.Timeout), Mock())
        assert db.execute("SELECT count(*) FROM elements").fetchone()[0] == 1
        assert not worker.eligible(db, "Space-Track")


def test_celestrak_rejects_bad_csv():
    session = Mock()
    session.get.return_value = Mock(status_code=200, text="<html>bad result</html>")
    with pytest.raises(ValueError):
        worker.celestrak(session, 64541)


def test_history_checkpoint_and_resumption(db_path, gp, monkeypatch):
    monkeypatch.setattr(worker, "paced", lambda *_: None)
    space = Mock()
    space.query.return_value = [gp]
    with database(db_path) as db:
        initialize(db)
        with db:
            db.execute("UPDATE satellites SET verified=0 WHERE id<>64541")
        worker.history(db, space)
        first = db.execute("SELECT through_date FROM checkpoints").fetchone()[0]
        assert space.query.call_args.args[1]["EPOCH"].endswith(first)
        with db:
            db.execute("UPDATE provider_state SET next=0")
        worker.history(db, space)
        assert space.query.call_args.args[1]["EPOCH"].startswith(first)


def test_backfill_drains_all_windows(db_path, monkeypatch):
    ticks = count(start=100, step=60)
    monkeypatch.setattr(worker, "time", SimpleNamespace(
        time=lambda: next(ticks), sleep=Mock()
    ))
    space = Mock()
    space.query.return_value = []
    today = datetime.now(UTC).date()
    with database(db_path) as db:
        initialize(db)
        with db:
            db.execute("UPDATE satellites SET verified=0 WHERE id<>64541")
            db.execute("UPDATE satellites SET launch=? WHERE id=64541",
                       ((today - timedelta(days=61)).isoformat(),))
        assert worker.backfill(db, space)
        assert space.query.call_count == 3
        assert db.execute("SELECT through_date FROM checkpoints").fetchone()[0] == today.isoformat()
        assert worker.backfill(db, space)
        assert space.query.call_count == 3


@pytest.mark.parametrize("provisional_name", ["OBJECT P", "TBA - TO BE ASSIGNED"])
def test_history_retains_failed_window_for_local_retry(db_path, gp, monkeypatch, provisional_name):
    monkeypatch.setattr(worker, "paced", lambda *_: None)
    space = Mock()
    space.query.return_value = [{**gp, "OBJECT_NAME": provisional_name}]
    with database(db_path) as db:
        initialize(db)
        with db:
            db.execute("UPDATE satellites SET verified=0 WHERE id<>64541")
        worker.history(db, space)
        assert db.execute("SELECT count(*) FROM history_downloads").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM checkpoints").fetchone()[0] == 0
        with db:
            db.execute("UPDATE satellites SET designator='2025-135P' WHERE id=64541")
            db.execute("UPDATE provider_state SET next=0")
        worker.history(db, space)
        space.query.assert_called_once()
        assert db.execute("SELECT count(*) FROM history_downloads").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM checkpoints").fetchone()[0] == 1


def test_metrics_and_sgp4(gp):
    catalog, epoch, record = normalize(gp)
    values = metrics(record)
    assert values["Period (min)"] == 96
    assert values["Mean argument of latitude (°)"] == 20
    assert values["J2 RAAN drift (°/day)"] > 0
    position, velocity = propagate(catalog, epoch, record, datetime.fromisoformat(epoch))
    assert 400 < math.hypot(*position) - RADIUS < 700
    assert 7 < math.hypot(*velocity) < 8
    assert propagate(101111, epoch, record, datetime.fromisoformat(epoch)) == (position, velocity)


def test_relative_geometry():
    assert wrapped_difference(1, 359) == 2
    assert plane_separation(90, 1, 90, 359) == pytest.approx(2)
    assert plane_separation(53, 90, 53, 90) == pytest.approx(0, abs=1e-6)


def test_ground_track_and_observer_geometry(gp):
    catalog, epoch, record = normalize(gp)
    start = datetime.fromisoformat(epoch)
    times, position = sample_track(catalog, epoch, record, start, 3)
    latitudes, longitudes = ground_latlon(position)
    assert times[-1] == 10800
    assert len(latitudes) == len(longitudes) == len(times)
    assert np.all(np.abs(longitudes) <= 180)
    assert np.all(np.abs(latitudes) <= 90)

    overhead = np.array([[EARTH_RADIUS_KM + 500, 0, 0]])
    elevation, distance = observer_elevation(overhead, 0, 0, 0)
    assert elevation[0] == pytest.approx(90)
    assert distance[0] == pytest.approx(500)


def test_orbit_view_freezes_earth_orientation_at_start(gp):
    from sgp4.api import jday

    catalog, epoch, record = normalize(gp)
    start = datetime.fromisoformat(epoch)
    times, track = sample_track(catalog, epoch, record, start, 3)
    view = orbit_view_positions(track, start, times)
    sample = 90
    later = start + timedelta(seconds=int(times[sample]))
    inertial, _ = propagate(catalog, epoch, record, later)
    jd, fraction = jday(start.year, start.month, start.day, start.hour, start.minute,
                        start.second + start.microsecond / 1e6)
    expected = teme_to_earth(np.array([inertial]), (jd - 2451545) + fraction)
    assert view[0] == pytest.approx(track[0])
    assert view[sample] == pytest.approx(expected[0], abs=1e-6)


def test_pass_interpolation_and_window_clipping():
    start = datetime(2026, 12, 1, tzinfo=UTC)
    times = np.arange(0, 181, 30)
    elevation = np.array([15, 5, 5, 15, 30, 15, 5])
    passes = find_passes(start, times, elevation, np.full(len(times), 600), 10)
    assert len(passes) == 2
    assert passes[0]["Window clipped"]
    assert passes[0]["End (UTC)"] == start + timedelta(seconds=15)
    assert passes[1]["Start (UTC)"] == start + timedelta(seconds=75)
    assert passes[1]["Peak elevation (°)"] == 30
    assert passes[1]["End (UTC)"] == start + timedelta(seconds=165)
    assert not passes[1]["Window clipped"]


def test_dop_with_sufficient_insufficient_and_degenerate_geometry():
    sky = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=float)
    three_visible = sky.copy()
    three_visible[3:] = [0, 0, -1]
    four_coplanar = sky.copy()
    four_coplanar[4] = [0, 0, -1]
    counts, values = visibility_dop(np.stack([sky, three_visible, four_coplanar]), 0)
    assert counts.tolist() == [5, 3, 4]
    assert values[0] == pytest.approx([1.5, 1, math.sqrt(1.25), 0.5, math.sqrt(2.5)])
    assert np.isnan(values[1:]).all()


def test_coverage_search_returns_the_coordinate_used_for_dop():
    constellation = np.array([[500, 0, 0], [450, 300, 0], [450, 0, 300], [300, -240, -240]],
                             dtype=float) + [EARTH_RADIUS_KM, 0, 0]
    positions = constellation[None, :, :]
    matches, maximum = search_coverage(positions, 10, 0)
    assert maximum[-1] == 4
    assert len(matches) == 1
    _, latitude, longitude, visible, pdop = matches[0]
    directions, _ = observer_geometry(constellation, latitude, longitude, 0)
    count, values = visibility_dop(directions[None, :, :], 10)
    assert visible == count[0] == 4
    assert pdop == pytest.approx(values[0, 0])
    matches, maximum = search_coverage(positions[:, :3], 10, 0)
    assert not matches
    assert maximum[-1] == 3


def test_manual_refresh_reports_cooldown_then_new_records(db_path, monkeypatch):
    with database(db_path) as db:
        initialize(db)
        request = json.dumps({"status": "pending", "requested": utc()})
        with db:
            db.execute("INSERT INTO worker VALUES ('manual_refresh',?)", (request,))
            db.execute("INSERT INTO provider_state (key,next,status) VALUES ('CelesTrak',9999999999,'Cooldown')")
        mock_sync = Mock()
        monkeypatch.setattr(worker, "sync", mock_sync)
        worker.manual_refresh(db, None, None, request)
        result = json.loads(db.execute("SELECT value FROM worker WHERE key='manual_refresh'").fetchone()[0])
        assert result["status"] == "cooldown"
        assert result["next"]

        def simulate_sync(db, *_):
            with db:
                db.execute("INSERT INTO acquisition_log (key,time,status,added) VALUES (?,?,?,?)",
                           ("CelesTrak:64541", utc(), "OK", 1))
        monkeypatch.setattr(worker, "sync", simulate_sync)
        with db:
            db.execute("UPDATE worker SET value=? WHERE key='manual_refresh'", (request,))
        worker.manual_refresh(db, None, None, request)
        result = json.loads(db.execute("SELECT value FROM worker WHERE key='manual_refresh'").fetchone()[0])
        assert result["status"] == "saved"
        assert result["added"] == 1


@pytest.mark.parametrize(("level", "step", "minimum"), [(6900, 1.2, 0.25), (53, -0.08, 0.01)])
def test_manoeuvre_screen_detects_steps_and_suppresses_isolated_points(level, step, minimum):
    epochs = pd.date_range("2026-11-01", periods=32, freq="6h", tz="UTC")
    values = pd.Series(level, index=epochs, dtype=float)
    values.iloc[6] += 4 * step
    values.iloc[16:] += step
    screened, diagnostics = screen_series(values, minimum)
    events = screened[screened["Candidate"]]
    assert events.index.tolist() == [epochs[16]]
    assert events.iloc[0]["Change"] == pytest.approx(step)
    assert not events.iloc[0]["Low confidence"]
    assert not diagnostics["short_segments"]


@pytest.mark.parametrize(("step", "observations", "flagged", "low_confidence"), [
    (0.150, 30, False, False),
    (0.151, 30, True, False),
    (-0.249, 30, False, False),
    (-0.250, 30, True, False),
    (0.151, 8, True, True),
])
def test_orbit_size_screen_uses_directional_thresholds(step, observations, flagged, low_confidence):
    dates = pd.date_range("2026-01-01", periods=observations, freq="h", tz="UTC")
    split = observations // 2
    series = pd.Series([7000.0] * split + [7000.0 + step] * (observations - split), index=dates)
    screened, _ = screen_series(series, 0.25, minimum_rise=MIN_AXIS_RISE_KM)
    assert bool(screened["Candidate"].any()) == flagged
    if flagged:
        assert bool(screened.loc[screened["Candidate"], "Low confidence"].any()) == low_confidence


@pytest.mark.parametrize(("step", "trend", "observations", "expected"), [
    (0.190, -0.003, 30, "Persistent change"),
    (0, 0.100, 30, "Step not sustained"),
    (0.190, 0, 6, "Insufficient nearby fits"),
])
def test_candidate_evidence_distinguishes_a_step_from_drift(step, trend, observations, expected):
    gaps = np.ones(observations)
    gaps[observations // 2] = 2.0
    hours = np.cumsum(gaps)
    dates = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(hours, unit="h")
    values = 7000 + trend * hours + step * (np.arange(observations) >= observations // 2)
    screened, _ = screen_series(pd.Series(values, index=dates), 0.25, minimum_rise=MIN_AXIS_RISE_KM)
    event, = group_candidates(screened)
    fitted, evidence = assess_candidate(screened, event)
    assert evidence == expected
    if evidence != "Insufficient nearby fits":
        assert fitted == pytest.approx(step, abs=1e-8)


def test_manoeuvre_screen_marks_sparse_cadence_and_does_not_bridge_a_gap():
    epochs = pd.date_range("2026-09-01", periods=20, freq="36h", tz="UTC")
    gap_start = epochs[-1] + pd.Timedelta(days=8)
    extra = pd.date_range(gap_start, periods=4, freq="36h")
    observations = pd.Series([6900] * 10 + [6901] * 10 + [6920] * 4, index=epochs.append(extra))
    screened, diagnostics = screen_series(observations, 0.25)
    assert diagnostics["gaps"] == 1
    assert diagnostics["short_segments"] == 1
    assert screened[screened["Candidate"]].index.tolist() == [epochs[10]]
    assert screened.loc[epochs[10], "Low confidence"]
    assert screened.loc[extra, "MAD score"].isna().all()


def test_manoeuvre_timeline_groups_adjacent_changes_in_the_same_direction():
    epochs = pd.date_range("2026-11-01", periods=5, freq="12h", tz="UTC")
    screened = pd.DataFrame({
        "Candidate": [False, True, True, True, True],
        "Earlier epoch (UTC)": [pd.NaT, epochs[0], epochs[1], epochs[2], epochs[3]],
        "Change": [None, 1.0, 2.0, -0.5, 0.7],
        "Low confidence": [False, False, True, False, False],
    }, index=epochs)
    events = group_candidates(screened)
    assert len(events) == 3
    assert events[0]["start"] == epochs[0]
    assert events[0]["end"] == epochs[2]
    assert events[0]["change"] == pytest.approx(3.0)
    assert events[0]["low_confidence"]


def test_same_time_orbit_check_uses_similar_intervals(monkeypatch):
    epochs = pd.date_range("2026-11-01", periods=12, freq="12h", tz="UTC")
    long_gap = epochs[-1] + pd.Timedelta(hours=40)
    records = dict.fromkeys(epochs.append(pd.DatetimeIndex([long_gap])), {})
    flagship = epochs[7]

    def fake_propagate(_catalog, epoch, _record, at):
        if pd.Timestamp(epoch) == at:
            offset = 20 if at == flagship or at == long_gap else 1
        else:
            offset = 0
        return (7000 + offset, 0, 0), (0, 7.5, 0)

    monkeypatch.setattr("manoeuvres.propagate", fake_propagate)
    result = compare_orbital_fits(101114, records, {flagship, long_gap}, set(records))
    assert result[flagship]["Orbit check"] == "Unusual orbit mismatch"
    assert result[flagship]["Radial (km)"] == 20
    assert result[flagship]["Comparison intervals"] == 10
    assert result[long_gap]["Orbit check"] == "Limited comparison data"
    assert rtn_residual((7000, 0, 0), (0, 7.5, 0), (7001, 2, 3)) == pytest.approx([1, 2, 3])


def test_dashboard_empty_and_populated(db_path, gp, monkeypatch):
    app = AppTest.from_file(ROOT / "app.py", default_timeout=120)
    app.run()
    assert not app.exception
    assert "No orbital records" in app.info[0].value
    with database(db_path) as db:
        initialize(db)
        with db:
            worker.ingest(db, [gp], "CelesTrak", {64541})
            worker.ingest(db, [{**gp, "NORAD_CAT_ID": "101111", "OBJECT_NAME": "PULSAR-001",
                                "INCLINATION": 53}], "CelesTrak", {101111})
    app.run()
    assert not app.exception
    assert not app.get("plotly_chart")
    app.checkbox[0].check().run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 1
    app.sidebar.radio[0].set_value("Orbital history").run()
    assert not app.exception
    next(item for item in app.selectbox if item.label == "Orbital parameter").set_value(
        "Combined apogee perigee").run()
    altitude_traces = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
    assert len(altitude_traces) == 4
    assert {trace["line"]["dash"] for trace in altitude_traces} == {"solid", "dot"}
    app.sidebar.radio[0].set_value("Formation").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Ground tracks & passes").run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 4
    assert any("3D DOP unavailable" in message.value for message in app.info)
    next(item for item in app.radio if item.label == "Satellite view").set_value("3D orbit").run()
    assert not app.exception
    assert any("100 minutes in space" in caption.value for caption in app.caption)
    app.sidebar.radio[0].set_value("Manoeuvre screening").run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 2
    assert any("Low confidence" in warning.value for warning in app.warning)
    app.sidebar.radio[0].set_value("Data acquisition").run()
    assert not app.exception
    launch = Mock()
    monkeypatch.setattr(subprocess, "Popen", launch)
    app.button[0].click().run()
    assert not app.exception
    assert launch.call_args.args[0][-1] == "--refresh"
    with database(db_path) as db:
        request = json.loads(db.execute("SELECT value FROM worker WHERE key='manual_refresh'").fetchone()[0])
        assert request["status"] == "pending"


def test_public_dashboard_uses_isolated_data_and_disables_manual_refresh(
        db_path, gp, monkeypatch, tmp_path):
    import store

    monkeypatch.setenv("XONA_PUBLIC", "1")
    monkeypatch.setattr(store, "PUBLIC_DATABASE", tmp_path / "public.sqlite3")
    monkeypatch.delenv("XONA_EXTERNAL_WORKER", raising=False)
    launch = Mock()
    launch.return_value.poll.return_value = None
    monkeypatch.setattr(subprocess, "Popen", launch)
    path = store.database_path()
    assert path != db_path

    monkeypatch.delenv("XONA_PUBLIC")
    app = AppTest.from_file(ROOT / "app.py", default_timeout=120).run()
    assert not app.exception
    assert not app.button
    assert store.public_mode()
    assert any("Stored CelesTrak records" in item.value for item in app.markdown)
    assert any("Snapshot updated" in item.value for item in app.markdown)
    assert launch.call_args.args[0][-1] == "--loop"
    for page in ("Orbital history", "Formation", "Ground tracks & passes",
                 "Manoeuvre screening", "Data acquisition"):
        app.sidebar.radio[int(page == "Experimental")].set_value(page).run()
        assert not app.exception, page
    with database(path) as db:
        assert db.execute("SELECT count(DISTINCT satellite) FROM elements").fetchone()[0] == 7
        assert db.execute("SELECT count(*) FROM elements").fetchone()[0] > 7

    with database(path) as db:
        with db:
            worker.ingest(db, [gp], "Space-Track", {64541})
    app.run()
    assert not app.exception
    assert any("Could not read the orbital database" in item.value for item in app.error)


def test_public_snapshot_excludes_private_data_and_imports_idempotently(db_path, gp, tmp_path, monkeypatch):
    from snapshot import publish_snapshot, read_snapshot

    path = tmp_path / "snapshot.json"
    with database(db_path) as db:
        initialize(db)
        with db:
            worker.ingest(db, [{**gp, "EXTRA_FIELD": "not exported"}], "CelesTrak", {64541})
            worker.ingest(db, [{**gp, "MEAN_MOTION": 16}], "Space-Track", {64541})
        assert publish_snapshot(db, path) == 1
        assert publish_snapshot(db, path) == 1
    rows = read_snapshot(path)
    assert float(rows[0]["elements"]["MEAN_MOTION"]) == float(gp["MEAN_MOTION"])
    assert "EXTRA_FIELD" not in rows[0]["elements"]
    monkeypatch.setattr(worker, "read_snapshot", lambda: rows)
    with database(tmp_path / "public.sqlite3") as db:
        initialize(db)
        worker.import_public_snapshot(db)
        worker.import_public_snapshot(db)
        assert db.execute("SELECT count(*) FROM elements").fetchone()[0] == 1
        assert db.execute("SELECT provider FROM provenance").fetchone()[0] == "CelesTrak"
        assert db.execute("SELECT value FROM worker WHERE key='celestrak_snapshot'").fetchone()[0] == rows[0]["collected_at"]
        earlier = pd.Timestamp(gp["EPOCH"]) - pd.Timedelta(hours=2)
        rows.append({"collected_at": rows[0]["collected_at"],
                     "elements": {**rows[0]["elements"], "EPOCH": earlier.isoformat()}})
        worker.import_public_snapshot(db)
        assert db.execute("SELECT count(*) FROM elements").fetchone()[0] == 2


def test_hosted_worker_restarts_with_backoff(tmp_path, monkeypatch):
    import hosted_worker

    now = 100
    monkeypatch.setattr(hosted_worker, "monotonic", lambda: now)
    first, replacement = Mock(), Mock()
    first.poll.return_value = None
    replacement.poll.return_value = None
    launch = Mock(side_effect=[first, replacement])
    monkeypatch.setattr(subprocess, "Popen", launch)
    worker = hosted_worker.HostedWorker(tmp_path, tmp_path / "test.sqlite3")
    assert worker.ensure_running()
    first.poll.return_value = 1
    assert not worker.ensure_running()
    assert launch.call_count == 1
    now += 30
    assert worker.ensure_running()
    assert launch.call_count == 2
    assert worker.ensure_running()
    assert launch.call_count == 2


def test_authenticated_host_enables_worker_and_manual_refresh(db_path, monkeypatch):
    monkeypatch.setenv("SPACETRACK_USER", "")
    monkeypatch.setenv("SPACETRACK_PASSWORD", "")
    monkeypatch.delenv("XONA_EXTERNAL_WORKER", raising=False)
    launch = Mock()
    launch.return_value.poll.return_value = None
    monkeypatch.setattr(subprocess, "Popen", launch)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=120)
    app.secrets["space_track"] = {"user": "test-user", "password": "test-password"}
    app.secrets["history_import"] = {"token": "test-token-placeholder-long-enough"}
    app.run()
    assert not app.exception
    assert launch.call_args.args[0][-1] == "--loop"
    assert launch.call_args.kwargs["env"]["SPACETRACK_USER"] == "test-user"
    assert launch.call_args.kwargs["env"]["SPACETRACK_PASSWORD"] == "test-password"
    assert any(button.label == "Fetch latest data" for button in app.button)
    app.sidebar.radio[0].set_value("Data acquisition").run()
    assert not app.exception
    assert any(expander.label == "Restore Space-Track history" for expander in app.expander)


def test_space_track_timeout_identifies_request_stage():
    from requests import ConnectTimeout

    session = Mock()
    session.post.side_effect = ConnectTimeout("private transport detail")
    client = worker.SpaceTrack(session, "test-user", "test-password")
    with pytest.raises(worker.ProviderError, match=r"^Space-Track login: ConnectTimeout$"):
        client.query("gp", {})

    client.authenticated = True
    session.get.side_effect = ConnectTimeout("private transport detail")
    with pytest.raises(worker.ProviderError, match=r"^Space-Track gp_history query: ConnectTimeout$"):
        client.query("gp_history", {})
    assert not client.authenticated


def test_history_archive_restores_records_and_checkpoints(db_path, gp, tmp_path):
    from history_archive import export_history, restore_history

    archive = tmp_path / "history.json.gz"
    with database(db_path) as db:
        initialize(db)
        with db:
            worker.ingest(db, [gp], "Space-Track", {64541})
            worker.ingest(db, [{**gp, "MEAN_MOTION": 16}], "CelesTrak", {64541})
            db.execute("INSERT INTO checkpoints VALUES (64541,'2026-11-02')")
        assert export_history(db, archive) == 1
    with database(tmp_path / "hosted.sqlite3") as db:
        initialize(db)
        for _ in range(2):
            assert restore_history(db, archive.read_bytes()) == 1
        assert db.execute("SELECT count(*) FROM elements").fetchone()[0] == 1
        assert db.execute("SELECT provider FROM provenance").fetchone()[0] == "Space-Track"
        assert db.execute("SELECT through_date FROM checkpoints").fetchone()[0] == "2026-11-02"


def test_experimental_dashboard_keeps_eossat1_out_of_xona(db_path, gp, monkeypatch):
    import manoeuvres
    from store import EXPERIMENT_ID, SATELLITES, experimental_elements, save_experimental

    with database(db_path) as db:
        initialize(db)
        assert EXPERIMENT_ID not in SATELLITES
        with db:
            assert save_experimental(db, [{**gp, "NORAD_CAT_ID": EXPERIMENT_ID}], "CelesTrak") == 1
        assert db.execute("SELECT count(*) FROM elements").fetchone()[0] == 0
        assert experimental_elements(db)[0]["satellite"] == EXPERIMENT_ID
        with pytest.raises(ValueError, match="different catalog number"):
            save_experimental(db, [gp], "CelesTrak")
    app = AppTest.from_file(ROOT / "app.py", default_timeout=120).run()
    assert not app.exception
    assert not app.get("plotly_chart")
    assert [section.label for section in app.sidebar.expander] == ["Xona", "Experimental"]
    app.sidebar.radio[1].set_value("Experimental").run()
    assert not app.exception
    assert any("EOSSAT1" in item.value for item in app.subheader)
    assert any("ISS validation example" in item.label for item in app.expander)
    next(item for item in app.selectbox if item.label == "Orbital parameter").set_value("Mean anomaly (°)").run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 1
    next(item for item in app.selectbox if item.label == "Orbital parameter").set_value(
        "Combined apogee perigee").run()
    altitude_traces = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
    assert len(altitude_traces) == 2
    assert altitude_traces[0]["x"] == altitude_traces[1]["x"]
    monkeypatch.delattr(manoeuvres, "sustained_rises")
    next(item for item in app.radio if item.label == "Experimental view").set_value("Manoeuvre screening").run()
    assert not app.exception
    assert callable(manoeuvres.sustained_rises)
    assert any("Low confidence" in message.value for message in app.warning)
    latest = pd.Timestamp(gp["EPOCH"])
    earlier = latest - pd.Timedelta(days=2)
    with database(db_path) as db:
        with db:
            save_experimental(db, [{**gp, "NORAD_CAT_ID": EXPERIMENT_ID,
                                    "EPOCH": earlier.isoformat()}], "CelesTrak")
    app.run()
    next(item for item in app.selectbox if item.label == "Time range").set_value("Custom dates (UTC)").run()
    app.date_input[0].set_value((earlier.date(), earlier.date())).run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 2
    for chart in app.get("plotly_chart"):
        points = json.loads(chart.proto.spec)["data"][0]["x"]
        assert [pd.Timestamp(point).date() for point in points] == [earlier.date()]
    next(item for item in app.radio if item.label == "Experimental view").set_value("Orbital elements").run()
    assert [pd.Timestamp(point).date() for point in json.loads(
        app.get("plotly_chart")[0].proto.spec)["data"][0]["x"]] == [earlier.date()]
    gap = (earlier + pd.Timedelta(days=1)).date()
    app.date_input[0].set_value((gap, gap)).run()
    assert not app.exception
    assert not app.get("plotly_chart")
    assert any("No saved orbital records fall" in message.value for message in app.info)


def test_experimental_backfill_fetches_only_uncovered_history(db_path, gp):
    from store import EXPERIMENT_ID, EXPERIMENT_LAUNCH

    space = Mock()
    space.query.return_value = [{**gp, "NORAD_CAT_ID": EXPERIMENT_ID}]
    through = date.fromisoformat("2026-12-10")
    with database(db_path) as db:
        initialize(db)
        worker.experimental_history(db, space, through)
        worker.experimental_history(db, space, through)
        space.query.assert_called_once_with(
            "gp_history", {"NORAD_CAT_ID": EXPERIMENT_ID, "EPOCH": f"{EXPERIMENT_LAUNCH}--{through}"})
        assert worker.experimental_checkpoint(db) == through
        assert db.execute("SELECT count(*) FROM experimental_records").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM elements").fetchone()[0] == 0


def test_experimental_lookup_queues_and_loads_only_selected_satellite(db_path, gp):
    from store import experimental_elements, save_experimental

    catalog_id = 60001
    app = AppTest.from_file(ROOT / "app.py", default_timeout=150)
    app.query_params["page"] = "Experimental"
    app.run()
    assert not app.exception
    app.text_input[0].set_value(str(catalog_id))
    next(button for button in app.button if button.label == "Load satellite history").click().run()
    assert not app.exception
    assert any(f"NORAD {catalog_id}" in heading.value for heading in app.subheader)
    with database(db_path) as db:
        with db:
            save_experimental(db, [{**gp, "NORAD_CAT_ID": 55053}], "CelesTrak")
        space = Mock()
        space.query.return_value = [{**gp, "NORAD_CAT_ID": catalog_id, "OBJECT_NAME": "TEST SAT"}]
        worker.process_experimental_request(db, space)
        worker.process_experimental_request(db, space)
        space.query.assert_called_once_with("gp_history", {"NORAD_CAT_ID": catalog_id})
        assert [row["name"] for row in experimental_elements(db, catalog_id=catalog_id)] == ["TEST SAT"]
        assert len(experimental_elements(db)) == 1
        assert db.execute("SELECT count(*) FROM elements").fetchone()[0] == 0
    app.run()
    assert not app.exception
    assert any(f"TEST SAT · NORAD {catalog_id}" in heading.value for heading in app.subheader)
    assert len(app.get("plotly_chart")) >= 1


def test_idle_worker_wakes_when_experimental_request_arrives(db_path, monkeypatch):
    with database(db_path) as db:
        initialize(db)
        clock = iter((0, 0, 1))
        monkeypatch.setattr(worker.time, "monotonic", lambda: next(clock))

        def queue_during_sleep(_seconds):
            with db:
                db.execute("""INSERT INTO experimental_targets (satellite,name,queued_at)
                              VALUES (60001,'TEST SAT','queued')""")

        pause = Mock(side_effect=queue_during_sleep)
        monkeypatch.setattr(worker.time, "sleep", pause)
        worker.wait_for_acquisition_work(db, Mock())
        pause.assert_called_once_with(1)
