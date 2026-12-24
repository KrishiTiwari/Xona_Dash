"""Streamlit dashboard backed by stored orbital records and an acquisition worker."""
import hmac
import json
import logging
import os
import sqlite3
import subprocess
import sys
from collections.abc import Mapping
from contextlib import closing
from datetime import UTC, datetime, timedelta
from importlib import reload

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import manoeuvres as manoeuvre_analysis

from coverage_search import search_coverage
from drag_evidence import (DOCUMENTED_EVENTS, KP_STORM_THRESHOLD, MIN_STEP_KM,
                           orbit_raise_evidence, preceding_weather, read_observed_weather)
from ground import (EARTH_RADIUS_KM, POLAR_RADIUS_KM, STEP_SECONDS, find_passes,
                    ground_latlon, observer_elevation, observer_frame, observer_geometry,
                    orbit_view_positions, sample_track, visibility_dop)
from history_archive import MAX_ARCHIVE_BYTES, restore_history
from hosted_worker import HostedWorker
from manoeuvres import DEFAULT_SCORE, MEDIAN_WINDOW, MIN_BASELINE, compare_orbital_fits, group_candidates
from orbit import metrics, plane_separation, wrapped_difference
from snapshot import SNAPSHOT
from space_weather import ARCHIVE as WEATHER_ARCHIVE, GFZ_CITATION_URL
from store import (EXPERIMENT_ID, EXPERIMENT_NAME, ROOT, SATELLITES, database,
                   database_path, experimental_elements, initialize, public_mode, utc)
from worker import import_public_snapshot

DASHBOARD_NAME = "Satellite Monitoring Tool"
st.set_page_config(page_title=DASHBOARD_NAME, layout="wide")
try:
    hosted_credentials = st.secrets.get("space_track")
    history_settings = st.secrets.get("history_import")
except FileNotFoundError:
    hosted_credentials = None
    history_settings = None

hosted_user = hosted_credentials.get("user") if isinstance(hosted_credentials, Mapping) else None
hosted_password = hosted_credentials.get("password") if isinstance(hosted_credentials, Mapping) else None
private_host = bool(isinstance(hosted_user, str) and hosted_user.strip()
                    and isinstance(hosted_password, str) and hosted_password)
history_token = history_settings.get("token") if isinstance(history_settings, Mapping) else None
if private_host:
    os.environ.update(XONA_PUBLIC="0", SPACETRACK_USER=hosted_user.strip(),
                      SPACETRACK_PASSWORD=hosted_password)
    os.environ.setdefault("XONA_DB", str(ROOT / "data" / "xona-hosted.sqlite3"))
elif os.environ.get("XONA_PUBLIC") != "0":
    os.environ["XONA_PUBLIC"] = "1"
st.html(f"<style>{(ROOT / '.streamlit' / 'dashboard.css').read_text(encoding='utf-8')}</style>")
REFERENCE = json.loads((ROOT / "reference.json").read_text())
COLORS = dict(zip((entry["name"] for entry in SATELLITES.values()),
                  ["#59D8D3", "#80A9FF", "#FFBC71", "#A8DB7D", "#CCA6FF", "#F398B7", "#83C3E0"]))
EPOCH = "Element epoch (UTC)"
ORBITAL_HISTORY_GAP = pd.Timedelta(hours=24)
REFRESH_TIMEOUT = timedelta(minutes=8)
PAGES = {
    "Overview": ("Constellation overview", "Current orbital elements and data freshness across the tracked fleet."),
    "Orbital history": ("Orbital history", "Compare how altitude, inclination, and other orbital parameters change over time."),
    "Formation": ("Orbital formation", "Compare the orientation and drift of the satellites’ orbital planes."),
    "Ground tracks & passes": ("Ground tracks & passes", "Explore predicted paths, observer passes, and navigation geometry."),
    "Manoeuvre screening": ("Manoeuvre screening", "Review candidate orbital changes and the strength of their evidence."),
    "Data acquisition": ("Data acquisition", "Check provider updates, saved records, and historical import progress."),
    "Experimental": ("Experimental", "Study one satellite’s orbital history and manoeuvre candidates."),
}
FRESHNESS_STYLE = {
    "Fresh": "color: #82E4CB; background-color: #163333;",
    "Aging": "color: #F8CF89; background-color: #382F24;",
    "Stale": "color: #F9B490; background-color: #3B2B29;",
    "Very stale": "color: #FFACBC; background-color: #3D2838;",
}
pio.templates["pulsar"] = go.layout.Template(layout={
    "paper_bgcolor": "#132236", "plot_bgcolor": "#132236",
    "font": {"family": "Source Sans Pro, system-ui, sans-serif", "size": 13, "color": "#DCEAF8"},
    "title": {"font": {"size": 18, "color": "#F3F8FF"}, "x": 0.035},
    "margin": {"l": 62, "r": 24, "t": 51, "b": 68},
    "legend": {"orientation": "h", "y": -0.25, "x": 0, "font": {"color": "#BCD0E5"}},
    "xaxis": {"gridcolor": "#263A51", "zerolinecolor": "#39516B", "tickfont": {"color": "#B9CCE0"}},
    "yaxis": {"gridcolor": "#263A51", "zerolinecolor": "#39516B", "tickfont": {"color": "#B9CCE0"}},
    "hoverlabel": {"bgcolor": "#1A2C43", "bordercolor": "#3C5870", "font_color": "#EAF3FC"},
})


def render_chart(chart, **options):
    chart.update_layout(template="plotly_dark+pulsar")
    st.plotly_chart(chart, theme=None, width="stretch", on_select="ignore", **options)

ORBIT_TERMS = {
    "Mean altitude (km)": "An estimate of the orbit’s average height above Earth. The satellite’s actual height changes as it travels.",
    "Semi-major axis (km)": "Half the longest width of the orbit. For a nearly circular orbit, it is approximately the distance from Earth’s center to the satellite.",
    "RAAN (°)": "The direction in space where the satellite crosses the equator heading north. It tells you how the orbital plane is turned around Earth.",
    "Unwrapped RAAN (°)": "RAAN displayed continuously across 0° and 360°. This keeps a small change such as 359° to 1° from looking like a large jump.",
    "Inclination (°)": "The tilt of the orbit relative to Earth’s equator. At 90°, the orbital plane passes over the poles.",
    "Eccentricity": "How stretched the orbit is. Zero means circular, and larger values mean a more elongated orbit.",
    "Perigee altitude (km)": "Estimated height above Earth at the closest point of the orbit.",
    "Apogee altitude (km)": "Estimated height above Earth at the farthest point of the orbit.",
    "Mean motion (rev/day)": "The average number of orbits the satellite completes in one day.",
    "Period (min)": "The estimated time needed to complete one orbit.",
    "BSTAR": "A number fitted when estimating the orbit to help account for atmospheric drag. It combines several effects and can vary between records.",
    "J2 RAAN drift (°/day)": "The estimated daily turning of the orbital plane due to Earth’s equatorial bulge.",
    "Mean argument of latitude (°)": "An averaged orbital angle marking how far around the orbit the satellite has moved since crossing the equator northbound.",
    "Argument of perigee (°)": "The angle along the orbit from the northbound equator crossing to the closest point to Earth.",
    "Mean anomaly (°)": "An angle that represents how far the satellite has progressed around its orbit at the record’s epoch.",
    "Mean motion first derivative": "The catalog’s first mean-motion rate term. This fitted value describes how the orbital rate changes.",
    "Mean motion second derivative": "The catalog’s second mean-motion rate term. It describes how the rate of change itself varies.",
}
EXPERIMENT_FIELDS = {
    "Argument of perigee (°)": "ARG_OF_PERICENTER",
    "Mean anomaly (°)": "MEAN_ANOMALY",
    "Mean motion first derivative": "MEAN_MOTION_DOT",
    "Mean motion second derivative": "MEAN_MOTION_DDOT",
}


def explain(title, terms):
    with st.expander(title, icon=":material/info:"):
        for term, meaning in terms:
            st.markdown(f"**{term}** · {meaning}")


ELEMENT_QUERY = """
    SELECT e.satellite, e.epoch, e.omm, e.id, s.name, s.role, s.verified,
           group_concat(p.provider, ', ') AS providers, max(p.ingested) AS ingested
    FROM elements e JOIN satellites s ON s.id=e.satellite
    JOIN provenance p ON p.element=e.id
"""


@st.cache_resource(max_entries=4, show_spinner=False)
def read_experimental_records(path, catalog_id, public_only, revision):
    """Share the read-only records for a saved revision across display reruns."""
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return experimental_elements(db, public_only, catalog_id)


def load(page, catalog_id=EXPERIMENT_ID, include_records=True):
    path = database_path()
    if not path.exists():
        return {}, []
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        tables = ["satellites", "worker", "provider_state"]
        if page == "Data acquisition":
            tables.extend(("acquisition_log", "checkpoints"))
        db.execute("BEGIN")
        if public_mode():
            if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='provenance'").fetchone():
                return {}, []
            if db.execute("SELECT 1 FROM provenance WHERE provider != 'CelesTrak' LIMIT 1").fetchone():
                raise sqlite3.OperationalError("Unexpected provider in public data store")
        if page == "Experimental":
            if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='experimental_targets'").fetchone():
                return {}, []
            target = db.execute("SELECT * FROM experimental_targets WHERE satellite=?", (catalog_id,)).fetchone()
            states = db.execute("SELECT * FROM provider_state WHERE key LIKE ?",
                                (f"%:experimental:{catalog_id}:%",))
            worker = dict(db.execute("SELECT key,value FROM worker WHERE key IN ('heartbeat','space_configured')"))
            metadata = {"target": dict(target) if target else {}, "worker": worker,
                        "provider_state": [dict(row) for row in states]}
            if not include_records:
                return metadata, []
            revision = db.execute("""SELECT ingested FROM experimental_records
                WHERE satellite=? AND (NOT ? OR provider='CelesTrak')
                ORDER BY ingested DESC LIMIT 1""", (catalog_id, public_mode())).fetchone()
            records = read_experimental_records(path, catalog_id, public_mode(), revision["ingested"]) if revision else []
            return metadata, records
        metadata = {}
        for name in tables:
            query = f"SELECT * FROM {name}"
            if name in {"provider_state", "acquisition_log"}:
                query += " WHERE key NOT LIKE '%:experimental:%'"
            elif name == "worker":
                query += " WHERE key NOT GLOB 'experimental_*'"
            if name == "acquisition_log":
                query += " ORDER BY id DESC LIMIT 100"
            metadata[name] = [dict(row) for row in db.execute(query)]
        if page == "Data acquisition":
            metadata["record_count"], metadata["latest_epoch"] = db.execute(
                "SELECT count(*),max(epoch) FROM elements").fetchone()
            metadata["space_records"] = db.execute(
                "SELECT count(*) FROM provenance WHERE provider='Space-Track'").fetchone()[0]
            return metadata, []
        rows = latest_elements(db)
        metadata["latest_epoch"] = rows[-1]["epoch"] if rows else None
    return metadata, rows


def latest_elements(db, through=None):
    filter_epoch = "AND epoch <= ?" if through is not None else ""
    return db.execute(ELEMENT_QUERY + f"""
        WHERE e.id = (SELECT id FROM elements WHERE satellite=s.id {filter_epoch}
                      ORDER BY epoch DESC, id DESC LIMIT 1)
        GROUP BY e.id ORDER BY e.epoch, e.id
    """, (through,) if through is not None else ()).fetchall()


def load_history(satellites, since):
    if not satellites:
        return []
    placeholders = ",".join("?" for _ in satellites)
    with closing(sqlite3.connect(database_path().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(
            ELEMENT_QUERY + f""" WHERE e.satellite IN ({placeholders}) AND e.epoch >= ?
                                  GROUP BY e.id ORDER BY e.epoch, e.id""",
            (*satellites, since))]


@st.cache_data(max_entries=12, show_spinner=False)
def history_frame(rows):
    return frame(rows)


def frame(rows, add_freshness=False):
    records = [{
        "Satellite": row["name"], "NORAD ID": row["satellite"], "Role": row["role"],
        "Identity": "Verified" if row["verified"] else "Candidate",
        EPOCH: row["epoch"], "Providers": row["providers"], "Ingested (UTC)": row["ingested"],
        **metrics(json.loads(row["omm"])),
    } for row in rows]
    data = pd.DataFrame(records)
    if not data.empty:
        data[EPOCH] = pd.to_datetime(data[EPOCH], utc=True, format="ISO8601")
    if add_freshness and not data.empty:
        data["Data age (h)"] = (pd.Timestamp.now(tz="UTC") - data[EPOCH]).dt.total_seconds() / 3600
        data["Freshness"] = pd.cut(data["Data age (h)"], [-np.inf, 24, 48, 72, np.inf],
                                  labels=["Fresh", "Aging", "Stale", "Very stale"])
    return data


def provider_table(metadata):
    states = pd.DataFrame(metadata.get("provider_state", []))
    if states.empty:
        st.info("No provider requests have been recorded.")
        return
    states = states[states["attempted"].notna() | states["status"].str.startswith("Paused")].copy()
    states["next"] = pd.to_datetime(states["next"], unit="s", utc=True)
    st.dataframe(states.rename(columns={"key": "Provider / operation", "next": "Next eligible (UTC)",
                                       "attempted": "Last attempt (UTC)", "success": "Last success (UTC)",
                                       "added": "New records"}), hide_index=True)


def request_is_pending(request):
    return (request.get("status") == "pending"
            and datetime.now(UTC) - datetime.fromisoformat(request["requested"]) < REFRESH_TIMEOUT)


def queue_refresh(db):
    """Queue one shared request, coalescing clicks from multiple browser sessions."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute("SELECT value FROM worker WHERE key='manual_refresh'").fetchone()
        if previous and request_is_pending(json.loads(previous["value"])):
            return None
        request = json.dumps({"status": "pending", "requested": utc()})
        db.execute("INSERT OR REPLACE INTO worker VALUES ('manual_refresh',?)", (request,))
    return request


def request_live_data():
    path = database_path()
    initialized = path.exists()
    with database(path) as db:
        if not initialized:
            initialize(db)
        request = queue_refresh(db)
        if request:
            try:
                subprocess.Popen([sys.executable, "-B", str(ROOT / "worker.py"), "--refresh"],
                                 cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError:
                result = {**json.loads(request), "status": "failed"}
                with db:
                    db.execute("UPDATE worker SET value=? WHERE key='manual_refresh' AND value=?",
                               (json.dumps(result), request))
                raise


def live_refresh_control(worker):
    request = json.loads(worker.get("manual_refresh", "{}"))
    pending = request_is_pending(request)
    if st.button("Fetch latest data", disabled=pending, type="primary", width="stretch",
                 help="Check the orbital data providers once, using the scheduled request limits."):
        try:
            request_live_data()
        except (OSError, sqlite3.Error):
            st.warning("Could not start the live check. Saved records are still available.")
            return
        st.caption("Live check requested. This status updates automatically.")
        return
    status = request.get("status")
    if pending:
        st.caption("Live check requested. This status updates automatically.")
    elif status == "saved":
        st.caption(f"Live check saved {request['added']} new records."
                   + (" Some provider requests failed." if request.get("failures") else ""))
    elif status == "no_new":
        st.caption("Live check found no newer records."
                   + (" Some provider requests failed." if request.get("failures") else ""))
    elif status == "cooldown":
        next_check = pd.Timestamp(request["next"]).strftime("%d %b %Y, %H:%M UTC")
        st.caption(f"Next live check eligible at {next_check}.")
    elif status == "paused":
        st.caption("Live checks are paused. See Data acquisition for provider details.")
    elif status in {"failed", "pending"}:
        st.caption("The live check did not complete successfully. See Data acquisition for provider details.")


def data_status(metadata):
    worker = {row["key"]: row["value"] for row in metadata.get("worker", [])}
    heartbeat = worker.get("heartbeat")
    active = bool(heartbeat and datetime.now(UTC) - datetime.fromisoformat(heartbeat)
                  < pd.Timedelta(minutes=5))
    state = "Worker checked in recently" if active else "No recent worker check-in"
    latest = metadata.get("latest_epoch")
    source = "Stored orbital records" if latest else "No stored orbital records"
    if public_mode() and latest:
        source = "Stored CelesTrak records"
    snapshot = worker.get("celestrak_snapshot")
    current = [row for row in metadata.get("provider_state", [])
               if row["key"] == "Space-Track:current" or row["key"].startswith("CelesTrak:")]
    successes = [pd.Timestamp(row["success"]) for row in current if row.get("success")]
    fetched = max(successes).strftime("%d %b %Y, %H:%M UTC") if successes else "Unavailable"
    epoch = pd.Timestamp(latest).strftime("%d %b %Y, %H:%M UTC") if latest else "Unavailable"
    with st.container(border=True, key="data-strip"):
        columns = st.columns([1.25, 1, 1, 1] if snapshot or not public_mode() else [1.25, 1, 1], gap="small")
        data_source, record_time, check_time = columns[:3]
        data_source.markdown(f"**{source}**")
        data_source.caption(state)
        record_time.markdown("**Latest orbital epoch**")
        record_time.caption(epoch)
        check_time.markdown("**Last successful API check**")
        check_time.caption(fetched)
        if snapshot:
            snapshot_column = columns[3] if public_mode() else record_time
            snapshot_column.markdown("**Snapshot updated**")
            snapshot_column.caption(pd.Timestamp(snapshot).strftime("%d %b %Y, %H:%M UTC"))
        if not public_mode():
            with columns[3]:
                live_refresh_control(worker)
    explain("What do these data timestamps mean?", [
        ("Stored orbital records", "The charts read saved records. A background worker checks the configured sources and saves new records when available."),
        ("Last successful API check", "When a provider last answered a request for current data. A successful check can return an orbital record we already have."),
        ("Orbital epoch", "The date and time the orbital record describes. UTC is the common time standard used on this dashboard."),
        ("Snapshot updated", "When the newest record in the saved CelesTrak snapshot was collected. The dashboard can show snapshot records even if this server cannot reach CelesTrak."),
        ("Worker heartbeat", "A recent check-in from the background process that fetches records. This tells you whether the process was recently running."),
    ])


def overview(metadata, data):
    registry = metadata.get("satellites", list(SATELLITES.values()))
    verified = [row for row in registry if row.get("verified")]
    production = sum(row["role"] == "production" for row in verified)
    latest = data.drop_duplicates("NORAD ID", keep="last") if not data.empty else data
    fresh = 0 if latest.empty else int(latest["Freshness"].eq("Fresh").sum())
    columns = st.columns(3)
    columns[0].metric("Cataloged spacecraft", len(verified), border=True)
    columns[1].metric("Production spacecraft", production, border=True)
    columns[2].metric("Fresh elements (≤24 h)", f"{fresh} / {len(latest)}" if len(latest) else "—", border=True)
    if latest.empty:
        return

    st.subheader("Orbital status")
    explain("How to read orbital status", [
        ("Cataloged and production spacecraft", "Cataloged spacecraft have a verified catalog identity. Production spacecraft belong to the deployment program. Payload operating status is tracked separately from catalog identity."),
        ("Freshness and age", "Age is the time since the orbital epoch. Fresh is up to 24 hours, aging is up to 48 hours, and stale is up to 72 hours. Older records are marked very stale."),
        ("NORAD ID and identity", "The NORAD ID is the spacecraft’s catalog number. A verified identity has a checked catalog association. Candidate identities still need checking."),
        ("ITU reference", "A published reference plan for the constellation. The dashboard uses it to put the production spacecraft count in context."),
        *((term, ORBIT_TERMS[term]) for term in ("Mean altitude (km)", "Inclination (°)", "RAAN (°)", "Eccentricity")),
    ])
    shown = ["Satellite", "Role", "Freshness", "Data age (h)", "Mean altitude (km)",
             "Inclination (°)", "RAAN (°)", "Eccentricity"]
    altitude = "Mean altitude (km)"
    table = latest.sort_values("Satellite")[shown].rename(columns={"Data age (h)": "Age (h)"})
    status_table = (table.style.set_uuid("orbital-status").hide(axis="index")
                    .format({"Age (h)": "{:.1f}", altitude: "{:.1f}", "Inclination (°)": "{:.2f}",
                             "RAAN (°)": "{:.2f}", "Eccentricity": "{:.6f}"}, escape="html", na_rep="—")
                    .map(lambda value: FRESHNESS_STYLE.get(value, ""), subset=["Freshness"]))
    st.html(f'<div class="pulsar-table">{status_table.to_html()}</div>')
    if st.checkbox("Show altitude and inclination chart"):
        chart = px.scatter(latest, x="Inclination (°)", y=altitude, color="Satellite",
                           color_discrete_map=COLORS, hover_data=["Role", "Freshness"],
                           title="Altitude and inclination")
        chart.update_traces(marker_size=12, marker_line_width=1)
        chart.update_layout(height=350, legend_title_text=None)
        render_chart(chart)

    with st.expander("Catalog and source details"):
        reference_total = sum(s["planes"] * s["satellites_per_plane"] for s in REFERENCE["shells"])
        st.caption(f"{production} cataloged production spacecraft against the {reference_total}-satellite ITU reference. "
                   "Payload operational status is unverified.")
        catalog_table = latest[["Satellite", "NORAD ID", "Identity", EPOCH, "Providers"]]
        st.html(f'<div class="pulsar-table">{catalog_table.to_html(index=False)}</div>')


def plot_history_sample(observations, metric):
    """Keep the start, end, and extrema within each bucket of the displayed series."""
    if len(observations) <= 6000:
        return observations
    bucket_size = int(np.ceil(len(observations) / 1500))
    buckets = observations.groupby([observations["Segment"], np.arange(len(observations)) // bucket_size])
    limits = buckets[metric].agg(["idxmin", "idxmax"]).to_numpy().ravel()
    indices = buckets.head(1).index.union(buckets.tail(1).index).union(limits)
    return observations.loc[observations.index.isin(indices)]


def history(rows, experiment_rows=None):
    if not rows:
        return
    if public_mode() and experiment_rows is None:
        st.caption("This view uses the public CelesTrak archive. Its date range grows as new records arrive.")
    spacecraft = {row["satellite"]: row for row in rows}
    windows = ["Complete history", "24 hours", "7 days", "30 days"]
    if experiment_rows is None:
        selected = st.multiselect("Satellites", list(spacecraft), default=list(spacecraft),
                                  format_func=lambda catalog_id: spacecraft[catalog_id]["name"])
        controls = st.columns(2)
        period = controls[0].selectbox("Time window", windows)
        roles = ["All", *sorted({row["role"] for row in rows})]
        role = controls[1].selectbox("Mission role", roles)
        selected = [catalog_id for catalog_id in selected
                    if role == "All" or spacecraft[catalog_id]["role"] == role]
    try:
        if experiment_rows is None:
            since = "" if period == "Complete history" else utc(
                (pd.Timestamp.now(tz="UTC") - pd.Timedelta(period)).floor("min").to_pydatetime())
            records = load_history(selected, since)
        else:
            records = experiment_rows
        data = history_frame(records)
    except sqlite3.OperationalError:
        st.error("Could not read orbital history from the local database.")
        return
    if data.empty:
        st.info("No orbital records match these filters.")
        return
    data = data.copy()
    data["Unwrapped RAAN (°)"] = data.groupby("NORAD ID")["RAAN (°)"].transform(
        lambda angles: np.rad2deg(np.unwrap(np.deg2rad(angles))))
    altitude_pair = ("Perigee altitude (km)", "Apogee altitude (km)")
    combined_altitude = "Combined apogee perigee"
    choices = ["Mean altitude (km)", "Semi-major axis (km)", "RAAN (°)", "Unwrapped RAAN (°)",
               "Inclination (°)", "Eccentricity", combined_altitude,
               "Mean motion (rev/day)", "Period (min)", "BSTAR", "J2 RAAN drift (°/day)",
               "Mean argument of latitude (°)"]
    if experiment_rows is not None:
        choices.extend(EXPERIMENT_FIELDS)
    key = st.selectbox("Orbital parameter", choices,
                       help="Choose what to plot over time. The explanation below updates when you change the selection.")
    if key in EXPERIMENT_FIELDS:
        data[key] = [json.loads(row["omm"])[EXPERIMENT_FIELDS[key]] for row in records]
    metrics = altitude_pair if key == combined_altitude else (key,)
    explain("What does this chart show?", [
        *((metric, ORBIT_TERMS[metric]) for metric in metrics),
        ("Dots and lines", "Each dot is a saved observation. The line helps you follow changes between observations. A break means the records are more than 24 hours apart."),
        ("GP records and providers", "General Perturbations (GP) records are fitted estimates of the orbit. Providers are the services that supplied the records, such as Space-Track and CelesTrak."),
    ])
    if data.groupby("NORAD ID")[EPOCH].nunique().max() < 2:
        st.info("One epoch per selected spacecraft is available. Trends need additional observations.")
    observations = data.drop_duplicates(["NORAD ID", EPOCH], keep="last").copy()
    intervals = observations.groupby("NORAD ID")[EPOCH].diff()
    segments = intervals.gt(ORBITAL_HISTORY_GAP).groupby(observations["NORAD ID"]).cumsum()
    observations["Segment"] = observations["NORAD ID"].astype(str) + "-" + segments.astype(str)
    plotted = observations
    if experiment_rows is not None:
        sampled_indices = pd.Index([])
        for metric in metrics:
            sampled_indices = sampled_indices.union(plot_history_sample(observations, metric).index)
        plotted = observations.loc[observations.index.isin(sampled_indices)]
    chart_options = dict(x=EPOCH, color="Satellite", line_group="Segment", markers=True,
                         color_discrete_map=COLORS, hover_data={"Providers": True, "Segment": False})
    if key == combined_altitude:
        paired = plotted.melt(id_vars=[EPOCH, "Satellite", "Segment", "Providers"],
                             value_vars=metrics, var_name="Orbital point", value_name="Altitude (km)")
        chart = px.line(paired, y="Altitude (km)", line_dash="Orbital point",
                        line_dash_map={altitude_pair[0]: "solid", altitude_pair[1]: "dot"},
                        **chart_options)
    else:
        chart = px.line(plotted, y=key, **chart_options)
    chart.update_traces(marker_size=5, line_width=2)
    chart.update_layout(height=430, legend_title_text=None)
    render_chart(chart)
    if key == combined_altitude:
        st.caption("Solid lines show perigee. Dotted lines show apogee. Each satellite has its own color.")
    st.caption("Markers show recorded epochs. Lines break when observations are more than 24 hours apart.")
    if len(plotted) < len(observations):
        st.caption(f"Showing {len(plotted):,} of {len(observations):,} epochs for faster drawing. Exports include every record in the selected range.")
    with st.expander("Export filtered records"):
        prefix = f"norad-{rows[-1]['satellite']}" if experiment_rows is not None else "xona"
        st.download_button("Export CSV", data.to_csv(index=False), f"{prefix}-orbital-history.csv", "text/csv")
        st.download_button("Export JSON", data.to_json(orient="records", date_format="iso"),
                           f"{prefix}-orbital-history.json", "application/json")


def status(metadata):
    worker = {row["key"]: row["value"] for row in metadata.get("worker", [])}
    heartbeat = worker.get("heartbeat")
    live = bool(heartbeat and (datetime.now(UTC) - datetime.fromisoformat(heartbeat)).total_seconds() < 300)
    if live:
        st.success(f"Recent worker heartbeat at {heartbeat}")
    else:
        st.warning("No recent worker heartbeat. The dashboard can display previously stored records.")
    if private_host:
        st.info("This deployment checks Space-Track and builds orbital history in the background. The checkpoints below show how far each import has progressed.")
        attempted = [row for row in metadata.get("provider_state", [])
                     if row["key"].startswith("Space-Track:") and row["attempted"]]
        if attempted:
            last_attempt = max(attempted, key=lambda row: row["attempted"])
            if last_attempt["status"] not in {"OK", "No records", "Running"}:
                st.warning(f"Latest Space-Track error · {last_attempt['status']}")
    elif public_mode():
        st.info("The hosted dashboard uses a saved CelesTrak snapshot and checks for newer records in the background.")
    elif worker.get("space_configured") != "True":
        st.info("Space-Track requires local credentials in .env.")
    st.metric("Stored GP records", metadata.get("record_count", 0), border=True)
    if private_host:
        st.caption(f"{metadata.get('space_records', 0):,} records from Space-Track.")
    explain("How data updates work", [
        ("GP record", "A fitted description of a spacecraft’s orbit at a specific time, supplied by a catalog provider."),
        ("Last attempt and last success", "An attempt is when the worker sent a request. A success means the provider supplied a valid response. New records counts how many saved records that request added."),
        ("Next eligible and paused", "Next eligible is the earliest time another check can run. A paused provider may need attention before checks resume."),
        ("Historical import checkpoint", "The last date through which the worker checked for older records. The next import uses it to pick up where it left off."),
        ("Acquisition log and SQLite", "The log lists recent requests and their results. SQLite is the local database file that holds the records."),
    ])
    provider_table(metadata)
    with st.expander("Acquisition diagnostics"):
        path = database_path()
        if path.exists():
            st.caption(f"SQLite database size {path.stat().st_size / 1024:,.0f} KiB")
        if not public_mode():
            st.subheader("Historical import checkpoints")
            st.dataframe(metadata.get("checkpoints", []), hide_index=True)
        st.subheader("Recent acquisition log")
        st.dataframe(metadata.get("acquisition_log", []), hide_index=True)
    if private_host and isinstance(history_token, str) and len(history_token) >= 24:
        with st.expander("Restore Space-Track history"):
            st.caption("Import a history archive from your desktop. [Source: USSPACECOM via Space-Track.org](https://www.space-track.org/documentation)")
            with st.form("restore-history", clear_on_submit=True):
                token = st.text_input("Import token", type="password")
                archive = st.file_uploader("Space-Track history archive", type=["gz"])
                restore = st.form_submit_button("Restore history")
            if restore:
                if not hmac.compare_digest(token.encode(), history_token.encode()) or archive is None:
                    st.error("Enter the configured import token and choose an archive.")
                elif archive.size > MAX_ARCHIVE_BYTES:
                    st.error("The archive is too large.")
                else:
                    try:
                        with database() as db:
                            count = restore_history(db, archive.getvalue())
                        st.success(f"Restored {count:,} Space-Track records. The record total will update on the next refresh.")
                    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, EOFError):
                        logging.exception("Could not restore Space-Track GP history")
                        st.error("Could not restore the archive. Export a fresh copy from the desktop dashboard.")


def formation(data):
    if data.empty:
        return
    latest = data[data["Identity"] == "Verified"].drop_duplicates("NORAD ID", keep="last").copy()
    if latest.empty:
        st.info("Formation analysis requires orbital records for verified catalog objects.")
        return
    explain("What is formation?", [
        ("Orbital plane", "Imagine each orbit as a hoop around Earth. Formation compares how the hoops are tilted and turned."),
        ("Inclination", ORBIT_TERMS["Inclination (°)"]),
        ("Recorded RAAN", ORBIT_TERMS["RAAN (°)"]),
        ("Projected RAAN", "An estimate that brings each recorded RAAN forward to the same comparison time. The dashboard uses estimated drift from Earth’s equatorial bulge, known as the J2 effect."),
        ("Offset and drift", "Offset is the number of hours from the record to the comparison time. Drift is the estimated amount the plane turns per day."),
        ("Plane separation", "The angle between two orbital planes. A small angle means the planes are nearly aligned. The satellites can be far apart along those orbits."),
        ("Relative RAAN and differential J2 drift", "Relative RAAN compares the planes’ orientations. Differential drift compares their estimated turning rates. The sign follows row spacecraft minus column spacecraft."),
    ])
    epoch = latest[EPOCH].max()
    latest["Offset (h)"] = (epoch - latest[EPOCH]).dt.total_seconds() / 3600
    latest = latest[latest["Offset (h)"] <= 24].copy()
    latest["Projected RAAN (°)"] = (
        latest["RAAN (°)"] + latest["J2 RAAN drift (°/day)"] * latest["Offset (h)"] / 24
    ) % 360
    st.caption(f"RAAN projected to {epoch} using first-order J2. Input epochs within 24 hours of comparison.")
    chart = px.scatter(latest, x="Projected RAAN (°)", y="Mean altitude (km)",
                       color="Satellite", color_discrete_map=COLORS,
                       hover_data={EPOCH: True, "Inclination (°)": ":.2f", "RAAN (°)": ":.2f",
                                   "Projected RAAN (°)": ":.2f", "Offset (h)": ":.1f",
                                   "J2 RAAN drift (°/day)": ":.3f"})
    chart.update_traces(marker_size=12, marker_line_width=1)
    chart.update_layout(height=380, legend_title_text=None)
    render_chart(chart)
    names = latest["Satellite"].tolist()
    if len(names) < 2:
        st.info("Pairwise analysis requires two or more spacecraft with eligible epochs.")
        return
    raan = latest["Projected RAAN (°)"].to_numpy()
    inclination = latest["Inclination (°)"].to_numpy()
    drift = latest["J2 RAAN drift (°/day)"].to_numpy()
    charts = {
        "Plane separation (°)": [[plane_separation(inclination[i], raan[i], inclination[j], raan[j])
                                   if i != j else 0 for j in range(len(names))] for i in range(len(names))],
        "Relative RAAN (°)": [[wrapped_difference(left, right) for right in raan] for left in raan],
        "Differential J2 drift (°/day)": drift[:, None] - drift[None, :],
    }
    with st.expander("Pairwise comparison"):
        chosen = st.selectbox("Metric (row minus column for signed values)", list(charts))
        signed = chosen != "Plane separation (°)"
        heatmap = px.imshow(charts[chosen], x=names, y=names, text_auto=".2f",
                            color_continuous_scale="RdBu_r" if signed else "Blues",
                            color_continuous_midpoint=0 if signed else None,
                            labels={"color": chosen})
        render_chart(heatmap)


@st.cache_data(max_entries=16, show_spinner=False)
def predicted_track(catalog_id, epoch, omm, start, hours):
    return sample_track(catalog_id, epoch, json.loads(omm), start, hours)


def coverage_table(tracks, names, times, observer, minimum, window_mode, epochs):
    """Show a few locations where the stored tracks support a 3D geometry estimate."""
    settings = (tuple(zip(names, epochs)), len(times), observer[2], minimum, window_mode)
    if st.button("Find DOP locations", help="Search for coordinates with at least four visible spacecraft."):
        search_stride = 60 // STEP_SECONDS
        sample_times = times[::search_stride]
        with st.spinner("Searching for locations with usable geometry…"):
            windows, maximum = search_coverage(
                np.stack(tracks, axis=1)[::search_stride], minimum, observer[2])
        st.session_state["coverage_search"] = (settings, sample_times, windows, maximum)
    result = st.session_state.get("coverage_search")
    if not result or result[0] != settings:
        return
    _, sample_times, windows, maximum = result
    st.caption(f"Search window {sample_times[0]:%d %b %Y %H:%M} to "
               f"{sample_times[-1]:%d %b %Y %H:%M} UTC · one-minute samples")
    if windows:
        table = [{"Latitude (°)": latitude, "Longitude (°)": longitude,
                  "Time (UTC)": sample_times[index], "Visible": count, "PDOP": round(pdop, 2)}
                 for index, latitude, longitude, count, pdop in windows[:8]]
        st.dataframe(table, hide_index=True, width="stretch")
    else:
        index, latitude, longitude, count = maximum
        st.info(f"No usable 3D DOP in the sampled locations. The highest count was {count} "
                f"at {latitude:.2f}°, {longitude:.2f}° on {sample_times[index]:%d %b %Y at %H:%M UTC}.")


def coverage_map(tracks, names, times, observer):
    sample_count = 100 * 60 // STEP_SECONDS + 1
    paths = []
    for name, track in zip(names, tracks):
        latitude, longitude = ground_latlon(track[:sample_count])
        path = pd.DataFrame({"Satellite": name, "Latitude": latitude, "Longitude": longitude,
                             "Time (UTC)": times[:len(latitude)]})
        segment = path["Longitude"].diff().abs().gt(180).cumsum()
        path["Segment"] = name + "-" + segment.astype(str)
        paths.append(path)
    map_data = pd.concat(paths, ignore_index=True)
    chart = px.line_geo(map_data, lat="Latitude", lon="Longitude", color="Satellite",
                        line_group="Segment", color_discrete_map=COLORS, projection="natural earth",
                        hover_data={"Time (UTC)": "|%d %b %H:%M UTC", "Segment": False})
    chart.update_traces(line_width=1.5)
    track_colors = {trace.name: trace.line.color for trace in chart.data}
    for path in paths:
        first = path.iloc[0]
        name = first["Satellite"]
        chart.add_trace(go.Scattergeo(lat=[first["Latitude"]], lon=[first["Longitude"]],
                                      name=name, legendgroup=name, showlegend=False, mode="markers",
                                      marker={"size": 9, "color": track_colors[name]},
                                      hovertemplate="<b>%{fullData.name}</b><br>%{lat:.2f}°, %{lon:.2f}°<extra></extra>"))
    chart.add_trace(go.Scattergeo(lat=[observer[0]], lon=[observer[1]], name="Observer",
                                  mode="markers", marker={"size": 8, "color": "#ffc268", "symbol": "diamond"}))
    chart.update_geos(showland=True, landcolor="#233951", showocean=True, oceancolor="#101b2b",
                      coastlinecolor="#687e97", bgcolor="#0e1726")
    chart.update_layout(height=320, margin=dict(l=0, r=0, b=0, t=0),
                        legend={"orientation": "h", "title": None})
    st.caption(f"Dots show predicted positions at {times[0]:%d %b %Y, %H:%M UTC}. "
               "Lines show where the satellites travel over Earth over the next 100 minutes.")
    render_chart(chart)


def coverage_orbit_view(tracks, names, times, observer):
    seconds = np.arange(0, 100 * 60 + 1, STEP_SECONDS)
    start = times[0].to_pydatetime()
    latitude, longitude = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, 37),
                                     np.linspace(-np.pi, np.pi, 73), indexing="ij")
    chart = go.Figure(go.Surface(
        x=EARTH_RADIUS_KM * np.cos(latitude) * np.cos(longitude),
        y=EARTH_RADIUS_KM * np.cos(latitude) * np.sin(longitude),
        z=POLAR_RADIUS_KM * np.sin(latitude),
        surfacecolor=np.zeros_like(latitude), colorscale=[[0, "#244463"], [1, "#244463"]],
        showscale=False, hoverinfo="skip", lighting={"ambient": 0.72, "roughness": 0.85},
    ))
    equator = np.linspace(0, 2 * np.pi, 145)
    chart.add_scatter3d(x=EARTH_RADIUS_KM * 1.001 * np.cos(equator),
                        y=EARTH_RADIUS_KM * 1.001 * np.sin(equator), z=np.zeros_like(equator),
                        mode="lines", line={"color": "#6888a8", "width": 2},
                        name="Equator", showlegend=False, hoverinfo="skip")
    for name, track in zip(names, tracks):
        position = orbit_view_positions(track[:len(seconds)], start, seconds)
        color = COLORS.get(name, "#41c9d8")
        lat, lon = ground_latlon(position)
        surface, axes = observer_frame(lat, lon, 0)
        altitude = np.sum((position - surface) * axes[:, 2], axis=1)
        details = [f"{at:%d %b %H:%M:%S UTC}<br>Altitude {height:.0f} km"
                   for at, height in zip(times, altitude)]
        chart.add_scatter3d(x=position[:, 0], y=position[:, 1], z=position[:, 2],
                            mode="lines", name=name, legendgroup=name,
                            line={"color": color, "width": 3}, text=details,
                            hovertemplate="<b>%{fullData.name}</b><br>%{text}<extra></extra>")
        chart.add_scatter3d(x=position[:1, 0], y=position[:1, 1], z=position[:1, 2],
                            mode="markers", name=name, legendgroup=name, showlegend=False,
                            marker={"size": 5, "color": color}, text=details[:1],
                            hovertemplate="<b>%{fullData.name}</b><br>%{text}<extra></extra>")
    site, _ = observer_frame(*observer)
    chart.add_scatter3d(x=[site[0]], y=[site[1]], z=[site[2]], mode="markers", name="Observer",
                        marker={"size": 5, "color": "#ffc268", "symbol": "diamond"},
                        hovertemplate="Observer at start<extra></extra>")
    chart.update_layout(
        height=425, margin={"l": 0, "r": 0, "b": 0, "t": 0}, uirevision="coverage-orbit",
        legend={"orientation": "h"},
        scene={"aspectmode": "data", "dragmode": "orbit", "xaxis": {"visible": False},
               "yaxis": {"visible": False}, "zaxis": {"visible": False}},
    )
    st.caption(f"Dots mark predicted positions at {times[0]:%d %b %Y, %H:%M UTC}. "
               "Lines show the next 100 minutes in space. Earth and the observer are shown at the start time.")
    render_chart(chart, key="coverage-orbit-3d")


def dop_view(rows, start, hours, observer, minimum, window_mode):
    st.subheader("Visibility and DOP")
    include_tests = st.checkbox("Include test spacecraft",
                                help="Add verified demonstration and validation spacecraft to the geometry estimate.")
    if any(datetime.fromisoformat(row["epoch"]) > start for row in rows):
        with closing(sqlite3.connect(database_path().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = latest_elements(db, utc(start))
    roles = {"production", "demonstration", "validation"} if include_tests else {"production"}
    candidates = [row for row in rows if row["verified"] and row["role"] in roles]
    directions = []
    tracks = []
    names = []
    epochs = []
    skipped = []
    stale = []
    for row in candidates:
        try:
            seconds, positions = predicted_track(row["satellite"], row["epoch"], row["omm"], start, hours)
        except ValueError:
            skipped.append(row["name"])
            continue
        direction, _ = observer_geometry(positions, *observer)
        directions.append(direction)
        tracks.append(positions)
        names.append(row["name"])
        epochs.append(row["epoch"])
        epoch = datetime.fromisoformat(row["epoch"])
        if start + timedelta(hours=hours) - epoch > timedelta(days=3):
            stale.append(row["name"])
    if skipped:
        st.warning("Prediction unavailable for " + ", ".join(skipped) + ".")
    if not directions:
        st.info("3D DOP unavailable. No eligible spacecraft have usable orbital records at the start of this window.")
        return
    if stale:
        st.warning("The prediction extends beyond three days from the saved records for "
                   + ", ".join(stale) + ". Visibility and DOP are less certain.")
    counts, values = visibility_dop(np.stack(directions, axis=1), minimum)
    times = pd.Timestamp(start) + pd.to_timedelta(seconds, unit="s")
    pdop = values[:, 0]
    available = np.isfinite(pdop)
    summary = st.columns(3)
    summary[0].metric("Max. visible spacecraft", f"{counts.max()} / {len(directions)}", border=True)
    summary[1].metric("3D DOP available", f"{available[:-1].mean():.1%} of window", border=True)
    summary[2].metric("Best PDOP", f"{np.nanmin(pdop):.2f}" if available.any() else "Unavailable",
                      border=True, help="A lower PDOP means the satellites’ positions in the sky give better geometry for a 3D fix.")
    if not available.any():
        reason = ("Fewer than four spacecraft were visible together."
                  if counts.max() < 4 else "The visible spacecraft did not provide usable 3D and clock geometry.")
        st.info(f"3D DOP unavailable. {reason}")
    chart = go.Figure()
    chart.add_scatter(x=times, y=counts, name="Visible spacecraft", mode="lines",
                      line={"shape": "hv", "color": "#41c9d8"})
    if available.any():
        chart.add_scatter(x=times, y=pdop, name="PDOP", mode="lines+markers",
                          yaxis="y2", marker={"size": 4}, line={"color": "#ffc268"})
        chart.update_layout(yaxis2={"title": "PDOP", "overlaying": "y", "side": "right"})
    chart.update_layout(height=280, xaxis_title="Time (UTC)", yaxis_title="Visible spacecraft",
                        legend={"orientation": "h"})
    render_chart(chart)
    st.caption(f"Observer {observer[0]:.4f}°, {observer[1]:.4f}° · predicted from stored orbital records")
    coverage_table(tracks, names, times, observer, minimum, window_mode, epochs)
    with st.expander("Coverage at this observer"):
        view = st.radio("Satellite view", ["Ground map", "3D orbit"], horizontal=True)
        if view == "3D orbit":
            coverage_orbit_view(tracks, names, times, observer)
        else:
            coverage_map(tracks, names, times, observer)
        visible = np.stack(directions, axis=1)[:, :, 2] >= np.sin(np.radians(minimum)) - 1e-12
        rises = np.diff(np.vstack((np.zeros((1, len(names)), dtype=bool), visible)).astype(int), axis=0)
        st.dataframe(pd.DataFrame({
            "Satellite": names,
            "Passes": (rises == 1).sum(axis=0),
            "Time above cutoff (%)": (100 * visible[:-1].mean(axis=0)).round(1),
        }), hide_index=True, width="stretch")
    explain("What does DOP mean?", [
        ("DOP", "Dilution of precision tells you how the arrangement of visible satellites affects positioning accuracy. Satellites spread across the sky usually give lower values."),
        ("3D availability", "A receiver needs at least four visible spacecraft with usable geometry to solve for its position and clock error."),
        ("PDOP", "Position DOP describes how the arrangement of the satellites affects a 3D position estimate."),
    ])


def ground_tracks(rows):
    if not rows:
        return
    spacecraft = {row["satellite"]: row for row in rows}
    controls = st.columns(3)
    catalog_id = controls[0].selectbox("Satellite", list(spacecraft),
                                       format_func=lambda key: spacecraft[key]["name"])
    hours = controls[1].selectbox("Window (hours)", [3, 6, 12, 24, 48], index=3,
                                 help="How many hours to show after the selected start time.")
    anchor = controls[2].selectbox(
        "Window start", ["Current UTC time", "Latest element epoch"],
        help="Current UTC time shows upcoming hours. Latest element epoch starts at the time "
             "described by the saved orbital record, which may be in the past.",
    )
    row = spacecraft[catalog_id]
    epoch = datetime.fromisoformat(row["epoch"])
    start = (pd.Timestamp.now(tz="UTC").floor("min").to_pydatetime()
             if anchor == "Current UTC time" else epoch)
    end = start + timedelta(hours=hours)
    window_label = "Upcoming prediction" if anchor == "Current UTC time" else "Prediction from saved observation"
    st.markdown(f"**{window_label}** · {start:%d %b %Y, %H:%M} to {end:%d %b %Y, %H:%M} UTC")
    st.caption(f"{row['name']} · Saved orbital record {epoch:%d %b %Y, %H:%M UTC} · {row['providers']}")
    farthest = max(abs(start - epoch), abs(end - epoch))
    if farthest > timedelta(days=3):
        st.warning(f"Part of this prediction is {farthest.total_seconds() / 86400:.1f} days from the saved "
                   "orbital record. The dashboard warns after three days because the predicted path and pass times can be less accurate.")
    observer = st.columns(4)
    latitude = observer[0].number_input("Observer latitude (°)", -90.0, 90.0, 12.97, 0.01, format="%.4f",
                                       help="Your location north or south of the equator. South uses negative numbers.")
    longitude = observer[1].number_input("Observer longitude (°)", -180.0, 180.0, 77.59, 0.01, format="%.4f",
                                        help="Your location east or west of Greenwich. West uses negative numbers.")
    altitude = observer[2].number_input("Observer altitude (m)", -500, 9000, 0, 10,
                                       help="Height of the observer’s location in metres. Use 0 for a near-sea-level estimate.")
    minimum = observer[3].number_input("Minimum elevation (°)", 0.0, 90.0, 10.0, 1.0,
                                      help="How high above the horizon the satellite must be to count as a pass. "
                                           "0° is the horizon and 90° is directly overhead.")
    explain("How to read the map and passes", [
        ("Ground track", "The line on the map follows the point directly below the satellite as it travels around Earth. The amber dot marks your selected location."),
        ("Start, peak and end of a pass", "A pass starts when the satellite rises above your minimum elevation and ends when it drops below it. Peak is when the satellite appears highest in your sky."),
        ("Range at peak", "The straight-line distance from your location to the satellite when it appears highest."),
        ("Window clipped", "The satellite was already above the selected angle at the start of the window, or was still above it at the end. The full pass extends beyond the displayed time."),
        ("SGP4 and prediction accuracy", "SGP4 is the model used to estimate the satellite’s position. The dashboard samples every 30 seconds and estimates the start and end between those samples. It uses a simplified Earth rotation model, so the times are approximate."),
    ])
    try:
        seconds, earth_position = predicted_track(catalog_id, row["epoch"], row["omm"], start, hours)
    except ValueError as error:
        st.warning(f"Unable to propagate this window: {error}. Try starting at the latest element epoch.")
        dop_view(rows, start, hours, (latitude, longitude, altitude / 1000), minimum, anchor)
        return
    track_lat, track_lon = ground_latlon(earth_position)
    elevation, distance = observer_elevation(earth_position, latitude, longitude, altitude / 1000)
    points = pd.DataFrame({
        "Time (UTC)": pd.Timestamp(start) + pd.to_timedelta(seconds, unit="s"),
        "Latitude": track_lat, "Longitude": track_lon, "Elevation (°)": elevation,
    })
    points["Track segment"] = points["Longitude"].diff().abs().gt(180).cumsum()
    globe = px.line_geo(points, lat="Latitude", lon="Longitude", line_group="Track segment",
                        hover_data={"Time (UTC)": "|%d %b %H:%M:%S", "Track segment": False},
                        title="Ground track", projection="natural earth")
    globe.update_traces(line_color="#41c9d8")
    globe.add_trace(go.Scattergeo(lat=[latitude], lon=[longitude], name="Observer",
                                  mode="markers", marker={"size": 10, "color": "#ffc268"}))
    globe.update_geos(showland=True, landcolor="#233951", showocean=True, oceancolor="#101b2b",
                      coastlinecolor="#687e97", bgcolor="#0e1726")
    globe.update_layout(height=440, margin=dict(l=0, r=0, b=0, t=45))
    render_chart(globe)

    st.subheader("Predicted passes")
    passes = find_passes(start, seconds, elevation, distance, minimum)
    if passes:
        st.dataframe(passes, hide_index=True, width="stretch")
    else:
        st.info("No passes reached the minimum elevation in this window.")
    title, help_button = st.columns([3, 1], vertical_alignment="center")
    title.subheader("Observer elevation")
    with help_button.popover("About this curve", icon=":material/info:"):
        st.markdown(
            "This curve shows how high the selected satellite is predicted to be "
            "in the sky from your chosen location. 0° is the horizon, 90° is "
            "directly overhead, and below 0° means Earth blocks your view."
        )
        st.markdown(
            f"The dashboard uses a saved orbital record to predict the satellite’s position "
            f"every **{STEP_SECONDS} seconds**, even when it is below the horizon. "
            "Each point is a prediction. New orbital records arrive separately from data providers."
        )
        st.markdown("The dashed line marks your minimum elevation for counting a pass.")
    elevation_chart = px.line(points, x="Time (UTC)", y="Elevation (°)")
    elevation_chart.add_hline(y=minimum, line_dash="dash", annotation_text="Minimum elevation")
    elevation_chart.update_layout(height=300, margin_t=20)
    render_chart(elevation_chart)
    st.caption("Pass start and end times are approximate.")
    dop_view(rows, start, hours, (latitude, longitude, altitude / 1000), minimum, anchor)


@st.cache_data(max_entries=8, show_spinner=False)
def fit_evidence(catalog_id, history_records, flagged_epochs, scored_epochs):
    records = {pd.Timestamp(row["epoch"]): json.loads(row["omm"]) for row in history_records}
    return compare_orbital_fits(catalog_id, records, set(flagged_epochs), set(scored_epochs))


@st.cache_data(show_spinner=False)
def observed_weather(snapshot_modified):
    return read_observed_weather()


@st.cache_data(max_entries=16, show_spinner=False)
def drag_candidates(values):
    return orbit_raise_evidence(values)


def drag_evidence_panel(catalog_id, values, display_range):
    with st.expander("Orbit raises and drag evidence"):
        with st.popover("How this works", icon=":material/info:"):
            st.markdown(
                "**Orbit size and persistence** · We take the middle fitted orbit size for each UTC day. "
                f"A step must be at least {MIN_STEP_KM * 1000:g} m, exceed typical fitting noise when a "
                "baseline is available, and retain at least half its gain across three daily medians. "
                "This reduces flags from one-off changes in the tracking data.\n\n"
                "**Atmospheric drag** · Solar activity and geomagnetic storms can heat the upper "
                "atmosphere. The denser air removes orbital energy and can shrink the orbit faster. "
                "We compare the decay rate over the previous seven days with the preceding baseline.\n\n"
                "**Space weather** · Kp measures global geomagnetic activity on a 0–9 scale. Ap expresses "
                "that activity on a linear scale. F10.7 is solar radio flux and helps describe solar "
                "activity. These are environmental indicators rather than measurements of drag on this spacecraft.\n\n"
                f"**Evidence labels** · A persistent step is an orbit raise candidate. Faster-than-usual "
                f"decay followed by a rise, with Kp reaching {KP_STORM_THRESHOLD:g} in the prior week, "
                "is consistent with drag compensation. A confirmed label requires an operations report. "
                "Sparse records lower confidence. Direct sunlight pressure is a separate force and "
                "cannot be isolated by this check."
            )
        start, end = display_range or (values.index.min(), values.index.max() + pd.Timedelta(microseconds=1))
        documented = DOCUMENTED_EVENTS.get(catalog_id)
        if documented and start <= documented[0] < end:
            time, label, detail, source = documented
            st.markdown(f"**{label} · {time:%d %b %Y %H:%M UTC}.** {detail} [Operations report]({source})")

        candidates = drag_candidates(values)
        candidates = candidates[(candidates.index < end) & (candidates.index + pd.Timedelta(days=1) > start)]
        st.caption(f"Looks for an increase of at least {MIN_STEP_KM * 1000:g} m in the fitted orbit size "
                   "with at least half the gain present across three daily medians. The minimum rises when "
                   "the satellite’s orbit estimates are noisier. The date is the first higher daily fit.")
        if candidates.empty:
            if values.resample("D").median().notna().rolling(6).sum().lt(6).all():
                st.info("Low confidence. This check needs six consecutive days with orbital records.")
            else:
                st.info("No persistent orbit-size step found in this date range.")
            return

        weather = None
        if st.checkbox("Show observed space weather", key=f"drag_weather_{catalog_id}"):
            try:
                weather = observed_weather(WEATHER_ARCHIVE.stat().st_mtime_ns)
                st.caption(f"Saved GFZ space weather through {weather.index.max():%d %b %Y} UTC. "
                           "Recent geomagnetic readings may be preliminary.")
            except (OSError, ValueError):
                logging.exception("Could not read the saved GFZ space-weather snapshot")
                st.warning("The saved GFZ space-weather file could not be read. Orbital results are still shown.")

        rows = []
        for day, event in candidates.iloc[::-1].iterrows():
            context = preceding_weather(weather, day) if weather is not None else {}
            peak_kp = context.get("Peak Kp", float("nan"))
            enough_history = pd.notna(event["Prior 7 days (km/day)"]) and pd.notna(event["Baseline (km/day)"])
            label = "Orbit raise candidate"
            if event["Faster decay"] and peak_kp >= KP_STORM_THRESHOLD:
                label = "Consistent with drag compensation"
            rows.append({
                "First higher fit (UTC)": day.date(),
                "Evidence": label,
                "Orbital baseline": "Available" if enough_history else "Low confidence",
                "Daily orbit rise (km)": event["Daily orbit rise (km)"],
                "Prior 7 days (km/day)": event["Prior 7 days (km/day)"],
                "Baseline (km/day)": event["Baseline (km/day)"],
                "Peak Kp": peak_kp,
                "Mean Ap": context.get("Mean Ap"),
                "Mean F10.7 (sfu)": context.get("Mean F10.7 (sfu)"),
            })
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        st.caption("Weather columns summarize the seven full UTC days before the rise and are blank "
                   "when the archive lacks a complete window. Kp measures geomagnetic activity. Ap "
                   "expresses that activity on a linear scale. F10.7 is a measure of solar radio flux.")
        st.markdown("A drag-consistent flag needs faster decay than the satellite’s earlier baseline "
                    "and Kp of at least 5 in that week. The flag describes the evidence available "
                    "from public records. A confirmed purpose requires an operations report. "
                    f"[GFZ data and attribution]({GFZ_CITATION_URL})")


def manoeuvres(rows, experiment_rows=None, display_range=None):
    if not rows:
        return
    analysis = manoeuvre_analysis
    if not hasattr(analysis, "assess_candidate"):
        # Streamlit can retain the previous detector in memory after a source update.
        analysis = reload(analysis)
    minimum_rise = analysis.MIN_AXIS_RISE_KM
    if public_mode() and experiment_rows is None:
        st.caption("Screening uses saved CelesTrak records. A satellite can have a current orbit while its history is still too short to score.")
    spacecraft = {row["satellite"]: row["name"] for row in rows}
    catalog_id = (st.selectbox("Satellite", list(spacecraft), format_func=spacecraft.__getitem__)
                  if experiment_rows is None else rows[-1]["satellite"])
    explain("How manoeuvre screening works", [
        ("Manoeuvre candidate", "A change large enough to flag for review. The available orbital records give an estimated time interval and can include fitting errors."),
        ("East–west and north–south candidates", "A jump in orbit size, or semi-major axis, can be a clue to a speed change along the orbit. A jump in tilt, or inclination, can be a clue to a change in the orbital plane."),
        ("Rolling median", "The middle value of five nearby observations. It smooths one-off spikes before the app compares consecutive values."),
        ("Orbit rises", f"A rise of more than {minimum_rise * 1000:g} m in the smoothed orbit size is flagged even when the MAD score is low or unavailable."),
        ("MAD score", "A measure of how unusual a change is compared with the satellite’s usual variation. MAD stands for median absolute deviation. The score is used for drops in orbit size and changes in inclination."),
        ("Same-time orbit check", "The app uses the older and newer orbit records to estimate the satellite’s position at the same time. It compares the mismatch with other observations of the same satellite that were taken a similar number of hours apart."),
        ("Trend check", "We fit a line through the raw GP measurements on each side of a flag, using their actual timestamps. The lines account for gradual drift. At least four nearby fits on each side must support a lasting change before it is marked persistent."),
        ("Evidence strength", "Stronger evidence requires both a lasting change and an unusual same-time orbit mismatch with sufficient cadence. Both checks use the same public GP records. An operations report is needed to confirm the manoeuvre and its purpose."),
        ("Cadence and low confidence", "Cadence is how often observations are available. Long gaps make it harder to tell when a change happened. Short stretches with too few observations are left unscored."),
    ])
    with st.expander("Screening thresholds"):
        st.caption(f"Rises above {minimum_rise * 1000:g} m are flagged before the evidence checks.")
        controls = st.columns(3)
        threshold = controls[0].number_input("Absolute MAD score", min_value=1.0,
                                             value=DEFAULT_SCORE, step=0.5,
                                             help="Minimum unusualness score for orbit drops and inclination changes.")
        axis_min = controls[1].number_input("Minimum semi-major axis drop (km)", min_value=0.001,
                                           value=0.25, step=0.05, format="%.3f",
                                           help="Smallest drop in orbit size that can be flagged if it also meets the MAD score.")
        inclination_min = controls[2].number_input("Minimum inclination change (°)", min_value=0.001,
                                                   value=0.01, step=0.005, format="%.3f",
                                                   help="The smallest change in tilt that can be flagged, even if its score is high.")
    try:
        history_records = load_history([catalog_id], "") if experiment_rows is None else experiment_rows
        data = history_frame(history_records)
    except sqlite3.OperationalError:
        st.error("Could not read orbital history from the local database.")
        return
    if data.empty:
        st.info("No orbital history is available for this satellite.")
        return
    data = data.drop_duplicates(EPOCH, keep="last").set_index(EPOCH)
    indicators = [
        ("Orbit size", "Semi-major axis (km)", axis_min, minimum_rise),
        ("North–south candidate", "Inclination (°)", inclination_min, None),
    ]
    results = [(kind, metric, *analysis.screen_series(data[metric], minimum, threshold, minimum_rise=rise))
               for kind, metric, minimum, rise in indicators]
    diagnostics = results[0][3]
    cadence = diagnostics["cadence"]
    if display_range:
        range_start, range_end = display_range
        st.caption("Plots and candidate events follow the selected range. Scoring and cadence use the full saved history.")
    if pd.notna(cadence):
        st.caption(f"{len(data)} distinct GP epochs · Median separation {cadence.total_seconds() / 3600:.1f} h")
    else:
        st.caption("Only one distinct GP epoch is available. Cadence is unknown.")
    if diagnostics["short_segments"] or diagnostics["gaps"] or diagnostics["has_sparse_cadence"]:
        st.warning(
            f"Low confidence where coverage is sparse. {diagnostics['short_segments']} segment(s) "
            f"have fewer than {MIN_BASELINE} usable differences and are unscored. "
            f"{diagnostics['gaps']} gap(s) split the series. Candidate intervals or segment "
            "cadences longer than 24 hours and orbit rises with too little baseline for a MAD score "
            "carry a low-confidence label."
        )
        with st.expander("Sparse coverage intervals"):
            coverage = results[0][2]
            issues = []
            breaks = coverage["Segment"].diff().gt(0)
            for epoch, record in coverage[breaks | coverage["Low confidence"]].iterrows():
                issues.append({"From (UTC)": record["Earlier epoch (UTC)"], "To (UTC)": epoch,
                               "Reason": "Series gap" if breaks.loc[epoch] else "Sparse cadence"})
            for _, segment in coverage.groupby("Segment"):
                if segment["MAD score"].isna().all():
                    issues.append({"From (UTC)": segment.index[0], "To (UTC)": segment.index[-1],
                                   "Reason": "Too few usable differences"})
            st.caption(f"Series break across gaps longer than {diagnostics['gap_limit'].total_seconds() / 3600:.1f} h.")
            intervals = pd.DataFrame(issues, columns=["From (UTC)", "To (UTC)", "Reason"])
            if display_range and not intervals.empty:
                begins = intervals["From (UTC)"].fillna(intervals["To (UTC)"])
                intervals = intervals[(begins < range_end) & (intervals["To (UTC)"] >= range_start)]
            st.dataframe(intervals.sort_values("From (UTC)"), hide_index=True)
    events = []
    flagged_epochs = set()
    scored_epochs = set()
    screened_metrics = {}
    for kind, metric, result, _ in results:
        screened_metrics[metric] = result
        events.extend((kind, metric, event) for event in group_candidates(result))
        flagged_epochs.update(result.index[result["Candidate"]])
        scored_epochs.update(result.index[result["MAD score"].notna()])
    if display_range:
        events = [(kind, metric, event) for kind, metric, event in events
                  if event["start"] < range_end and event["end"] >= range_start]
    st.subheader("Sustained orbit rises")
    st.caption("Checks five daily median semi-major-axis values within eight days. The rise must span several days and total at least 0.5 km between the first and last two-day medians. This measures a trend in fitted orbital records. Confirmation of a burn requires independent evidence.")
    rises = analysis.sustained_rises(data["Semi-major axis (km)"])
    if display_range:
        rises = [rise for rise in rises if rise["start"] < range_end
                 and rise["end"] + pd.Timedelta(days=1) > range_start]
    if rises:
        st.dataframe(pd.DataFrame([
            {"Start date (UTC)": rise["start"].date(), "End date (UTC)": rise["end"].date(),
             "Semi-major axis rise (km)": round(rise["rise"], 3),
             "Coverage": "Missing days" if rise["low_confidence"] else "Daily observations"}
            for rise in rises
        ]), hide_index=True, width="stretch")
    else:
        st.info("No sustained orbit rises found in this view.")
    drag_evidence_panel(catalog_id, data["Semi-major axis (km)"], display_range)
    st.subheader("Candidate events")
    if events:
        checks = fit_evidence(catalog_id, history_records, tuple(sorted(flagged_epochs)),
                              tuple(sorted(scored_epochs)))
        timeline = []
        for kind, metric, event in events:
            fitted_change, persistence = analysis.assess_candidate(screened_metrics[metric], event)
            labels = [checks[epoch]["Orbit check"] for epoch in event["epochs"]]
            unusual = labels.count("Unusual orbit mismatch")
            orbit_check = f"{unusual} of {len(labels)} unusual" if unusual else (
                "Within comparison range" if all(label == "Within comparison range" for label in labels)
                else "Limited comparison data")
            unit = "km" if metric.endswith("(km)") else "°"
            evidence = persistence
            if persistence == "Persistent change" and unusual and not event["low_confidence"]:
                evidence = "Stronger evidence"
            timeline.append({"Indicator": kind, "From (UTC)": event["start"], "To (UTC)": event["end"],
                             "Flagged change": f"{event['change']:+.4g} {unit}",
                             "Step after accounting for drift": f"{fitted_change:+.4g} {unit}" if fitted_change is not None else None,
                             "Evidence": evidence, "Same-time orbit check": orbit_check,
                             "Timing": "Low confidence" if event["low_confidence"] else "Sufficient cadence"})
        st.dataframe(pd.DataFrame(timeline).sort_values("From (UTC)", ascending=False),
                     hide_index=True, width="stretch")
        st.caption("Consecutive changes in the same direction are grouped. The times bracket an observed change in GP fits. "
                   "An operations report is needed to confirm a burn.")
    elif scored_epochs and (not display_range or any(range_start <= epoch < range_end for epoch in scored_epochs)):
        st.info("No candidate events in the selected range." if display_range else "No candidate crossings in the scored history.")
    else:
        st.info("No scored observations in the selected range." if display_range
                else "Low confidence: too few observations to score any segment.")
    with st.expander("Orbital trends"):
        st.caption(f"The charts show a centered {MEDIAN_WINDOW}-observation rolling median. "
                   "The newest two epochs in each segment need later observations before screening.")
        for _, metric, result, _ in results:
            if display_range:
                result = result[(result.index >= range_start) & (result.index < range_end)]
            flagged = result[result["Candidate"]]
            chart = go.Figure()
            add_points = chart.add_scattergl if experiment_rows is not None else chart.add_scatter
            add_points(x=result.index, y=result["Observed"], mode="markers", name="GP observations",
                              marker=dict(size=4, color="#8191a8"))
            for index, (_, segment) in enumerate(result.groupby("Segment")):
                chart.add_scatter(x=segment.index, y=segment["Rolling median"], mode="lines",
                                  name="Rolling median", legendgroup="smoothed", showlegend=index == 0,
                                  line=dict(color="#41c9d8", width=2))
            if not flagged.empty:
                chart.add_scatter(x=flagged.index, y=flagged["Rolling median"], mode="markers", name="Candidate",
                                  marker=dict(symbol="diamond", size=11, color="#ffc268"))
            chart.update_layout(title=metric, xaxis_title=EPOCH, height=330)
            render_chart(chart)


@st.cache_resource(show_spinner=False)
def hosted_worker(db_path):
    return HostedWorker(ROOT, db_path)


@st.fragment(run_every=15)
def monitor_hosted_worker():
    if not hosted_worker(database_path()).ensure_running():
        st.warning("Automatic data collection is restarting. Stored records remain available.")


@st.cache_resource(show_spinner=False)
def load_hosted_snapshot(path, snapshot_modified):
    """Import bundled records before waiting for the provider worker."""
    with database(path) as db:
        initialize(db)
        import_public_snapshot(db)


def experimental_picker():
    if public_mode():
        return EXPERIMENT_ID
    with st.form("experimental-lookup"):
        value = st.text_input("NORAD ID", value=str(st.session_state.get("experimental_catalog", EXPERIMENT_ID)),
                              key="experimental_lookup_id", max_chars=9)
        search = st.form_submit_button("Load satellite history")
    if search:
        value = value.strip()
        if not value.isascii() or not value.isdecimal() or not 0 < int(value) <= 999_999_999:
            st.error("Enter a positive NORAD catalog number with up to nine digits.")
        else:
            catalog_id = int(value)
            try:
                with database() as db:
                    initialize(db)
                    with db:
                        db.execute("""INSERT INTO experimental_targets (satellite,name,queued_at)
                                      VALUES (?,?,?) ON CONFLICT(satellite) DO UPDATE
                                      SET queued_at=COALESCE(experimental_targets.queued_at,excluded.queued_at)
                                      WHERE through_date IS NULL OR through_date<?""",
                                   (catalog_id, f"Satellite {catalog_id}", utc(), str(datetime.now(UTC).date())))
                st.session_state.experimental_catalog = catalog_id
            except sqlite3.Error:
                logging.exception("Could not queue the experimental history import")
                st.error("Could not queue this satellite. Try again after the data worker finishes its current write.")
    return st.session_state.get("experimental_catalog", EXPERIMENT_ID)


@st.fragment(run_every=3)
def experimental_progress(catalog_id):
    try:
        metadata, _ = load("Experimental", catalog_id, include_records=False)
    except sqlite3.OperationalError:
        st.info("Waiting for the worker to finish writing the history.")
        return
    if not metadata.get("target", {}).get("queued_at"):
        st.rerun()
    else:
        worker = metadata.get("worker", {})
        attempt = next((row for row in metadata.get("provider_state", [])
                        if row["key"].endswith(":history")), None)
        if attempt and attempt["status"] not in {"Ready", "Running", "OK", "No records"}:
            st.warning(f"History import is waiting to retry. Space-Track reported {attempt['status']}.")
        elif worker.get("space_configured") == "False":
            st.warning("Space-Track credentials are needed to import historical data.")
        elif not worker.get("heartbeat") or datetime.now(UTC) - datetime.fromisoformat(worker["heartbeat"]) >= timedelta(minutes=5):
            st.warning("History import is queued. No recent worker check-in was recorded.")
        else:
            st.info("History import is queued or in progress. The plots will update when it finishes.")


def experimental_range(records, catalog_id):
    earliest = pd.Timestamp(records[0]["epoch"])
    latest = pd.Timestamp(records[-1]["epoch"])
    window = st.selectbox("Time range", ["Complete history", "24 hours", "7 days", "30 days", "Custom dates (UTC)"],
                          key=f"experimental_range_{catalog_id}",
                          help="Short presets count back from the latest saved epoch. Custom dates include both selected days in UTC.")
    if window == "Complete history":
        return earliest, latest + pd.Timedelta(microseconds=1)
    if window != "Custom dates (UTC)":
        return max(earliest, latest - pd.Timedelta(window)), latest + pd.Timedelta(microseconds=1)
    days = st.date_input("Start and end dates (UTC)", value=(earliest.date(), latest.date()),
                         min_value=earliest.date(), max_value=latest.date(),
                         key=f"experimental_dates_{catalog_id}")
    if not days or len(days) != 2:
        st.info("Choose both a start date and an end date.")
        return None
    return pd.Timestamp(days[0], tz="UTC"), pd.Timestamp(days[1], tz="UTC") + pd.Timedelta(days=1)


def experimental(metadata, records, catalog_id):
    target = metadata.get("target", {})
    name = target.get("name", EXPERIMENT_NAME if catalog_id == EXPERIMENT_ID else f"Satellite {catalog_id}")
    st.subheader(f"{name} · NORAD {catalog_id}")
    with st.expander("ISS validation example · NORAD 25544"):
        st.markdown("**6–11 June 2016 (UTC).** The sustained-rise check found a **0.70 km** increase "
                    "in semi-major axis between the first and last two-day medians.")
        st.caption("Historical verification example. The measurements are daily medians derived from "
                   "Space-Track GP records. A change in these records is evidence of an orbital trend.")
        st.markdown("NASA confirmed a reboost on **8 June at 14:00 UTC** to prepare for a Soyuz "
                    "landing and rendezvous. [NASA flight report]"
                    "(https://www.nasa.gov/blogs/stationreport/2016/06/08/iss-daily-summary-report-06-08-16/)")
        st.table(pd.DataFrame({
            "Date (UTC)": [f"2016-06-{day:02}" for day in range(6, 12)],
            "Median semi-major axis (km)": [
                6781.006783, 6780.980626, 6781.383463, 6781.683633, 6781.700583, 6781.687530,
            ],
        }).round(3))
    through = target.get("through_date")
    if target.get("queued_at"):
        experimental_progress(catalog_id)
    if records:
        latest = pd.Timestamp(records[-1]["epoch"]).strftime("%d %b %Y, %H:%M UTC")
        count = len({row["epoch"] for row in records})
        st.caption(f"{count:,} distinct epochs · Latest epoch {latest} · Latest source {records[-1]['providers']}")
    else:
        st.info("The provider returned no historical records for this catalog number." if through
                else "No orbital elements have been saved for this satellite yet.")
    with st.expander("Experimental data sources"):
        st.markdown("The plots use published mean orbital elements in the same format family as two-line elements (TLEs).")
        if public_mode():
            st.caption("Public mode collects current CelesTrak records. Space-Track history is available in credentialed mode.")
        elif through:
            st.caption(f"Historical import checked through {through} UTC.")
        st.caption("Space-Track data source: USSPACECOM via Space-Track.org.")
        provider_table(metadata)
    if not records:
        return
    display_range = experimental_range(records, catalog_id)
    if display_range is None:
        return
    start, end = (utc(bound.to_pydatetime()) for bound in display_range)
    selected = [row for row in records if start <= row["epoch"] < end]
    view = st.radio("Experimental view", ["Orbital elements", "Manoeuvre screening"],
                    horizontal=True, label_visibility="collapsed")
    if not selected:
        st.info("No saved orbital records fall in the selected date range.")
        return
    if view == "Orbital elements":
        history(selected[-1:], experiment_rows=selected)
    else:
        manoeuvres(records[-1:], experiment_rows=records, display_range=display_range)


@st.fragment(run_every=45)
def constellation_status(rendered_ids):
    try:
        metadata, rows = load("Overview")
    except sqlite3.OperationalError:
        st.warning("The data status is temporarily unavailable.")
        return
    data_status(metadata)
    if tuple(row["id"] for row in rows) != rendered_ids:
        if st.button("Show new orbital records"):
            st.rerun()


with st.sidebar:
    st.html(f'<div class="pulsar-brand">{DASHBOARD_NAME}</div>')
    sections = {
        "Xona": ("Overview", "Orbital history", "Formation", "Ground tracks & passes",
                 "Manoeuvre screening", "Data acquisition"),
        "Experimental": ("Experimental",),
    }
    requested_page = st.query_params.get("page", "Overview")
    page = st.session_state.get("dashboard_page", requested_page if requested_page in PAGES else "Overview")

    def navigate(key):
        st.session_state.dashboard_page = st.session_state[key]

    for section, pages in sections.items():
        key = f"navigation_{section}"
        st.session_state[key] = page if page in pages else None
        with st.expander(section, expanded=page in pages):
            st.radio(f"{section} pages", pages, index=None, key=key,
                     on_change=navigate, args=(key,), label_visibility="collapsed")
heading, description = PAGES[page]
st.html(f'<header class="pulsar-hero"><h1>{heading}</h1><p>{description}</p></header>')


def show():
    if hosted_credentials is not None and not private_host:
        st.error("Space-Track settings are incomplete. Add both user and password under [space_track] in Streamlit Secrets.")
    hosted = public_mode() or private_host
    if hosted and SNAPSHOT.exists():
        try:
            load_hosted_snapshot(database_path(), SNAPSHOT.stat().st_mtime_ns)
        except (OSError, sqlite3.Error, ValueError, KeyError):
            logging.exception("Could not load the public CelesTrak snapshot")
            st.warning("The saved CelesTrak snapshot is unavailable.")
    try:
        catalog_id = experimental_picker() if page == "Experimental" else EXPERIMENT_ID
        metadata, rows = load(page, catalog_id)
    except sqlite3.OperationalError:
        logging.exception("Could not read the orbital database")
        st.error("Could not read the orbital database. Try reloading the dashboard.")
        return
    if page == "Experimental":
        experimental(metadata, rows, catalog_id)
        return
    if page == "Data acquisition":
        data_status(metadata)
    else:
        constellation_status(tuple(row["id"] for row in rows))
    if not metadata.get("latest_epoch"):
        st.info("No orbital records have been acquired. " +
                ("The dashboard will show data once the background check saves its first records."
                 if hosted else "Start the acquisition worker to populate the database."))
    if page == "Overview":
        overview(metadata, frame(rows, add_freshness=True))
    elif page == "Orbital history":
        history(rows)
    elif page == "Formation":
        formation(frame(rows))
    elif page == "Ground tracks & passes":
        ground_tracks(rows)
    elif page == "Manoeuvre screening":
        manoeuvres(rows)
    else:
        status(metadata)


if (public_mode() or private_host) and os.getenv("XONA_EXTERNAL_WORKER") != "1":
    monitor_hosted_worker()
if page == "Data acquisition":
    st.fragment(show, run_every=45)()
else:
    show()
