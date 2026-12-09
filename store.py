"""SQLite storage and GP normalization shared by the worker and dashboard."""
import hashlib
import json
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLIC_DATABASE = ROOT / "data" / "xona-public.sqlite3"
SATELLITES = {s["id"]: s for s in json.loads((ROOT / "satellites.json").read_text())}
FIELDS = ("MEAN_MOTION", "ECCENTRICITY", "INCLINATION", "RA_OF_ASC_NODE",
          "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR", "MEAN_MOTION_DOT",
          "MEAN_MOTION_DDOT")
SCHEMA = """
CREATE TABLE IF NOT EXISTS satellites (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL,
    launch TEXT, verified INTEGER NOT NULL, source TEXT, designator TEXT,
    catalog_status TEXT, verified_at TEXT
);
CREATE TABLE IF NOT EXISTS elements (
    id INTEGER PRIMARY KEY, satellite INTEGER NOT NULL REFERENCES satellites(id),
    epoch TEXT NOT NULL, checksum TEXT NOT NULL, omm TEXT NOT NULL,
    UNIQUE (satellite, epoch, checksum)
);
CREATE TABLE IF NOT EXISTS provenance (
    element INTEGER NOT NULL REFERENCES elements(id), provider TEXT NOT NULL,
    ingested TEXT NOT NULL, raw TEXT NOT NULL, PRIMARY KEY (element, provider)
);
CREATE TABLE IF NOT EXISTS provider_state (
    key TEXT PRIMARY KEY, attempted TEXT, success TEXT, next REAL NOT NULL,
    status TEXT NOT NULL, failures INTEGER NOT NULL DEFAULT 0, added INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS acquisition_log (
    id INTEGER PRIMARY KEY, key TEXT, time TEXT, status TEXT, added INTEGER
);
CREATE TABLE IF NOT EXISTS checkpoints (
    satellite INTEGER PRIMARY KEY REFERENCES satellites(id), through_date TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS history_downloads (
    satellite INTEGER NOT NULL REFERENCES satellites(id), start_date TEXT NOT NULL,
    end_date TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY (satellite, start_date, end_date)
);
CREATE TABLE IF NOT EXISTS worker (key TEXT PRIMARY KEY, value TEXT NOT NULL);
PRAGMA user_version=2;
"""


def utc(value=None):
    value = value or datetime.now(UTC)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (value.replace(tzinfo=UTC) if value.tzinfo is None else
            value.astimezone(UTC)).isoformat(timespec="microseconds")


def public_mode():
    return os.getenv("XONA_PUBLIC") == "1"


def database_path():
    if public_mode():
        return PUBLIC_DATABASE
    return Path(os.environ.get("XONA_DB", ROOT / "data" / "xona.sqlite3")).resolve()


@contextmanager
def database(path=None):
    path = Path(path or database_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        yield connection
    finally:
        connection.close()


def initialize(db):
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    with db:
        db.executemany(
            """INSERT INTO satellites (id,name,role,launch,verified,source)
               VALUES (?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
               name=excluded.name, role=excluded.role,
               verified=max(satellites.verified,excluded.verified),
               source=COALESCE(satellites.source,excluded.source)""",
            [(s["id"], s["name"], s["role"], s.get("launch"),
              bool(s.get("verified")), s.get("source")) for s in SATELLITES.values()],
        )


def normalize(raw):
    satellite = int(raw["NORAD_CAT_ID"])
    if satellite <= 0:
        raise ValueError("Invalid catalog number")
    if not raw["EPOCH"]:
        raise ValueError("Missing GP epoch")
    epoch = utc(raw["EPOCH"])
    values = {key: float(raw[key]) for key in FIELDS}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Non-finite orbital value")
    if not (values["MEAN_MOTION"] > 0 and 0 <= values["ECCENTRICITY"] < 1
            and 0 <= values["INCLINATION"] <= 180):
        raise ValueError("Invalid orbital element range")
    if any(not 0 <= values[key] < 360 for key in FIELDS[3:6]):
        raise ValueError("Invalid orbital angle")
    for key, expected in {"REF_FRAME": "TEME", "TIME_SYSTEM": "UTC",
                          "CENTER_NAME": "EARTH", "MEAN_ELEMENT_THEORY": "SGP4"}.items():
        if (raw.get(key) or expected).upper() != expected:
            raise ValueError(f"Unsupported {key}")
        values[key] = expected
    return satellite, epoch, values


def save(db, records, provider):
    added = 0
    for raw, satellite, epoch, omm in records:
        data = json.dumps(omm, sort_keys=True)
        checksum = hashlib.sha256(data.encode()).hexdigest()
        cursor = db.execute("INSERT OR IGNORE INTO elements (satellite,epoch,checksum,omm)"
                            " VALUES (?,?,?,?)", (satellite, epoch, checksum, data))
        added += cursor.rowcount
        key = db.execute("SELECT id FROM elements WHERE satellite=? AND epoch=? AND checksum=?",
                         (satellite, epoch, checksum)).fetchone()[0]
        db.execute("""INSERT INTO provenance VALUES (?,?,?,?) ON CONFLICT(element,provider)
                      DO UPDATE SET raw=excluded.raw WHERE provenance.raw<>excluded.raw""",
                   (key, provider, utc(), json.dumps(raw, sort_keys=True)))
    return added
