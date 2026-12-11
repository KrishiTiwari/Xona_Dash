"""Export and restore tracked Space-Track GP history and its import checkpoints."""
import argparse
import gzip
import io
import json
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path

from snapshot import PUBLIC_FIELDS
from store import SATELLITES, normalize, save

MAX_ARCHIVE_BYTES = 12_000_000
MAX_RECORDS = 25_000
ALLOWED_FIELDS = frozenset(PUBLIC_FIELDS)


def export_history(db, output):
    records = [
        {key: raw[key] for key in PUBLIC_FIELDS if key in raw}
        for satellite, payload in db.execute(
            """SELECT e.satellite, p.raw FROM provenance p
               JOIN elements e ON e.id=p.element
               WHERE p.provider='Space-Track' ORDER BY e.epoch, e.id"""
        )
        if satellite in SATELLITES
        for raw in [json.loads(payload)]
    ]
    checkpoints = dict(db.execute("SELECT satellite,through_date FROM checkpoints"))
    archive = {"version": 1, "records": records,
               "checkpoints": {satellite: checkpoints[satellite]
                               for satellite in SATELLITES if satellite in checkpoints}}
    with gzip.open(output, "wt", encoding="utf-8") as stream:
        json.dump(archive, stream, separators=(",", ":"))
    return len(records)


def restore_history(db, archive_bytes):
    with gzip.GzipFile(fileobj=io.BytesIO(archive_bytes)) as stream:
        payload = stream.read(MAX_ARCHIVE_BYTES + 1)
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("The uncompressed archive is too large.")
    archive = json.loads(payload)
    if archive["version"] != 1 or not 0 < len(archive["records"]) <= MAX_RECORDS:
        raise ValueError("Unsupported history archive or record count.")
    records = []
    covered = set()
    for raw in archive["records"]:
        if not set(raw) <= ALLOWED_FIELDS:
            raise ValueError("The archive contains unsupported fields.")
        satellite, epoch, omm = normalize(raw)
        if satellite not in SATELLITES:
            raise ValueError("The archive contains an untracked satellite.")
        covered.add(satellite)
        records.append((raw, satellite, epoch, omm))
    checkpoints = []
    today = datetime.now(UTC).date()
    for catalog_id, through in archive["checkpoints"].items():
        satellite = int(catalog_id)
        if satellite not in covered:
            raise ValueError("The archive contains a checkpoint without records.")
        launch = date.fromisoformat(SATELLITES[satellite]["launch"])
        if not launch <= date.fromisoformat(through) <= today:
            raise ValueError("The archive contains an invalid checkpoint.")
        checkpoints.append((satellite, through))
    with db:
        save(db, records, "Space-Track")
        db.executemany(
            """INSERT INTO checkpoints VALUES (?,?)
               ON CONFLICT(satellite) DO UPDATE SET
               through_date=max(checkpoints.through_date, excluded.through_date)""",
            checkpoints,
        )
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    uri = args.database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        count = export_history(db, args.archive)
    print(f"Exported {count} Space-Track GP records to {args.archive}.")


if __name__ == "__main__":
    main()
