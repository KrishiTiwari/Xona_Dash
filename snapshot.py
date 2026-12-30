"""Publish a rolling archive of CelesTrak records for the configured spacecraft."""
import argparse
import json
import sqlite3
import sys
from contextlib import closing
from collections import defaultdict
from pathlib import Path

from store import FIELDS, ROOT, SATELLITES, database, initialize, normalize

SNAPSHOT = ROOT / "celestrak_snapshot.json"
MAX_EPOCHS = 90
PUBLIC_FIELDS = (*FIELDS, "NORAD_CAT_ID", "EPOCH", "OBJECT_NAME", "OBJECT_ID")


def read_snapshot(path=SNAPSHOT):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def publish_snapshot(db, path=SNAPSHOT):
    existing = read_snapshot(path)
    by_satellite = defaultdict(dict)
    for row in existing:
        satellite, epoch, _ = normalize(row["elements"])
        if satellite in SATELLITES:
            by_satellite[satellite][epoch] = row
    records = db.execute(
        """SELECT e.satellite, e.epoch, p.ingested, p.raw FROM elements e
           JOIN provenance p ON p.element = e.id AND p.provider = 'CelesTrak'
           ORDER BY e.epoch, p.ingested, e.id"""
    )
    for satellite, epoch, ingested, raw in records:
        if satellite not in SATELLITES:
            continue
        previous = by_satellite[satellite].get(epoch)
        source = json.loads(raw)
        elements = {key: source[key] for key in PUBLIC_FIELDS if key in source}
        normalize(elements)
        if previous is None or (previous["elements"] != elements and ingested > previous["collected_at"]):
            by_satellite[satellite][epoch] = {"collected_at": ingested, "elements": elements}
    snapshot = [
        epochs[epoch] for _, epochs in sorted(by_satellite.items())
        for epoch in sorted(epochs)[-MAX_EPOCHS:]
    ]
    if snapshot != existing:
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
        pending.replace(path)
    return len(snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("--refresh", action="store_true", help="Check CelesTrak before exporting")
    args = parser.parse_args()
    if args.refresh:
        from requests import Session
        from worker import sync

        with database(args.db) as db, Session() as session:
            initialize(db)
            last_log = db.execute("SELECT COALESCE(max(id), 0) FROM acquisition_log").fetchone()[0]
            sync(db, None, session)
            print(f"Snapshot contains {publish_snapshot(db)} orbital records.")
            for row in db.execute("""SELECT key,status,failures FROM provider_state
                                     WHERE key='CelesTrak' OR key LIKE 'CelesTrak:%'
                                     ORDER BY key"""):
                print(f"{row['key']}: {row['status']}")
            attempts = db.execute("SELECT key,status FROM acquisition_log WHERE id>? ORDER BY id",
                                  (last_log,)).fetchall()
            if not attempts:
                print("No CelesTrak requests were due or the provider is paused. Existing records were retained.")
            failures = [row for row in attempts if row["status"] not in {"OK", "No records"}]
            for row in failures:
                print(f"CelesTrak request failed this run ({row['key']}): {row['status']}. "
                      "Existing records were retained.", file=sys.stderr)
            if failures:
                return 1
    else:
        uri = args.db.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            print(f"Snapshot contains {publish_snapshot(db)} orbital records.")


if __name__ == "__main__":
    raise SystemExit(main())
