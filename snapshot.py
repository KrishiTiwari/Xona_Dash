"""Publish only the newest CelesTrak orbital record for each configured spacecraft."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from store import FIELDS, ROOT, SATELLITES, database, initialize, normalize

SNAPSHOT = ROOT / "celestrak_snapshot.json"
PUBLIC_FIELDS = (*FIELDS, "NORAD_CAT_ID", "EPOCH", "OBJECT_NAME", "OBJECT_ID")


def read_snapshot(path=SNAPSHOT):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def publish_snapshot(db, path=SNAPSHOT):
    existing = read_snapshot(path)
    by_satellite = {int(row["elements"]["NORAD_CAT_ID"]): row for row in existing}
    records = db.execute(
        """SELECT e.satellite, e.epoch, p.ingested, p.raw FROM elements e
           JOIN provenance p ON p.element = e.id AND p.provider = 'CelesTrak'
           ORDER BY e.epoch, p.ingested, e.id"""
    )
    for satellite, epoch, ingested, raw in records:
        if satellite not in SATELLITES:
            continue
        previous = by_satellite.get(satellite)
        if previous and normalize(previous["elements"])[1] >= epoch:
            continue
        source = json.loads(raw)
        elements = {key: source[key] for key in PUBLIC_FIELDS if key in source}
        normalize(elements)
        by_satellite[satellite] = {"collected_at": ingested, "elements": elements}
    snapshot = [by_satellite[satellite] for satellite in sorted(by_satellite)]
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
            sync(db, None, session)
            print(f"Snapshot contains {publish_snapshot(db)} spacecraft.")
            for row in db.execute("SELECT key,status FROM provider_state ORDER BY key"):
                print(f"{row['key']}: {row['status']}")
    else:
        uri = args.db.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            print(f"Snapshot contains {publish_snapshot(db)} spacecraft.")


if __name__ == "__main__":
    main()
