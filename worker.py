"""The sole process allowed to issue orbital data requests."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sqlite3
import time
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import requests
from dotenv import load_dotenv

from snapshot import read_snapshot
from store import (EXPERIMENT_ID, EXPERIMENT_LAUNCH, ROOT, SATELLITES, database,
                   database_path, initialize, normalize, public_mode, save, save_experimental, utc)

SPACE = "https://www.space-track.org"
CELES = "https://celestrak.org/NORAD/elements/gp.php"
REQUEST_SPACING = {"Space-Track": 13, "CelesTrak": 4, "GitHub": 1}
PUBLISHED_SNAPSHOT = "https://raw.githubusercontent.com/KrishiTiwari/Xona_Dash/main/celestrak_snapshot.json"


class ProviderError(Exception):
    def __init__(self, status, delay=0):
        super().__init__(status)
        self.delay = delay


class RecordError(ValueError):
    """A diagnostic safe to store in the acquisition log."""


def checked(response):
    if response.status_code == 200:
        return response
    retry = response.headers.get("Retry-After", "")
    try:
        delay = float(retry) if retry.isdecimal() else (
            parsedate_to_datetime(retry).timestamp() - time.time() if retry else 0)
    except (ValueError, TypeError, OverflowError):
        delay = 0
    raise ProviderError(f"HTTP {response.status_code}", max(0, delay))


class SpaceTrack:
    def __init__(self, session, user, password):
        self.session = session
        self.user = user
        self.password = password
        self.authenticated = False

    def query(self, kind, predicates):
        if not self.authenticated:
            try:
                response = checked(self.session.post(
                    SPACE + "/ajaxauth/login", data={"identity": self.user, "password": self.password},
                    timeout=25, allow_redirects=False))
            except requests.RequestException as error:
                raise ProviderError(f"Space-Track login: {type(error).__name__}") from error
            except ProviderError as error:
                raise ProviderError(f"Space-Track login: {error}", error.delay) from error
            if "Failed" in response.text or not self.session.cookies:
                raise ProviderError("Authentication rejected", 3600)
            self.authenticated = True
            time.sleep(3)
        try:
            parts = [f"{key}/{quote(str(value), safe=',<>')}" for key, value in predicates.items()]
            url = f"{SPACE}/basicspacedata/query/class/{kind}/" + "/".join(parts) + "/format/json"
            payload = checked(self.session.get(url, timeout=45, allow_redirects=False)).json()
        except (ProviderError, requests.RequestException) as error:
            self.authenticated = False
            detail = str(error) if isinstance(error, ProviderError) else type(error).__name__
            raise ProviderError(f"Space-Track {kind} query: {detail}", getattr(error, "delay", 0)) from error
        if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
            raise ProviderError(f"Space-Track {kind} response did not contain a list of records")
        return payload


def acquire(db, key, interval, run, consume):
    provider = key.split(":")[0]
    now = time.time()
    db.execute("BEGIN IMMEDIATE")
    try:
        states = {row["key"]: row for row in db.execute(
            "SELECT * FROM provider_state WHERE key IN (?,?)", (key, provider))}
        if any(row["next"] > now or row["status"].startswith("Paused")
               for row in states.values()):
            db.commit()
            return
        previous = states.get(key)
        failures = previous["failures"] if previous else 0
        db.execute(
            """INSERT INTO provider_state (key,attempted,next,status) VALUES (?,?,?,'Running')
               ON CONFLICT(key) DO UPDATE SET attempted=excluded.attempted,
               next=excluded.next,status=excluded.status""", (key, utc(), now + interval))
        db.execute("""INSERT INTO provider_state (key,next,status) VALUES (?,?,'Ready')
                      ON CONFLICT(key) DO UPDATE SET next=excluded.next""",
                   (provider, now + REQUEST_SPACING[provider]))
        db.commit()
    except BaseException:
        db.rollback()
        raise
    try:
        incoming = run()
        with db:
            count = consume(incoming)
            db.execute("""UPDATE provider_state SET success=?,status=?,failures=0,added=?
                          WHERE key=?""", (utc(), "OK" if incoming else "No records", count, key))
            db.execute("INSERT INTO acquisition_log (key,time,status,added) VALUES (?,?,?,?)",
                       (key, utc(), "OK" if incoming else "No records", count))
    except (requests.RequestException, ProviderError, ValueError, KeyError, TypeError) as error:
        status = str(error) if isinstance(error, (ProviderError, RecordError)) else type(error).__name__
        delay = max(interval, min(86400, 900 * 2 ** min(failures, 7)),
                    getattr(error, "delay", 0))
        local_history_error = ":history:" in key and isinstance(error, RecordError)
        if local_history_error:
            delay = interval
        # Server failures and throttling need a cooldown, including Retry-After.
        permanent_http = re.fullmatch(r"HTTP (?:3\d\d|4\d\d)", status) and status != "HTTP 429"
        pause = provider == "CelesTrak" and permanent_http
        cooldown = time.time() + delay
        with db:
            db.execute("""UPDATE provider_state SET status=?,failures=failures+1,next=?,added=0
                          WHERE key=?""", (status, cooldown, key))
            if not local_history_error:
                db.execute("UPDATE provider_state SET next=?,status=? WHERE key=?",
                           (cooldown, f"Paused on {status}" if pause else "Cooldown", provider))
            db.execute("INSERT INTO acquisition_log (key,time,status,added) VALUES (?,?,?,0)",
                       (key, utc(), status))


def names_match(satellite, name):
    configured = SATELLITES.get(satellite)
    if not configured:
        return False
    name = re.sub(r"[\s_-]+", "", name.upper())
    aliases = {re.sub(r"[\s_-]+", "", alias.upper()) for alias in configured["aliases"]}
    return name in aliases


def catalog(db, rows):
    added = 0
    for row in rows:
        satellite = int(row["NORAD_CAT_ID"])
        name = row["SATNAME"]
        designator = row.get("INTLDES")
        status = "decayed" if row.get("DECAY") else "cataloged"
        if satellite in SATELLITES and names_match(satellite, name):
            db.execute("""UPDATE satellites SET verified=1,source=?,launch=COALESCE(?,launch),
                          designator=?,catalog_status=?,verified_at=? WHERE id=?""",
                       (SPACE + "/documentation", row.get("LAUNCH") or None, designator,
                        status, utc(), satellite))
        elif satellite not in SATELLITES and name.upper().startswith("PULSAR-"):
            added += db.execute(
                """INSERT OR IGNORE INTO satellites (id,name,role,launch,verified,source,
                   designator,catalog_status) VALUES (?,?,'candidate',?,0,?,?,?)""",
                (satellite, name, row.get("LAUNCH"), SPACE + "/documentation", designator, status)).rowcount
    return added


def ingest(db, rows, provider, expected, historical=False):
    records = []
    for raw in rows:
        try:
            satellite, epoch, omm = normalize(raw)
        except KeyError as error:
            raise RecordError(f"GP record missing required field {error.args[0]}") from error
        except (TypeError, ValueError) as error:
            raise RecordError("GP record contains invalid epoch, numeric elements or frame metadata") from error
        if satellite not in expected:
            raise RecordError("GP record returned a catalog number outside the request")
        name = raw.get("OBJECT_NAME") or ""
        known_name = names_match(satellite, name)
        if name and not known_name:
            registry = db.execute("SELECT verified,designator FROM satellites WHERE id=?",
                                  (satellite,)).fetchone()
            label = name.strip().upper()
            provisional_name = label == "TBA - TO BE ASSIGNED" or re.fullmatch(
                r"(?:[A-Z0-9-]+ )?OBJECT [A-Z0-9]+", label)
            if not (historical and provisional_name and registry["verified"] and registry["designator"]
                    and registry["designator"] == raw.get("OBJECT_ID")):
                raise RecordError(f"GP object name does not match configured aliases for NORAD {satellite}")
        if known_name and not historical:
            db.execute("""UPDATE satellites SET verified=1,source=COALESCE(source,?),
                          designator=COALESCE(?,designator),verified_at=?
                          WHERE id=?""", (provider, raw.get("OBJECT_ID"), utc(), satellite))
        records.append((raw, satellite, epoch, omm))
    return save(db, records, provider)


def celestrak(session, satellite):
    body = checked(session.get(CELES, params={"CATNR": satellite, "FORMAT": "CSV"},
                               timeout=25, allow_redirects=False)).text
    if body.strip().rstrip(".") in {"", "No GP data found"}:
        return []
    reader = csv.DictReader(io.StringIO(body))
    if not {"NORAD_CAT_ID", "EPOCH", "MEAN_MOTION"} <= set(reader.fieldnames or []):
        raise ValueError("Invalid CSV header")
    return list(reader)


def import_public_snapshot(db, rows=None):
    rows = read_snapshot() if rows is None else rows
    if not isinstance(rows, list):
        raise RecordError("Published CelesTrak snapshot must contain a list")
    if not rows:
        return 0
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    previous = db.execute("SELECT value FROM worker WHERE key='celestrak_snapshot_digest'").fetchone()
    if previous and previous["value"] == digest:
        return 0
    updated = max(utc(row["collected_at"]) for row in rows)
    saved = db.execute("SELECT value FROM worker WHERE key='celestrak_snapshot'").fetchone()
    with db:
        added = ingest(db, [row["elements"] for row in rows], "CelesTrak", SATELLITES)
        db.executemany("INSERT OR REPLACE INTO worker VALUES (?,?)",
                       [("celestrak_snapshot", max(updated, saved["value"]) if saved else updated),
                        ("celestrak_snapshot_digest", digest)])
    return added


def sync_published_snapshot(db, session):
    acquire(db, "GitHub:celestrak-snapshot", 900,
            lambda: checked(session.get(PUBLISHED_SNAPSHOT, timeout=(5, 15), allow_redirects=False)).json(),
            lambda rows: import_public_snapshot(db, rows))


def eligible(db, key):
    row = db.execute("SELECT next,status FROM provider_state WHERE key=?", (key,)).fetchone()
    return row is None or (row["next"] <= time.time() and not row["status"].startswith("Paused"))


def paced(db, key):
    row = db.execute("SELECT next FROM provider_state WHERE key=?", (key,)).fetchone()
    if row:
        remaining = row["next"] - time.time()
        if 0 < remaining <= REQUEST_SPACING[key] + 1:
            time.sleep(remaining)


def sync(db, space, public, discovery=False, interleave_experimental=False, check_celestrak=True):
    ids = ",".join(map(str, SATELLITES))
    if space:
        paced(db, "Space-Track")
        acquire(db, "Space-Track:current", 3600, lambda: space.query(
            "gp", {"NORAD_CAT_ID": ids, "DECAY_DATE": "null-val", "EPOCH": ">now-10"}),
                lambda rows: ingest(db, rows, "Space-Track", SATELLITES))
        if discovery and datetime.now(UTC).hour >= 17:
            for kind, predicates in (
                ("satcat", {"NORAD_CAT_ID": ids}),
                ("satcat_debut", {"SATNAME": "PULSAR~~", "DEBUT": ">now-1"}),
            ):
                paced(db, "Space-Track")
                acquire(db, f"Space-Track:{kind}", 86400,
                        lambda: space.query(kind, predicates),
                        lambda rows: catalog(db, rows))
    if not check_celestrak:
        return
    # Older workers persisted temporary provider failures as permanent pauses.
    with db:
        db.execute("""UPDATE provider_state SET status='Cooldown' WHERE key='CelesTrak'
                      AND (status GLOB 'Paused on HTTP 5[0-9][0-9]' OR status='Paused on HTTP 429')""")
    failed = {row["key"] for row in db.execute(
        "SELECT key FROM provider_state WHERE key LIKE 'CelesTrak:%' AND failures > 0"
    )}
    for satellite in sorted(SATELLITES, key=lambda item: f"CelesTrak:{item}" in failed):
        if interleave_experimental:
            process_experimental_request(db, space)
        paced(db, "CelesTrak")
        if not eligible(db, "CelesTrak"):
            break
        key = f"CelesTrak:{satellite}"
        if eligible(db, key):
            acquire(db, key, 7200, lambda: celestrak(public, satellite),
                    lambda rows: ingest(db, rows, "CelesTrak", {satellite}))


def manual_refresh(db, space, public, request_json, published_snapshot=False):
    """Run one rate-limited current-data check and store its outcome for the dashboard."""
    request = json.loads(request_json)
    last_log = db.execute("SELECT COALESCE(max(id),0) FROM acquisition_log").fetchone()[0]
    if published_snapshot:
        sync_published_snapshot(db, public)
        sync(db, space, public, check_celestrak=False)
    else:
        sync(db, space, public)
    attempts = db.execute("SELECT status,added FROM acquisition_log WHERE id>?", (last_log,)).fetchall()
    request["added"] = sum(row["added"] for row in attempts)
    request["failures"] = sum(row["status"] not in {"OK", "No records"} for row in attempts)
    if request["added"]:
        request["status"] = "saved"
    elif attempts:
        request["status"] = "failed" if request["failures"] == len(attempts) else "no_new"
    else:
        keys = ({"GitHub": ["GitHub:celestrak-snapshot"]} if published_snapshot
                else {"CelesTrak": [f"CelesTrak:{satellite}" for satellite in SATELLITES]})
        if space:
            keys["Space-Track"] = ["Space-Track:current"]
        states = {row["key"]: row for row in db.execute("SELECT key,next,status FROM provider_state")}
        eligible_times = []
        for provider, operations in keys.items():
            if provider in states and states[provider]["status"].startswith("Paused"):
                continue
            provider_next = states[provider]["next"] if provider in states else 0
            for operation in operations:
                row = states.get(operation)
                if not row or not row["status"].startswith("Paused"):
                    eligible_times.append(max(provider_next, row["next"] if row else 0))
        request["status"] = "cooldown" if eligible_times else "paused"
        if eligible_times:
            request["next"] = utc(datetime.fromtimestamp(min(eligible_times), UTC))
    with db:
        db.execute("UPDATE worker SET value=? WHERE key='manual_refresh' AND value=?",
                   (json.dumps(request), request_json))


def backup(db):
    target = database_path().with_name("xona-backup.sqlite3")
    with database(target) as destination:
        db.backup(destination)


def pending_history(db, through):
    targets = db.execute("""SELECT s.id,s.launch,c.through_date FROM satellites s
                            LEFT JOIN checkpoints c ON c.satellite=s.id
                            WHERE s.verified=1 AND s.launch IS NOT NULL""").fetchall()
    return [(satellite, date.fromisoformat(checkpoint or launch))
            for satellite, launch, checkpoint in targets
            if date.fromisoformat(checkpoint or launch) < through]


def history(db, space, through=None, interleave_experimental=False):
    if not space:
        return
    through = through or datetime.now(UTC).date()
    for satellite, start in pending_history(db, through):
        if interleave_experimental:
            process_experimental_request(db, space)
        if not eligible(db, f"Space-Track:history:{satellite}"):
            continue
        end = min(start + timedelta(days=30), through)
        window = (satellite, str(start), str(end))

        def fetch():
            existing = db.execute("""SELECT payload FROM history_downloads
                                     WHERE satellite=? AND start_date=? AND end_date=?""",
                                  window).fetchone()
            if existing:
                return json.loads(existing["payload"])
            rows = space.query("gp_history", {"NORAD_CAT_ID": satellite, "EPOCH": f"{start}--{end}"})
            with db:
                db.execute("INSERT INTO history_downloads VALUES (?,?,?,?)", (*window, json.dumps(rows)))
            return rows

        def consume(rows):
            count = ingest(db, rows, "Space-Track", {satellite}, historical=True)
            db.execute("""INSERT INTO checkpoints VALUES (?,?) ON CONFLICT(satellite)
                          DO UPDATE SET through_date=max(checkpoints.through_date, excluded.through_date)""",
                       (satellite, str(end)))
            db.execute("DELETE FROM history_downloads WHERE satellite=? AND start_date=? AND end_date=?",
                       window)
            return count
        paced(db, "Space-Track")
        acquire(db, f"Space-Track:history:{satellite}", REQUEST_SPACING["Space-Track"], fetch, consume)


def experimental_checkpoint(db, catalog_id=EXPERIMENT_ID):
    row = db.execute("SELECT through_date FROM experimental_targets WHERE satellite=?", (catalog_id,)).fetchone()
    value = row["through_date"] if row else None
    if value is None and catalog_id == EXPERIMENT_ID:
        value = EXPERIMENT_LAUNCH
    return date.fromisoformat(value) if value else None


def experimental_history(db, space, through, window_days=None, catalog_id=EXPERIMENT_ID):
    start = experimental_checkpoint(db, catalog_id)
    end = min(start + timedelta(days=window_days), through) if start and window_days else through
    if start and start >= end:
        return
    cache_key = f"experimental_download:{catalog_id}:{start}:{end if start else 'all'}"
    predicates = {"NORAD_CAT_ID": catalog_id}
    if start:
        predicates["EPOCH"] = f"{start}--{end}"

    def fetch():
        staged = db.execute("SELECT value FROM worker WHERE key=?", (cache_key,)).fetchone()
        if staged:
            return json.loads(staged["value"])
        rows = space.query("gp_history", predicates)
        with db:
            db.execute("INSERT OR REPLACE INTO worker VALUES (?,?)", (cache_key, json.dumps(rows)))
        return rows

    def consume(rows):
        count = save_experimental(db, rows, "Space-Track", catalog_id)
        name = max(rows, key=lambda row: utc(row["EPOCH"])).get("OBJECT_NAME") if rows else None
        name = " ".join(name.split())[:100] if isinstance(name, str) else None
        db.execute("""UPDATE experimental_targets SET through_date=?,name=COALESCE(?,name)
                      WHERE satellite=?""",
                   (str(end), name if catalog_id != EXPERIMENT_ID else None, catalog_id))
        db.execute("DELETE FROM worker WHERE key=?", (cache_key,))
        return count

    paced(db, "Space-Track")
    acquire(db, f"Space-Track:experimental:{catalog_id}:history",
            REQUEST_SPACING["Space-Track"], fetch, consume)


def pending_experimental_catalog(db):
    target = db.execute("""SELECT satellite FROM experimental_targets
                           WHERE queued_at IS NOT NULL ORDER BY queued_at, satellite LIMIT 1""").fetchone()
    return target["satellite"] if target else None


def process_experimental_request(db, space):
    if not space:
        return
    catalog_id = pending_experimental_catalog(db)
    if catalog_id is None:
        return
    through = datetime.now(UTC).date()
    experimental_history(db, space, through, catalog_id=catalog_id)
    checkpoint = experimental_checkpoint(db, catalog_id)
    if checkpoint and checkpoint >= through:
        with db:
            db.execute("UPDATE experimental_targets SET queued_at=NULL WHERE satellite=?", (catalog_id,))


def wait_for_acquisition_work(db, space):
    deadline = time.monotonic() + 30
    while (remaining := deadline - time.monotonic()) > 0:
        if space and eligible(db, "Space-Track"):
            catalog_id = pending_experimental_catalog(db)
            if catalog_id is not None and eligible(db, f"Space-Track:experimental:{catalog_id}:history"):
                return
        time.sleep(min(1, remaining))


def sync_experimental(db, space, public):
    if space:
        paced(db, "Space-Track")
        acquire(db, f"Space-Track:experimental:{EXPERIMENT_ID}:current", 3600,
                lambda: space.query("gp", {"NORAD_CAT_ID": EXPERIMENT_ID, "EPOCH": ">now-10"}),
                lambda rows: save_experimental(db, rows, "Space-Track"))
        experimental_history(db, space, datetime.now(UTC).date(), window_days=30)
    paced(db, "CelesTrak")
    acquire(db, f"CelesTrak:experimental:{EXPERIMENT_ID}:current", 7200,
            lambda: celestrak(public, EXPERIMENT_ID),
            lambda rows: save_experimental(db, rows, "CelesTrak"))


def backfill(db, space):
    """Import all outstanding windows up to the start of the current UTC day."""
    through = datetime.now(UTC).date()
    while remaining := pending_history(db, through):
        history(db, space, through)
        pending = pending_history(db, through)
        if not pending:
            break
        with db:
            db.execute("INSERT OR REPLACE INTO worker VALUES ('heartbeat',?)", (utc(),))
        if pending == remaining:
            staged = {row["satellite"] for row in db.execute("SELECT satellite FROM history_downloads")}
            retry_ids = [satellite for satellite, _ in pending if satellite not in staged]
            if not retry_ids:
                print("Backfill has a downloaded window awaiting validation. See the acquisition log.")
                return False
            # Ordinary request spacing can delay the next pass.
            keys = {"Space-Track", *(f"Space-Track:history:{satellite}" for satellite in retry_ids)}
            now = time.time()
            waits = {row["key"]: row["next"] - now for row in db.execute(
                "SELECT key,next,status FROM provider_state") if row["key"] in keys}
            provider_wait = waits.get("Space-Track", 0)
            next_attempt = max(provider_wait, min(
                waits.get(f"Space-Track:history:{satellite}", 0) for satellite in retry_ids))
            if not 0 < next_attempt <= REQUEST_SPACING["Space-Track"]:
                print("Backfill paused. See the acquisition log and rerun after the provider cooldown.")
                return False
            time.sleep(next_attempt)
    print(f"Historical checkpoints are complete through {through} 00:00 UTC.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("sync", "history", "loop", "discover", "backup", "refresh", "experimental",
                 "experimental-history"):
        mode.add_argument(f"--{flag}", action="store_true")
    mode.add_argument("--resume-celestrak", action="store_true",
                      help="Clear a provider pause after reviewing the HTTP error")
    args = parser.parse_args()
    hosted = public_mode()
    published_snapshot = os.getenv("XONA_FETCH_PUBLISHED_SNAPSHOT") == "1"
    if not hosted:
        load_dotenv(ROOT / ".env")
    user, password = (None, None) if hosted else (
        os.getenv("SPACETRACK_USER"), os.getenv("SPACETRACK_PASSWORD"))
    if args.backup:
        with database() as db:
            initialize(db)
            backup(db)
        return
    with database() as db, database(database_path().with_suffix(".worker-lock.sqlite3")) as lock:
        lock.execute("PRAGMA busy_timeout=0")
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            parser.exit(1, "Another acquisition worker holds the database lock.\n")
        initialize(db)
        if args.resume_celestrak:
            with db:
                db.execute("UPDATE provider_state SET status='Cooldown' WHERE key='CelesTrak'")
            return
        with requests.Session() as private, requests.Session() as public:
            space = SpaceTrack(private, user, password) if user and password else None
            if not space and not hosted:
                print("Space-Track credentials missing. CelesTrak remains available.")
            if args.history and not space:
                parser.exit(1, "Historical import requires Space-Track credentials.\n")
            if args.experimental_history:
                if not space:
                    parser.exit(1, "Experimental history requires Space-Track credentials.\n")
                through = datetime.now(UTC).date()
                experimental_history(db, space, through)
                if experimental_checkpoint(db) < through:
                    state = db.execute("SELECT status FROM provider_state WHERE key=?",
                                       (f"Space-Track:experimental:{EXPERIMENT_ID}:history",)).fetchone()
                    detail = state["status"] if state else "provider cooldown"
                    parser.exit(1, f"EOSSAT1 import incomplete: {detail}.\n")
                print(f"EOSSAT1 history checked through {through} 00:00 UTC.")
                return
            if args.experimental:
                sync_experimental(db, space, public)
                return
            while True:
                with db:
                    db.executemany("INSERT OR REPLACE INTO worker VALUES (?,?)",
                                   [("heartbeat", utc()), ("space_configured", str(bool(space)))])
                request = db.execute("SELECT value FROM worker WHERE key='manual_refresh'").fetchone()
                if (not hosted and (args.refresh or args.loop) and request
                        and json.loads(request["value"])["status"] == "pending"):
                    manual_refresh(db, space, public, request["value"], published_snapshot)
                elif args.sync or args.loop or args.discover:
                    if published_snapshot:
                        sync_published_snapshot(db, public)
                    if args.loop:
                        process_experimental_request(db, space)
                    sync(db, space, public, discovery=True, interleave_experimental=args.loop,
                         check_celestrak=not published_snapshot)
                if args.history:
                    if not backfill(db, space):
                        parser.exit(1)
                if args.loop:
                    history(db, space, interleave_experimental=True)
                    sync_experimental(db, space, public)
                if not args.loop:
                    break
                wait_for_acquisition_work(db, space)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
