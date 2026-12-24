"""Publish a compact snapshot of GFZ daily geomagnetic and solar measurements."""
import csv
from datetime import date, datetime, UTC
from io import StringIO
from pathlib import Path

import requests

ARCHIVE = Path(__file__).with_name("space_weather.csv")
GFZ_DATA_URL = "https://kp.gfz.de/fileadmin/files_for_gfz_cms/Kp_ap_Ap_SN_F107_since_1932.txt"
GFZ_CITATION_URL = "https://doi.org/10.5880/Kp.0001"


def build_snapshot(text, today):
    """Keep only complete UTC Kp days and retain blanks for missing metrics."""
    rows = []
    previous = None
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 28:
            raise ValueError("Unexpected GFZ archive row format")
        day = date(*map(int, fields[:3]))
        if previous is not None and day <= previous:
            raise ValueError("GFZ dates must be unique and in order")
        previous = day
        kp = list(map(float, fields[7:15]))
        if day >= today or not all(0 <= value <= 9 for value in kp):
            continue
        ap, flux = int(fields[23]), float(fields[25])
        rows.append((day, max(kp), ap if ap >= 0 else "", flux if flux > 0 else ""))

    if len(rows) < 30_000 or (today - rows[-1][0]).days > 7:
        raise ValueError("GFZ archive is incomplete or stale")
    output = StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["Date", "Peak Kp", "Mean Ap", "Mean F10.7 (sfu)"])
    writer.writerows(rows)
    return output.getvalue(), rows[-1][0]


def refresh_snapshot(path=ARCHIVE):
    response = requests.get(GFZ_DATA_URL, timeout=(5, 30))
    response.raise_for_status()
    content, latest = build_snapshot(response.text, datetime.now(UTC).date())
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if latest < date.fromisoformat(existing.splitlines()[-1].split(",")[0]):
            raise ValueError("GFZ archive ends before the existing snapshot")
        if existing == content:
            return latest
    pending = path.with_suffix(".tmp")
    pending.write_text(content, encoding="utf-8", newline="\n")
    pending.replace(path)
    return latest


if __name__ == "__main__":
    print(f"GFZ space-weather snapshot through {refresh_snapshot()} UTC")
