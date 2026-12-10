# Xona Pulsar Monitor

A dashboard for tracking the orbits of Xona’s Pulsar satellites and exploring their predicted visibility and navigation geometry.

## Features

- **Constellation overview** shows the tracked satellites, their latest orbital records, and when the data was last checked.
- **Orbital history and formation** show changes in altitude, inclination, and orbital plane orientation.
- **Ground tracks and passes** show predicted satellite paths, 3D orbits, and passes for a selected observer.
- **Coverage and DOP** estimate how many satellites are visible and how their geometry affects positioning. The dashboard can search for example locations where at least four satellites are visible.
- **Manoeuvre screening** flags changes in orbital history and labels cases with sparse data as low confidence.

## Run locally

With Python installed, open PowerShell in the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start.ps1
```

Open [localhost:8501](http://127.0.0.1:8501). The launcher starts the dashboard and the data worker. Press Ctrl+C to stop both.

## Data sources

CelesTrak supplies current orbital elements without credentials. To enable historical imports from Space-Track, copy `.env.example` to `.env` and enter your credentials there. The worker stores orbital records in a local SQLite database. The dashboard shows the orbital epoch and the time of the last successful provider check separately. [CelesTrak GP data](https://celestrak.org/NORAD/documentation/gp-data-formats.php) · [Space-Track API](https://www.space-track.org/documentation)

Ground tracks, passes, and DOP are predictions based on catalog orbital elements. Manoeuvre flags identify candidates for review.

The hosted dashboard can fall back to the latest saved CelesTrak record per spacecraft. **Snapshot updated** shows when the newest saved record was collected. The **Update CelesTrak snapshot** GitHub workflow runs every two hours and preserves saved records if a fetch fails. To export the latest CelesTrak records from an existing local database, run `python snapshot.py data/xona.sqlite3`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
