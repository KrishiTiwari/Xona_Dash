# Xona Pulsar Monitor

The dashboard reads stored orbital records every 45 seconds. A background worker checks the data providers and saves new records as they become available.

## Publish a public dashboard

1. Push the project files to your GitHub repository. Keep your local `.env`, SQLite data and backups, and dependency folders out of the commit. `.env.example` contains empty placeholders.
2. Create an app in Streamlit Community Cloud, select your repository and branch, and use `app.py` as the entry point. Select Python 3.12.
3. In **Advanced settings → Secrets**, set the public deployment flag, then deploy.

   ```toml
   XONA_PUBLIC = "1"
   ```

4. Open the assigned `.streamlit.app` link. The first session starts the CelesTrak worker. The dashboard shows when records were saved and when the provider last responded. History builds from records collected by that deployment.

The public mode uses `data/xona-public.sqlite3` and automatically checks current CelesTrak records on a two-hour schedule per spacecraft, subject to provider availability. Public visitors can browse the data and run coverage calculations. Keep Space-Track credentials and its imported history in your local setup.

Community Cloud can hibernate after inactivity. For a continuously available link with persistent history, deploy the Docker image on an always-on host, attach a writable volume at `/app/data`, and use the host’s HTTPS endpoint. The container starts acquisition when it boots.

```sh
docker build -t xona-pulsar .
docker run --init --restart unless-stopped -d --name xona-pulsar -p 127.0.0.1:8501:8501 -v xona-public-data:/app/data xona-pulsar
```

The Docker example binds to loopback for an HTTPS reverse proxy on the same host. Use a single app instance per SQLite volume. With the restart policy above, the container restarts if either process exits. Provider request errors and pauses appear on **Data acquisition**.

See [Streamlit Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app), [Community Cloud app hibernation](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#app-hibernation), and the [CelesTrak usage policy](https://celestrak.org/usage-policy.php).

## Windows setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
./start.ps1
```

To use Space-Track, fill in the local .env before starting. CelesTrak current data can be used without credentials. Visit [the local dashboard](http://127.0.0.1:8501). Ctrl+C stops the dashboard and its launcher cleans up the worker. You can also run either process separately.

If the workspace already has dependencies installed in `.deps`, `./start.ps1` can use those directly. It prefers a populated virtual environment when one is available.

```powershell
.\.venv\Scripts\python.exe worker.py --sync
.\.venv\Scripts\python.exe worker.py --history
.\.venv\Scripts\python.exe worker.py --loop
.\.venv\Scripts\python.exe worker.py --backup
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1
.\.venv\Scripts\python.exe -m pytest -q
```

Run worker commands separately. Continuous mode checks every 30 seconds and advances history in 30-day windows. After reviewing a CelesTrak HTTP error, stop the worker, run `worker.py --resume-celestrak`, then restart it. Existing cooldowns still apply. On Linux use `.venv/bin/python` in separate terminals. The database defaults to `data/xona.sqlite3` and can be overridden with `XONA_DB`.

## Sources and interpretation

- CelesTrak supports the 64541 Pulsar-0 association. Public SATCAT and GCAT agree with the six Bandwagon-5 catalog associations and October 20, 2026 launch date. Mission roles follow the brief and Xona's description of the two groups. Supplemental Bandwagon IDs belong to a separate product. [Public SATCAT](https://www.satcat.com/?owner=XONA&pageNo=1&sortDirection=DESC&sortType=satcatEntry.LAUNCH) · [GCAT](https://www.planet4589.org/space/gcat/data/cat/psatcat100k.html) · [Xona](https://www.xonaspace.com/news/pulsars-first-deployment) · [Bandwagon-5 SupGP](https://celestrak.org/norad/elements/supplemental/table.php?FILE=bandwagon-5&FORMAT=csv)
- The overview uses the 258-satellite ITU reference as the deployment denominator. Xona describes about 300 satellites on its product page. The FCC notice records a partial grant and partial deferral. [ITU profile](https://www.itu.int/dms_pubrec/itu-r/rec/m/R-REC-M.1787-6-202602-I%21%21PDF-E.pdf#page=66) · [Xona product page](https://www.xonaspace.com/pulsar) · [FCC notice](https://docs.fcc.gov/public/attachments/DA-26-825A1.pdf#page=2)
- [Space-Track API](https://www.space-track.org/documentation) · [CelesTrak usage policy](https://celestrak.org/usage-policy.php) · [CelesTrak GP format](https://celestrak.org/NORAD/documentation/gp-data-formats.php)

Epochs and ingestion timestamps use UTC. Semi-major axis and mean-element altitudes use the Keplerian approximation and WGS-72 constants (398600.8 km³/s² and a 6378.135 km equatorial radius). J2 drift is the first-order secular estimate for fixed elements. Feed agreement may reflect common source tracking data. Catalog identity does not establish payload status or service availability.

## Implementation status

- The overview, history, formation and acquisition pages work from the local database. Formation currently shows first-order J2 projections and pairwise plane angles, RAAN differences and drift differences.
- Authenticated Space-Track GP history was imported for all seven verified spacecraft. `--history` advances the local checkpoints in 30-day windows through the start of the current UTC day. A downloaded window is retained locally if validation fails so it can be reprocessed without making the same provider request. Continuous mode also advances the checkpoints.
- Overview and Formation query the newest stored record per spacecraft. Orbital history applies spacecraft and date filters in SQLite and caches calculated values for matching records.
- Ground tracks & passes uses stored elements to project one satellite from the current UTC time or the element epoch. Set observer coordinates and an elevation threshold to see pass times, peak elevation, and range. SGP4 is sampled at 30-second intervals. The Earth-fixed rotation uses GMST82 with UTC in place of UT1 and omits polar motion. [TEME transformation reference](https://www.celestrak.org/publications/aiaa/2006-6753/AIAA-2006-6753.pdf#page=32)
- Manoeuvre screening uses semi-major-axis and inclination series from stored GP history. A centered five-observation median is differenced and screened by a modified MAD score. A gap splits the series, and segments with fewer than eight usable differences stay unscored. Cadences over 24 hours carry a low-confidence label. Candidates are inferred from orbital elements and have approximate epoch brackets. [Modified z-score method](https://itl.nist.gov/div898/handbook/eda/section3/eda35h.htm)
- The manoeuvre page groups consecutive flags in the same direction and compares the two SGP4 orbit estimates at the later epoch. Unusual mismatches are flagged against at least eight unflagged intervals with similar observation spacing. The orbit check uses the same catalog records as the trend screen.
- The ground-track page shows predicted visible spacecraft and position DOP for the selected observer and window. It starts with verified production spacecraft, with an option to include test spacecraft. Fewer than four visible spacecraft or poorly conditioned geometry leave DOP unavailable.
- Find DOP locations samples the window every minute and refines locations on a geographic grid. The results list example coordinates, times, visible counts, and PDOP. Coverage at this observer shows the number of predicted passes and fraction of the window above the elevation cutoff per spacecraft.
- Fetch latest data requests a one-time current-data check through the acquisition worker. The dashboard shows stored records during the check and reports the result alongside the record timestamp. Provider cooldowns apply to manual checks.
- Advanced formation and phasing, wider PNT coverage analysis, external intelligence, and daily reporting remain pending.
