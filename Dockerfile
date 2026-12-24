FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 XONA_PUBLIC=1 XONA_EXTERNAL_WORKER=1 XONA_FETCH_PUBLISHED_SNAPSHOT=1
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py coverage_search.py ground.py history_archive.py hosted_worker.py manoeuvres.py orbit.py snapshot.py store.py worker.py ./
COPY drag_evidence.py space_weather.py space_weather.csv ./
COPY reference.json satellites.json celestrak_snapshot.json ./
COPY .streamlit/config.toml .streamlit/dashboard.css .streamlit/
EXPOSE 8501
CMD ["bash", "-c", "python worker.py --loop & python -m streamlit run app.py --server.address=0.0.0.0 & wait -n; exit 1"]
