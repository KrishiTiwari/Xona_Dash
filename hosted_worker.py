"""Keep the hosted acquisition subprocess running across Streamlit reruns."""
import atexit
import logging
import os
import subprocess
import sys
from threading import Lock
from time import monotonic


class HostedWorker:
    def __init__(self, root, database):
        self.root = root
        self.database = database
        self.process = None
        self.next_start = 0
        self.lock = Lock()
        atexit.register(self.stop)

    def ensure_running(self):
        with self.lock:
            if self.process is not None:
                exit_code = self.process.poll()
                if exit_code is None:
                    return True
                logging.warning("Hosted acquisition worker exited with status %s", exit_code)
                self.process = None
            now = monotonic()
            if now < self.next_start:
                return False
            self.next_start = now + 30
            try:
                self.process = subprocess.Popen(
                    [sys.executable, "-u", str(self.root / "worker.py"), "--loop"],
                    cwd=self.root,
                    env={**os.environ, "XONA_DB": str(self.database),
                         "XONA_FETCH_PUBLISHED_SNAPSHOT": "1"},
                )
            except OSError:
                logging.exception("Could not start the hosted acquisition worker")
                return False
            return True

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
