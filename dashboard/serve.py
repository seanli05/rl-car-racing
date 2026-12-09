"""Serve the dashboard: .venv/bin/python -m dashboard.serve, then open http://localhost:8000

/api/runs re-reads evals/ on every request (dashboard/data.py), so a finished rollout shows up on
the next refresh; the page also re-checks when its tab regains focus. On start, a background thread
records the seed-0 clip of any run that lacks one (dashboard/record.py: backfill).
"""

import argparse
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from dashboard.data import EVALS_DIR, GIF_NAME, clean, load_all, run_dir

STATIC = Path(__file__).parent
status = {"recording": None, "log": []}  # backfill progress, shown in the page footer


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/runs":
            data = load_all()
            data["status"] = status
            body = json.dumps(clean(data), allow_nan=False, default=str).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path.startswith("/media/"):
            parts = path.split("/")  # ["", "media", <run>, "seed0.gif"]
            d = run_dir(parts[2]) if len(parts) == 4 and parts[3] == GIF_NAME else None
            if d is None or not (d / GIF_NAME).exists():
                self.send_error(404)
                return
            body = (d / GIF_NAME).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/gif")
            self.send_header("Cache-Control", "max-age=31536000")  # the URL carries the mtime
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path.endswith((".py", ".pyc")) or "__pycache__" in path:
            self.send_error(404)
            return
        super().do_GET()

    def end_headers(self):
        if not self.path.startswith("/media/"):
            self.send_header("Cache-Control", "no-cache")  # edits to app.js show on refresh
        super().end_headers()

    def log_message(self, fmt, *args):
        pass  # quiet: one line per request drowns out the backfill messages


def run_backfill():
    def log(msg):
        print(msg)
        status["log"] = (status["log"] + [msg])[-5:]
        status["recording"] = msg if msg.endswith("...") else None

    try:
        from dashboard.record import backfill  # torch + gym: imported here so serving starts at once
        backfill(log=log)
    except Exception as e:
        log(f"clip backfill failed: {type(e).__name__}: {e}")
    status["recording"] = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-backfill", action="store_true", help="don't record missing clips")
    args = parser.parse_args()
    if not EVALS_DIR.exists():
        raise SystemExit("run from the repo root (no evals/ here)")
    if not args.no_backfill:
        threading.Thread(target=run_backfill, daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"dashboard: http://{'localhost' if args.host == '127.0.0.1' else args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
