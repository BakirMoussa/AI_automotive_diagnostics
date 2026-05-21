"""
ecu_simulator.py
----------------
Simulates a car ECU by streaming OBD-II sensor readings from a CSV file.

It reads rows at a configurable rate (default 10 Hz) and sends them as
JSON to the edge device endpoint. This is the entry point of the demo —
everything downstream depends on this stream being active.

Additionally, it exposes a lightweight Flask HTTP server on port 5000
so the live dashboard (Frontend 1) can poll the latest sensor reading
without interfering with the stream.

Endpoints:
  GET /current-reading   ← polled by the live sensor dashboard
  GET /health            ← simple heartbeat

Usage:
    python ecu_simulator.py --file ../data/seat_leon_anomaly.csv
    python ecu_simulator.py --file ../data/seat_leon_anomaly.csv --hz 20 --speed 3.0
"""

import argparse
import csv
import json
import time
import threading
import requests
import sys
from pathlib import Path
from flask import Flask, jsonify
from flask_cors import CORS


# ── CONFIG ────────────────────────────────────────────────────────────────────
EDGE_DEVICE_URL  = "http://localhost:5001/reading"  # edge device endpoint
DASHBOARD_PORT   = 5000                             # Frontend 1 polls here
DEFAULT_HZ       = 10     # readings per second (real OBD-II rate)
DEFAULT_SPEED    = 1.0    # playback multiplier (2.0 = 2× faster for demo)
# ──────────────────────────────────────────────────────────────────────────────


# ── SHARED STATE ──────────────────────────────────────────────────────────────
# Thread 1 (stream loop) writes here.
# Thread 2 (Flask server) reads here.
# The lock prevents both from touching it at the same moment.
latest_reading = {}
reading_lock   = threading.Lock()
# ──────────────────────────────────────────────────────────────────────────────


# ── FLASK SERVER (Thread 2) ───────────────────────────────────────────────────
flask_app = Flask(__name__)
CORS(flask_app)   # allow the dashboard HTML on a different port


@flask_app.route("/current-reading", methods=["GET"])
def current_reading():
    """
    Returns the most recently streamed sensor reading as JSON.
    Polled by the live dashboard at a human-friendly rate (~500 ms).
    Returns 204 No Content if streaming hasn't started yet.
    """
    with reading_lock:
        if not latest_reading:
            return "", 204          # no data yet — dashboard shows "waiting"
        return jsonify(latest_reading), 200


@flask_app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "timestamp": time.time()}), 200


def start_flask():
    """Runs Flask in a background daemon thread — dies when main thread exits."""
    flask_app.run(
        host="0.0.0.0",
        port=DASHBOARD_PORT,
        threaded=True,
        use_reloader=False,   # must be False inside a thread
    )
# ──────────────────────────────────────────────────────────────────────────────


# ── STREAM LOOP (Thread 1 / main thread) ─────────────────────────────────────
def stream_dataset(filepath: str, hz: float, speed_multiplier: float):
    """
    Opens the CSV and streams rows one by one to the edge device,
    maintaining the correct inter-row timing.
    Also updates latest_reading so the Flask server can serve it.
    """
    global latest_reading

    interval = (1.0 / hz) / speed_multiplier

    path = Path(filepath)
    if not path.exists():
        print(f"ERROR: File not found — {filepath}")
        sys.exit(1)

    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        rows   = list(reader)

    total = len(rows)
    print(f"ECU Simulator starting")
    print(f"  File     : {filepath}")
    print(f"  Rows     : {total}")
    print(f"  Rate     : {hz} Hz × {speed_multiplier}× = "
          f"{hz * speed_multiplier:.1f} readings/sec")
    print(f"  Duration : ~{total / (hz * speed_multiplier):.0f} seconds")
    print(f"  Target   : {EDGE_DEVICE_URL}")
    print(f"  Dashboard: http://localhost:{DASHBOARD_PORT}/current-reading")
    print()

    sent   = 0
    errors = 0

    for i, row in enumerate(rows):
        # Convert all values to float (OBD-II readings are numeric)
        reading = {}
        for key, val in row.items():
            try:
                reading[key] = float(val)
            except (ValueError, TypeError):
                reading[key] = val   # keep strings as-is (e.g. timestamp)

        reading["_row_index"] = i   # useful for debugging / dashboard sync

        # ── Update shared state for the dashboard ──────────────────────────
        with reading_lock:
            latest_reading = reading
        # ──────────────────────────────────────────────────────────────────

        payload = json.dumps(reading)

        try:
            resp = requests.post(
                EDGE_DEVICE_URL,
                data=payload,
                headers={"Content-Type": "application/json"},
                timeout=0.5,
            )
            if resp.status_code != 200:
                errors += 1
        except requests.exceptions.ConnectionError:
            if sent == 0:
                print("ERROR: Cannot reach edge device. Is it running?")
                print(f"       Expected at: {EDGE_DEVICE_URL}")
                sys.exit(1)
            errors += 1
        except requests.exceptions.Timeout:
            errors += 1

        sent += 1

        # Progress every 100 rows
        if sent % 100 == 0:
            pct = (sent / total) * 100
            print(f"  [{pct:5.1f}%]  Row {sent}/{total}  |  Errors: {errors}")

        time.sleep(interval)

    print(f"\nStream complete — {sent} rows sent, {errors} errors.")
# ──────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="ECU OBD-II data streamer")
    parser.add_argument(
        "--file",
        default="../data/seat_leon_anomaly.csv",
        help="Path to the CSV dataset to stream"
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=DEFAULT_HZ,
        help=f"Readings per second (default: {DEFAULT_HZ})"
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=DEFAULT_SPEED,
        help=f"Playback speed multiplier (default: {DEFAULT_SPEED})"
    )
    args = parser.parse_args()

    # ── Start Flask server in background thread ────────────────────────────
    flask_thread = threading.Thread(target=start_flask, daemon=True)
    flask_thread.start()
    print(f"Dashboard endpoint live at http://localhost:{DASHBOARD_PORT}/current-reading")
    # ──────────────────────────────────────────────────────────────────────

    # ── Start streaming (blocks until CSV is exhausted) ───────────────────
    stream_dataset(args.file, args.hz, args.speed)


if __name__ == "__main__":
    main()
