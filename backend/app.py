"""
backend/app.py
--------------
Flask cloud backend. Receives anomaly pages from the edge device,
accumulates them into episodes, calls the LLM once per episode,
and serves results to the diagnostic dashboard.

Episode logic:
  IDLE          → first anomalous page arrives    → RECORDING
  RECORDING     → score drops below threshold     → COOLING_DOWN
  COOLING_DOWN  → 10 consecutive healthy pages    → call LLM → IDLE

This ensures one LLM call per anomaly event regardless of how many
pages the edge device transmits, solving the rate-limit problem.

Endpoints:
  POST /anomaly   ← receives pages from edge device
  GET  /latest    ← dashboard polls for latest diagnosis
  GET  /history   ← dashboard polls for all past events
  GET  /health    ← simple heartbeat check
"""

import time
import threading
from flask import Flask, request, jsonify
from flask_cors import CORS
from llm.diagnostic_agent import diagnose

app  = Flask(__name__)
CORS(app)

# ── RESULTS STORE ──────────────────────────────────────────────────────────────
state_lock    = threading.Lock()
latest_event  = None
event_history = []
MAX_HISTORY   = 200   # increased from 50

# ── EPISODE STATE ──────────────────────────────────────────────────────────────
# Tracks an ongoing anomaly episode across multiple /anomaly requests.
# Shared between the request thread and the background LLM worker thread,
# so all reads/writes must happen inside state_lock.
episode_state     = "IDLE"   # IDLE | RECORDING | COOLING_DOWN
episode_buffer    = []       # accumulates all pages of the current episode
episode_meta      = {}       # stores score, sensors, dtcs from peak anomaly page
healthy_counter   = 0        # counts healthy pages during COOLING_DOWN
COOLDOWN_PAGES    = 10       # healthy pages required to close an episode
# ──────────────────────────────────────────────────────────────────────────────


@app.route("/anomaly", methods=["POST"])
def receive_anomaly():
    """
    Called by the edge device for each transmitted page.

    Expected JSON payload:
    {
        "buffer"            : [ [ {sensor readings} ], ... ],  ← FIFO pages
        "page"              : [ {sensor readings}, ... ],       ← current page
        "anomaly_score"     : float,
        "anomalous_sensors" : [ { "sensor": str, "error": float }, ... ],
        "threshold"         : float,
        "simulated_dtcs"    : [ { "code": str, "description": str }, ... ],
        "timestamp"         : float
    }
    """
    global episode_state, episode_buffer, episode_meta, healthy_counter

    payload = request.get_json(force=True)

    required = ["buffer", "anomaly_score", "anomalous_sensors", "threshold", "simulated_dtcs"]
    missing  = [k for k in required if k not in payload]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    is_anomaly = payload["anomaly_score"] > payload["threshold"]
    current_page = payload.get("page", [])

    with state_lock:

        if episode_state == "IDLE":
            if is_anomaly:
                # Episode starts — include FIFO prefix buffer + current page
                episode_buffer  = list(payload["buffer"]) + [current_page]
                episode_meta    = {
                    "timestamp"         : payload.get("timestamp", time.time()),
                    "anomaly_score"     : payload["anomaly_score"],
                    "threshold"         : payload["threshold"],
                    "anomalous_sensors" : payload["anomalous_sensors"],
                    "simulated_dtcs"    : payload["simulated_dtcs"],
                }
                healthy_counter = 0
                episode_state   = "RECORDING"
                print(f"\n[EPISODE] Started  — score={payload['anomaly_score']:.5f}")

        elif episode_state == "RECORDING":
            episode_buffer.append(current_page)

            # Track peak anomaly (highest score seen in this episode)
            if payload["anomaly_score"] > episode_meta["anomaly_score"]:
                episode_meta.update({
                    "anomaly_score"     : payload["anomaly_score"],
                    "anomalous_sensors" : payload["anomalous_sensors"],
                    "simulated_dtcs"    : payload["simulated_dtcs"],
                })

            if not is_anomaly:
                healthy_counter = 1
                episode_state   = "COOLING_DOWN"
                print(f"[EPISODE] Cooling  — waiting for {COOLDOWN_PAGES} healthy pages")

        elif episode_state == "COOLING_DOWN":
            episode_buffer.append(current_page)

            if is_anomaly:
                # Anomaly returned — go back to recording
                episode_state   = "RECORDING"
                healthy_counter = 0
                print(f"[EPISODE] Resumed  — anomaly returned")
            else:
                healthy_counter += 1
                if healthy_counter >= COOLDOWN_PAGES:
                    # Episode complete — snapshot and reset state before LLM call
                    snapshot_buffer = list(episode_buffer)
                    snapshot_meta   = dict(episode_meta)
                    episode_state   = "IDLE"
                    episode_buffer  = []
                    episode_meta    = {}
                    healthy_counter = 0
                    print(f"[EPISODE] Complete — {len(snapshot_buffer)} pages, calling LLM")

                    # Call LLM in background thread
                    threading.Thread(
                        target=_process_episode,
                        args=(snapshot_buffer, snapshot_meta),
                        daemon=True,
                    ).start()

    return jsonify({"status": "received", "episode": episode_state}), 200


def _process_episode(buffer: list, meta: dict):
    """
    Background worker: builds consolidated payload, calls LLM once
    for the full episode, and stores the result.
    """
    global latest_event, event_history

    print(f"[LLM] Processing episode — {len(buffer)} pages, "
          f"score={meta['anomaly_score']:.5f}")
    print(f"      Sensors : {[s['sensor'] for s in meta['anomalous_sensors']]}")
    print(f"      DTCs    : {[d['code']   for d in meta['simulated_dtcs']]}")

    # Build consolidated payload for the diagnostic agent
    consolidated = {
        "buffer"            : buffer,
        "anomaly_score"     : meta["anomaly_score"],
        "anomalous_sensors" : meta["anomalous_sensors"],
        "threshold"         : meta["threshold"],
        "simulated_dtcs"    : meta["simulated_dtcs"],
    }

    try:
        diagnosis = diagnose(consolidated)
        print(f"[LLM] Diagnosis complete — severity={diagnosis.get('severity')}")
    except Exception as e:
        print(f"[LLM] Error: {e}")
        diagnosis = {
            "driver_message"  : "An anomaly was detected. Please have your vehicle inspected.",
            "mechanic_report" : f"Autoencoder anomaly detected. LLM unavailable: {e}",
            "severity"        : "medium",
            "error"           : str(e),
        }

    event = {
        "timestamp"         : meta["timestamp"],
        "received_at"       : time.time(),
        "anomaly_score"     : meta["anomaly_score"],
        "threshold"         : meta["threshold"],
        "anomalous_sensors" : meta["anomalous_sensors"],
        "dtcs"              : meta["simulated_dtcs"],
        "diagnosis"         : diagnosis,
        "buffer_pages"      : len(buffer),
    }

    with state_lock:
        latest_event = event
        event_history.append(event)
        if len(event_history) > MAX_HISTORY:
            event_history.pop(0)

    print(f"[BACKEND] Event stored. Total events: {len(event_history)}")


@app.route("/latest", methods=["GET"])
def get_latest():
    with state_lock:
        if latest_event is None:
            return jsonify({"status": "no_events"}), 200
        return jsonify({"status": "ok", "event": latest_event}), 200


@app.route("/history", methods=["GET"])
def get_history():
    with state_lock:
        return jsonify({
            "status" : "ok",
            "count"  : len(event_history),
            "events" : list(reversed(event_history)),
        }), 200


@app.route("/health", methods=["GET"])
def health():
    with state_lock:
        return jsonify({
            "status"        : "ok",
            "timestamp"     : time.time(),
            "episode_state" : episode_state,
            "event_count"   : len(event_history),
        }), 200


if __name__ == "__main__":
    print("Cloud backend starting on http://localhost:5002")
    print("Episode-based LLM calling active.")
    print(f"Cooldown window: {COOLDOWN_PAGES} healthy pages\n")
    app.run(host="0.0.0.0", port=5002, threaded=True)
