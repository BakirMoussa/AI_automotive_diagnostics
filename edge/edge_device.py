"""
edge_device.py
--------------
Simulates the edge ECU device. It:
  1. Receives sensor readings from the ECU simulator (Flask endpoint)
  2. Accumulates readings into pages (PAGE_SIZE readings per page)
  3. Maintains a FIFO buffer of MAX_NORMAL_PAGES pages
  4. Runs the autoencoder on each completed page
  5. On anomaly: starts transmitting the buffer to the cloud backend
  6. Stops transmitting 10 healthy pages after the last anomaly

This is the intelligence at the edge — the first filter before the cloud.

Run this before starting the ECU simulator:
    python edge_device.py
"""

import json
import time
import threading
import collections
import numpy as np
import requests
import joblib
from flask import Flask, request, jsonify
from tensorflow import keras

# ── CONFIG ────────────────────────────────────────────────────────────────────
# Paths to your trained model and scaler from previous work
MODEL_PATH  = "../models/autoencoder_model.keras"
SCALER_PATH = "../models/scaler.pkl"

# Feature columns — exact names and order from training (see DOCUMENTATION_v1.md)
FEATURE_COLUMNS = [
    "coolant_temp",
    "manifold_pressure",
    "rpm",
    "speed",
    "intake_temp",
    "mass_air_flow",
    "throttle_pos",
    "ambient_temp",
    "accel_pedal",
]

PAGE_SIZE        = 10    # readings per page (matches training batch size)
MAX_NORMAL_PAGES = 10    # pages kept in FIFO during normal operation
POST_RECOVERY_PAGES = 10 # pages transmitted after returning to healthy state
ANOMALY_THRESHOLD = 0.0282  # MSE threshold from your training (adjust if needed)

# Where to send the anomaly buffer
CLOUD_BACKEND_URL = "http://localhost:5002/anomaly"

# This device's own endpoint (receives readings from simulator)
EDGE_PORT = 5001
# ──────────────────────────────────────────────────────────────────────────────

app   = Flask(__name__)
model  = None
scaler = None

# Shared state (protected by lock for thread safety)
state_lock    = threading.Lock()
current_page  : list = []                          # readings accumulating into next page
page_buffer   : collections.deque = collections.deque(maxlen=MAX_NORMAL_PAGES)
is_transmitting : bool = False
healthy_pages_since_recovery : int = 0
anomaly_score_history : list = []                  # for dashboard display


def load_model_and_scaler():
    global model, scaler
    print("Loading autoencoder model ...")
    model  = keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print(f"  Model loaded  : {MODEL_PATH}")
    print(f"  Scaler loaded : {SCALER_PATH}")
    print(f"  Threshold     : {ANOMALY_THRESHOLD}")


def extract_features(reading: dict) -> np.ndarray:
    """Pull the 9 sensor values out of a reading dict in training order."""
    return np.array([reading[col] for col in FEATURE_COLUMNS], dtype=np.float32)


def score_page(page: list) -> float:
    """
    Run autoencoder inference on a page of readings.
    Returns the mean MSE across the page — higher = more anomalous.
    """
    features = np.array([extract_features(r) for r in page])
    features_scaled = scaler.transform(features)

    reconstructed = model.predict(features_scaled, verbose=0)
    mse_per_row   = np.mean((features_scaled - reconstructed) ** 2, axis=1)
    return float(np.mean(mse_per_row))


def get_anomalous_sensors(page: list) -> list:
    """
    Return the sensors contributing most to the reconstruction error.
    Used to tell the LLM which sensors are behaving abnormally.
    """
    features = np.array([extract_features(r) for r in page])
    features_scaled = scaler.transform(features)

    reconstructed     = model.predict(features_scaled, verbose=0)
    error_per_sensor  = np.mean((features_scaled - reconstructed) ** 2, axis=0)

    # Return sensors sorted by error, highest first
    ranked = sorted(
        zip(FEATURE_COLUMNS, error_per_sensor.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )
    return [{"sensor": name, "error": round(err, 6)} for name, err in ranked[:3]]


def transmit_buffer(buffer_snapshot: list, page_score: float, anomalous_sensors: list):
    """
    Send the anomaly buffer to the cloud backend.
    Runs in a background thread so it doesn't block reading ingestion.
    """
    payload = {
        "buffer"           : buffer_snapshot,
        "anomaly_score"    : page_score,
        "anomalous_sensors": anomalous_sensors,
        "threshold"        : ANOMALY_THRESHOLD,
        "simulated_dtcs"   : get_simulated_dtcs(anomalous_sensors),
        "timestamp"        : time.time(),
    }
    try:
        resp = requests.post(
            CLOUD_BACKEND_URL,
            json=payload,
            timeout=5.0,
        )
        if resp.status_code == 200:
            print(f"  [EDGE → CLOUD] Buffer transmitted  score={page_score:.5f}")
        else:
            print(f"  [EDGE → CLOUD] Transmission failed: HTTP {resp.status_code}")
    except Exception as e:
        print(f"  [EDGE → CLOUD] Error: {e}")


def get_simulated_dtcs(anomalous_sensors: list) -> list:
    """
    Map anomalous sensors to realistic OBD-II DTC codes.
    In a real system these come from the ECU fault memory.
    """
    dtc_map = {
        "coolant_temp"      : {"code": "P0217", "description": "Engine Over Temperature Condition"},
        "manifold_pressure" : {"code": "P0106", "description": "MAP Sensor Range/Performance"},
        "mass_air_flow"     : {"code": "P0101", "description": "MAF Sensor Range/Performance"},
        "rpm"               : {"code": "P0300", "description": "Random Misfire Detected"},
        "accel_pedal"       : {"code": "P0122", "description": "Throttle/Pedal Position Sensor Low"},
        "throttle_pos"      : {"code": "P0122", "description": "Throttle Position Sensor Low"},
        "intake_temp"       : {"code": "P0113", "description": "Intake Air Temperature Sensor High"},
        "ambient_temp"      : {"code": "P0073", "description": "Ambient Air Temperature Sensor High"},
        "speed"             : {"code": "P0500", "description": "Vehicle Speed Sensor Malfunction"},
    }
    dtcs = []
    for s in anomalous_sensors[:2]:   # top 2 sensors only
        if s["sensor"] in dtc_map:
            dtcs.append(dtc_map[s["sensor"]])
    return dtcs


def process_page(page: list):
    """
    Core edge logic — called every time a page fills up.
    Decides whether to transmit or discard based on anomaly score.
    """
    global is_transmitting, healthy_pages_since_recovery

    page_score = score_page(page)
    is_anomaly = page_score > ANOMALY_THRESHOLD

    anomaly_score_history.append({
        "score"     : page_score,
        "anomaly"   : is_anomaly,
        "timestamp" : time.time(),
    })

    print(
        f"  Page scored: MSE={page_score:.5f}  "
        f"{'⚠ ANOMALY' if is_anomaly else '✓ healthy'}"
    )

    with state_lock:
        page_buffer.append(page)   # always add to buffer (FIFO handles overflow)

        if is_anomaly:
            is_transmitting = True
            healthy_pages_since_recovery = 0
            anomalous_sensors = get_anomalous_sensors(page)

            # Snapshot the full buffer for transmission
            buffer_snapshot = list(page_buffer)

            thread = threading.Thread(
                target=transmit_buffer,
                args=(buffer_snapshot, page_score, anomalous_sensors),
                daemon=True,
            )
            thread.start()

        elif is_transmitting:
            # Recovering from anomaly — keep transmitting until threshold met
            healthy_pages_since_recovery += 1

            anomalous_sensors = []
            buffer_snapshot   = [page]   # send just this page during recovery

            thread = threading.Thread(
                target=transmit_buffer,
                args=(buffer_snapshot, page_score, anomalous_sensors),
                daemon=True,
            )
            thread.start()

            if healthy_pages_since_recovery >= POST_RECOVERY_PAGES:
                is_transmitting = False
                healthy_pages_since_recovery = 0
                print("  [EDGE] Transmission stopped — vehicle healthy.")


# ── Flask endpoint ─────────────────────────────────────────────────────────────

@app.route("/reading", methods=["POST"])
def receive_reading():
    """Receives a single sensor reading from the ECU simulator."""
    reading = request.get_json(force=True)

    # Validate that all required features are present
    missing = [col for col in FEATURE_COLUMNS if col not in reading]
    if missing:
        return jsonify({"error": f"Missing features: {missing}"}), 400

    with state_lock:
        current_page.append(reading)

        if len(current_page) >= PAGE_SIZE:
            # Page is full — process it and start fresh
            full_page  = current_page.copy()
            current_page.clear()

            # Process in background to not block the HTTP response
            thread = threading.Thread(
                target=process_page,
                args=(full_page,),
                daemon=True,
            )
            thread.start()

    return jsonify({"status": "ok"}), 200


@app.route("/status", methods=["GET"])
def status():
    """Returns current edge device state — polled by the dashboard."""
    with state_lock:
        latest_score = (
            anomaly_score_history[-1]["score"]
            if anomaly_score_history else 0.0
        )
        return jsonify({
            "is_transmitting"              : is_transmitting,
            "buffer_pages"                 : len(page_buffer),
            "current_page_readings"        : len(current_page),
            "healthy_pages_since_recovery" : healthy_pages_since_recovery,
            "latest_mse_score"             : latest_score,
            "is_anomaly"                   : latest_score > ANOMALY_THRESHOLD,
            "score_history"                : anomaly_score_history[-50:],
        })


@app.route("/latest_reading", methods=["GET"])
def latest_reading():
    """Returns the most recent sensor reading — polled by the dashboard gauges."""
    with state_lock:
        if current_page:
            return jsonify(current_page[-1]), 200
        elif page_buffer:
            last_page = list(page_buffer)[-1]
            return jsonify(last_page[-1]), 200
        return jsonify({}), 200


if __name__ == "__main__":
    load_model_and_scaler()
    print(f"\nEdge device listening on port {EDGE_PORT} ...")
    print(f"  Page size     : {PAGE_SIZE} readings")
    print(f"  Buffer size   : {MAX_NORMAL_PAGES} pages (FIFO)")
    print(f"  Cloud backend : {CLOUD_BACKEND_URL}")
    print()
    app.run(host="0.0.0.0", port=EDGE_PORT, threaded=True)
