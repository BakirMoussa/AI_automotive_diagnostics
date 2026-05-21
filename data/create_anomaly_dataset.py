"""
create_anomaly_dataset.py
-------------------------
Produces two clean datasets from the raw Seat Leon OBD-II CSV:

  seat_leon_healthy.csv  - full 30,807 rows, 9 short column names, no injection
  seat_leon_anomaly.csv  - same format + two injected anomalies:
                             * Coolant temperature spike   (rows 1500-1700)
                             * MAF / MAP correlation break (rows 2800-3000)

Steps applied to both:
  1 - Load with latin-1 encoding  (fixes Â°C corruption)
  2 - Rename columns via partial matching (handles verbose names + unit suffixes)
  3 - Keep only the 9 training features, drop Time and Accel E
"""

import sys
import pandas as pd
import numpy as np

# -- CONFIG -------------------------------------------------------------------
INPUT_FILE     = "2017-07-05_Seat_Leon_S_KA_Normal.csv"
HEALTHY_OUTPUT = "seat_leon_healthy.csv"
ANOMALY_OUTPUT = "seat_leon_anomaly.csv"

SENSOR_PATTERNS = [
    ("coolant_temp",       "Engine Coolant Temperature"),
    ("manifold_pressure",  "Intake Manifold Absolute Pressure"),
    ("rpm",                "Engine RPM"),
    ("speed",              "Vehicle Speed Sensor"),
    ("intake_temp",        "Intake Air Temperature"),
    ("mass_air_flow",      "Air Flow Rate from Mass Flow Sensor"),
    ("throttle_pos",       "Absolute Throttle Position"),
    ("ambient_temp",       "Ambient Air Temperature"),
    ("accel_pedal",        "Accelerator Pedal Position D"),   # D not E
]

COOLANT_SPIKE_START = 1500
COOLANT_SPIKE_END   = 1700
COOLANT_SPIKE_TEMP  = 118.0   # Celsius (normal: 85-100)

CORR_BREAK_START = 2800
CORR_BREAK_END   = 3000
MAP_DROP_VALUE   = 12.0       # kPa — MAP collapses while MAF stays high
# -----------------------------------------------------------------------------


def find_column(columns, pattern):
    for col in columns:
        if pattern in col:
            return col
    return None


def load_and_rename(filepath):
    """Load raw CSV, rename 9 sensor columns to short names, drop the rest."""
    df = pd.read_csv(filepath, encoding="latin-1")
    print(f"  Rows: {len(df):,}  |  Raw columns: {len(df.columns)}")

    rename_map, missing = {}, []
    for short_name, pattern in SENSOR_PATTERNS:
        matched = find_column(df.columns, pattern)
        if matched:
            rename_map[matched] = short_name
            print(f"  OK  {short_name:22s} <- '{matched}'")
        else:
            missing.append((short_name, pattern))

    if missing:
        print("\nERROR: Could not find columns for:")
        for short_name, pattern in missing:
            print(f"  '{short_name}' - looking for: '{pattern}'")
        print(f"Available columns: {list(df.columns)}")
        sys.exit(1)

    df = df.rename(columns=rename_map)
    df = df[[s for s, _ in SENSOR_PATTERNS]].copy()
    df = df.reset_index(drop=True)
    return df


def inject_coolant_spike(df):
    """Ramp coolant_temp to COOLANT_SPIKE_TEMP and back via sine envelope."""
    col    = "coolant_temp"
    window = COOLANT_SPIKE_END - COOLANT_SPIKE_START

    df[col]  = df[col].astype(float)           # cast before writing floats
    envelope = np.sin(np.linspace(0, np.pi, window))
    baseline = df.loc[COOLANT_SPIKE_START, col]
    delta    = COOLANT_SPIKE_TEMP - baseline

    df.loc[COOLANT_SPIKE_START : COOLANT_SPIKE_END - 1, col] = (
        baseline + delta * envelope
    )
    return df


def inject_map_maf_break(df):
    """Drop manifold_pressure while mass_air_flow stays unchanged."""
    col      = "manifold_pressure"
    window   = CORR_BREAK_END - CORR_BREAK_START

    df[col]      = df[col].astype(float)       # cast before writing floats
    envelope     = np.sin(np.linspace(0, np.pi, window))
    baseline_map = df.loc[CORR_BREAK_START, col]
    delta_map    = MAP_DROP_VALUE - baseline_map

    df.loc[CORR_BREAK_START : CORR_BREAK_END - 1, col] = (
        baseline_map + delta_map * envelope
    )
    return df


def verify(df):
    peak_coolant = df.loc[COOLANT_SPIKE_START:COOLANT_SPIKE_END, "coolant_temp"].max()
    min_map      = df.loc[CORR_BREAK_START:CORR_BREAK_END, "manifold_pressure"].min()
    corr_value   = df.loc[CORR_BREAK_START:CORR_BREAK_END,
                          ["manifold_pressure", "mass_air_flow"]].corr() \
                     .loc["manifold_pressure", "mass_air_flow"]

    print(f"\n  Verification:")
    print(f"    Peak coolant_temp      rows {COOLANT_SPIKE_START}-{COOLANT_SPIKE_END}: "
          f"{peak_coolant:.1f} C  (target ~{COOLANT_SPIKE_TEMP})")
    print(f"    Min manifold_pressure  rows {CORR_BREAK_START}-{CORR_BREAK_END}: "
          f"{min_map:.1f} kPa  (target ~{MAP_DROP_VALUE})")
    status = "broken OK" if abs(corr_value) < 0.5 else "still correlated - check injection"
    print(f"    MAF/MAP correlation during break: {corr_value:.3f}  ({status})")


def save_healthy(filepath):
    """Full 30,807 rows, same 9 short column names, no anomaly injection."""
    print(f"\n--- Healthy dataset ---")
    df = load_and_rename(filepath)
    df.to_csv(HEALTHY_OUTPUT, index=False)
    print(f"  Saved -> {HEALTHY_OUTPUT}  ({len(df):,} rows)")


def save_anomaly(filepath):
    """Same format as healthy + two injected anomalies."""
    print(f"\n--- Anomaly dataset ---")
    df = load_and_rename(filepath)

    print("  Injecting coolant temperature spike ...")
    df = inject_coolant_spike(df)

    print("  Injecting MAF / MAP correlation break ...")
    df = inject_map_maf_break(df)

    verify(df)
    df.to_csv(ANOMALY_OUTPUT, index=False)
    print(f"  Saved -> {ANOMALY_OUTPUT}  ({len(df):,} rows)")


if __name__ == "__main__":
    print(f"Loading {INPUT_FILE} ...")
    save_healthy(INPUT_FILE)
    save_anomaly(INPUT_FILE)
    print(f"\nBoth datasets ready. Columns: {[s for s, _ in SENSOR_PATTERNS]}")
    print("Next: stream with ecu_simulator.py")
