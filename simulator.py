"""
simulator.py
============
Simulated VFD (variable frequency drive) readings plus a simple rule-based
health analysis.

IMPORTANT: Everything in this file is SIMULATED. The thresholds and the
health score are simple, illustrative rules for a student prototype. They are
NOT Danfoss specifications or proprietary algorithms, and the generated
numbers are NOT measurements from real hardware.

Run `python simulator.py` to preview a batch of readings (no database needed).
"""

import argparse
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
TABLE_NAME = "drive_readings"
CYCLE_MINUTES = 30            # length of one simulated degradation cycle
OFFLINE_AFTER_MINUTES = 5     # no reading for this long => dashboard shows "Offline"
OFFLINE_DRIVE_LOST_MINUTES_AGO = 20  # the "offline" drive stops reporting this long ago

# The five simulated drives. "scenario" decides how each drive behaves.
DRIVES = [
    {"drive_id": "DRV-001", "name": "Pump Station A",   "scenario": "healthy"},
    {"drive_id": "DRV-002", "name": "Conveyor Line 2",  "scenario": "voltage_instability"},
    {"drive_id": "DRV-003", "name": "Cooling Fan Bank", "scenario": "overheating"},
    {"drive_id": "DRV-004", "name": "Compressor 4",     "scenario": "bearing_wear"},
    {"drive_id": "DRV-005", "name": "Mixer Drive 5",    "scenario": "offline"},
]

SCENARIO_NOTES = {
    "healthy": "Simulated scenario: stable operation with small random noise.",
    "voltage_instability": "Simulated scenario: supply voltage sags and fluctuates during each cycle.",
    "overheating": "Simulated scenario: temperature slowly climbs each cycle (e.g. a degrading cooling fan).",
    "bearing_wear": "Simulated scenario: vibration slowly climbs each cycle (e.g. a wearing bearing).",
    "offline": "Simulated scenario: communication lost - this drive stops sending readings.",
}

# Illustrative limits. For mode "high" the limits are absolute values.
# For mode "band" (voltage, frequency) the limits are deviations from nominal.
THRESHOLDS = {
    "voltage":     {"label": "Voltage",       "unit": "V",    "mode": "band",
                    "nominal": 400.0, "watch": 20.0, "action": 40.0, "weight": 15},
    "current":     {"label": "Motor current", "unit": "A",    "mode": "high",
                    "nominal": 10.0,  "watch": 14.0, "action": 16.5, "weight": 20},
    "temperature": {"label": "Temperature",   "unit": "°C",   "mode": "high",
                    "nominal": 55.0,  "watch": 70.0, "action": 85.0, "weight": 30},
    "vibration":   {"label": "Vibration",     "unit": "mm/s", "mode": "high",
                    "nominal": 2.0,   "watch": 4.5,  "action": 7.0,  "weight": 30},
    "frequency":   {"label": "Frequency",     "unit": "Hz",   "mode": "band",
                    "nominal": 50.0,  "watch": 1.0,  "action": 2.5,  "weight": 5},
}

# Generic, plain-language explanations (not a real diagnosis).
CAUSES = {
    ("voltage", "high"): "Possible causes: supply overvoltage, regenerative energy raising the DC bus, or incorrect supply settings.",
    ("voltage", "low"): "Possible causes: supply sag, a loose or high-resistance connection, or large loads starting on the same supply.",
    ("current", "high"): "Possible causes: mechanical overload, a jammed load, a motor winding fault or wrong motor parameters.",
    ("temperature", "high"): "Possible causes: blocked airflow, a failed cooling fan, high ambient temperature or sustained overload.",
    ("vibration", "high"): "Possible causes: bearing wear, shaft misalignment, imbalance or loose mounting.",
    ("frequency", "high"): "Output frequency is above the expected 50 Hz. Possible causes: speed reference changes or process control hunting.",
    ("frequency", "low"): "Output frequency is below the expected 50 Hz. Possible causes: speed reference changes, heavy load or a configuration issue.",
}

_RNG = np.random.default_rng()


# ----------------------------------------------------------------------------
# Health analysis
# ----------------------------------------------------------------------------
def assess_parameter(param, value):
    """Check ONE value against its limits.

    Returns a dict with:
      level     - "ok", "watch" or "action"
      direction - "high" or "low"
      severity  - 0 at nominal, 1 at the action limit (capped at 2)
      limit     - the limit that was crossed (None if level is "ok")
    """
    t = THRESHOLDS[param]
    if t["mode"] == "band":
        deviation = abs(value - t["nominal"])
        direction = "high" if value >= t["nominal"] else "low"
        sign = 1 if direction == "high" else -1
        severity = deviation / t["action"]
        if deviation >= t["action"]:
            level = "action"
        elif deviation >= t["watch"]:
            level = "watch"
        else:
            level = "ok"
        limit = t["nominal"] + sign * t[level] if level != "ok" else None
    else:
        direction = "high"
        severity = max(0.0, value - t["nominal"]) / (t["action"] - t["nominal"])
        if value >= t["action"]:
            level = "action"
        elif value >= t["watch"]:
            level = "watch"
        else:
            level = "ok"
        limit = t[level] if level != "ok" else None
    return {"level": level, "direction": direction,
            "severity": min(severity, 2.0), "limit": limit}


def evaluate_reading(reading):
    """Turn one reading into a health score (0-100), a status and explanations.

    Rules:
      1. Start at 100. Each parameter removes points based on how far it has
         drifted from nominal (bigger weight = more important).
      2. Any parameter at its ACTION limit  -> status "Action Needed", score <= 49.
      3. Any parameter at its WATCH limit   -> status "Watch",         score <= 79.
      4. Otherwise "Healthy" (unless the combined drift pushes the score under 80).
    """
    penalty = 0.0
    worst = "ok"
    findings = []

    for param, t in THRESHOLDS.items():
        value = float(reading[param])
        a = assess_parameter(param, value)
        penalty += t["weight"] * a["severity"]

        if a["level"] != "ok":
            if a["level"] == "action":
                worst = "action"
            elif worst == "ok":
                worst = "watch"
            above = a["direction"] == "high"
            findings.append({
                "parameter": param,
                "label": t["label"],
                "level": a["level"],
                "short": f"{a['direction'].capitalize()} {t['label'].lower()} ({a['level']})",
                "message": (
                    f"{t['label']} is {value:g} {t['unit']}, which is "
                    f"{'above' if above else 'below'} the {a['level']} limit of "
                    f"{a['limit']:g} {t['unit']}. "
                    f"{CAUSES.get((param, a['direction']), '')}"
                ),
            })

    score = max(0.0, 100.0 - penalty)

    if worst == "action":
        status, score = "Action Needed", min(score, 49.0)
    elif worst == "watch":
        status, score = "Watch", min(score, 79.0)
    elif score < 80:
        status = "Watch"
        findings.append({
            "parameter": "combined",
            "label": "Combined drift",
            "level": "watch",
            "short": "Multi-parameter drift (watch)",
            "message": "Several readings are within their own limits but are drifting together "
                       "away from nominal values, which lowers the health score.",
        })
    else:
        status = "Healthy"

    anomaly = "; ".join(f["short"] for f in findings) if findings else "None"
    return {"health_score": round(score, 1), "status": status,
            "anomaly": anomaly, "findings": findings}


def zscore_outliers(series, window=20, threshold=3.0):
    """Statistical anomaly detection.

    Compares each point with the mean/standard deviation of the PREVIOUS
    `window` points. Returns a True/False Series (True = unusual jump).
    """
    rolling = series.shift(1).rolling(window, min_periods=8)
    std = rolling.std().replace(0, np.nan)
    z = (series - rolling.mean()) / std
    return z.abs() > threshold


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
def _cycle_progress(ts):
    """Position in the repeating degradation cycle, from 0.5 (start) to 1.0 (end).
    Based on the timestamp, so history and live readings line up."""
    minutes = ts.timestamp() / 60.0
    phase = (minutes % CYCLE_MINUTES) / CYCLE_MINUTES
    return 0.5 + 0.5 * phase


def generate_reading(drive, ts=None, rng=None):
    """Create ONE simulated reading (including health analysis) for a drive."""
    rng = rng or _RNG
    ts = ts or datetime.now(timezone.utc)
    p = _cycle_progress(ts)
    scenario = drive["scenario"]

    # Normal operating values + small random noise
    voltage = 400.0 + rng.normal(0, 3)
    current = 10.0 + rng.normal(0, 0.4)
    temperature = 55.0 + rng.normal(0, 1.5)
    vibration = 2.0 + abs(rng.normal(0, 0.2))
    frequency = 50.0 + rng.normal(0, 0.15)

    # Scenario-specific behaviour
    if scenario == "voltage_instability":
        voltage += rng.normal(0, 8)
        voltage -= 45.0 * max(0.0, p - 0.6) / 0.4   # slow sag late in the cycle
        if rng.random() < 0.08:
            voltage -= rng.uniform(25, 50)           # random sudden dip
    elif scenario == "overheating":
        temperature += 45.0 * p ** 2 - 11.25
        current += 2.0 * (p - 0.5)
    elif scenario == "bearing_wear":
        vibration += 7.0 * p ** 2 - 1.75
        temperature += 8.0 * (p - 0.5)

    # Rare random current spike on any drive (good for statistical outliers)
    if rng.random() < 0.015:
        current += rng.uniform(3, 5)

    reading = {
        "drive_id": drive["drive_id"],
        "voltage": round(float(max(voltage, 0.0)), 1),
        "current": round(float(max(current, 0.0)), 2),
        "temperature": round(float(temperature), 1),
        "vibration": round(float(max(vibration, 0.0)), 2),
        "frequency": round(float(max(frequency, 0.0)), 2),
    }
    analysis = evaluate_reading(reading)
    reading["health_score"] = analysis["health_score"]
    reading["status"] = analysis["status"]
    reading["anomaly"] = analysis["anomaly"]
    reading["recorded_at"] = ts.isoformat()
    return reading


def generate_live_batch():
    """One new reading per drive, timestamped now. The 'offline' drive sends nothing."""
    now = datetime.now(timezone.utc)
    return [generate_reading(d, now) for d in DRIVES if d["scenario"] != "offline"]


def generate_history(minutes=60, interval_seconds=30):
    """Back-dated readings for every drive, ending now (used to fill an empty table)."""
    now = datetime.now(timezone.utc)
    steps = int(minutes * 60 / interval_seconds)
    lost_after = now - timedelta(minutes=OFFLINE_DRIVE_LOST_MINUTES_AGO)
    rows = []
    for drive in DRIVES:
        for i in range(steps):
            ts = now - timedelta(seconds=interval_seconds * (steps - 1 - i))
            if drive["scenario"] == "offline" and ts > lost_after:
                continue  # this drive "lost communication"
            rows.append(generate_reading(drive, ts))
    return rows


# ----------------------------------------------------------------------------
# Database helper (shared by the dashboard and the command line)
# ----------------------------------------------------------------------------
def insert_rows(client, rows, chunk_size=200):
    """Insert rows into Supabase in chunks. Returns how many rows the database
    confirmed. Raises an exception if the database rejects the insert."""
    inserted = 0
    for i in range(0, len(rows), chunk_size):
        result = client.table(TABLE_NAME).insert(rows[i:i + chunk_size]).execute()
        inserted += len(result.data or [])
    return inserted


def _client_from_env():
    from dotenv import load_dotenv
    from supabase import create_client

    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise SystemExit("Missing SUPABASE_URL or SUPABASE_KEY. Check your .env file.")
    return create_client(url, key)


# ----------------------------------------------------------------------------
# Command line:  python simulator.py [--seed 60] [--live]
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Simulated VFD fleet data generator")
    parser.add_argument("--seed", type=int, metavar="MINUTES",
                        help="insert this many minutes of back-dated history into Supabase")
    parser.add_argument("--live", action="store_true",
                        help="keep inserting one new reading per drive (Ctrl+C to stop)")
    parser.add_argument("--interval", type=int, default=10,
                        help="seconds between live batches (default 10)")
    args = parser.parse_args()

    if not args.seed and not args.live:
        print("PREVIEW ONLY - nothing is written to the database.\n")
        print(pd.DataFrame(generate_live_batch()).to_string(index=False))
        print("\nUse --seed 60 to insert history, or --live to stream readings.")
        return

    client = _client_from_env()

    if args.seed:
        count = insert_rows(client, generate_history(args.seed))
        print(f"Database confirmed {count} rows inserted.")

    if args.live:
        print(f"Inserting a batch every {args.interval}s. Press Ctrl+C to stop.")
        try:
            while True:
                count = insert_rows(client, generate_live_batch())
                print(f"{datetime.now():%H:%M:%S}  database confirmed {count} rows")
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("Stopped.")


if __name__ == "__main__":
    main()