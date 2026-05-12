"""
Predictive Maintenance for Industrial Equipment
================================================
Script: generate_dataset.py
Purpose: Generate a realistic synthetic time-series sensor dataset
         with anomaly injection, missing values, and ~5% failure rate.

Random seed: 42
"""

import numpy as np
import pandas as pd
import os

# --- Configuration -----------------------------------------------------------
SEED = 42
rng  = np.random.default_rng(SEED)

EQUIPMENT_IDS  = ["M1", "M2", "M3", "M4", "M5"]
START_DATE     = "2024-01-01"
END_DATE       = "2024-12-31 23:00:00"   # hourly -> 8 760 rows per machine
TARGET_FAILURE_RATE = 0.05               # ~5 %
MISSING_RATE        = 0.03              # ~3 %
ANOMALY_WINDOW      = (6, 12)           # hours before failure

SENSOR_COLS = ["temperature", "vibration", "pressure",
               "rotational_speed", "oil_level"]

OUTPUT_PATH = os.path.join("data", "raw_sensor_data.csv")

# --- Helpers -----------------------------------------------------------------

def generate_base_signals(n: int) -> dict:
    """Generate normal-range sensor readings for n timesteps."""
    return {
        "temperature"    : rng.uniform(60,   90,   n).astype(float),
        "vibration"      : rng.uniform(0.5,  4.5,  n).astype(float),
        "pressure"       : rng.uniform(1.0,  6.0,  n).astype(float),
        "rotational_speed": rng.uniform(1000, 3500, n).astype(float),
        "oil_level"      : rng.uniform(30,   100,  n).astype(float),
    }


def inject_anomalies(df: pd.DataFrame, failure_indices: np.ndarray) -> pd.DataFrame:
    """
    For each failure event, spike temperature and vibration in the
    6–12 hour window immediately preceding the failure.
    """
    df = df.copy()
    for fi in failure_indices:
        window = rng.integers(ANOMALY_WINDOW[0], ANOMALY_WINDOW[1] + 1)
        start  = max(0, fi - window)
        # Temperature spike: add 15–30 °C above current value (capped at 120 °C)
        temp_spike = rng.uniform(15, 30, fi - start)
        df.loc[start:fi - 1, "temperature"] = np.clip(
            df.loc[start:fi - 1, "temperature"].values + temp_spike, 60, 120
        )
        # Vibration spike: add 3–8 mm/s above current value (capped at 15)
        vib_spike = rng.uniform(3, 8, fi - start)
        df.loc[start:fi - 1, "vibration"] = np.clip(
            df.loc[start:fi - 1, "vibration"].values + vib_spike, 0.5, 15
        )
    return df


def introduce_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Randomly set ~3 % of sensor readings to NaN."""
    df = df.copy()
    total_cells = df[SENSOR_COLS].size
    n_missing   = int(total_cells * MISSING_RATE)

    row_idx = rng.integers(0, len(df), n_missing)
    col_idx = rng.integers(0, len(SENSOR_COLS), n_missing)

    for r, c in zip(row_idx, col_idx):
        df.at[df.index[r], SENSOR_COLS[c]] = np.nan

    return df


# --- Main Generation Logic ---------------------------------------------------

def generate_machine_data(machine_id: str) -> pd.DataFrame:
    """Generate one year of hourly data for a single machine."""
    timestamps = pd.date_range(start=START_DATE, end=END_DATE, freq="h")
    n = len(timestamps)

    # --- base sensor signals ---
    signals = generate_base_signals(n)
    df = pd.DataFrame(signals, index=range(n))
    df.insert(0, "timestamp",    timestamps)
    df.insert(1, "equipment_id", machine_id)

    # --- assign failures (~5% of rows) ---
    # Sample failure events (non-adjacent to avoid overlap artefacts)
    failure_mask = np.zeros(n, dtype=int)
    n_failures   = int(n * TARGET_FAILURE_RATE)

    # Pick failure indices at least 12 hours apart
    candidates   = np.arange(12, n)          # leave head room for anomaly window
    chosen       = []
    remaining    = list(candidates)
    while len(chosen) < n_failures and remaining:
        idx = rng.choice(remaining)
        chosen.append(idx)
        # Remove idx ±12 from pool to avoid crowding
        remaining = [r for r in remaining if abs(r - idx) > 12]

    for idx in chosen:
        failure_mask[idx] = 1

    df["failure"] = failure_mask
    failure_indices = np.where(failure_mask == 1)[0]

    # --- inject pre-failure anomalies ---
    df = inject_anomalies(df, failure_indices)

    # --- introduce missing values ---
    df = introduce_missing_values(df)

    return df


# --- Assemble & Save ---------------------------------------------------------

def main():
    print("=" * 60)
    print(" Predictive Maintenance - Synthetic Dataset Generator")
    print("=" * 60)

    frames = []
    for mid in EQUIPMENT_IDS:
        print(f"  Generating data for {mid} ...", end=" ")
        mdf = generate_machine_data(mid)
        frames.append(mdf)
        print(f"done ({len(mdf):,} rows)")

    dataset = pd.concat(frames, ignore_index=True)

    # Shuffle rows so machines are interleaved (realistic log order)
    dataset = dataset.sample(frac=1, random_state=SEED).reset_index(drop=True)

    # ── Save ──
    os.makedirs("data", exist_ok=True)
    dataset.to_csv(OUTPUT_PATH, index=False)
    print(f"\n  [OK] Saved -> {OUTPUT_PATH}")

    # -- Summary --
    print("\n" + "-" * 60)
    print(f"  Dataset shape      : {dataset.shape}")
    failure_rate = dataset["failure"].mean() * 100
    print(f"  Overall failure rate: {failure_rate:.2f}%")

    missing_pct = dataset[SENSOR_COLS].isna().mean().mean() * 100
    print(f"  Missing value rate  : {missing_pct:.2f}% (across sensor cols)")

    print("\n  Failure count per machine:")
    per_machine = dataset.groupby("equipment_id")["failure"].agg(
        total="count", failures="sum"
    )
    per_machine["rate_%"] = (per_machine["failures"] / per_machine["total"] * 100).round(2)
    print(per_machine.to_string())

    print("\n  First 5 rows:")
    print(dataset.head().to_string(index=False))
    print("-" * 60)


if __name__ == "__main__":
    main()
