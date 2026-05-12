"""
Predictive Maintenance for Industrial Equipment
================================================
Script : preprocess.py
Purpose: Data preprocessing and feature engineering pipeline.
         - Missing value imputation (ffill/bfill per machine)
         - Rolling window features (mean, std, max, min)
         - Lag features for temperature & vibration
         - Hour-of-day feature
         - Label encoding for equipment_id
         - StandardScaler on numeric features
         - Time-based train/test split (80/20)
Outputs:
         /data/processed_train.csv
         /data/processed_test.csv
         /models/scaler.pkl
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_PATH   = os.path.join("data", "raw_sensor_data.csv")
TRAIN_PATH  = os.path.join("data", "processed_train.csv")
TEST_PATH   = os.path.join("data", "processed_test.csv")
SCALER_PATH = os.path.join("models", "scaler.pkl")

os.makedirs("data",   exist_ok=True)
os.makedirs("models", exist_ok=True)

SENSOR_COLS  = ["temperature", "vibration", "pressure",
                "rotational_speed", "oil_level"]
ROLL_FEATS   = SENSOR_COLS                          # all 5 sensors
ROLL_WINDOW  = 6                                    # hours
LAG_COLS     = ["temperature", "vibration"]
LAG_STEPS    = [1, 3, 6]
TEST_FRAC    = 0.20

SEP = "-" * 65

print("\n" + "=" * 65)
print("  PREDICTIVE MAINTENANCE - PREPROCESSING & FEATURE ENGINEERING")
print("=" * 65)

# ===========================================================================
# 1. Load
# ===========================================================================
print("\n[1] Loading dataset ...")
df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])

# Sort by machine + time so rolling/lag operations are correct
df = df.sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)

print(f"    Raw shape: {df.shape}")
print(f"    Missing values before fill:\n"
      f"{df[SENSOR_COLS].isnull().sum().to_string()}")

# ===========================================================================
# 2. Missing Value Imputation (ffill then bfill per equipment_id)
# ===========================================================================
print("\n[2] Imputing missing values (ffill -> bfill per machine) ...")

df[SENSOR_COLS] = (
    df.groupby("equipment_id", group_keys=False)[SENSOR_COLS]
    .apply(lambda g: g.ffill().bfill())
)

remaining = df[SENSOR_COLS].isnull().sum().sum()
assert remaining == 0, f"Still {remaining} nulls after fill!"
print(f"    Nulls remaining after fill: {remaining}  [OK]")

# ===========================================================================
# 3. Rolling Window Features (per equipment_id, window = 6h)
# ===========================================================================
print(f"\n[3] Creating rolling-window features (window={ROLL_WINDOW}h) ...")

roll_dfs = []
for eid, grp in df.groupby("equipment_id", sort=False):
    grp = grp.copy()
    for col in ROLL_FEATS:
        roll = grp[col].rolling(window=ROLL_WINDOW, min_periods=1)
        grp[f"{col}_roll_mean"] = roll.mean()
        grp[f"{col}_roll_std"]  = roll.std().fillna(0)   # std=NaN for window<2 -> 0
        grp[f"{col}_roll_max"]  = roll.max()
        grp[f"{col}_roll_min"]  = roll.min()
    roll_dfs.append(grp)

df = pd.concat(roll_dfs).sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)

rolling_feature_names = [
    f"{col}_{agg}"
    for col in ROLL_FEATS
    for agg in ("roll_mean", "roll_std", "roll_max", "roll_min")
]
print(f"    Rolling features added: {len(rolling_feature_names)}")

# ===========================================================================
# 4. Lag Features (temperature & vibration, lags 1, 3, 6)
# ===========================================================================
print(f"\n[4] Creating lag features for {LAG_COLS} at lags {LAG_STEPS} ...")

lag_feature_names = []
lag_dfs = []
for eid, grp in df.groupby("equipment_id", sort=False):
    grp = grp.copy()
    for col in LAG_COLS:
        for lag in LAG_STEPS:
            fname = f"{col}_lag{lag}"
            grp[fname] = grp[col].shift(lag)
            lag_feature_names.append(fname)
    lag_dfs.append(grp)

lag_feature_names = list(dict.fromkeys(lag_feature_names))   # deduplicate
df = pd.concat(lag_dfs).sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)

print(f"    Lag features added: {len(lag_feature_names)}")

# ===========================================================================
# 5. Time-based Feature: hour_of_day
# ===========================================================================
print("\n[5] Extracting hour_of_day from timestamp ...")
df["hour_of_day"] = df["timestamp"].dt.hour
print("    hour_of_day added.")

# ===========================================================================
# 6. Drop NaN rows introduced by rolling/lag (min_periods=1 used for rolling
#    so only lag NaNs remain at the start of each machine's series)
# ===========================================================================
print("\n[6] Dropping NaN rows from lag operations ...")
before = len(df)
df.dropna(inplace=True)
after  = len(df)
print(f"    Rows dropped: {before - after:,}  |  Remaining: {after:,}")

# ===========================================================================
# 7. Label Encode equipment_id
# ===========================================================================
print("\n[7] Label-encoding equipment_id ...")
le = LabelEncoder()
df["equipment_id_enc"] = le.fit_transform(df["equipment_id"])
print(f"    Mapping: { {cls: idx for idx, cls in enumerate(le.classes_)} }")

# ===========================================================================
# 8. Time-based Train / Test Split (last 20% of timestamps = test)
# ===========================================================================
print(f"\n[8] Time-based train/test split (test = last {int(TEST_FRAC*100)}%) ...")

# Sort globally by timestamp for a clean temporal cut
df = df.sort_values("timestamp").reset_index(drop=True)

split_idx   = int(len(df) * (1 - TEST_FRAC))
cutoff_time = df["timestamp"].iloc[split_idx]
print(f"    Cutoff timestamp: {cutoff_time}")

train_df = df.iloc[:split_idx].copy()
test_df  = df.iloc[split_idx:].copy()

print(f"    Train shape: {train_df.shape}")
print(f"    Test  shape: {test_df.shape}")

# ===========================================================================
# 9. Define Final Feature Set
# ===========================================================================

# Columns to drop (non-feature)
DROP_COLS = ["timestamp", "equipment_id", "failure"]

feature_cols = [
    c for c in df.columns
    if c not in DROP_COLS
]
TARGET = "failure"

print(f"\n    Feature columns ({len(feature_cols)}):")
for fc in feature_cols:
    print(f"      - {fc}")

# ===========================================================================
# 10. Scale Numeric Features (fit on train only)
# ===========================================================================
print("\n[9] Scaling numeric features with StandardScaler (fit on train) ...")

# Identify numeric feature columns (exclude label-encoded already-int cols
# that are categorical in nature — we scale everything numeric here)
numeric_feats = [c for c in feature_cols if train_df[c].dtype in [np.float64, np.int64]
                 and c != TARGET]

scaler = StandardScaler()
train_df[numeric_feats] = scaler.fit_transform(train_df[numeric_feats])
test_df[numeric_feats]  = scaler.transform(test_df[numeric_feats])

print(f"    Scaled {len(numeric_feats)} numeric features.")

# ===========================================================================
# 11. Save Outputs
# ===========================================================================
print("\n[10] Saving processed datasets and scaler ...")

train_df.to_csv(TRAIN_PATH, index=False)
test_df.to_csv(TEST_PATH,   index=False)

with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)

print(f"    Saved train -> {TRAIN_PATH}")
print(f"    Saved test  -> {TEST_PATH}")
print(f"    Saved scaler-> {SCALER_PATH}")

# ===========================================================================
# Final Summary
# ===========================================================================
train_failure_rate = train_df[TARGET].mean() * 100
test_failure_rate  = test_df[TARGET].mean()  * 100

print("\n" + "=" * 65)
print("  PREPROCESSING SUMMARY")
print("=" * 65)
print(f"\n  Final feature count   : {len(feature_cols)}")
print(f"  Train shape           : {train_df.shape}")
print(f"  Test  shape           : {test_df.shape}")
print(f"\n  Failure rate - Train  : {train_failure_rate:.2f}%")
print(f"  Failure rate - Test   : {test_failure_rate:.2f}%")
print(f"\n  Cutoff timestamp      : {cutoff_time}")
print(f"  Scaler saved at       : {SCALER_PATH}")
print("\n  Full feature list:")
for i, f in enumerate(feature_cols, 1):
    print(f"    {i:>2}. {f}")
print("=" * 65 + "\n")
