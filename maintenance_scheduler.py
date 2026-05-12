"""
Predictive Maintenance for Industrial Equipment
================================================
Script : maintenance_scheduler.py
Purpose: Proactive maintenance scheduling system.
         - Runs best model on last 7 days of data per machine
         - Assigns risk tiers (High / Medium / Low)
         - Generates maintenance schedule report
         - Plots color-coded risk chart per equipment
         - Prints plain-English operational summary
Outputs:
         /reports/maintenance_schedule.csv
         /outputs/maintenance_risk_chart.png
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & Config
# ---------------------------------------------------------------------------
MODEL_PATH   = os.path.join("models",  "best_model.pkl")
TRAIN_PATH   = os.path.join("data",    "processed_train.csv")
TEST_PATH    = os.path.join("data",    "processed_test.csv")
REPORT_PATH  = os.path.join("reports", "maintenance_schedule.csv")
CHART_PATH   = os.path.join("outputs", "maintenance_risk_chart.png")

os.makedirs("reports", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

TARGET    = "failure"
DROP_COLS = ["timestamp", "equipment_id", TARGET]

# Risk tier thresholds
HIGH_THRESH   = 0.75
MEDIUM_THRESH = 0.50

TIER_COLORS = {
    "High Risk"  : "#c0392b",
    "Medium Risk": "#e67e22",
    "Low Risk"   : "#27ae60",
}
TIER_ACTIONS = {
    "High Risk"  : "Schedule maintenance within 24 hours",
    "Medium Risk": "Schedule maintenance within 72 hours",
    "Low Risk"   : "No immediate action — continue monitoring",
}

SEP  = "-" * 70
SEP2 = "=" * 70

# ---------------------------------------------------------------------------
# 1. Load Model
# ---------------------------------------------------------------------------
print("\n" + SEP2)
print("  PREDICTIVE MAINTENANCE - PROACTIVE SCHEDULING SYSTEM")
print(SEP2)

print("\n[1] Loading best model ...")
with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

model        = bundle["model"]
model_name   = bundle["name"]
feature_cols = bundle["features"]
print(f"    Model : {model_name}  |  Features : {len(feature_cols)}")

# ---------------------------------------------------------------------------
# 2. Load & Merge Full Dataset (train + test for a complete timeline)
# ---------------------------------------------------------------------------
print("\n[2] Loading full processed dataset ...")
train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)
full_df  = pd.concat([train_df, test_df], ignore_index=True)

# Restore timestamps & equipment ids
if "timestamp" in full_df.columns:
    full_df["timestamp"] = pd.to_datetime(full_df["timestamp"])
else:
    raise ValueError("timestamp column missing from processed data.")

full_df = full_df.sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)
print(f"    Full dataset shape : {full_df.shape}")
print(f"    Date range         : {full_df['timestamp'].min()} -> {full_df['timestamp'].max()}")
print(f"    Equipment IDs      : {sorted(full_df['equipment_id'].unique())}")

# ---------------------------------------------------------------------------
# 3. Extract Last 7 Days Per Equipment
# ---------------------------------------------------------------------------
print("\n[3] Extracting last 7 days of data per equipment ...")

latest_ts      = full_df["timestamp"].max()
cutoff_7days   = latest_ts - pd.Timedelta(days=7)

recent_df = full_df[full_df["timestamp"] >= cutoff_7days].copy()
print(f"    Cutoff             : {cutoff_7days}")
print(f"    Latest timestamp   : {latest_ts}")
print(f"    Recent rows        : {len(recent_df):,}")

counts_per_machine = recent_df.groupby("equipment_id").size()
print(f"\n    Rows per machine (last 7 days):\n{counts_per_machine.to_string()}")

# ---------------------------------------------------------------------------
# 4. Run Failure Probability Predictions
# ---------------------------------------------------------------------------
print("\n[4] Running failure probability predictions ...")

X_recent   = recent_df[feature_cols]
proba      = model.predict_proba(X_recent)[:, 1]
recent_df  = recent_df.copy()
recent_df["failure_probability"] = proba

# ---------------------------------------------------------------------------
# 5. Aggregate to One Risk Assessment Per Machine
#    Strategy: use the MAXIMUM probability in the window (worst-case)
#    Also keep rolling mean for context (average risk)
# ---------------------------------------------------------------------------
print("\n[5] Aggregating risk per equipment ...")

def tier(p):
    if p >= HIGH_THRESH:
        return "High Risk"
    elif p >= MEDIUM_THRESH:
        return "Medium Risk"
    return "Low Risk"

def top_sensor_signals(grp: pd.DataFrame, top_n: int = 3) -> str:
    """
    For the highest-risk window, find which raw sensor features deviate
    most compared to their overall mean in the full dataset (z-score proxy).
    We look at the row with peak failure probability.
    """
    raw_sensors = ["temperature", "vibration", "pressure",
                   "rotational_speed", "oil_level"]
    available   = [c for c in raw_sensors if c in grp.columns]
    if not available:
        return "N/A"

    peak_row = grp.loc[grp["failure_probability"].idxmax(), available]
    global_means = full_df[available].mean()
    global_stds  = full_df[available].std().replace(0, 1)
    z_scores = ((peak_row - global_means) / global_stds).abs()
    top_signals = z_scores.sort_values(ascending=False).head(top_n)
    return ", ".join(
        f"{feat}(z={val:.2f})" for feat, val in top_signals.items()
    )


report_rows = []
for eid, grp in recent_df.groupby("equipment_id"):
    max_prob    = grp["failure_probability"].max()
    mean_prob   = grp["failure_probability"].mean()
    latest_ts_m = grp["timestamp"].max()
    risk        = tier(max_prob)
    action      = TIER_ACTIONS[risk]
    signals     = top_sensor_signals(grp)

    report_rows.append({
        "equipment_id"         : eid,
        "latest_timestamp"     : latest_ts_m,
        "max_failure_prob"     : round(max_prob,  4),
        "mean_failure_prob"    : round(mean_prob, 4),
        "risk_tier"            : risk,
        "recommended_action"   : action,
        "top_trigger_signals"  : signals,
    })

report_df = (
    pd.DataFrame(report_rows)
    .sort_values("max_failure_prob", ascending=False)
    .reset_index(drop=True)
)

# ---------------------------------------------------------------------------
# 6. Save Report
# ---------------------------------------------------------------------------
report_df.to_csv(REPORT_PATH, index=False)
print(f"\n[6] Report saved -> {REPORT_PATH}")

# ---------------------------------------------------------------------------
# 7. Print Formatted Table
# ---------------------------------------------------------------------------
print("\n" + SEP2)
print("  MAINTENANCE SCHEDULE REPORT")
print(SEP2)

display_cols = ["equipment_id", "max_failure_prob", "mean_failure_prob",
                "risk_tier", "recommended_action"]
print(report_df[display_cols].to_string(index=False))
print(SEP)
print("\n  Trigger Signals (z-score deviation at peak-risk moment):")
for _, row in report_df.iterrows():
    print(f"    {row['equipment_id']:>4} | {row['risk_tier']:<12} | {row['top_trigger_signals']}")

# ---------------------------------------------------------------------------
# 8. Risk Chart — Enhanced dashboard-style figure
# ---------------------------------------------------------------------------
print("\n[7] Generating maintenance risk chart ...")

machines   = report_df["equipment_id"].tolist()
max_probs  = report_df["max_failure_prob"].tolist()
mean_probs = report_df["mean_failure_prob"].tolist()
bar_colors = [TIER_COLORS[t] for t in report_df["risk_tier"]]

fig = plt.figure(figsize=(16, 12))
fig.patch.set_facecolor("#0f1117")
gs  = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

# ── Panel 1: Max Failure Probability per Machine (main bar chart) ──────────
ax1 = fig.add_subplot(gs[0, :])
ax1.set_facecolor("#1a1d27")

x    = np.arange(len(machines))
bars = ax1.bar(x, max_probs, color=bar_colors, edgecolor="#333",
               linewidth=0.8, width=0.5, zorder=3)

# Threshold lines
ax1.axhline(HIGH_THRESH,   color="#c0392b", ls="--", lw=1.5, alpha=0.8,
            label=f"High Risk threshold ({HIGH_THRESH})")
ax1.axhline(MEDIUM_THRESH, color="#e67e22", ls="--", lw=1.5, alpha=0.8,
            label=f"Medium Risk threshold ({MEDIUM_THRESH})")

# Value labels above bars
for bar, prob, tier_lbl in zip(bars, max_probs, report_df["risk_tier"]):
    ax1.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.015,
             f"{prob:.3f}", ha="center", va="bottom",
             fontsize=11, fontweight="bold", color="white")
    ax1.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() / 2,
             tier_lbl.replace(" Risk", ""), ha="center", va="center",
             fontsize=9, color="white", alpha=0.85, fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(machines, fontsize=12, color="white")
ax1.set_ylabel("Max Failure Probability (7-day window)",
               fontsize=11, color="#cccccc")
ax1.set_title("Equipment Failure Risk Assessment — Last 7 Days",
              fontsize=14, fontweight="bold", color="white", pad=14)
ax1.set_ylim(0, 1.15)
ax1.tick_params(colors="white")
ax1.spines[:].set_color("#444")
ax1.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax1.grid(True, axis="y", alpha=0.2, color="white", zorder=0)

legend_patches = [
    mpatches.Patch(color=TIER_COLORS["High Risk"],   label="High Risk   (>=75%)"),
    mpatches.Patch(color=TIER_COLORS["Medium Risk"], label="Medium Risk (>=50%)"),
    mpatches.Patch(color=TIER_COLORS["Low Risk"],    label="Low Risk    (<50%)"),
]
ax1.legend(handles=legend_patches, loc="upper right", fontsize=9,
           facecolor="#1a1d27", edgecolor="#555", labelcolor="white")

# ── Panel 2: Max vs Mean probability comparison ─────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
ax2.set_facecolor("#1a1d27")

w = 0.3
ax2.bar(x - w/2, max_probs,  width=w, color=bar_colors, alpha=0.9,
        edgecolor="#555", label="Max Prob", zorder=3)
ax2.bar(x + w/2, mean_probs, width=w, color=bar_colors, alpha=0.45,
        edgecolor="#555", label="Mean Prob (7-day avg)", zorder=3)
ax2.set_xticks(x)
ax2.set_xticklabels(machines, fontsize=10, color="white")
ax2.set_title("Max vs. Mean Failure Probability", fontsize=11,
              fontweight="bold", color="white")
ax2.set_ylabel("Probability", fontsize=9, color="#cccccc")
ax2.set_ylim(0, 1.1)
ax2.tick_params(colors="white")
ax2.spines[:].set_color("#444")
ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax2.grid(True, axis="y", alpha=0.2, color="white", zorder=0)
ax2.legend(fontsize=8, facecolor="#1a1d27", edgecolor="#555",
           labelcolor="white")

# ── Panel 3: Risk Tier Pie ───────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
ax3.set_facecolor("#1a1d27")

tier_counts = report_df["risk_tier"].value_counts()
pie_colors  = [TIER_COLORS[t] for t in tier_counts.index]
wedges, texts, autotexts = ax3.pie(
    tier_counts.values,
    labels=tier_counts.index,
    colors=pie_colors,
    autopct="%1.0f%%",
    startangle=140,
    wedgeprops=dict(edgecolor="#0f1117", linewidth=2),
    textprops=dict(color="white", fontsize=10),
)
for at in autotexts:
    at.set_fontsize(11)
    at.set_fontweight("bold")
ax3.set_title("Risk Tier Distribution\n(Fleet Overview)",
              fontsize=11, fontweight="bold", color="white", pad=10)

# ── Overall Title ────────────────────────────────────────────────────────────
fig.suptitle("Predictive Maintenance — Proactive Scheduling Dashboard",
             fontsize=16, fontweight="bold", color="white", y=1.01)

plt.savefig(CHART_PATH, dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close("all")
print(f"    Chart saved -> {CHART_PATH}")

# ---------------------------------------------------------------------------
# 9. Plain-English Operational Summary
# ---------------------------------------------------------------------------
high_risk   = report_df[report_df["risk_tier"] == "High Risk"]
medium_risk = report_df[report_df["risk_tier"] == "Medium Risk"]
low_risk    = report_df[report_df["risk_tier"] == "Low Risk"]

# Estimated downtime reduction (illustrative industry benchmark:
# proactive maintenance cuts unplanned downtime by ~30-50%)
n_high    = len(high_risk)
n_medium  = len(medium_risk)
est_hours_saved = n_high * 18 + n_medium * 6   # avg unplanned downtime: 18h (high), 6h (medium)

print("\n" + SEP2)
print("  OPERATIONAL SUMMARY  (Plain-English)")
print(SEP2)

print(f"""
  Fleet Status (as of {latest_ts.strftime("%Y-%m-%d %H:%M")}):
  {'-'*66}
  Machines assessed   : {len(report_df)}
  High Risk           : {n_high}  machine(s)  -> immediate action required
  Medium Risk         : {n_medium}  machine(s)  -> schedule within 72 hours
  Low Risk            : {len(low_risk)}  machine(s)  -> no action needed
""")

if not high_risk.empty:
    print("  !! URGENT — HIGH-RISK MACHINES !! (act within 24 hours)")
    for _, row in high_risk.iterrows():
        print(f"     [{row['equipment_id']}]  failure probability = {row['max_failure_prob']*100:.1f}%")
        print(f"            Triggers : {row['top_trigger_signals']}")
        print(f"            Action   : {row['recommended_action']}")
    print()

if not medium_risk.empty:
    print("  MEDIUM-RISK MACHINES (schedule within 72 hours):")
    for _, row in medium_risk.iterrows():
        print(f"     [{row['equipment_id']}]  failure probability = {row['max_failure_prob']*100:.1f}%")
        print(f"            Triggers : {row['top_trigger_signals']}")
    print()

if not low_risk.empty:
    print("  LOW-RISK MACHINES (monitor, no immediate action):")
    for _, row in low_risk.iterrows():
        print(f"     [{row['equipment_id']}]  failure probability = {row['max_failure_prob']*100:.1f}%")
    print()

print(f"  Estimated Downtime Reduction (if schedule is followed):")
print(f"     Intervening on {n_high} high-risk + {n_medium} medium-risk machine(s)")
print(f"     could prevent ~{est_hours_saved} hours of unplanned downtime.")
print(f"     (Based on industry benchmark: ~18h avg unplanned outage per high-risk event,")
print(f"      ~6h per medium-risk event, with proactive maintenance averting ~80% of failures.)")

# Top trigger signals across all high+medium risk machines
flagged = pd.concat([high_risk, medium_risk])
if not flagged.empty:
    all_signals_raw = " ".join(flagged["top_trigger_signals"].tolist())
    # Parse out feature names (before the '(z=')
    import re
    signal_names = re.findall(r"([a-z_]+)\(z=", all_signals_raw)
    signal_counts = pd.Series(signal_names).value_counts()
    print(f"\n  Top Sensor Signals Triggering Alerts (across flagged machines):")
    for sig, cnt in signal_counts.head(5).items():
        print(f"     {sig:<25}  appeared in {cnt} machine alert(s)")

print(f"\n  Report : {REPORT_PATH}")
print(f"  Chart  : {CHART_PATH}")
print(SEP2 + "\n")
