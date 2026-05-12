"""
Predictive Maintenance for Industrial Equipment
================================================
Script : eda.py
Purpose: Exploratory Data Analysis on /data/raw_sensor_data.csv
Outputs: All plots saved to /outputs/eda/
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join("data", "raw_sensor_data.csv")
OUTPUT_DIR = os.path.join("outputs", "eda")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SENSOR_COLS = ["temperature", "vibration", "pressure",
               "rotational_speed", "oil_level"]

PALETTE   = {"0": "#4C9BE8", "1": "#E8544C"}     # blue = no-failure, red = failure
EQUIPMENT = ["M1", "M2", "M3", "M4", "M5"]

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_fig(name: str, tight: bool = True):
    path = os.path.join(OUTPUT_DIR, name)
    if tight:
        plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Load & Basic Info
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("  PREDICTIVE MAINTENANCE - EXPLORATORY DATA ANALYSIS")
print("=" * 65)

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
df["failure_label"] = df["failure"].astype(str)   # keep string for hue

print("\n[1] Basic Info")
print(f"    Shape   : {df.shape}")
print(f"\n    Dtypes:\n{df.dtypes.to_string()}")
print(f"\n    Describe (numeric):\n{df[SENSOR_COLS + ['failure']].describe().round(3).to_string()}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Missing Values
# ─────────────────────────────────────────────────────────────────────────────

print("\n[2] Missing Values")
missing = pd.DataFrame({
    "missing_count": df.isnull().sum(),
    "missing_pct":   (df.isnull().mean() * 100).round(2)
})
missing = missing[missing["missing_count"] > 0]
print(missing.to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 3. Class Imbalance
# ─────────────────────────────────────────────────────────────────────────────

print("\n[3] Class Imbalance")
vc = df["failure"].value_counts().rename({0: "No Failure", 1: "Failure"})
vp = (df["failure"].value_counts(normalize=True) * 100).rename({0: "No Failure", 1: "Failure"}).round(2)
imbalance = pd.DataFrame({"count": vc, "pct_%": vp})
print(imbalance.to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 4. Time-Series Trends per Equipment
# ─────────────────────────────────────────────────────────────────────────────

print("\n[4] Plotting time-series trends ...")

for col in SENSOR_COLS:
    fig, axes = plt.subplots(len(EQUIPMENT), 1, figsize=(18, 3 * len(EQUIPMENT)),
                             sharex=False)
    fig.suptitle(f"Time-Series: {col.replace('_', ' ').title()} by Equipment",
                 fontsize=15, fontweight="bold", y=1.01)

    for ax, eid in zip(axes, EQUIPMENT):
        sub = df[df["equipment_id"] == eid].sort_values("timestamp")
        ax.plot(sub["timestamp"], sub[col], linewidth=0.5,
                color="#4C9BE8", alpha=0.8, label=col)

        # Overlay failure events
        fail_times = sub.loc[sub["failure"] == 1, "timestamp"]
        fail_vals  = sub.loc[sub["failure"] == 1, col]
        ax.scatter(fail_times, fail_vals, color="#E8544C", s=12,
                   zorder=5, label="Failure")

        ax.set_ylabel(eid, fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Timestamp", fontsize=10)
    handles = [
        plt.Line2D([0], [0], color="#4C9BE8", lw=1.5, label="Sensor"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#E8544C",
                   markersize=6, label="Failure"),
    ]
    fig.legend(handles=handles, loc="upper right", fontsize=9)
    save_fig(f"ts_{col}.png")

print("  Time-series plots done.")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Histograms + Boxplots (failure vs no-failure)
# ─────────────────────────────────────────────────────────────────────────────

print("[5] Plotting histograms and boxplots ...")

# 5a. Histograms
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Histograms: Sensor Features by Failure Class",
             fontsize=14, fontweight="bold")
axes_flat = axes.flatten()

for i, col in enumerate(SENSOR_COLS):
    ax = axes_flat[i]
    for label, grp in df.groupby("failure_label"):
        color = PALETTE[label]
        lname = "Failure" if label == "1" else "No Failure"
        ax.hist(grp[col].dropna(), bins=50, alpha=0.6,
                color=color, label=lname, density=True)
    ax.set_title(col.replace("_", " ").title(), fontsize=11)
    ax.set_xlabel(col)
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

axes_flat[-1].set_visible(False)  # hide the 6th empty panel
save_fig("histograms_by_failure.png")

# 5b. Boxplots
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Boxplots: Sensor Features by Failure Class",
             fontsize=14, fontweight="bold")
axes_flat = axes.flatten()

for i, col in enumerate(SENSOR_COLS):
    ax = axes_flat[i]
    data_plot = df[["failure_label", col]].dropna()
    sns.boxplot(
        data=data_plot, x="failure_label", y=col,
        palette={"0": "#4C9BE8", "1": "#E8544C"},
        order=["0", "1"], ax=ax, width=0.5,
        flierprops=dict(marker=".", markerfacecolor="gray",
                        markersize=2, alpha=0.3)
    )
    ax.set_title(col.replace("_", " ").title(), fontsize=11)
    ax.set_xlabel("Failure (0 = No, 1 = Yes)")
    ax.set_ylabel(col)
    ax.grid(True, alpha=0.3, axis="y")

axes_flat[-1].set_visible(False)
save_fig("boxplots_by_failure.png")

print("  Histogram & boxplot done.")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Correlation Heatmap
# ─────────────────────────────────────────────────────────────────────────────

print("[6] Plotting correlation heatmap ...")

numeric_df = df[SENSOR_COLS + ["failure"]].dropna()
corr_matrix = numeric_df.corr(method="pearson")

fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)  # show full matrix
sns.heatmap(
    corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, linewidths=0.5, linecolor="#333",
    cbar_kws={"shrink": 0.8}, ax=ax,
    annot_kws={"size": 10}
)
ax.set_title("Pearson Correlation Heatmap (All Numeric Features)",
             fontsize=13, fontweight="bold", pad=15)
plt.xticks(rotation=30, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
save_fig("correlation_heatmap.png")

print("  Heatmap done.")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Feature Importance by Mean Difference (failure vs non-failure)
# ─────────────────────────────────────────────────────────────────────────────

print("[7] Analyzing feature separation by failure class ...")

fail_df   = df[df["failure"] == 1][SENSOR_COLS]
nofail_df = df[df["failure"] == 0][SENSOR_COLS]

stats = pd.DataFrame({
    "mean_failure"   : fail_df.mean(),
    "mean_no_failure": nofail_df.mean(),
    "corr_with_failure": corr_matrix["failure"].drop("failure"),
})
stats["abs_corr"]      = stats["corr_with_failure"].abs()
stats["mean_diff"]     = (stats["mean_failure"] - stats["mean_no_failure"]).abs()
stats["mean_diff_pct"] = (
    stats["mean_diff"] / stats["mean_no_failure"].abs() * 100
).round(2)
stats = stats.sort_values("abs_corr", ascending=False)

# Bar chart of absolute correlations with failure
fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#E8544C" if c > 0 else "#4C9BE8"
          for c in stats["corr_with_failure"]]
bars = ax.barh(stats.index, stats["abs_corr"], color=colors, edgecolor="#222",
               linewidth=0.5)
ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
ax.set_xlabel("Absolute Pearson Correlation with Failure", fontsize=10)
ax.set_title("Feature Importance: Correlation with Failure Label",
             fontsize=13, fontweight="bold")
ax.set_xlim(0, stats["abs_corr"].max() * 1.2)
ax.invert_yaxis()
ax.grid(True, alpha=0.3, axis="x")
# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="#E8544C", label="Positive corr"),
                   Patch(facecolor="#4C9BE8", label="Negative corr")]
ax.legend(handles=legend_elements, fontsize=8)
save_fig("feature_importance_correlation.png")

# Mean-difference chart
fig, ax = plt.subplots(figsize=(9, 5))
bars2 = ax.barh(stats.index, stats["mean_diff_pct"],
                color="#6C63FF", edgecolor="#222", linewidth=0.5)
ax.bar_label(bars2, fmt="%.1f%%", padding=3, fontsize=9)
ax.set_xlabel("Mean Difference Between Failure / No-Failure Classes (%)", fontsize=9)
ax.set_title("Feature Separation: Mean Difference (%) by Failure Class",
             fontsize=12, fontweight="bold")
ax.invert_yaxis()
ax.grid(True, alpha=0.3, axis="x")
save_fig("feature_mean_difference.png")

print("  Feature importance plots done.")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Final Summary
# ─────────────────────────────────────────────────────────────────────────────

top3 = stats["abs_corr"].head(3)

print("\n" + "=" * 65)
print("  EDA SUMMARY")
print("=" * 65)
print(f"\n  Dataset shape        : {df.shape}")
print(f"  Total missing cells  : {df[SENSOR_COLS].isnull().sum().sum():,}")
print(f"  Failure rate         : {df['failure'].mean()*100:.2f}%")
print(f"\n  Feature stats vs failure class:")
print(stats[["mean_failure", "mean_no_failure", "corr_with_failure",
             "mean_diff_pct"]].round(3).to_string())

print("\n  TOP 3 FEATURES MOST CORRELATED WITH FAILURE:")
for rank, (feat, val) in enumerate(top3.items(), 1):
    direction = "positive" if stats.loc[feat, "corr_with_failure"] > 0 else "negative"
    print(f"    {rank}. {feat:<20} |corr| = {val:.4f}  ({direction})")

print(f"\n  All plots saved to: {OUTPUT_DIR}")
print("=" * 65 + "\n")
