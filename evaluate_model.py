"""
Predictive Maintenance for Industrial Equipment
================================================
Script : evaluate_model.py
Purpose: Deep evaluation of the best trained model.
         - Confusion Matrix, ROC Curve, Precision-Recall Curve
         - Feature Importance (top 15, top 3 highlighted)
         - SHAP beeswarm + bar summary plots
         - Printed conclusion with top 3 failure drivers
Outputs: /outputs/evaluation/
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
import seaborn as sns
import shap

from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc,
    precision_recall_curve, average_precision_score,
    precision_score, recall_score, f1_score, roc_auc_score,
    accuracy_score
)

warnings.filterwarnings("ignore")
shap.initjs()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join("models", "best_model.pkl")
TEST_PATH  = os.path.join("data",   "processed_test.csv")
OUT_DIR    = os.path.join("outputs", "evaluation")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET    = "failure"
DROP_COLS = ["timestamp", "equipment_id", TARGET]

SEP  = "-" * 65
SEP2 = "=" * 65

# Shared style
plt.rcParams.update({
    "font.family"  : "DejaVu Sans",
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "figure.dpi"        : 150,
})

def save(name: str):
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"    Saved -> {path}")
    return path

# ===========================================================================
# 1. Load Model & Test Data
# ===========================================================================
print("\n" + SEP2)
print("  PREDICTIVE MAINTENANCE - DEEP MODEL EVALUATION")
print(SEP2)

print("\n[1] Loading model and test data ...")
with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

model        = bundle["model"]
model_name   = bundle["name"]
feature_cols = bundle["features"]
saved_f1     = bundle["f1_score"]

print(f"    Model     : {model_name}")
print(f"    Features  : {len(feature_cols)}")
print(f"    Saved F1  : {saved_f1:.4f}")

test_df = pd.read_csv(TEST_PATH)
drop    = [c for c in DROP_COLS if c in test_df.columns]
X_test  = test_df.drop(columns=drop)[feature_cols]
y_test  = test_df[TARGET]

y_pred  = model.predict(X_test)
y_prob  = model.predict_proba(X_test)[:, 1]

print(f"    Test shape: {X_test.shape}")
print(f"    Failure rate in test: {y_test.mean()*100:.2f}%")

# Metrics
acc     = accuracy_score(y_test, y_pred)
prec    = precision_score(y_test, y_pred,  zero_division=0)
rec     = recall_score(y_test, y_pred,     zero_division=0)
f1      = f1_score(y_test, y_pred,         zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)
avg_prec= average_precision_score(y_test, y_prob)

# ===========================================================================
# 2a. Confusion Matrix
# ===========================================================================
print("\n[2] Generating evaluation plots ...")
print("  [2a] Confusion Matrix ...")

cm     = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Failure", "Failure"]
)
disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")

# Annotate each cell with extra context
cell_texts = [
    (0, 0, f"TN\n{tn:,}", "#1a5276"),
    (0, 1, f"FP\n{fp:,}", "#922b21"),
    (1, 0, f"FN\n{fn:,}", "#922b21"),
    (1, 1, f"TP\n{tp:,}", "#1a5276"),
]
for row, col, txt, clr in cell_texts:
    ax.text(col, row + 0.28, txt, ha="center", va="center",
            fontsize=9, color=clr, fontweight="bold")

ax.set_title(f"Confusion Matrix — {model_name}\n"
             f"Precision={prec:.3f}  Recall={rec:.3f}  F1={f1:.3f}",
             fontsize=12, fontweight="bold", pad=14)
ax.set_xlabel("Predicted Label", fontsize=11)
ax.set_ylabel("True Label",      fontsize=11)
save("confusion_matrix.png")

# ===========================================================================
# 2b. ROC Curve
# ===========================================================================
print("  [2b] ROC Curve ...")

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc_val = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, color="#E8544C", lw=2.5,
        label=f"{model_name}  (AUC = {roc_auc_val:.4f})")
ax.fill_between(fpr, tpr, alpha=0.08, color="#E8544C")
ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Classifier (AUC = 0.50)")
ax.set_xlim([-0.01, 1.01])
ax.set_ylim([-0.01, 1.05])
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate",  fontsize=12)
ax.set_title("ROC Curve — Receiver Operating Characteristic",
             fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.grid(True, alpha=0.25)

# Annotate optimal threshold (closest to top-left)
optimal_idx   = np.argmax(tpr - fpr)
optimal_fpr   = fpr[optimal_idx]
optimal_tpr   = tpr[optimal_idx]
ax.scatter(optimal_fpr, optimal_tpr, marker="*", s=220,
           color="#2e86c1", zorder=5, label="Optimal threshold")
ax.annotate(f"  Optimal\n  FPR={optimal_fpr:.3f}\n  TPR={optimal_tpr:.3f}",
            xy=(optimal_fpr, optimal_tpr),
            xytext=(optimal_fpr + 0.08, optimal_tpr - 0.12),
            fontsize=8.5, color="#2e86c1",
            arrowprops=dict(arrowstyle="->", color="#2e86c1", lw=1.2))
ax.legend(loc="lower right", fontsize=10)
save("roc_curve.png")

# ===========================================================================
# 2c. Precision-Recall Curve
# ===========================================================================
print("  [2c] Precision-Recall Curve ...")

precision_vals, recall_vals, thresholds_pr = precision_recall_curve(y_test, y_prob)
baseline = y_test.mean()

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(recall_vals, precision_vals, color="#27ae60", lw=2.5,
        label=f"{model_name}  (AP = {avg_prec:.4f})")
ax.fill_between(recall_vals, precision_vals, alpha=0.08, color="#27ae60")
ax.axhline(baseline, ls="--", color="#999", lw=1.2,
           label=f"Baseline (failure rate = {baseline:.3f})")

# Highlight operating point matching best F1 on test
f1_curve = 2 * precision_vals[:-1] * recall_vals[:-1] / (
    precision_vals[:-1] + recall_vals[:-1] + 1e-9)
best_pr_idx = np.argmax(f1_curve)
ax.scatter(recall_vals[best_pr_idx], precision_vals[best_pr_idx],
           marker="*", s=220, color="#e67e22", zorder=5)
ax.annotate(f"  Best F1={f1_curve[best_pr_idx]:.3f}\n"
            f"  @thresh={thresholds_pr[best_pr_idx]:.3f}",
            xy=(recall_vals[best_pr_idx], precision_vals[best_pr_idx]),
            xytext=(recall_vals[best_pr_idx] - 0.22,
                    precision_vals[best_pr_idx] - 0.12),
            fontsize=8.5, color="#e67e22",
            arrowprops=dict(arrowstyle="->", color="#e67e22", lw=1.2))

ax.set_xlabel("Recall",    fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Precision-Recall Curve\n(critical for imbalanced failure detection)",
             fontsize=13, fontweight="bold")
ax.legend(loc="upper right", fontsize=10)
ax.set_xlim([0, 1.02])
ax.set_ylim([0, 1.05])
ax.grid(True, alpha=0.25)
save("precision_recall_curve.png")

# ===========================================================================
# 3. Feature Importance (Top 15, Top 3 highlighted)
# ===========================================================================
print("\n[3] Feature Importance ...")

fi = pd.Series(model.feature_importances_, index=feature_cols)
fi_top15 = fi.sort_values(ascending=False).head(15)

colors = []
for i, feat in enumerate(fi_top15.index):
    if i == 0:
        colors.append("#c0392b")   # 1st — deep red
    elif i == 1:
        colors.append("#e67e22")   # 2nd — orange
    elif i == 2:
        colors.append("#f1c40f")   # 3rd — gold
    else:
        colors.append("#4C9BE8")   # rest — blue

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.barh(
    fi_top15.index[::-1], fi_top15.values[::-1],
    color=colors[::-1], edgecolor="#333", linewidth=0.5, height=0.65
)
ax.bar_label(bars, fmt="%.4f", fontsize=9, padding=4)

# Top-3 legend
legend_patches = [
    mpatches.Patch(color="#c0392b", label=f"#1  {fi_top15.index[0]}"),
    mpatches.Patch(color="#e67e22", label=f"#2  {fi_top15.index[1]}"),
    mpatches.Patch(color="#f1c40f", label=f"#3  {fi_top15.index[2]}"),
    mpatches.Patch(color="#4C9BE8", label="Other features"),
]
ax.legend(handles=legend_patches, loc="lower right", fontsize=9,
          title="Feature Rank", title_fontsize=9)

ax.set_xlabel("Feature Importance (Gini)", fontsize=11)
ax.set_title(f"Top 15 Feature Importances — {model_name}",
             fontsize=13, fontweight="bold")
ax.set_xlim(0, fi_top15.max() * 1.18)
ax.grid(True, axis="x", alpha=0.3)
save("feature_importance.png")

# ===========================================================================
# 4. SHAP Explanations
# ===========================================================================
print("\n[4] Computing SHAP values (TreeExplainer) ...")

# Use a sample for speed — SHAP on full test can be slow for RF
SHAP_SAMPLE = min(2000, len(X_test))
X_shap = X_test.sample(n=SHAP_SAMPLE, random_state=42)

explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_shap)

# Normalise to 2-D array for class-1 (failure)
# sklearn RF -> list of two 2-D arrays  OR  single 3-D array (samples, feats, classes)
if isinstance(shap_values, list):
    sv = shap_values[1]          # list[1] = class-1 SHAP values (2-D)
elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    sv = shap_values[:, :, 1]    # 3-D -> slice class 1  (2-D)
else:
    sv = shap_values             # already 2-D

print(f"    SHAP values computed on {SHAP_SAMPLE} test samples.")

# 4a. Beeswarm (summary) plot
print("  [4a] SHAP beeswarm summary plot ...")
fig, ax = plt.subplots(figsize=(11, 8))
shap.summary_plot(
    sv, X_shap,
    feature_names=feature_cols,
    plot_type="dot",
    max_display=15,
    show=False,
    plot_size=None,
    color_bar_label="Feature Value"
)
plt.title(f"SHAP Beeswarm Plot — {model_name}\n"
          f"(impact on Failure prediction, sample n={SHAP_SAMPLE})",
          fontsize=12, fontweight="bold", pad=12)
plt.tight_layout()
save("shap_beeswarm.png")

# 4b. Bar plot (mean |SHAP|)
print("  [4b] SHAP bar summary plot ...")
fig, ax = plt.subplots(figsize=(11, 7))
shap.summary_plot(
    sv, X_shap,
    feature_names=feature_cols,
    plot_type="bar",
    max_display=15,
    show=False,
    plot_size=None,
    color=["#E8544C"],
)
plt.title(f"SHAP Bar Plot — Mean |SHAP Value| — {model_name}",
          fontsize=12, fontweight="bold", pad=12)
plt.tight_layout()
save("shap_bar.png")

# SHAP-based top-3
shap_importance = pd.Series(
    np.abs(sv).mean(axis=0), index=feature_cols
).sort_values(ascending=False)

shap_top3 = shap_importance.head(3)

# ===========================================================================
# 5. Conclusion
# ===========================================================================
print("\n" + SEP2)
print("  EVALUATION CONCLUSION")
print(SEP2)

print(f"\n  Model          : {model_name}")
print(f"  Test samples   : {len(y_test):,}  (failure={y_test.sum():,}, rate={y_test.mean()*100:.2f}%)")
print(f"\n  Performance on unseen test set:")
print(f"    Accuracy   : {acc:.4f}")
print(f"    Precision  : {prec:.4f}  <- of all alerted failures, {prec*100:.1f}% were real")
print(f"    Recall     : {rec:.4f}  <- detected {rec*100:.1f}% of all actual failures")
print(f"    F1-Score   : {f1:.4f}")
print(f"    ROC-AUC    : {roc_auc:.4f}")
print(f"    Avg Precision (PR-AUC): {avg_prec:.4f}")

print(f"\n  TOP 3 FEATURES DRIVING EQUIPMENT FAILURES")
print(f"  (by Gini feature importance from {model_name})")
for rank, (feat, val) in enumerate(fi_top15.head(3).items(), 1):
    print(f"    {rank}. {feat:<30}  importance = {val:.4f}")

print(f"\n  TOP 3 FEATURES BY SHAP MEAN |VALUE|")
for rank, (feat, val) in enumerate(shap_top3.items(), 1):
    print(f"    {rank}. {feat:<30}  mean|SHAP| = {val:.4f}")

print(f"\n  All evaluation plots saved to: {OUT_DIR}")
print(SEP2 + "\n")
