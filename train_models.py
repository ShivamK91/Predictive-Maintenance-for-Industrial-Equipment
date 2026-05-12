"""
Predictive Maintenance for Industrial Equipment
================================================
Script : train_models.py
Purpose: Train and evaluate multiple ML classifiers for failure prediction.
         - SMOTE oversampling on train only
         - Logistic Regression, Random Forest, XGBoost, LightGBM
         - Per-model: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
         - Best model (highest F1 on failure class) saved to /models/best_model.pkl
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import (accuracy_score, precision_score,
                                     recall_score, f1_score,
                                     roc_auc_score, confusion_matrix,
                                     classification_report)
from imblearn.over_sampling  import SMOTE
from xgboost                 import XGBClassifier
from lightgbm                import LGBMClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & Config
# ---------------------------------------------------------------------------
TRAIN_PATH   = os.path.join("data",   "processed_train.csv")
TEST_PATH    = os.path.join("data",   "processed_test.csv")
BEST_PATH    = os.path.join("models", "best_model.pkl")
OUT_DIR      = os.path.join("outputs", "models")
os.makedirs(OUT_DIR,   exist_ok=True)
os.makedirs("models",  exist_ok=True)

TARGET    = "failure"
DROP_COLS = ["timestamp", "equipment_id", TARGET]
SEED      = 42

SEP  = "-" * 65
SEP2 = "=" * 65

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
print("\n" + SEP2)
print("  PREDICTIVE MAINTENANCE - MODEL TRAINING & EVALUATION")
print(SEP2)

print("\n[1] Loading datasets ...")
train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)

# Drop non-feature columns that may have survived
drop_train = [c for c in DROP_COLS if c in train_df.columns]
drop_test  = [c for c in DROP_COLS if c in test_df.columns]

X_train = train_df.drop(columns=drop_train)
y_train = train_df[TARGET]
X_test  = test_df.drop(columns=drop_test)
y_test  = test_df[TARGET]

FEATURE_COLS = list(X_train.columns)

print(f"    Train : X={X_train.shape}, y distribution: {dict(y_train.value_counts().sort_index())}")
print(f"    Test  : X={X_test.shape},  y distribution: {dict(y_test.value_counts().sort_index())}")

# ---------------------------------------------------------------------------
# 2. SMOTE on training data only
# ---------------------------------------------------------------------------
print("\n[2] Applying SMOTE to balance training classes ...")
smote = SMOTE(random_state=SEED)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"    Before SMOTE: {dict(pd.Series(y_train).value_counts().sort_index())}")
print(f"    After  SMOTE: {dict(pd.Series(y_train_res).value_counts().sort_index())}")
print(f"    Resampled train shape: {X_train_res.shape}")

# ---------------------------------------------------------------------------
# 3. Define Models
# ---------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=SEED, n_jobs=-1
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=SEED, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100, learning_rate=0.1, random_state=SEED,
        eval_metric="logloss", verbosity=0, use_label_encoder=False,
        n_jobs=-1
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=100, learning_rate=0.1, random_state=SEED,
        verbose=-1, n_jobs=-1
    ),
}

# ---------------------------------------------------------------------------
# 4. Train, Evaluate, Plot Confusion Matrices
# ---------------------------------------------------------------------------
print("\n[3] Training and evaluating models ...")
print(SEP)

results = {}

def plot_confusion_matrix(cm, model_name: str, save_path: str):
    """Plot and save a styled confusion matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))
    labels  = ["No Failure (0)", "Failure (1)"]
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.5, linecolor="#ccc",
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax
    )
    ax.set_xlabel("Predicted Label",  fontsize=11)
    ax.set_ylabel("True Label",       fontsize=11)
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=13,
                 fontweight="bold", pad=12)

    # Annotate TP / TN / FP / FN
    tn, fp, fn, tp = cm.ravel()
    stats_text = (f"TN={tn}  FP={fp}\nFN={fn}  TP={tp}\n"
                  f"Recall={tp/(tp+fn):.3f}  Precision={tp/(tp+fp):.3f}")
    ax.text(1.02, 0.5, stats_text, transform=ax.transAxes,
            fontsize=9, va="center",
            bbox=dict(boxstyle="round,pad=0.4", fc="#f0f4ff", ec="#aaa"))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")


for name, model in models.items():
    print(f"\n  Training: {name} ...")
    model.fit(X_train_res, y_train_res)

    y_pred     = model.predict(X_test)
    y_prob     = (model.predict_proba(X_test)[:, 1]
                  if hasattr(model, "predict_proba") else None)

    acc       = accuracy_score(y_test, y_pred)
    prec      = precision_score(y_test, y_pred, zero_division=0)
    rec       = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    roc_auc   = roc_auc_score(y_test, y_prob) if y_prob is not None else float("nan")
    cm        = confusion_matrix(y_test, y_pred)

    results[name] = {
        "Accuracy":  round(acc,     4),
        "Precision": round(prec,    4),
        "Recall":    round(rec,     4),
        "F1-Score":  round(f1,      4),
        "ROC-AUC":   round(roc_auc, 4),
        "model":     model,
    }

    print(f"    Accuracy  : {acc:.4f}")
    print(f"    Precision : {prec:.4f}  (failure class)")
    print(f"    Recall    : {rec:.4f}  (failure class)")
    print(f"    F1-Score  : {f1:.4f}  (failure class)")
    print(f"    ROC-AUC   : {roc_auc:.4f}")

    print(f"\n    Classification Report:\n"
          f"{classification_report(y_test, y_pred, target_names=['No Failure','Failure'])}")

    # Save confusion matrix plot
    safe_name = name.lower().replace(" ", "_")
    cm_path   = os.path.join(OUT_DIR, f"cm_{safe_name}.png")
    plot_confusion_matrix(cm, name, cm_path)
    print(f"    Confusion matrix saved -> {cm_path}")

# ---------------------------------------------------------------------------
# 5. Summary Comparison Table
# ---------------------------------------------------------------------------
print("\n" + SEP2)
print("  MODEL COMPARISON SUMMARY")
print(SEP2)

summary_df = pd.DataFrame(
    {name: {k: v for k, v in metrics.items() if k != "model"}
     for name, metrics in results.items()}
).T.sort_values("F1-Score", ascending=False)

print("\n" + summary_df.to_string())

# Save summary table as CSV
summary_csv = os.path.join("outputs", "models", "model_comparison.csv")
summary_df.drop(columns=[], errors="ignore").to_csv(summary_csv)
print(f"\n  Summary table saved -> {summary_csv}")

# ---------------------------------------------------------------------------
# 5b. Comparison Bar Chart (all metrics side-by-side)
# ---------------------------------------------------------------------------
plot_metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
plot_df      = summary_df[plot_metrics].reset_index().rename(columns={"index": "Model"})
plot_df_melt = plot_df.melt(id_vars="Model", var_name="Metric", value_name="Score")

palette = sns.color_palette("Set2", len(plot_metrics))
fig, ax  = plt.subplots(figsize=(14, 6))
bar_plot  = sns.barplot(
    data=plot_df_melt, x="Model", y="Score", hue="Metric",
    palette=palette, edgecolor="#333", linewidth=0.5, ax=ax
)
ax.set_title("Model Comparison - All Evaluation Metrics",
             fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Model", fontsize=11)
ax.set_ylabel("Score", fontsize=11)
ax.set_ylim(0, 1.12)
ax.axhline(0.5, ls="--", color="#aaa", lw=0.8)
ax.legend(title="Metric", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
ax.bar_label(bar_plot.containers[plot_metrics.index("F1-Score")],
             fmt="%.3f", fontsize=7.5, padding=2)
for container in bar_plot.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=6.5, padding=1, rotation=90)
plt.tight_layout()
bar_chart_path = os.path.join(OUT_DIR, "model_comparison_bar.png")
plt.savefig(bar_chart_path, dpi=150, bbox_inches="tight")
plt.close("all")
print(f"  Comparison bar chart saved -> {bar_chart_path}")

# ---------------------------------------------------------------------------
# 6. Save Best Model (highest F1 on failure class)
# ---------------------------------------------------------------------------
best_name  = summary_df["F1-Score"].idxmax()
best_f1    = summary_df.loc[best_name, "F1-Score"]
best_model = results[best_name]["model"]

with open(BEST_PATH, "wb") as f:
    pickle.dump({"model": best_model, "name": best_name,
                 "features": FEATURE_COLS, "f1_score": best_f1}, f)

print(f"\n  Best model: {best_name}  (F1 = {best_f1:.4f})")
print(f"  Saved to  : {BEST_PATH}")

# ---------------------------------------------------------------------------
# Feature Importances (tree-based models)
# ---------------------------------------------------------------------------
for name, metrics in results.items():
    mdl = metrics["model"]
    if hasattr(mdl, "feature_importances_"):
        fi = pd.Series(mdl.feature_importances_, index=FEATURE_COLS)
        fi = fi.sort_values(ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(10, 6))
        colors  = ["#E8544C" if i < 3 else "#4C9BE8" for i in range(len(fi))]
        bars    = ax.barh(fi.index[::-1], fi.values[::-1],
                          color=colors[::-1], edgecolor="#333", lw=0.5)
        ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
        ax.set_xlabel("Feature Importance", fontsize=10)
        ax.set_title(f"Top 15 Feature Importances - {name}",
                     fontsize=13, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        safe_n = name.lower().replace(" ", "_")
        fi_path = os.path.join(OUT_DIR, f"feature_importance_{safe_n}.png")
        plt.savefig(fi_path, dpi=150, bbox_inches="tight")
        plt.close("all")
        print(f"  Feature importance saved -> {fi_path}")

print("\n" + SEP2 + "\n")
