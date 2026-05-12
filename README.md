# 🔧 Predictive Maintenance for Industrial Equipment

> **End-to-end Machine Learning pipeline to forecast equipment failures and schedule proactive maintenance — before breakdowns happen.**

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-enabled-red)
![LightGBM](https://img.shields.io/badge/LightGBM-enabled-brightgreen)
![SHAP](https://img.shields.io/badge/SHAP-explainability-purple)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Problem Statement

Industrial equipment failures cause **massive unplanned downtime**, safety incidents, and high repair costs. Traditional time-based maintenance is either too early (wasteful) or too late (catastrophic).

This project builds a **data-driven predictive maintenance system** that:
- Reads continuous sensor telemetry (temperature, vibration, pressure, RPM, oil level)
- Predicts **which machines are likely to fail** in the near future
- Automatically generates a **risk-tiered maintenance schedule** so engineers can act before failure occurs

---

## 🏆 Key Results

| Metric | Value |
|--------|-------|
| Best Model | **Random Forest Classifier** |
| Test Accuracy | **99.33%** |
| Failure Class F1-Score | **0.9336** |
| ROC-AUC | **0.9976** |
| PR-AUC | **0.9621** |
| Recall (failure detection) | **94.53%** — caught 415 of 439 real failures |
| Accuracy target (≥ 85%) | ✅ Exceeded by **+14.33%** |
| Estimated downtime saved | **~90 hours** per scheduling cycle |

---

## 🗂️ Project Structure

```
Predictive Maintenance for Industrial Equipment/
│
├── data/
│   ├── raw_sensor_data.csv          # 43,920 rows × 8 columns (generated)
│   ├── processed_train.csv          # 35,112 rows × 36 columns
│   └── processed_test.csv           # 8,778 rows × 36 columns
│
├── models/
│   ├── best_model.pkl               # Random Forest (F1 = 0.9336)
│   └── scaler.pkl                   # StandardScaler (fit on train only)
│
├── outputs/
│   ├── eda/                         # 10 EDA plots
│   ├── models/                      # 9 model evaluation plots + comparison CSV
│   ├── evaluation/                  # 6 deep evaluation plots (ROC, PR, SHAP)
│   └── maintenance_risk_chart.png   # Dashboard risk chart
│
├── reports/
│   ├── maintenance_schedule.csv     # Per-machine risk tiers & actions
│   └── final_report.md             # Full structured project report
│
├── generate_dataset.py             # Step 1: Synthetic data generation
├── eda.py                          # Step 2: Exploratory Data Analysis
├── preprocess.py                   # Step 3: Feature engineering pipeline
├── train_models.py                 # Step 4: Model training & comparison
├── evaluate_model.py               # Step 5: Deep evaluation + SHAP
├── maintenance_scheduler.py        # Step 6: Proactive scheduling system
└── README.md
```

---

## ⚙️ Pipeline Overview

```
Raw Sensor Data  →  EDA  →  Feature Engineering  →  Model Training
                                                          ↓
              Maintenance Schedule  ←  Risk Tiers  ←  Best Model
```

### Step-by-Step

| Step | Script | Description | Key Output |
|------|--------|-------------|------------|
| 1 | `generate_dataset.py` | Generates 1 year of hourly sensor data for 5 machines with realistic anomaly injection | `raw_sensor_data.csv` |
| 2 | `eda.py` | Time-series trends, histograms, boxplots, correlation heatmap, feature-failure analysis | 10 plots in `outputs/eda/` |
| 3 | `preprocess.py` | Missing value imputation, rolling window + lag features, label encoding, StandardScaler, time-based split | `processed_train.csv`, `processed_test.csv`, `scaler.pkl` |
| 4 | `train_models.py` | SMOTE resampling + trains LR, Random Forest, XGBoost, LightGBM; saves best model | `best_model.pkl`, comparison plots |
| 5 | `evaluate_model.py` | ROC curve, Precision-Recall curve, confusion matrix, feature importance, SHAP beeswarm & bar | 6 plots in `outputs/evaluation/` |
| 6 | `maintenance_scheduler.py` | Runs model on last 7 days, assigns risk tiers, generates actionable maintenance report | `maintenance_schedule.csv`, risk chart |

---

## 📊 Dataset

Synthetic time-series data simulating real industrial sensor telemetry:

| Property | Value |
|----------|-------|
| Records | 43,920 (5 machines × 8,784 hourly readings) |
| Time Range | 2024-01-01 to 2024-12-31 |
| Failure Rate | 5% (~2,195 events) |
| Missing Values | ~3% randomly injected |
| Random Seed | 42 (fully reproducible) |

**Sensors:**

| Feature | Unit | Normal Range |
|---------|------|-------------|
| temperature | °C | 60 – 90 |
| vibration | mm/s | 0.5 – 4.5 |
| pressure | bar | 1.0 – 6.0 |
| rotational_speed | RPM | 1000 – 3500 |
| oil_level | % | 30 – 100 |

**Anomaly Injection:** Temperature (+15–30°C) and vibration (+3–8 mm/s) spikes are injected in the 6–12 hours before each failure — mimicking real equipment degradation signatures.

---

## 🧠 Feature Engineering

33 features engineered from 5 raw sensor columns:

| Type | Count | Examples |
|------|-------|---------|
| Raw sensors | 5 | `temperature`, `vibration`, ... |
| Rolling window (6h): mean, std, max, min | 20 | `vibration_roll_mean`, `temperature_roll_std` |
| Lag features (1h, 3h, 6h) | 6 | `vibration_lag1`, `temperature_lag6` |
| Time feature | 1 | `hour_of_day` |
| Encoded ID | 1 | `equipment_id_enc` |

**Train/Test split:** Last 20% of timestamps = test set. **No shuffling** — temporal order strictly preserved to prevent data leakage.

---

## 🤖 Models & Performance

SMOTE applied to training data to address 19:1 class imbalance before training.

| Model | Accuracy | Precision | Recall | **F1** | AUC |
|-------|----------|-----------|--------|--------|-----|
| **Random Forest** 🏆 | **99.33%** | **92.22%** | 94.53% | **0.9336** | 0.9976 |
| LightGBM | 99.32% | 91.29% | 95.44% | 0.9332 | **0.9986** |
| XGBoost | 99.31% | 90.38% | **96.36%** | 0.9327 | 0.9985 |
| Logistic Regression | 97.00% | 63.66% | 93.39% | 0.7572 | 0.9917 |

> All metrics reported on the unseen test set. Precision, Recall, F1 are for the **failure class (class 1)**.

---

## 🔍 Top Failure Drivers (SHAP + Feature Importance)

Both Gini importance and SHAP independently confirm:

| Rank | Feature | Interpretation |
|------|---------|---------------|
| 🥇 1 | `vibration` | Mechanical bearing/shaft degradation |
| 🥈 2 | `vibration_roll_mean` | Sustained vibration elevation — early trend |
| 🥉 3 | `vibration_lag1` | Rapid recent change in vibration |

> **Actionable insight:** A sustained rise in vibration over 6 hours is the single strongest early-warning indicator of impending failure.

---

## 🗓️ Maintenance Scheduling System

The scheduler runs the trained model on the last 7 days of sensor data and assigns each machine a risk tier:

| Tier | Threshold | Action |
|------|-----------|--------|
| 🔴 High Risk | Prob ≥ 75% | Dispatch maintenance within **24 hours** |
| 🟠 Medium Risk | 50% ≤ Prob < 75% | Schedule within **72 hours** |
| 🟢 Low Risk | Prob < 50% | Continue monitoring |

**Output includes:**
- Per-machine failure probability (max and mean over 7-day window)
- Which sensors triggered the alert (z-score deviation)
- Recommended action per machine
- Estimated hours of downtime prevented

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/predictive-maintenance.git
cd predictive-maintenance
```

### 2. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm imbalanced-learn shap
```

### 3. Run the Full Pipeline
```bash
python generate_dataset.py      # ~30 sec  — generates dataset
python eda.py                   # ~30 sec  — EDA plots
python preprocess.py            # ~1 min   — feature engineering
python train_models.py          # ~3 min   — train all models
python evaluate_model.py        # ~3 min   — deep evaluation + SHAP
python maintenance_scheduler.py # ~30 sec  — maintenance schedule
```

All outputs are automatically saved to `data/`, `models/`, `outputs/`, and `reports/`.

---

## 🛠️ Tech Stack

| Category | Library |
|----------|---------|
| Data Processing | `pandas`, `numpy` |
| Visualisation | `matplotlib`, `seaborn` |
| ML Models | `scikit-learn`, `xgboost`, `lightgbm` |
| Imbalance Handling | `imbalanced-learn` (SMOTE) |
| Explainability | `shap` |
| Serialisation | `pickle` |

---

## 📈 Sample Outputs

**Maintenance Risk Dashboard** — color-coded by risk tier, with max vs. mean probability comparison and fleet-wide pie chart.

**SHAP Beeswarm Plot** — shows which features push each prediction toward failure, and by how much.

**ROC Curve** — AUC = 0.9976 with optimal threshold annotated.

*(All plots saved to `outputs/` after running the pipeline)*

---

## 📋 Requirements

- Python 3.8+
- No GPU required — all models run on CPU
- ~500 MB disk space for all outputs

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 👤 Author

Built as part of a placement assignment demonstrating end-to-end ML engineering for industrial IoT.

---

*All models trained with `random_state=42` for full reproducibility.*
