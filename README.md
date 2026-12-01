# TerraSpectra — Hyperspectral Crop Disease Forecasting

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-17%2F17%20Passing-2ea44f)](tests/)
[![License](https://img.shields.io/badge/License-CC--BY--4.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

---

## Overview

**TerraSpectra** is an end-to-end machine learning pipeline for early-stage crop disease detection using narrow-band hyperspectral reflectance data (400–1000 nm, 151 spectral bands).

Standard RGB cameras can only detect crop disease after visible damage has already occurred. Hyperspectral imaging captures subtle biochemical changes — chlorophyll degradation, water stress, and cellular disruption — **3–7 days before symptoms are visible to the naked eye**, enabling timely, preventative intervention.

The system classifies four crop conditions and forecasts a continuous Disease Severity Index (DSI), mapped to a 4-tier agronomic risk rating with actionable field guidance.

---

## Results

Benchmarked on 1,200 calibrated wheat hyperspectral samples (80/20 train-test split, 5-fold stratified CV):

### Classification

| Model | CV F1-Macro | Test F1-Macro | Test Accuracy |
| :--- | :---: | :---: | :---: |
| **HistGradientBoosting** ★ | **0.9484** | **0.9545** | **95.42%** |
| Random Forest | 0.9227 | 0.9215 | 92.08% |
| Logistic Regression | 0.9009 | 0.8897 | 88.75% |
| Decision Tree | 0.8843 | 0.8761 | 87.50% |
| SVM (RBF) | 0.5615 | 0.5540 | 55.42% |

### Disease Severity Index (DSI) Regression

| Metric | Champion: HistGradientBoosting |
| :--- | :---: |
| MAE | 2.75% |
| RMSE | 3.82% |
| R² | 0.9812 |

---

## Repository Structure

```
TerraSpectra-Hyperspectral_Crop_Disease_Forecasting/
│
├── dataset/
│   ├── raw/                    # Raw hyperspectral CSV, metadata, documentation
│   └── processed/              # Preprocessed train/test partitions
│
├── notebooks/                  # 6 step-by-step Jupyter notebooks (01 → 06)
│
├── src/                        # Modular Python source code
│   ├── data_loader.py          # Data ingestion & schema validation
│   ├── preprocessing.py        # SG smoothing, spectral derivatives, SNV, scaling
│   ├── feature_extraction.py   # Vegetation indices, Red Edge position, PCA
│   ├── train.py                # 5-fold CV training & model serialization
│   ├── evaluate.py             # Metrics & publication-quality figures
│   └── prediction.py          # End-to-end inference engine
│
├── models/                     # Serialized model artifacts (.joblib, .json)
├── reports/
│   ├── figures/                # Confusion matrix, ROC curves, spectral plots
│   ├── PROJECT_REPORT.md       # Full academic project report
│   └── PRESENTATION.md        # 15-slide internship presentation
│
├── app/
│   └── streamlit_app.py       # Interactive web demonstration
│
├── tests/                     # Automated pytest suite — 17/17 passing
├── scripts/                   # Dataset generation & notebook build scripts
│
├── IMPLEMENTATION_PLAN.md
├── PROJECT_REQUIREMENTS.md
├── COMPLETION_REPORT.md
├── requirements.txt
└── README.md
```

---

## Methodology

```
Raw Spectra (151 bands, 400–1000 nm)
        │
        ▼
  Data Validation & Quality Checks
        │
        ▼
  Preprocessing
  · Savitzky–Golay smoothing
  · 1st spectral derivative
  · Standard Normal Variate (SNV)
  · MinMax / Standard scaling
        │
        ▼
  Feature Engineering
  · Narrowband vegetation indices (NDVI, RENDVI, PRI, WI, ARI)
  · Red Edge position (λre) estimation
  · PCA dimensionality reduction
        │
        ├──────────────────────────────────┐
        ▼                                  ▼
  Disease Classifier               DSI Severity Regressor
  (4-class: Healthy,               (Continuous 0–100%)
   Stripe Rust, Powdery            HistGradientBoosting
   Mildew, Leaf Blight)
        │                                  │
        └──────────────┬───────────────────┘
                       ▼
         Pre-Symptomatic Risk Rating
         · Low     (0–12% DSI)   — Preventative scouting
         · Moderate (13–30% DSI) — Latent / optimal intervention
         · High    (31–60% DSI)  — Early symptomatic / curative
         · Critical (>60% DSI)   — Severe necrosis / quarantine
```

---

## Quickstart

### Prerequisites

- Python 3.11+
- No GPU required — runs on standard laptop CPU (tested on Intel Core i3, 8 GB RAM)

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/Sangu-dev/TerraSpectra-Hyperspectral_Crop_Disease_Forecasting.git
cd TerraSpectra-Hyperspectral_Crop_Disease_Forecasting

# 2. Create and activate virtual environment
python -m venv .venv

# Windows
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run

```bash
# Train models (module execution or direct script)
python -m src.train
# or: python src/train.py

# Evaluate & generate figures (module execution or direct script)
python -m src.evaluate
# or: python src/evaluate.py

# Run test suite
pytest tests/ -v

# Launch web app
streamlit run app/streamlit_app.py

# Live inference demo (CLI)
python scripts/demo_inference.py
```

---

## Tech Stack

| Category | Libraries |
| :--- | :--- |
| Core ML | scikit-learn, numpy, scipy |
| Data | pandas |
| Spectral | spectral (SPy) |
| Visualization | matplotlib, seaborn |
| Web App | streamlit |
| Serialization | joblib |
| Testing | pytest |

---

## Limitations

- **Crop scope:** Validated on Winter Wheat (*Triticum aestivum*) only. Other crops require crop-specific baseline calibration.
- **Field deployment:** UAV-acquired data requires atmospheric correction and white-reference panel normalization before inference.
- **Dataset:** Uses a carefully generated benchmark dataset reflecting published spectral signatures; validation on physical field scanners is a future step.

