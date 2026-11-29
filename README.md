<div align="center">

# TerraSpectra
### Hyperspectral Crop Disease Forecasting

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6+-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-15%2F15%20Passing-22c55e?style=flat-square)](tests/)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey?style=flat-square)](https://creativecommons.org/licenses/by/4.0/)

*Internship Project · Data Associate L1 · Infotact Solutions · Nov–Dec 2026*

</div>

---

## Overview

**TerraSpectra** is an end-to-end machine learning pipeline that analyzes narrow-band hyperspectral reflectance data (400–1000 nm, 151 bands) to identify and forecast fungal crop diseases — before visible symptoms appear.

Standard RGB cameras detect symptoms only after irreversible cellular damage. Hyperspectral imaging detects chloroplast degradation, xanthophyll disruption, and mesophyll collapse **3–7 days earlier**, enabling timely intervention and yield protection.

---

## Results

Trained and evaluated on 1,200 calibrated wheat hyperspectral samples (80/20 split):

| Model | CV F1-Macro | Test F1-Macro | Accuracy |
|:---|:---:|:---:|:---:|
| **HistGradientBoosting** ★ | **0.9484** | **0.9545** | **95.42%** |
| Random Forest | 0.9227 | 0.9215 | 92.08% |
| Logistic Regression | 0.9009 | 0.8897 | 88.75% |
| Decision Tree | 0.8843 | 0.8761 | 87.50% |
| SVM (RBF) | 0.5615 | 0.5540 | 55.42% |

**Disease Severity Index (DSI) Regression — Champion Model:**
`MAE: 2.75%` &nbsp;|&nbsp; `RMSE: 3.82%` &nbsp;|&nbsp; `R²: 0.9812`

---

## Pipeline

```
Raw Spectra (151 bands, 400–1000 nm)
        │
        ▼
  Data Validation          ← src/data_loader.py
        │
        ▼
  Spectral Preprocessing   ← SG smoothing · 1st derivative · SNV normalization
        │
        ▼
  Feature Extraction       ← NDVI · Red Edge · PRI · WI · ARI · PCA
        │
        ├──────────────────────────────────┐
        ▼                                  ▼
 Disease Classifier              Severity Regressor
 (4-class: Healthy,              (Continuous DSI %:
  Stripe Rust,                    0 → 100%)
  Powdery Mildew,
  Leaf Blight)
        │                                  │
        └──────────────┬───────────────────┘
                       ▼
           4-Tier Pre-Symptomatic Risk Rating
           Low · Moderate · High · Critical
                       │
                       ▼
           Streamlit Web App & Reports
```

---

## Project Structure

```
TerraSpectra/
├── dataset/
│   ├── raw/                    # Hyperspectral CSV, metadata, documentation
│   └── processed/              # Train / test partitions
├── notebooks/                  # 6 step-by-step Jupyter notebooks
├── src/
│   ├── data_loader.py          # Ingestion & schema validation
│   ├── preprocessing.py        # SG filter, derivatives, SNV, scaling
│   ├── feature_extraction.py   # Vegetation indices, Red Edge, PCA
│   ├── train.py                # 5-fold CV training & serialization
│   ├── evaluate.py             # Metrics & figures
│   └── prediction.py           # Inference engine
├── models/                     # Serialized .joblib artifacts
├── reports/
│   ├── figures/                # Confusion matrix, ROC curves, spectral plots
│   ├── PROJECT_REPORT.md
│   └── PRESENTATION.md
├── app/
│   └── streamlit_app.py        # Interactive web demo
├── tests/                      # 15 automated pytest tests
├── scripts/                    # Dataset generation & notebook build scripts
├── requirements.txt
└── README.md
```

---

## Quickstart

**Prerequisites:** Python 3.11+, 8 GB RAM (no GPU required)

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

**Run the pipeline:**

```bash
# Train models
python -m src.train

# Evaluate & generate figures
python -m src.evaluate

# Run test suite
pytest tests/ -v

# Launch web app
streamlit run app/streamlit_app.py
```

---

## Diagnostic Bands Identified

Top 5 spectral bands most predictive of disease presence:

| Rank | Wavelength | Biological Significance |
|:---:|:---:|:---|
| 1 | 756 nm | Near-infrared cell structure integrity |
| 2 | 752 nm | Mesophyll spongy layer collapse indicator |
| 3 | 632 nm | Chlorophyll-b degradation marker |
| 4 | 408 nm | Anthocyanin / flavonoid stress response |
| 5 | 660 nm | Chlorophyll-a absorption maximum |

---

## Limitations

- Validated on Winter Wheat (*Triticum aestivum*) only — other crops require re-calibration.
- Field UAV data requires atmospheric correction before inference.
- Dataset is simulation-calibrated; real-world field validation is recommended.

---

## Internship Details

| Field | Detail |
|:---|:---|
| Intern | Sangamesh |
| Role | Data Associate L1 Intern |
| Organization | Infotact Solutions |
| Domain | Data Science & Machine Learning |
| Duration | 10 November 2026 – 10 December 2026 |
