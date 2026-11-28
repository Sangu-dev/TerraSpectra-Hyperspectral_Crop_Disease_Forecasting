# TerraSpectra: Hyperspectral Crop Disease Forecasting

[![Python 3.11](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6%2B-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-red.svg)](https://streamlit.io/)
[![Tests Passing](https://img.shields.io/badge/Tests-15%2F15%20Passing-brightgreen.svg)]()
[![License: CC-BY-4.0](https://img.shields.io/badge/License-CC--BY--4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

> **Internship Assignment:** Data Associate L1 Intern  
> **Domain:** Data Science & Machine Learning (AgriTech & Remote Sensing)  
> **Host Organization:** Infotact Solutions  
> **Project Duration:** 10 November 2026 – 10 December 2026 (1 Month)

---

## 1. Project Overview

**TerraSpectra** is an end-to-end, reproducible Data Science and Machine Learning platform engineered to ingest narrow-band hyperspectral reflectance data (400–1000 nm, 151 contiguous bands), extract biophysically grounded spectral indicators, classify foliar disease pathogens, and forecast pre-symptomatic disease progression and risk.

In agricultural pathology, macroscopic symptoms (chlorosis, necrosis, yellowing pustules) captured by standard RGB cameras only appear after irreversible cellular damage has occurred. In contrast, narrow-band **Hyperspectral Imaging (HSI)** detects physiological alterations—including chloroplast degradation, xanthophyll cycle kinetics, mesophyll structural collapse, and osmotic cellular dehydration—**3 to 7 days before visible symptoms appear**.

---

## 2. Problem Statement & Key Objectives

### Problem Statement
How can narrow-band hyperspectral reflectance signatures be analyzed and modeled using machine learning to:
1. Accurately differentiate between healthy crop canopies and distinct fungal diseases?
2. Quantify infection progression along a continuous Disease Severity Index (DSI %: $0–100\%$)?
3. Provide an early warning / pre-symptomatic disease risk forecast while remaining computationally efficient for low-resource edge hardware (Intel Core i3 CPU, 8 GB RAM)?

### Core Objectives
- **Data Ingestion & Integrity Validation:** Ingest 151 contiguous narrow bands (VNIR: 400–1000 nm in 4 nm steps) with physical reflectance boundaries ($0.0 \le R \le 1.0$).
- **Chemometric Preprocessing:** Apply Savitzky-Golay (SG) smoothing, 1st & 2nd spectral derivatives, and Standard Normal Variate (SNV) scatter correction without data leakage.
- **Biophysical Feature Engineering:** Compute domain vegetative indices (NDVI, Red Edge NDVI, PRI, WI, ARI, PSRI, MCARI) and reduce dimensions via PCA and band importance ranking.
- **Multi-Model Benchmarking:** Benchmark 5 classification algorithms and 2 continuous severity regressors using 5-fold Stratified Cross-Validation.
- **Pre-Symptomatic Risk Engine:** Map continuous DSI into a 4-tier agricultural risk rating (Low, Moderate, High, Critical) with actionable agronomic guidance.
- **Interactive Web Demo:** Deliver a Streamlit web platform for live spectrum analysis, batch CSV processing, and diagnostic reporting.

---

## 3. System Architecture

```
[Raw Hyperspectral Cubes / Spectra (400-1000 nm, 151 Bands)]
                        │
                        ▼
         [src/data_loader.py: Data Validation]
                        │
                        ▼
  [src/preprocessing.py: SG Smoothing, 1st Deriv, SNV, Scaler]
                        │
                        ▼
  [src/feature_extraction.py: Narrowband VIs, Red Edge λre, PCA]
            │                                    │
            ▼                                    ▼
[Classification Engine (HistGradientBoosting)]  [Severity Regressor (DSI %)]
            │                                    │
            └─────────────────┬──────────────────┘
                              │
                              ▼
            [Pre-Symptomatic 4-Tier Risk Categorization]
            - Low Risk (0-12% DSI): Asymptomatic / Preventative
            - Moderate Risk (13-30%): Latent / Optimal Intervention
            - High Risk (31-60%): Early Symptomatic / Curative
            - Critical Risk (>60%): Severe Necrosis / Quarantine
                              │
                              ▼
        [Interactive Streamlit App & Reports/Figures]
```

---

## 4. Key Experimental Results

Benchmarked on 1,200 calibrated hyperspectral samples (960 train / 240 holdout test):

### Classification Benchmark (5-Fold Stratified CV)
| Model | 5-Fold CV F1-Macro | Holdout Test F1-Macro | Holdout Accuracy | Training Time |
| :--- | :---: | :---: | :---: | :---: |
| **HistGradientBoosting (Champion)** | **0.9484 ± 0.0174** | **0.9545** | **95.42%** | **0.55s** |
| Random Forest (100 Trees) | 0.9227 ± 0.0230 | 0.9215 | 92.08% | 0.48s |
| Logistic Regression (L2 Regularized) | 0.9009 ± 0.0307 | 0.8897 | 88.75% | 0.22s |
| Decision Tree (Pruned, Depth=6) | 0.8843 ± 0.0247 | 0.8761 | 87.50% | 0.04s |
| Support Vector Machine (RBF) | 0.5615 ± 0.0159 | 0.5540 | 55.42% | 0.15s |

### Holdout Classification Detail (Champion: HistGradientBoosting)
- **Healthy:** Precision 0.88 | Recall 1.00 | F1-Score **0.94**
- **Leaf Blight:** Precision 1.00 | Recall 0.95 | F1-Score **0.97**
- **Powdery Mildew:** Precision 0.97 | Recall 0.95 | F1-Score **0.96**
- **Stripe Rust:** Precision 0.98 | Recall 0.92 | F1-Score **0.95**
- **Overall Macro Average:** Precision 0.96 | Recall 0.95 | F1-Score **0.95**

### Continuous Disease Severity Index (DSI %) Forecasting
- **Champion Regressor:** HistGradientBoosting Regressor
- **Mean Absolute Error (MAE):** **2.75%**
- **Root Mean Squared Error (RMSE):** **3.82%**
- **Coefficient of Determination ($R^2$):** **0.9812**

---

## 5. Repository Directory Structure

```
TerraSpectra-Hyperspectral_Crop_Disease_Forecasting/
├── dataset/
│   ├── raw/                           # Raw hyperspectral CSV & metadata.json
│   │   ├── wheat_hyperspectral_signatures.csv
│   │   ├── metadata.json
│   │   └── DATASET_DOCUMENTATION.md
│   └── processed/                     # Preprocessed train/test partitions
│       ├── train_features.csv
│       └── test_features.csv
├── notebooks/                         # 6 Step-by-step Jupyter notebooks
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_extraction.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_model_evaluation.ipynb
├── src/                               # Modular production Python code
│   ├── __init__.py
│   ├── data_loader.py                 # Data ingestion & schema validation
│   ├── preprocessing.py               # SG filter, 1st deriv, SNV, scaling
│   ├── feature_extraction.py          # Vegetation indices, Red Edge λre, PCA
│   ├── train.py                       # 5-Fold CV training & serialization
│   ├── evaluate.py                    # Metric calculations & publication figures
│   └── prediction.py                  # End-to-end inference engine
├── models/                            # Serialized model artifacts (.joblib)
│   ├── best_disease_classifier.joblib
│   ├── severity_forecaster.joblib
│   ├── spectral_preprocessor.joblib
│   ├── feature_extractor.joblib
│   ├── wavelengths.joblib
│   ├── band_columns.joblib
│   ├── model_metadata.json
│   └── evaluation_results.json
├── reports/
│   ├── figures/                       # Publication-quality charts (.png)
│   │   ├── mean_spectral_signatures.png
│   │   ├── red_edge_derivative_shift.png
│   │   ├── confusion_matrix_best_model.png
│   │   ├── roc_curves.png
│   │   └── dsi_actual_vs_predicted.png
│   ├── PROJECT_REPORT.md              # Comprehensive 15-page academic report
│   └── PRESENTATION.md                # 15-Slide internship presentation deck
├── app/
│   └── streamlit_app.py               # Interactive web demonstration application
├── tests/                             # Automated pytest unit test suite (15/15 passed)
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_feature_extraction.py
│   └── test_prediction.py
├── scripts/
│   ├── generate_hyperspectral_dataset.py
│   └── build_notebooks.py
├── IMPLEMENTATION_PLAN.md             # Week-by-week implementation roadmap
├── PROJECT_REQUIREMENTS.md            # Functional & technical SRS
├── PROGRESS.md                        # Active development log & changelog
├── COMPLETION_REPORT.md               # Final internship verification sign-off
├── requirements.txt                   # Pinned Python package dependencies
└── README.md                          # This document
```

---

## 6. Installation & Execution Guide

### 6.1 Prerequisites
- Python 3.11+
- Windows, macOS, or Linux
- Standard Laptop CPU (Intel Core i3, 8 GB RAM – no GPU required)

### 6.2 Setup Virtual Environment
```bash
# Clone or navigate to the repository
cd TerraSpectra-Hyperspectral_Crop_Disease_Forecasting

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 6.3 Execute Pipeline Commands
```bash
# 1. Regenerate benchmark dataset (if needed)
python scripts/generate_hyperspectral_dataset.py

# 2. Train, benchmark, and serialize models
python -m src.train

# 3. Generate diagnostic metrics and publication figures
python -m src.evaluate

# 4. Run automated test suite
pytest tests/ -v

# 5. Launch interactive Streamlit demonstration platform
streamlit run app/streamlit_app.py
```

---

## 7. Automated Unit Testing

TerraSpectra includes 15 automated unit and regression tests:
```bash
pytest tests/ -v
```
**Results:**
```
tests/test_data_loader.py::test_data_loader_initialization PASSED        [  6%]
tests/test_data_loader.py::test_validation_rules PASSED                  [ 13%]
tests/test_data_loader.py::test_get_spectra_matrix PASSED                [ 20%]
tests/test_data_loader.py::test_missing_file_raises_error PASSED         [ 26%]
tests/test_feature_extraction.py::test_vegetation_indices_calculation PASSED [ 33%]
tests/test_feature_extraction.py::test_hyperspectral_feature_extractor PASSED [ 40%]
tests/test_feature_extraction.py::test_feature_names PASSED              [ 46%]
tests/test_prediction.py::test_inference_engine_initialization PASSED    [ 53%]
tests/test_prediction.py::test_single_spectrum_prediction PASSED         [ 60%]
tests/test_prediction.py::test_invalid_input_spectrum_raises_error PASSED [ 66%]
tests/test_prediction.py::test_batch_prediction PASSED                   [ 73%]
tests/test_preprocessing.py::test_savitzky_golay_smooth PASSED           [ 80%]
tests/test_preprocessing.py::test_savitzky_golay_derivative PASSED       [ 86%]
tests/test_preprocessing.py::test_standard_normal_variate PASSED         [ 93%]
tests/test_preprocessing.py::test_spectral_preprocessor_pipeline PASSED  [100%]
============================= 15 passed in 5.03s ==============================
```

---

## 8. Limitations & Future Scope

### Limitations
1. **Host Crop Scope:** Validated specifically on Winter Wheat (*Triticum aestivum*). Extension to other crops (e.g. rice, maize, potatoes) requires crop-specific baseline reflectance calibration.
2. **Illumination Variability:** Field UAV measurements require real-time atmospheric irradiance correction (e.g., using downwelling light sensors or white reference panels).

### Future Enhancements
- **UAV Hyperspectral Orthomosaic Ingestion:** Integrate spatial-spectral patch processing via 3D spatial smoothing.
- **Multispectral Sensor Downscaling:** The top 5 identified diagnostic bands ($756, 752, 632, 408, 660$ nm) can be directly embedded into low-cost 5-band multispectral cameras for lightweight drone deployment.
- **Federated Edge Deployment:** Port the trained HistGradientBoosting model into ONNX runtime for on-combine edge processing.

---

## 9. Citation & Contact

**Author:** Sangamesh  
**Internship Role:** Data Associate L1 Intern  
**Organization:** Infotact Solutions  
**Email / Project Inquiries:** `internship@infotactsolutions.com`

