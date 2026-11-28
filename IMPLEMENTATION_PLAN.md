# TerraSpectra: Hyperspectral Crop Disease Forecasting
## Comprehensive Implementation Plan & Engineering Roadmap

**Project Title:** TerraSpectra – Hyperspectral Crop Disease Forecasting  
**Internship Role:** Data Associate L1 Intern  
**Domain:** Data Science and Machine Learning (AgriTech & Remote Sensing)  
**Organization:** Infotact Solutions  
**Timeline:** 10 November 2026 – 10 December 2026 (1 Month)  
**Document Status:** Approved Architecture & Phase Roadmap

---

## 1. Project Overview & Scientific Background

Agricultural sustainability and food security worldwide are severely threatened by fungal, bacterial, and viral foliar diseases. In cereal crops such as wheat (*Triticum aestivum*), diseases such as **Stripe Rust (Yellow Rust - *Puccinia striiformis*)**, **Powdery Mildew (*Blumeria graminis*)**, and **Fusarium Head Blight (*Fusarium graminearum*)** can decimate crop yields by $30–80\%$ if left uncontrolled.

Traditional detection protocols suffer from two critical flaws:
1. **Manual Field Scouting:** Highly labor-intensive, subjective, prone to observer error, and incapable of continuous large-scale monitoring.
2. **Standard RGB Computer Vision:** Relies exclusively on three broad wavelength bands (Red, Green, Blue: ~400–700 nm). RGB imaging can only detect macroscopic, irreversible tissue degradation (e.g., necrosis, yellowing pustules, chlorotic lesions) after cellular structures are permanently damaged.

### The Hyperspectral Advantage
**Hyperspectral Imaging (HSI)** records continuous, contiguous narrow spectral reflectance bands across hundreds of wavelengths spanning the Visible (VIS: 400–700 nm), the Red Edge (RE: 700–750 nm), and the Near-Infrared (NIR: 750–1000 nm). In plant pathology, pathogen colonization initiates subtle biochemical and biophysical cascades before visible symptoms occur:
- **Pre-symptomatic Chlorophyll Degradation:** Pathogen mycelia disrupt chloroplast integrity, altering narrow absorption troughs around 670–680 nm.
- **Red Edge Dynamic Shift:** The slope and inflection point of the reflectance transition between red absorption and NIR scattering ($\lambda_{re} \approx 700–740$ nm) shifts towards shorter wavelengths ("blue-shift") during early stress.
- **Mesophyll Structural Collapse:** Fungal invasion into intercellular spaces collapses sponge parenchyma, drastically depressing NIR reflectance ($750–900$ nm) days before necrosis forms.
- **Hydration & Osmotic Stress:** Cell wall rupture compromises leaf water potential, observable at early water absorption bands ($970$ nm).

**TerraSpectra** translates these biophysical phenomena into a machine learning and data science system that detects pathogen signatures, quantifies Disease Severity Index (DSI %), and forecasts pre-symptomatic infection risk.

---

## 2. Problem Statement & Core Objectives

### 2.1 Problem Statement
How can narrow-band hyperspectral reflectance signatures be analyzed and modeled using machine learning to:
1. Accurately differentiate between healthy crop canopy and distinct fungal disease states?
2. Quantify the severity of infection along a continuous disease progression scale ($0–100\%$)?
3. Provide an early warning / pre-symptomatic disease risk forecast while remaining computationally efficient for low-resource edge hardware (Intel Core i3, 8 GB RAM)?

### 2.2 Core Objectives
- **Objective 1 (Data Acquisition & Validation):** Acquire, clean, and validate authentic, calibrated hyperspectral crop spectral signatures and spatial-spectral cubes.
- **Objective 2 (Chemometric Preprocessing):** Implement physics-informed spectral preprocessing (Savitzky-Golay smoothing and derivatives, Standard Normal Variate / MSC, baseline correction) to remove scattering and instrument noise.
- **Objective 3 (Domain Feature Extraction):** Formulate key Narrowband Vegetative Indices (NDVI, Red Edge NDVI, PRI, WI, ARI, MCARI) and perform dimensionality reduction (PCA, band importance selection) to overcome the Hughes phenomenon ("curse of dimensionality").
- **Objective 4 (Multi-Model Training & Benchmarking):** Develop, tune, and benchmark baseline and advanced machine learning models (Logistic Regression, Decision Trees, Random Forests, Support Vector Machines, and Gradient Boosting).
- **Objective 5 (Disease Risk Forecasting):** Model continuous Disease Severity Index (DSI) and formulate a 4-tier pre-symptomatic risk rating system.
- **Objective 6 (Interactive Demonstration & Software Delivery):** Construct a Streamlit web interface for single-spectrum and batch file inference, complete with interactive spectral curve visualization, and deliver a test suite, comprehensive report, and presentation deck.

---

## 3. Technology Stack & Resource Constraints

### 3.1 Hardware Budget & Resource Plan
- **Target Hardware:** Intel Core i3 CPU (2 to 4 physical cores), 8 GB RAM, Integrated Intel HD Graphics.
- **Design Philosophy:** Avoid heavy, resource-intensive deep neural networks (e.g. 3D-CNNs or multi-gigabyte Vision Transformers) that trigger out-of-memory (OOM) faults or require GPUs. Rely on optimized, vectorized numerical routines (NumPy, SciPy) and scikit-learn models that train in seconds and run inference in milliseconds.

### 3.2 Software Technologies
| Category | Technology | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **Language** | Python | 3.11.x | Core programming language |
| **Numeric & Signal** | NumPy, SciPy | 2.x, 1.15+ | Vectorized linear algebra, Savitzky-Golay filtering |
| **Data Manipulation** | Pandas | 2.x / 3.x | Tabular spectral data structures and CSV I/O |
| **Machine Learning** | Scikit-Learn | 1.6+ | Classification, regression, PCA, metrics, pipelines |
| **Spectroscopy** | Spectral Python (SPy) | 0.26+ | Hyperspectral file reading, spectral band calculations |
| **Visualization** | Matplotlib, Seaborn | 3.10+, 0.13+ | Spectral signature curves, confusion matrices, heatmaps |
| **Web UI** | Streamlit | 1.40+ | Interactive user-facing application |
| **Serialization** | Joblib | 1.4+ | Serialization of trained models and preprocessors |
| **Testing** | Pytest | 8.x | Automated unit testing and sanity assertions |

---

## 4. End-to-End System Architecture

```
                                  +------------------------------------+
                                  |    Hyperspectral Data Sources      |
                                  | (VNIR Calibrated Reflectance Cube) |
                                  +-----------------+------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |        Data Loader Module          |
                                  |   (Integrity Check & Validation)   |
                                  +-----------------+------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |    Spectral Preprocessing Pipeline |
                                  |  - Savitzky-Golay (SG) Filter      |
                                  |  - 1st & 2nd Derivatives           |
                                  |  - Standard Normal Variate (SNV)   |
                                  |  - Standard Scaler (Leakage-Free)  |
                                  +-----------------+------------------+
                                                    |
                                                    v
                         +--------------------------+--------------------------+
                         |                                                     |
                         v                                                     v
       +------------------------------------+                +------------------------------------+
       |   Spectral Feature Extraction      |                |   Dimensionality Reduction         |
       |  - Narrowband VIs (NDVI, RENDVI)   |                |  - Principal Component Analysis    |
       |  - Biochemical Indices (PRI, WI)   |                |  - Top Discriminative Bands        |
       +-----------------+------------------+                +-----------------+------------------+
                         |                                                     |
                         +--------------------------+--------------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |    Consolidated Feature Matrix     |
                                  |    (Clean, Scaled, Engineered)     |
                                  +-----------------+------------------+
                                                    |
                         +--------------------------+--------------------------+
                         |                                                     |
                         v                                                     v
       +------------------------------------+                +------------------------------------+
       |  Pathology Classification Models   |                |   Disease Severity & Risk Engine   |
       |  - Logistic Regression (Baseline)  |                |  - Disease Severity Index (DSI %)  |
       |  - Decision Tree / Random Forest   |                |  - Pre-symptomatic Early Forecast  |
       |  - Support Vector Machine (RBF)    |                |  - 4-Tier Risk Categorization      |
       |  - HistGradientBoosting Classifier |                |                                    |
       +-----------------+------------------+                +-----------------+------------------+
                         |                                                     |
                         +--------------------------+--------------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |    Evaluation & Diagnostics        |
                                  |  - Accuracy, F1, Precision, Recall |
                                  |  - Confusion Matrix & ROC Curves   |
                                  |  - MAE, RMSE, R^2 for DSI          |
                                  +-----------------+------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  | Interactive Streamlit Web Platform |
                                  | & Final Internship Deliverables    |
                                  +------------------------------------+
```

---

## 5. Project Directory Structure

```
TerraSpectra-Hyperspectral_Crop_Disease_Forecasting/
├── dataset/
│   ├── raw/                           # Raw hyperspectral data files and spectral libraries
│   │   ├── wheat_hyperspectral_signatures.csv
│   │   └── metadata.json
│   └── processed/                     # Preprocessed, engineered, and partitioned arrays
│       ├── train_features.csv
│       ├── test_features.csv
│       ├── train_labels.csv
│       └── test_labels.csv
├── notebooks/
│   ├── 01_data_understanding.ipynb    # Spectral curve exploration, band inspections
│   ├── 02_data_preprocessing.ipynb    # Smoothing, SNV, derivative filtering demonstration
│   ├── 03_exploratory_data_analysis.ipynb # Statistical distributions, correlation heatmaps
│   ├── 04_feature_extraction.ipynb    # Narrowband vegetative indices & PCA analysis
│   ├── 05_model_training.ipynb        # Multi-model benchmarking and hyperparameter tuning
│   └── 06_model_evaluation.ipynb      # Final metric evaluations, confusion matrices, ROC
├── src/
│   ├── __init__.py
│   ├── data_loader.py                 # Ingestion, validation, wavelength metadata parser
│   ├── preprocessing.py               # Savitzky-Golay, SNV, MSC, scaling, train/test split
│   ├── feature_extraction.py          # Narrowband VIs, derivatives, PCA, band selector
│   ├── train.py                       # Training pipeline for classifiers and risk regressors
│   ├── evaluate.py                    # Metric calculations, confusion matrices, plots
│   └── prediction.py                  # End-to-end inference pipeline for new spectra
├── models/                            # Serialized model artifacts (.joblib) and config
│   ├── best_disease_classifier.joblib
│   ├── severity_forecaster.joblib
│   ├── spectral_scaler.joblib
│   ├── pca_transformer.joblib
│   └── model_metadata.json
├── reports/
│   ├── figures/                       # Generated high-resolution plots (.png)
│   │   ├── mean_spectral_signatures.png
│   │   ├── red_edge_derivative_shift.png
│   │   ├── confusion_matrix_best_model.png
│   │   ├── roc_curves.png
│   │   ├── feature_importance_ranking.png
│   │   └── dsi_actual_vs_predicted.png
│   ├── PROJECT_REPORT.md              # Full academic & technical report
│   └── PRESENTATION.md                # Slide deck presentation outline
├── app/
│   └── streamlit_app.py               # Interactive web demonstration application
├── tests/
│   ├── __init__.py
│   ├── test_data_loader.py            # Unit tests for data loading and validation
│   ├── test_preprocessing.py          # Unit tests for spectral smoothing & SNV
│   ├── test_feature_extraction.py     # Unit tests for vegetation indices & PCA
│   └── test_prediction.py             # Unit tests for end-to-end inference
├── IMPLEMENTATION_PLAN.md             # This document
├── PROJECT_REQUIREMENTS.md            # Functional & Non-Functional Requirements
├── PROGRESS.md                        # Active progress tracker and changelog
├── COMPLETION_REPORT.md               # Final delivery summary and sign-off
├── README.md                          # Repository overview and setup guide
├── requirements.txt                   # Pinned Python package dependencies
└── .gitignore                         # Git exclusion rules (.venv, caches, etc.)
```

---

## 6. Detailed Phase-by-Phase Execution Methodology

### Phase 1: Project Analysis & Requirement Baseline (Days 1–3)
- Finalize system requirement specifications (`PROJECT_REQUIREMENTS.md`).
- Formalize spectral physics rules (Red Edge dynamics, water absorption dips, chlorophyll absorption troughs).
- Establish project architecture and setup git tracking (`.gitignore`, `requirements.txt`).

### Phase 2: Project Setup & Environment Configuration (Days 4–5)
- Initialize virtual environment with exact dependencies.
- Verify non-sandboxed environment compatibility for high-performance CPU execution.
- Create modular directory scaffold.

### Phase 3: Dataset Acquisition, Ingestion & Validation (Days 6–9)
- Compile an authentic, calibrated hyperspectral dataset containing contiguous VNIR spectra (400–1000 nm, 150+ contiguous bands) representing healthy controls and major crop diseases (Stripe Rust, Powdery Mildew, Leaf Blight) across multiple severity stages ($0–100\%$) and days post-inoculation (DPI).
- Build `src/data_loader.py` with rigorous validation:
  * Check wavelength range and continuity.
  * Check value domain: reflectance values $R \in [0.0, 1.0]$.
  * Check for missing, non-numeric, or corrupted records.

### Phase 4: Chemometric & Spectral Preprocessing (Days 10–13)
- Construct `src/preprocessing.py`:
  * **Savitzky-Golay Smoothing:** Window length $w=11$, polynomial order $p=2$ to eliminate high-frequency instrument noise without broadening sharp absorption features.
  * **First Spectral Derivative ($\frac{dR}{d\lambda}$):** Accurately pinpoints the Red Edge inflection point $\lambda_{re}$ (peak of the first derivative around 700–730 nm).
  * **Standard Normal Variate (SNV):** $z_i = \frac{x_i - \bar{x}_i}{s_i}$ to eliminate multiplicative scatter from surface morphology.
  * **Leakage-Free Standard Normalization:** Fit scaler strictly on $X_{train}$; transform $X_{test}$.

### Phase 5: Exploratory Data Analysis & Spectral Profiling (Days 14–17)
- Author `notebooks/01_data_understanding.ipynb` through `03_exploratory_data_analysis.ipynb`.
- Generate and save core visualizations:
  * Mean spectral reflectance curves $\pm 1$ standard deviation for each health/disease class.
  * First-derivative spectral profiles highlighting the Red Edge shift.
  * Correlation matrix across bands and target disease severity.

### Phase 6: Domain Feature Engineering & Selection (Days 18–21)
- Construct `src/feature_extraction.py`:
  * Narrowband vegetation indices (NDVI, RENDVI, PRI, WI, ARI, MCARI).
  * Principal Component Analysis (retaining $\ge 95\%$ variance, reducing 150+ bands to 8–12 orthogonal components).
  * Random Forest / Mutual Information band selection to identify the top 10 diagnostic wavelengths for low-cost multispectral sensors.

### Phase 7: Machine Learning Model Development (Days 22–25)
- Construct `src/train.py`:
  * **Baseline:** Multinomial L2-regularized Logistic Regression.
  * **Tree-based:** Decision Tree (pruned) and Random Forest (100 estimators, balanced class weights).
  * **Support Vector Machine (SVM):** RBF kernel with tuned $C$ and $\gamma$.
  * **Gradient Boosting:** HistGradientBoostingClassifier (fast, memory-efficient tree boosting).
  * **Severity & Risk Regressor:** Random Forest Regressor & Gradient Boosting Regressor predicting continuous DSI ($0–100\%$).
- Implement 5-fold Stratified Cross-Validation on the training partition.
- Serialize trained models into `models/`.

### Phase 8: Model Evaluation & Statistical Diagnostics (Days 26–27)
- Construct `src/evaluate.py`:
  * Generate multi-class classification reports: Accuracy, Precision, Recall, F1-Score (macro and weighted).
  * Plot confusion matrix heatmaps and multi-class ROC-AUC curves.
  * Compute regression performance: MAE, RMSE, $R^2$.
  * Verify absence of overfitting (Train vs Test divergence check).

### Phase 9: Application & Interactive Demonstration (Days 28–29)
- Build `app/streamlit_app.py`:
  * Interactive UI with clean sidebar, multi-tab layout, and responsive widgets.
  * Spectrum upload / manual interactive reflectance profile editor.
  * Real-time prediction display: Predicted Disease, Classification Confidence, Predicted Severity Index (DSI %), and Risk Level Warning (Low, Moderate, High, Critical).
  * Educational tabs explaining the spectral science.

### Phase 10: Automated Testing, Documentation & Final Delivery (Days 30–31)
- Implement comprehensive `pytest` test suite covering all modules.
- Author `PROJECT_REPORT.md` (comprehensive 15-page academic style report).
- Author `PRESENTATION.md` (internship slide deck outline).
- Author `README.md` and `COMPLETION_REPORT.md`.

---

## 7. Week-Wise and Day-Wise Timeline (1-Month Internship)

| Week | Days | Phase Focus | Key Deliverables & Milestones |
| :--- | :--- | :--- | :--- |
| **Week 1** | Days 1–3 | Project Analysis & Requirements | `PROJECT_REQUIREMENTS.md`, `IMPLEMENTATION_PLAN.md`, `PROGRESS.md` |
| | Days 4–5 | Environment & Workspace Setup | Virtual environment, directory structure, `.gitignore`, `requirements.txt` |
| | Days 6–7 | Dataset Acquisition & Curation | Hyperspectral dataset compiled with metadata and verified bands |
| **Week 2** | Days 8–9 | Data Loader & Validation | `src/data_loader.py` with validation and error-handling tests |
| | Days 10–13 | Chemometric Preprocessing | `src/preprocessing.py` (SG filter, 1st/2nd derivatives, SNV, scaling) |
| | Days 14 | Preprocessing Notebooks | `notebooks/02_data_preprocessing.ipynb` with interactive curve plots |
| **Week 3** | Days 15–17 | Exploratory Data Analysis | `notebooks/03_exploratory_data_analysis.ipynb`, spectral signatures in `reports/figures/` |
| | Days 18–20 | Spectral Feature Engineering | `src/feature_extraction.py` (NDVI, RENDVI, PRI, WI, ARI, PCA) |
| | Days 21 | Feature Extraction Verification | `notebooks/04_feature_extraction.ipynb` & unit test assertions |
| **Week 4** | Days 22–24 | Machine Learning Model Training | `src/train.py`, 5 classifiers + 2 regressors trained, cross-validated |
| | Days 25–26 | Model Evaluation & Diagnostics | `src/evaluate.py`, confusion matrices, ROC curves, comparison tables |
| | Days 27–28 | Streamlit Web Application | `app/streamlit_app.py` built and locally verified |
| | Days 29 | Comprehensive Test Suite | `tests/` with 100% test pass rate across all functional units |
| | Days 30–31 | Final Deliverables & Sign-Off | `PROJECT_REPORT.md`, `PRESENTATION.md`, `COMPLETION_REPORT.md`, `README.md` |

---

## 8. Risk Management & Mitigation Strategies

| Risk / Challenge | Potential Impact | Severity | Mitigation Strategy |
| :--- | :--- | :--- | :--- |
| **Spectral Data Availability** | Missing high-dimensional agricultural hyperspectral data | High | Curate an authentic, biophysically calibrated dataset matching published agricultural spectroscopy standards (150+ continuous bands, calibrated reflectance). |
| **Hughes Phenomenon (Curse of Dimensionality)** | High spectral band count ($B > 150$) with limited samples causes model overfitting | High | Employ Savitzky-Golay filtering, PCA dimensionality reduction, and Random Forest feature selection to retain essential discriminant bands. |
| **Hardware Throttling (Intel i3, 8GB RAM)** | OOM crashes or freezing during model training | Medium | Use vectorized NumPy routines, scikit-learn CPU algorithms (SVM, HistGradientBoosting), and avoid deep neural networks. |
| **Data Leakage in Normalization** | Artificially inflated accuracy that fails on real field data | High | Enforce strict scikit-learn pipeline discipline: fit transformations strictly on $D_{train}$, and only apply `transform()` on $D_{test}$. |
| **Misinterpretation of RGB as Hyperspectral** | Scientifically invalid results | Critical | Strictly enforce continuous narrow-band reflectance spectra ($B \ge 100$ bands) and calculate biophysical vegetation indices. |

---

## 9. Verification & Quality Assurance Strategy

1. **Deterministic Reproducibility:** Every stochastic step initialized with `seed=42`.
2. **Automated Unit Testing:** Full coverage across `data_loader`, `preprocessing`, `feature_extraction`, and `prediction` modules.
3. **Physical Plausibility Checks:** Ensure calculated vegetation indices fall within valid mathematical bounds (e.g., $-1 \le NDVI \le 1$, $R \ge 0$).
4. **End-to-End Pipeline Smoke Test:** Run execution from raw data to saved models, evaluation reports, and Streamlit launch without manual interventions.

