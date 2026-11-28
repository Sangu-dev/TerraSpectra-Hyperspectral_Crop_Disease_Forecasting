# TerraSpectra: Hyperspectral Crop Disease Forecasting
## Software & System Requirements Specification (SRS)

**Document Version:** 1.0.0  
**Project Duration:** 10 November 2026 – 10 December 2026  
**Internship Role:** Data Associate L1 Intern  
**Organization:** Infotact Solutions  
**Domain:** Data Science & Machine Learning (Precision Agriculture & Remote Sensing)

---

## 1. Executive Summary & Problem Scope

Crop diseases cause upwards of 20–40% in annual agricultural yield losses globally. Conventional monitoring relies on manual agronomist scouting or standard 3-band RGB imaging. However, RGB imagery only detects macroscopic symptoms—such as extensive chlorosis, necrotic lesions, and wilting—by which stage cellular damage is irreversible and chemical intervention is largely palliative.

**Hyperspectral Imaging (HSI)** captures continuous, contiguous narrow spectral bands across the Visible (400–700 nm), Red Edge (700–750 nm), and Near-Infrared (750–1000+ nm) regions. Physiological stresses—including chlorophyll degradation, xanthophyll cycle kinetics, mesophyll cell wall disintegration, and intracellular hydration loss—induce diagnostic spectral reflectance alterations **3 to 7 days before macroscopic lesions appear**.

**TerraSpectra** is an end-to-end, reproducible, lightweight Data Science and Machine Learning framework designed to ingest hyperspectral crop data, extract biophysically grounded spectral indicators, classify disease pathogens, and forecast pre-symptomatic disease progression and risk.

---

## 2. Target Crops, Pathogens, and Spectral Domain

### 2.1 Target Crops & Diseases
- **Primary Host Crop:** Wheat (*Triticum aestivum*) and Cereal / Solanaceae models.
- **Target Pathological Conditions:**
  1. **Healthy / Control:** Asymptomatic canopy with high chlorophyll absorption (450 nm, 670 nm) and steep red-edge reflection.
  2. **Stripe Rust (Yellow Rust - *Puccinia striiformis*):** Fungal infection disrupting chlorophyll biosynthesis, causing steep drops in the 700–750 nm Red Edge slope and early NIR depression.
  3. **Powdery Mildew (*Blumeria graminis*):** Surface mycelial coating altering visible diffuse reflectance and decreasing internal light absorption.
  4. **Fusarium Head Blight / Leaf Blight (*Fusarium graminearum* / *Bipolaris sorokiniana*):** Rapid water loss, tissue necrosis, and cellular structure collapse, inducing severe alterations in the 800–1000 nm NIR plateau and water-absorption bands (970 nm).

### 2.2 Spectral Domain Specifications
- **Spectral Range:** Visible to Near-Infrared (VNIR: 400 nm – 1000 nm).
- **Spectral Resolution:** Contiguous narrow bands (e.g., 100 to 204 spectral bands at ~2–5 nm sampling interval).
- **Physical Property:** Calibrated Surface Reflectance ($R \in [0.0, 1.0]$ or percentage $0–100\%$).

---

## 3. Functional Requirements (FR)

### FR-1: Hyperspectral Data Ingestion & Format Support
- **FR-1.1:** System shall parse structured hyperspectral datasets formatted as spectral signatures (CSV/Parquet) and spatial-spectral cubes (NumPy `.npy` or ENVI `.hdr`/`.bil`/`.dat`).
- **FR-1.2:** System shall validate wavelength calibration metadata (checking band centers from ~400 nm to ~1000 nm).
- **FR-1.3:** System shall verify raw data integrity: identify missing values, infinite values, invalid negative reflectance readings ($R < 0$), and non-physical values ($R > 1.0$).

### FR-2: Chemometric & Spectral Preprocessing
- **FR-2.1: Savitzky-Golay (SG) Filtering:** Perform polynomial smoothing and compute 1st and 2nd spectral derivatives ($\frac{dR}{d\lambda}, \frac{d^2R}{d\lambda^2}$) to suppress high-frequency sensor noise while preserving narrow absorption peaks and identifying the Red Edge Inflection Point ($\lambda_{re}$).
- **FR-2.2: Standard Normal Variate (SNV) & Multiplicative Scatter Correction (MSC):** Correct for non-uniform illumination, leaf surface roughness, and light scattering variations across leaf geometries.
- **FR-2.3: Baseline Correction & Normalization:** Standardize features across spectra using Min-Max scaling or Z-score standardization, fitted strictly on the training partition to prevent data leakage.

### FR-3: Domain-Specific Spectral Feature Extraction
- **FR-3.1: Narrowband Vegetative Indices (VIs):**
  - **Normalized Difference Vegetation Index (NDVI):** $\frac{R_{800} - R_{670}}{R_{800} + R_{670}}$ (General vigor & canopy density).
  - **Red Edge NDVI (RENDVI):** $\frac{R_{750} - R_{705}}{R_{750} + R_{705}}$ (Early chlorophyll & pre-symptomatic stress).
  - **Photochemical Reflectance Index (PRI):** $\frac{R_{531} - R_{570}}{R_{531} + R_{570}}$ (Photosynthetic radiation-use efficiency & carotenoid:chlorophyll ratio).
  - **Water Index (WI):** $\frac{R_{900}}{R_{970}}$ (Cellular hydration & early wilt stress).
  - **Anthocyanin Reflectance Index (ARI):** $\left(\frac{1}{R_{550}}\right) - \left(\frac{1}{R_{700}}\right)$ (Defense response secondary pigment accumulation).
  - **Modified Chlorophyll Absorption Ratio Index (MCARI):** $((R_{700} - R_{670}) - 0.2(R_{700} - R_{550})) \times \left(\frac{R_{700}}{R_{670}}\right)$.
- **FR-3.2: Dimensionality Reduction:**
  - Principal Component Analysis (PCA) retaining $\ge 95\%$ cumulative variance.
  - Informative Band Selection using feature importance ranking (Random Forest / Mutual Information) to select top discriminating wavelengths for rapid, cost-effective multispectral sensor deployment.

### FR-4: Disease Classification & Pre-Symptomatic Forecasting Engine
- **FR-4.1: Multi-Class Disease Identification:**
  - Classify samples into: Healthy, Stripe Rust, Powdery Mildew, Leaf Blight.
  - Algorithms: Logistic Regression (Regularized baseline), Decision Tree, Random Forest, Support Vector Machine (SVM with RBF kernel), and Gradient Boosting (HistGradientBoosting / LightGBM).
- **FR-4.2: Pre-Symptomatic Risk Forecasting & Severity Estimation:**
  - Predict Disease Severity Index (DSI %: $0–100\%$) representing tissue damage progression.
  - Forecast Risk Category:
    * *Stage 0 (Low Risk, $0–10\%$):* Asymptomatic / Healthy tissue.
    * *Stage 1 (Moderate Risk, $11–30\%$):* Latent / Pre-symptomatic stress detected via subtle Red Edge shift; optimal intervention window.
    * *Stage 2 (High Risk, $31–60\%$):* Early symptomatic onset; rapid fungal sporulation risk.
    * *Stage 3 (Critical Risk, $>60\%$):* Severe necrosis; imminent systemic crop failure.
- **FR-4.3: Model Persistence:**
  - Export trained models, scalers, and feature selectors via `joblib` into the `models/` directory alongside versioned metadata.

### FR-5: Evaluation & Diagnostic Reporting
- **FR-5.1:** Compute Classification Metrics: Accuracy, Macro/Weighted Precision, Recall, F1-Score, and multi-class ROC-AUC where calibrated probabilities exist.
- **FR-5.2:** Compute Regression Metrics (for DSI forecasting): Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and $R^2$ coefficient of determination.
- **FR-5.3:** Generate Diagnostic Plots: Confusion Matrix heatmap, ROC curves, feature importance ranking, and true vs. predicted regression plots saved in `reports/figures/`.

### FR-6: Interactive Demonstration Application (Streamlit)
- **FR-6.1:** Interactive multi-page Streamlit web app providing:
  - *Overview & Methodology:* Educational tour of hyperspectral sensing and physical spectral signatures.
  - *Data Explorer & Spectrum Viewer:* Interactive plotting of reflectance curves across wavelengths with standard deviation envelopes.
  - *Inference & Forecasting Hub:* Single spectrum upload/manual simulation or batch CSV upload, running end-to-end preprocessing, model inference, class prediction, calibrated confidence probabilities, and disease risk forecast level.
  - *Model Benchmark Dashboard:* Comparative performance tables and metric visualizations.

### FR-7: Automated Verification & Unit Testing
- **FR-7.1:** Automated test suite using `pytest` covering:
  - Data ingestion, dimension checks, wavelength validation.
  - Preprocessing functions (SNV, SG filter, scaling, absence of NaN/Inf).
  - Feature extraction (vegetation index calculations and boundary conditions).
  - Model prediction consistency, input shape validation, and score ranges ($0 \le P \le 1, 0 \le DSI \le 100$).

---

## 4. Non-Functional Requirements (NFR)

### NFR-1: Computational Efficiency & Hardware Compatibility
- **Target Hardware:** Intel Core i3 CPU, 8 GB RAM, Integrated Graphics.
- **CPU Execution:** All preprocessing, feature extraction, and ML training pipelines must execute entirely on CPU without CUDA or GPU acceleration dependencies.
- **Memory Footprint:** Peak memory consumption must not exceed 2.0 GB during batch model training and inference.
- **Inference Latency:** Single-spectrum classification and risk forecasting inference must complete in under 200 milliseconds.

### NFR-2: Scientific Validity & Zero Data Leakage
- **No RGB-as-Hyperspectral Substitution:** Only continuous, contiguous multi-band spectral data ($B \ge 50$ bands) shall be treated as hyperspectral data.
- **Strict Leakage Prevention:** All scalers, normalizers, PCA transforms, and band selectors must be fitted solely on the training partition ($D_{train}$) and transformed onto test and production inputs.
- **Reproducibility:** All stochastic processes (data splits, cross-validation folds, model initialization) must be parameterized with fixed random seeds (`random_state=42`).

### NFR-3: Code Quality, Modularity & Architecture
- **Structure:** Clean separation of concerns across `src/` modules (`data_loader.py`, `preprocessing.py`, `feature_extraction.py`, `train.py`, `evaluate.py`, `prediction.py`).
- **Standard:** Adherence to PEP 8 style guidelines, clear type hints, and informative docstrings.
- **Packaging:** Explicit dependencies pinned in `requirements.txt`.

### NFR-4: Educational Clarity & Deliverables
- Step-by-step explanations written in clean, accessible language for an AIML undergraduate audience.
- Complete internship documentation: `IMPLEMENTATION_PLAN.md`, `PROJECT_REPORT.md`, `PRESENTATION.md` (slide deck outline), and `COMPLETION_REPORT.md`.

---

## 5. Technology Stack & Environment Specifications

| Component | Technology | Rationale |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ | Industry standard for Data Science and Machine Learning. |
| **Numerical & Array Ops** | NumPy 2.x, SciPy 1.15+ | Vectorized array math and Savitzky-Golay signal filtering (`scipy.signal`). |
| **Data Processing** | Pandas 2.x / 3.x | Tabular spectral data manipulation, metadata handling. |
| **Machine Learning** | Scikit-Learn 1.6+ | Lightweight, robust ML algorithms (SVM, RF, Gradient Boosting, PCA, metrics). |
| **Hyperspectral Ops** | Spectral Python (SPy) / SciPy | Native hyperspectral cube reading, band math, spectral angle mapper. |
| **Visualization** | Matplotlib 3.10+, Seaborn 0.13+ | Publication-quality spectral plots, confusion matrices, correlation heatmaps. |
| **Web Interface** | Streamlit 1.40+ | Interactive dashboard for live disease diagnosis and forecasting demonstration. |
| **Testing** | Pytest 8.x | Automated unit testing and pipeline verification. |
| **Model Persistence** | Joblib | Serialization and fast deserialization of fitted ML pipelines. |

---

## 6. Verification & Acceptance Criteria

1. **Plan & SRS Approval:** Detailed implementation roadmap and functional requirements established.
2. **Pipeline Execution:** Full execution of data loading $\rightarrow$ preprocessing $\rightarrow$ feature extraction $\rightarrow$ training $\rightarrow$ evaluation with zero fatal errors.
3. **Evaluation Performance:** Machine learning models demonstrate statistically sound discrimination ($F_1 > 0.85$ on test set) with full confusion matrix and metrics logged.
4. **Interactive Demo:** Streamlit app loads locally, accepts spectral inputs, and outputs accurate predictions and risk forecasts.
5. **Complete Deliverables:** Source code, notebooks, test suites, reports, presentation slides, and completion sign-off document verified.

