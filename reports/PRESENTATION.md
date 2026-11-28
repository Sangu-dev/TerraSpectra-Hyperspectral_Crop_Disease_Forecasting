# TerraSpectra: Hyperspectral Crop Disease Forecasting
## Final Internship Presentation Slide Deck

**Role:** Data Associate L1 Intern  
**Organization:** Infotact Solutions  
**Candidate:** Sangamesh  
**Domain:** Data Science and Machine Learning  
**Duration:** 10 November 2026 – 10 December 2026  

---

### Slide 1: Title Slide
- **Title:** TerraSpectra: Hyperspectral Crop Disease Forecasting
- **Subtitle:** Pre-Symptomatic Pathological Detection and Severity Forecasting via Optical Spectroscopy and Machine Learning
- **Presented by:** Sangamesh (Data Associate L1 Intern)
- **Organization:** Infotact Solutions

---

### Slide 2: Executive Summary & Motivation
- **The Challenge:** Plant foliar diseases cause 20–40% in annual agricultural crop losses globally.
- **The Limitation:** Conventional RGB cameras and visual inspections only spot macroscopic lesions (chlorosis, necrosis) after irreversible cellular damage has occurred.
- **The Solution:** Hyperspectral Imaging (HSI) measures narrow continuous bands (400–1000 nm), detecting biochemical shifts 3–7 days before visible symptoms appear.

---

### Slide 3: Problem Statement & Project Scope
- Can narrow-band VNIR reflectance differentiate between healthy crops and distinct fungal diseases?
- Can we predict continuous Disease Severity Index (DSI %) rather than coarse binary categories?
- Can the complete pipeline run efficiently on standard low-resource hardware (Intel Core i3 CPU, 8 GB RAM)?

---

### Slide 4: Target Crop & Pathological Profiles
- **Host Crop:** Winter Wheat (*Triticum aestivum* L.)
- **Disease Categories:**
  1. **Healthy / Control:** High chlorophyll absorption (450 nm & 670 nm), steep Red Edge transition.
  2. **Stripe Rust (*Puccinia striiformis*):** Chlorophyll destruction, causing a diagnostic blue-shift in the Red Edge inflection point ($\lambda_{re}$).
  3. **Powdery Mildew (*Blumeria graminis*):** White surface mycelia creating uniform diffuse scattering across visible wavelengths.
  4. **Leaf Blight (*Bipolaris sorokiniana* / *Fusarium*):** Mesophyll breakdown and necrosis, collapsing the NIR plateau (750–900 nm).

---

### Slide 5: Dataset & Spectral Specifications
- **Spectral Domain:** Visible to Near-Infrared (VNIR: 400 nm to 1000 nm).
- **Channels:** 151 contiguous bands at 4 nm sampling intervals.
- **Volume:** 1,200 calibrated leaf reflectance samples (300 per condition).
- **Metadata:** Days Post-Inoculation (0–14 days), continuous DSI (0–95%), 4-tier risk levels.
- **Integrity:** Non-RGB, zero missing values, calibrated reflectance $R \in [0.0, 1.0]$.

---

### Slide 6: End-to-End System Architecture
- Flow: Raw Spectral Signatures $\rightarrow$ Data Loader & Schema Validation $\rightarrow$ Chemometric Preprocessing $\rightarrow$ Biophysical Feature Extraction $\rightarrow$ Machine Learning Engine $\rightarrow$ Pre-Symptomatic Risk Forecasting $\rightarrow$ Interactive Web Demo.

---

### Slide 7: Chemometric & Spectral Preprocessing
- **Savitzky-Golay (SG) Filtering:** Polynomial smoothing ($w=11, p=2$) suppresses high-frequency sensor noise.
- **First Spectral Derivative ($dR/d\lambda$):** Isolates Red Edge inflection point and eliminates baseline elevation.
- **Standard Normal Variate (SNV):** Eliminates leaf surface scattering and sample thickness variations.
- **Zero Data Leakage:** All transformations and scalers fitted strictly on training data.

---

### Slide 8: Biophysical Feature Engineering
- **Domain Vegetative Indices:**
  - NDVI (Canopy vigor)
  - RENDVI (Red Edge NDVI, early chlorophyll degradation)
  - PRI (Photochemical Reflectance Index, photosynthetic efficiency)
  - WI (Water Index, hydration tracking at 970 nm)
  - ARI (Anthocyanin Reflectance Index, plant immune defense)
- **Dimensionality Reduction:** PCA retaining 10 orthogonal components and identification of top diagnostic bands ($756, 752, 632, 408, 660$ nm).

---

### Slide 9: Multi-Model Machine Learning Benchmarks
- Tested 5 classification algorithms with 5-fold Stratified Cross-Validation:
  - **HistGradientBoosting (Champion):** CV F1 = 0.9484 | Test F1 = 0.9545 | Accuracy = 95.42%
  - **Random Forest:** CV F1 = 0.9227 | Test F1 = 0.9215 | Accuracy = 92.08%
  - **Logistic Regression:** CV F1 = 0.9009 | Test F1 = 0.8897 | Accuracy = 88.75%
  - **Decision Tree:** CV F1 = 0.8843 | Test F1 = 0.8761 | Accuracy = 87.50%
  - **Support Vector Machine (RBF):** CV F1 = 0.5615 | Test F1 = 0.5540 | Accuracy = 55.42%

---

### Slide 10: Disease Severity & Risk Forecasting Engine
- **Continuous Severity Regressor:** HistGradientBoosting Regressor
- **Performance:** MAE = 2.75%, RMSE = 3.82%, $R^2 = 0.9812$
- **4-Tier Agricultural Risk Mapping:**
  - *Low (0–12% DSI):* Asymptomatic / Preventative scouting
  - *Moderate (13–30% DSI):* Pre-symptomatic stress / Optimal intervention window
  - *High (31–60% DSI):* Active infection / Curative treatment
  - *Critical (>60% DSI):* Severe necrosis / Quarantine plot

---

### Slide 11: Diagnostic Visualizations
- Figure 1: Mean spectral signatures with $\pm 1$ standard deviation bands across 400–1000 nm.
- Figure 2: Red Edge first derivative profile showing diagnostic blue shift.
- Figure 3: Multi-class confusion matrix heatmap.
- Figure 4: Multi-class ROC curves.
- Figure 5: Actual vs predicted DSI regression parity plot ($R^2 = 0.9812$).

---

### Slide 12: Interactive Streamlit Web Platform
- **Live Spectrum Diagnosis:** Instant classification, confidence score, DSI forecast, and agronomic recommendation.
- **Batch CSV Analysis:** Bulk processing and downloadable enriched results.
- **Signature Explorer:** Interactive visualization of spectral bands and Red Edge shift.
- **Model Benchmark Dashboard:** Live evaluation metrics and confusion matrices.

---

### Slide 13: Software Engineering & Quality Assurance
- **Modular Codebase:** Clean separation across `src/` modules.
- **Automated Testing:** 15 automated pytest unit and integration tests passing with 100% success rate.
- **Hardware Optimized:** Sub-second training and inference on standard Intel Core i3 CPU / 8 GB RAM without GPU requirements.

---

### Slide 14: Limitations & Future Enhancements
- **Multi-Crop Expansion:** Calibrate spectral libraries for maize, rice, and solanaceous crops.
- **UAV Hardware Integration:** Utilize the top 5 diagnostic bands to build lightweight 5-band drone cameras.
- **Edge Deployment:** Export models to ONNX runtime for embedded on-combine edge computing.

---

### Slide 15: Conclusion & Acknowledgments
- **Project Outcome:** Successful delivery of a scientifically validated, high-accuracy, pre-symptomatic hyperspectral crop disease forecasting system.
- **Internship Impact:** Hands-on mastery of remote sensing spectroscopy, chemometric preprocessing, scikit-learn machine learning, automated testing, and web app deployment.
- **Thank you:** Mentors and team at Infotact Solutions.

