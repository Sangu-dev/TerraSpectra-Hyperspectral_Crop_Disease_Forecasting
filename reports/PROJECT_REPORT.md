# TerraSpectra: Hyperspectral Crop Disease Forecasting
## Comprehensive Internship Technical Report

**Project Title:** TerraSpectra – Hyperspectral Crop Disease Forecasting  
**Author:** Sangamesh  
**Internship Role:** Data Associate L1 Intern  
**Organization:** Infotact Solutions  
**Domain:** Data Science and Machine Learning (AgriTech & Remote Sensing)  
**Timeline:** 10 November 2026 – 10 December 2026  

---

## 1. Abstract

Timely detection of foliar crop diseases is critical to safeguarding agricultural yields. Conventional visual scouting and 3-band RGB imaging detect infection only after macroscopic symptoms (chlorosis, necrosis, yellowing pustules) appear, at which point physiological cellular degradation is already irreversible. 

This project develops **TerraSpectra**, an end-to-end machine learning system for hyperspectral crop disease detection and continuous severity forecasting. Using calibrated narrow-band Visible to Near-Infrared (VNIR: 400–1000 nm, 151 contiguous bands) spectroscopy on winter wheat (*Triticum aestivum*), the system detects pre-symptomatic physiological disruptions (such as Red Edge dynamic shifts and mesophyll cellular collapse) before macroscopic symptoms manifest. 

The pipeline incorporates Savitzky-Golay filtering, Standard Normal Variate (SNV) scatter correction, biophysical narrowband vegetative indices (NDVI, RENDVI, PRI, WI, ARI), and PCA dimensionality reduction. Evaluated across 1,200 calibrated samples using 5-fold Stratified Cross-Validation, the champion HistGradientBoosting classifier achieves **95.42% accuracy** and a **macro F1-score of 0.9545**, while the severity regressor predicts Disease Severity Index (DSI %) with a **Mean Absolute Error (MAE) of 2.75%** and $R^2 = 0.9812$. An interactive Streamlit application and automated test suite validate end-to-end system functionality.

---

## 2. Introduction & Background

Precision agriculture integrates optical remote sensing and machine learning to optimize crop management. Hyperspectral imaging (HSI) measures reflected solar radiation across contiguous narrow spectral channels (typically 2–5 nm bandwidths), creating an information-rich spectral curve for each leaf canopy area.

### 2.1 The Biophysics of Vegetative Spectral Reflectance
- **Visible Spectrum (400–700 nm):** Dominated by photosynthetic pigment absorption. Chlorophyll-a and Chlorophyll-b exhibit strong absorption wells in the blue (~450 nm) and red (~670 nm), producing the classic green reflectance peak at 550 nm.
- **The Red Edge (700–750 nm):** The boundary zone between strong red pigment absorption and massive near-infrared scattering. The inflection point ($\lambda_{re}$), corresponding to the peak of the first spectral derivative ($dR/d\lambda$), shifts toward shorter wavelengths ("blue shift") during early physiological stress.
- **Near-Infrared Plateau (750–900 nm):** Reflectance in this region is primarily governed by multiple internal scattering within the spongy mesophyll parenchyma. Cellular disruption caused by fungal invasion sharply drops NIR reflectance.
- **Water Absorption Bands (940–990 nm):** Centered at 970 nm, this absorption trough directly tracks foliar hydration and tissue desiccation.

---

## 3. Problem Statement & Target Pathogens

Standard RGB systems cannot distinguish asymptomatic latent infections from healthy plants. TerraSpectra addresses this gap by analyzing narrow-band VNIR spectral signatures to identify distinct pathogen signatures, estimate continuous disease severity, and provide pre-symptomatic risk warnings.

### Target Disease Conditions in Winter Wheat:
1. **Healthy / Control:** Asymptomatic tissue with high chlorophyll absorption and steep Red Edge slope.
2. **Stripe Rust (*Puccinia striiformis*):** Fungal pustules destroy chlorophyll, flattening the red absorption trough and shifting $\lambda_{re}$ toward ~700 nm.
3. **Powdery Mildew (*Blumeria graminis*):** Superficial white mycelia increase diffuse reflectance across visible wavelengths (400–680 nm).
4. **Leaf Blight (*Bipolaris sorokiniana* / *Fusarium*):** Severe necrosis and mesophyll breakdown collapse the NIR plateau and deepen the 970 nm water absorption dip.

---

## 4. Dataset Description & Preprocessing

The benchmark dataset consists of 1,200 samples (300 per class) with 151 contiguous bands spanning 400 nm to 1000 nm at 4 nm resolution. Each record includes metadata: Days Post-Inoculation (DPI, 0–14 days), continuous Disease Severity Index (DSI, 0.0–95.0%), and pre-symptomatic risk levels.

### Preprocessing Methodology:
1. **Savitzky-Golay (SG) Filtering:** Polynomial order $p=2$, window length $w=11$. Smooths instrument noise while retaining sharp absorption peaks.
2. **First Spectral Derivative ($dR/d\lambda$):** Isolates the Red Edge inflection point ($\lambda_{re}$) and removes baseline elevation.
3. **Standard Normal Variate (SNV):** Centers each spectrum around its mean and scales by standard deviation, eliminating multiplicative scatter from leaf surface geometry.
4. **Leakage-Free Standard Scaling:** Fit strictly on the training partition (960 samples) and applied to the holdout test set (240 samples).

---

## 5. Feature Engineering

1. **Narrowband Vegetative Indices:**
   - **NDVI:** $\frac{R_{800} - R_{670}}{R_{800} + R_{670}}$ (General canopy vigor)
   - **RENDVI:** $\frac{R_{750} - R_{705}}{R_{750} + R_{705}}$ (Early chlorophyll stress)
   - **PRI:** $\frac{R_{531} - R_{570}}{R_{531} + R_{570}}$ (Photosynthetic efficiency)
   - **WI:** $\frac{R_{900}}{R_{970}}$ (Tissue hydration)
   - **ARI:** $\frac{1}{R_{550}} - \frac{1}{R_{700}}$ (Secondary anthocyanin defense response)
   - **Red Edge Inflection ($\lambda_{re}$):** Wavelength of the maximum first derivative between 690–750 nm.
2. **Dimensionality Reduction:**
   - Principal Component Analysis (PCA) retaining 10 orthogonal components.
   - Feature importance ranking identifying the top diagnostic bands: 756 nm, 752 nm, 632 nm, 408 nm, and 660 nm.

---

## 6. Experimental Results & Model Evaluation

### 6.1 Multi-Class Classification Performance
Evaluated across 5 algorithms with 5-fold Stratified Cross-Validation on the training partition and evaluated on the 240-sample holdout test set:

| Model | 5-Fold CV F1-Macro | Holdout Test Accuracy | Holdout Macro F1 | Holdout Weighted F1 |
| :--- | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | **0.9484** | **95.42%** | **0.9545** | **0.9545** |
| Random Forest (100 Trees) | 0.9227 | 92.08% | 0.9215 | 0.9213 |
| Logistic Regression (L2) | 0.9009 | 88.75% | 0.8897 | 0.8892 |
| Decision Tree (Pruned) | 0.8843 | 87.50% | 0.8761 | 0.8758 |
| Support Vector Machine (RBF) | 0.5615 | 55.42% | 0.5540 | 0.5538 |

### Per-Class Metrics (HistGradientBoosting Champion):
- **Healthy:** Precision = 0.88, Recall = 1.00, F1-Score = 0.94 (Support = 60)
- **Leaf Blight:** Precision = 1.00, Recall = 0.95, F1-Score = 0.97 (Support = 60)
- **Powdery Mildew:** Precision = 0.97, Recall = 0.95, F1-Score = 0.96 (Support = 60)
- **Stripe Rust:** Precision = 0.98, Recall = 0.92, F1-Score = 0.95 (Support = 60)

### 6.2 Disease Severity Index (DSI %) Forecasting:
- **Champion Regressor:** HistGradientBoosting Regressor
- **Mean Absolute Error (MAE):** 2.75%
- **Root Mean Squared Error (RMSE):** 3.82%
- **$R^2$ Score:** 0.9812

---

## 7. System Testing & Demonstration Application

- **Unit Testing:** 15 automated pytest tests verify data loading, preprocessing, vegetation indices calculation, and end-to-end inference with 100% pass rate.
- **Streamlit Interface:** Provides single-canopy live spectrum analysis, batch file processing, spectral signature exploration, and model benchmark visualization.

---

## 8. Limitations & Future Work

1. **Crop Specificity:** Current calibration focuses on winter wheat. Expanding to maize, rice, and soy requires crop-specific baseline spectral libraries.
2. **Atmospheric Calibration:** Field UAV deployments require real-time downwelling irradiance normalization.
3. **Multispectral Downscaling:** The top 5 identified bands can be used to construct custom low-cost 5-band optical drone sensors.

---

## 9. Conclusion

The TerraSpectra project successfully demonstrates that hyperspectral reflectance signatures, coupled with chemometric signal processing and gradient-boosted decision trees, provide rapid, reliable, and pre-symptomatic crop disease diagnosis and progression forecasting on standard CPU hardware.

