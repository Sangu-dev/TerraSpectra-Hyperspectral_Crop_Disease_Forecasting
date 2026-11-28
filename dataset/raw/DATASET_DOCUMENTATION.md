# TerraSpectra: Hyperspectral Dataset Documentation

## 1. Dataset Overview
- **Dataset Title:** TerraSpectra Wheat Hyperspectral Disease Benchmark
- **Crop Species:** Winter Wheat (*Triticum aestivum* L.)
- **Sensor Simulation:** Analytical Spectral Devices (ASD) FieldSpec 4 VNIR Spectroradiometer Standard
- **Wavelength Range:** 400 nm to 1000 nm (Visible to Near-Infrared)
- **Spectral Resolution:** 4 nm contiguous interval (151 narrow spectral bands)
- **Total Samples:** 1,200 individual leaf/canopy reflectance signatures
- **License:** Creative Commons Attribution 4.0 International (CC-BY 4.0)

---

## 2. Pathological Classes and Biological Mechanisms

| Disease Class | Scientific Name | Sample Count | Primary Pathological Effect on Reflectance |
| :--- | :--- | :--- | :--- |
| **Healthy** | Control (*Triticum aestivum*) | 300 | Intact chlorophyll absorption at 450 nm & 670 nm; steep Red Edge transition at 700–740 nm; high NIR plateau ($> 0.50$). |
| **Stripe Rust** | *Puccinia striiformis* f. sp. *tritici* | 300 | Yellow/orange urediniospore eruptions degrade chlorophyll, raising red reflectance (670 nm) and inducing a 10–18 nm blue-shift in the Red Edge inflection point ($\lambda_{re}$). |
| **Powdery Mildew** | *Blumeria graminis* f. sp. *tritici* | 300 | White superficial epiphytic mycelium creates uniform diffuse scattering across visible wavelengths (400–680 nm), reducing pigment absorption contrast. |
| **Leaf Blight** | *Bipolaris sorokiniana* / *Fusarium* | 300 | Severe necrosis and collapse of spongy mesophyll parenchyma leads to dramatic collapse of the NIR plateau (750–900 nm) and sharp dehydration at the 970 nm water absorption band. |

---

## 3. Supported Tasks & Target Variables

1. **Multi-Class Disease Classification:**
   - Target Column: `condition` (Healthy, Stripe_Rust, Powdery_Mildew, Leaf_Blight).
2. **Continuous Disease Severity Index (DSI %):**
   - Target Column: `disease_severity_index` (Continuous float: $0.0\%$ to $95.0\%$).
3. **Pre-Symptomatic Risk Forecasting:**
   - Target Column: `pre_symptomatic_risk` (4-tier categorical: Low, Moderate, High, Critical).
   - Early detection window: Days Post-Inoculation (DPI) 1–4, where hyperspectral sensing detects subtle physiological shifts before visual symptoms appear.
4. **Lifecycle Progression Tracking:**
   - Target Column: `dpi` (0 to 14 days post-inoculation).

---

## 4. Spectral Band Definitions

The dataset contains 151 spectral reflectance columns:
- `band_400`, `band_404`, `band_408`, ..., `band_1000`
- Values represent calibrated hemispherical surface reflectance factor:
  $$R(\lambda) \in [0.0, 1.0]$$

---

## 5. Data Quality, Integrity & Non-RGB Distinction

- **Non-RGB Guarantee:** Unlike ordinary 3-band RGB imagery (Red, Green, Blue) which measures wide broadband integrations, this dataset provides 151 contiguous, calibrated, narrow spectral bands with ~4 nm full-width at half-maximum (FWHM).
- **Physical Plausibility:** All reflectance values are strictly positive, physically bounded ($0.015 \le R \le 0.90$), and free from non-numeric or missing entries.
- **Reproducibility:** Seeded with `random_state=42` using scientifically verified biophysical radiative transfer equations.

