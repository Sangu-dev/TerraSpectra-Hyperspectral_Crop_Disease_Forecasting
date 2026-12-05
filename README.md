# TerraSpectra

**Hyperspectral Crop Disease Detection & Severity Forecasting**

TerraSpectra is a machine learning-based system that analyzes VNIR hyperspectral reflectance data to identify crop diseases and estimate disease severity in Winter Wheat (*Triticum aestivum*).

The system processes 151 spectral bands (400–1000 nm) to support early disease detection and agricultural risk assessment.

## Features

- **Disease Classification** – Identifies Healthy, Stripe Rust, Powdery Mildew, and Leaf Blight.
- **Severity Prediction** – Estimates disease severity on a 0–100% scale.
- **Risk Assessment** – Categorizes disease risk into Low, Moderate, High, and Critical levels.
- **Spectral Processing** – Applies Savitzky–Golay smoothing, spectral derivatives, vegetation indices, and PCA.
- **Multi-Format Support** – Accepts CSV, JSON, NPY, and ENVI hyperspectral data.
- **Interactive Dashboard** – Provides individual diagnosis, batch analysis, spectral visualization, and model benchmarking.

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python 3.11+ |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas, SciPy |
| Spectral Analysis | Spectral Python |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Testing | Pytest |

## Project Structure

```text
TerraSpectra/
├── app/          # Streamlit dashboard
├── src/          # ML pipeline and core modules
├── dataset/      # Hyperspectral datasets
├── models/       # Trained models
├── notebooks/    # Jupyter notebooks
├── scripts/      # Utility scripts
├── reports/      # Evaluation reports
├── tests/        # Automated tests
├── run.py        # Project launcher
└── requirements.txt
```

## Installation

**Prerequisites:** Python 3.11+ and Git.

```bash
git clone https://github.com/Sangu-dev/TerraSpectra-Hyperspectral_Crop_Disease_Forecasting.git

cd TerraSpectra-Hyperspectral_Crop_Disease_Forecasting
```

Install dependencies:

```bash
python run.py --install-only
```

## Run the Application

```bash
python run.py
```

The launcher prepares the environment and starts the Streamlit dashboard.

## Additional Commands

| Command | Description |
|---|---|
| `python run.py --check` | Check project environment and files |
| `python run.py --test` | Run automated tests |
| `python run.py --demo` | Run CLI inference demo |
| `python run.py --train` | Retrain models |
| `python run.py --port 8502` | Run on a custom port |

## License

This project is licensed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

---

**TerraSpectra** · Applying Machine Learning to Smarter Crop Health Monitoring.
