# TerraSpectra

Early crop disease detection and severity forecasting from VNIR hyperspectral reflectance data (400–1000 nm, 151 bands).

## Overview

TerraSpectra analyzes narrow-band hyperspectral leaf signatures to detect foliar diseases in Winter Wheat (*Triticum aestivum*) before symptoms become visible to the naked eye. It pairs a chemometric feature-engineering and machine learning pipeline with an interactive Streamlit dashboard, running completely locally on CPU with no database or external API keys required.

## Key Features

- **Disease Classification:** Distinguishes `Healthy`, `Stripe_Rust`, `Powdery_Mildew`, and `Leaf_Blight` from 151 spectral bands.
- **Severity & Risk Forecasting:** Predicts continuous Disease Severity Index (0–100%) and maps it to four agronomic risk tiers (`Low`, `Moderate`, `High`, `Critical`) with scouting flags.
- **Chemometric Pipeline:** Performs Savitzky–Golay smoothing, spectral derivatives, 9 narrowband vegetation indices, and PCA dimensionality reduction.
- **Multi-Sensor Ingestion:** Accepts `.csv`, `.json`, `.npy`, and ENVI `.hdr` + binary files with automatic reflectance scaling and 4 nm grid resampling.
- **Interactive Dashboard:** Provides single-spectrum diagnosis, a disease simulator, batch triage with CSV export, spectral exploration, and model benchmarks.

## Tech Stack

- **Language:** Python 3.11+
- **ML & Numerics:** `scikit-learn`, `numpy`, `scipy`, `joblib`
- **Data & Spectroscopy:** `pandas`, `spectral`
- **UI & Visualization:** `streamlit`, `matplotlib`, `seaborn`
- **Testing:** `pytest`

## Project Structure

```text
TerraSpectra-Hyperspectral_Crop_Disease_Forecasting/
├── app/              # Streamlit web dashboard
├── src/              # Data loading, preprocessing, feature extraction, training, evaluation, inference
├── scripts/          # Dataset generator, CLI inference demo, and notebook builder
├── dataset/          # Calibrated raw spectra and processed train/test feature splits
├── models/           # Serialized .joblib models and benchmark metrics
├── reports/          # Evaluation figures, technical report, and presentation
├── notebooks/        # Exploratory and modeling Jupyter notebooks (01–06)
├── tests/            # Automated pytest suite (30 tests)
├── run.py            # Single-command cross-platform launcher
└── requirements.txt  # Python dependencies
```

## Installation & Setup

**Prerequisites:** Python 3.11+ and Git (no GPU, database, or `.env` configuration required).

```bash
git clone https://github.com/Sangu-dev/TerraSpectra-Hyperspectral_Crop_Disease_Forecasting.git
cd TerraSpectra-Hyperspectral_Crop_Disease_Forecasting
python run.py --install-only
```

`run.py` automatically creates `.venv` and installs dependencies from `requirements.txt`. If you prefer manual setup:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## How to Run

Start the web application in one command (verifies dependencies and artifacts, selects an open port starting at `8501`, and opens Streamlit):

```bash
python run.py
```

On Windows you can also run `.\run.bat` (or `.\run.ps1`); on macOS/Linux, run `./run.sh`.

Common commands:

```bash
python run.py --test          # Run all 30 automated tests
python run.py --demo          # Run the CLI inference demo
python run.py --train         # Retrain models and regenerate evaluation figures
python run.py --check         # Verify environment, dataset, and model artifacts
python run.py --port 8502     # Launch on a custom port (or set TERRASPECTRA_PORT)
```

## License

Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
