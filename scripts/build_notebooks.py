"""TerraSpectra: Automated Jupyter Notebook Generator.

Generates 6 well-documented, executable Jupyter Notebooks in notebooks/:
01_data_understanding.ipynb
02_data_preprocessing.ipynb
03_exploratory_data_analysis.ipynb
04_feature_extraction.ipynb
05_model_training.ipynb
06_model_evaluation.ipynb
"""

import json
import os


def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python", "version": "3.11.9"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 2,
    }


def md_cell(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def generate_all_notebooks():
    os.makedirs("notebooks", exist_ok=True)

    # -------------------------------------------------------------
    # Notebook 01: Data Understanding
    # -------------------------------------------------------------
    nb01_cells = [
        md_cell(
            "# TerraSpectra: 01. Hyperspectral Data Understanding\n\n"
            "**Author:** Data Associate L1 Intern  \n"
            "**Project:** TerraSpectra – Hyperspectral Crop Disease Forecasting  \n"
            "**Host Crop:** Winter Wheat (*Triticum aestivum* L.)\n\n"
            "### Objectives:\n"
            "1. Ingest calibrated hyperspectral reflectance data.\n"
            "2. Inspect spectral band dimensions (151 contiguous bands: 400–1000 nm).\n"
            "3. Verify non-RGB characteristics and physical value bounds ($0.0 \le R \le 1.0$).\n"
            "4. Analyze target distribution across health and disease conditions."
        ),
        code_cell(
            "import os\n"
            "import sys\n"
            "sys.path.append('..')\n\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from src.data_loader import HyperspectralDataLoader, load_raw_dataset\n\n"
            "print('Environment ready!')"
        ),
        code_cell(
            "# Load and validate dataset\n"
            "data_path = '../dataset/raw/wheat_hyperspectral_signatures.csv'\n"
            "metadata_path = '../dataset/raw/metadata.json'\n"
            "loader = HyperspectralDataLoader(data_path, metadata_path)\n"
            "df = loader.load_data()\n"
            "summary = loader.validate_dataset()\n\n"
            "for k, v in summary.items():\n"
            "    print(f'{k}: {v}')"
        ),
        code_cell(
            "# Inspect dataset head\n"
            "print(f'Shape of dataset: {df.shape}')\n"
            "display_cols = ['sample_id', 'condition', 'dpi', 'disease_severity_index', 'pre_symptomatic_risk', 'band_400', 'band_716', 'band_800', 'band_970']\n"
            "df[display_cols].head(10)"
        ),
        code_cell(
            "# Class distribution\n"
            "plt.figure(figsize=(7, 4))\n"
            "df['condition'].value_counts().plot(kind='bar', color=['#2e7d32', '#f57f17', '#7b1fa2', '#c62828'])\n"
            "plt.title('Target Class Distribution (300 Samples / Class)', fontweight='bold')\n"
            "plt.xlabel('Condition')\n"
            "plt.ylabel('Sample Count')\n"
            "plt.xticks(rotation=0)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
    ]

    # -------------------------------------------------------------
    # Notebook 02: Data Preprocessing
    # -------------------------------------------------------------
    nb02_cells = [
        md_cell(
            "# TerraSpectra: 02. Chemometric & Spectral Preprocessing\n\n"
            "### Objectives:\n"
            "1. Apply Savitzky-Golay (SG) filtering for noise reduction.\n"
            "2. Compute 1st and 2nd spectral derivatives to isolate absorption inflection points.\n"
            "3. Apply Standard Normal Variate (SNV) to remove surface scatter.\n"
            "4. Enforce strict leakage-free standard scaling on training partitions."
        ),
        code_cell(
            "import os\n"
            "import sys\n"
            "sys.path.append('..')\n\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from src.data_loader import HyperspectralDataLoader\n"
            "from src.preprocessing import savitzky_golay_smooth, standard_normal_variate, SpectralPreprocessor\n\n"
            "loader = HyperspectralDataLoader('../dataset/raw/wheat_hyperspectral_signatures.csv')\n"
            "df = loader.load_data()\n"
            "X, wl = loader.get_spectra_matrix()\n"
            "print(f'Loaded raw spectra: {X.shape}')"
        ),
        code_cell(
            "# Demonstrate Savitzky-Golay Smoothing and 1st Derivative\n"
            "sample_idx = 10\n"
            "raw_spec = X[sample_idx]\n"
            "smoothed = savitzky_golay_smooth(X[sample_idx:sample_idx+1], window_length=11, polyorder=2, deriv=0)[0]\n"
            "deriv1 = savitzky_golay_smooth(X[sample_idx:sample_idx+1], window_length=11, polyorder=2, deriv=1)[0]\n\n"
            "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n"
            "ax1.plot(wl, raw_spec, label='Raw Spectrum', color='#757575', alpha=0.7)\n"
            "ax1.plot(wl, smoothed, label='SG Smoothed (w=11, p=2)', color='#2e7d32', linewidth=2)\n"
            "ax1.set_title('Savitzky-Golay Smoothing', fontweight='bold')\n"
            "ax1.set_xlabel('Wavelength (nm)')\n"
            "ax1.set_ylabel('Reflectance')\n"
            "ax1.legend()\n\n"
            "ax2.plot(wl, deriv1, label='1st Derivative (dR/dλ)', color='#e65100', linewidth=2)\n"
            "ax2.axvspan(700, 740, color='#ffe082', alpha=0.3, label='Red Edge Peak Zone')\n"
            "ax2.set_title('First Spectral Derivative', fontweight='bold')\n"
            "ax2.set_xlabel('Wavelength (nm)')\n"
            "ax2.set_ylabel('dR/dλ')\n"
            "ax2.legend()\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        code_cell(
            "# Demonstrate Standard Normal Variate (SNV) Scatter Correction\n"
            "snv_X = standard_normal_variate(X[:30])\n"
            "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n"
            "for i in range(10):\n"
            "    ax1.plot(wl, X[i], alpha=0.5)\n"
            "    ax2.plot(wl, snv_X[i], alpha=0.5)\n"
            "ax1.set_title('Raw Spectra (Subject to Scatter)', fontweight='bold')\n"
            "ax2.set_title('SNV Transformed Spectra (Mean=0, Std=1)', fontweight='bold')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
    ]

    # -------------------------------------------------------------
    # Notebook 03: EDA
    # -------------------------------------------------------------
    nb03_cells = [
        md_cell(
            "# TerraSpectra: 03. Exploratory Data Analysis (EDA)\n\n"
            "### Objectives:\n"
            "1. Plot mean reflectance profiles across all 4 pathological conditions.\n"
            "2. Pinpoint the diagnostic Red Edge inflection point blue-shift.\n"
            "3. Analyze correlation between narrow bands and continuous Disease Severity Index (DSI %)."
        ),
        code_cell(
            "import os\n"
            "import sys\n"
            "sys.path.append('..')\n\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from src.data_loader import HyperspectralDataLoader\n"
            "from src.evaluate import plot_mean_spectral_signatures, plot_red_edge_derivatives\n\n"
            "loader = HyperspectralDataLoader('../dataset/raw/wheat_hyperspectral_signatures.csv')\n"
            "df = loader.load_data()\n"
            "wl = loader.wavelengths\n"
            "band_cols = loader.band_columns"
        ),
        code_cell(
            "# Display Mean Spectral Signatures\n"
            "plot_mean_spectral_signatures(df, band_cols, wl, '../reports/figures/mean_spectral_signatures.png')\n"
            "from IPython.display import Image\n"
            "Image(filename='../reports/figures/mean_spectral_signatures.png')"
        ),
        code_cell(
            "# Display Red Edge 1st Derivative Blue Shift\n"
            "plot_red_edge_derivatives(df, band_cols, wl, '../reports/figures/red_edge_derivative_shift.png')\n"
            "Image(filename='../reports/figures/red_edge_derivative_shift.png')"
        ),
    ]

    # -------------------------------------------------------------
    # Notebook 04: Feature Extraction
    # -------------------------------------------------------------
    nb04_cells = [
        md_cell(
            "# TerraSpectra: 04. Feature Extraction & Dimensionality Reduction\n\n"
            "### Objectives:\n"
            "1. Calculate biophysical Narrowband Vegetation Indices (NDVI, RENDVI, PRI, WI, ARI, PSRI, MCARI).\n"
            "2. Extract Red Edge position ($\lambda_{re}$) and amplitude.\n"
            "3. Conduct Principal Component Analysis (PCA) to overcome the Hughes phenomenon.\n"
            "4. Identify the top 10 discriminative wavelengths for low-cost sensor design."
        ),
        code_cell(
            "import os\n"
            "import sys\n"
            "sys.path.append('..')\n\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from src.data_loader import HyperspectralDataLoader\n"
            "from src.feature_extraction import compute_vegetation_indices, HyperspectralFeatureExtractor\n\n"
            "loader = HyperspectralDataLoader('../dataset/raw/wheat_hyperspectral_signatures.csv')\n"
            "df = loader.load_data()\n"
            "X, wl = loader.get_spectra_matrix()\n"
            "y = df['condition'].values"
        ),
        code_cell(
            "# Compute Vegetative Indices\n"
            "vi_df = compute_vegetation_indices(X, wl)\n"
            "vi_df['condition'] = y\n"
            "print('Vegetation Indices computed:')\n"
            "display(vi_df.groupby('condition').mean())"
        ),
        code_cell(
            "# PCA Explained Variance Analysis\n"
            "extractor = HyperspectralFeatureExtractor(n_components=10, random_state=42)\n"
            "extractor.fit(X, y, wl)\n\n"
            "plt.figure(figsize=(8, 4))\n"
            "plt.plot(np.cumsum(extractor.explained_variance_ratio_) * 100, marker='o', color='#1565c0')\n"
            "plt.title('PCA Cumulative Explained Variance', fontweight='bold')\n"
            "plt.xlabel('Principal Component Index')\n"
            "plt.ylabel('Cumulative Variance (%)')\n"
            "plt.grid(True, linestyle='--')\n"
            "plt.show()\n"
            "print(f'Top 5 discriminative bands: {extractor.top_band_wavelengths[:5]} nm')"
        ),
    ]

    # -------------------------------------------------------------
    # Notebook 05: Model Training
    # -------------------------------------------------------------
    nb05_cells = [
        md_cell(
            "# TerraSpectra: 05. Machine Learning Model Training & Benchmarking\n\n"
            "### Objectives:\n"
            "1. Benchmark multi-class disease classifiers (Logistic Regression, Decision Tree, Random Forest, SVM RBF, HistGradientBoosting).\n"
            "2. Benchmark continuous disease severity regressors (DSI %).\n"
            "3. Perform 5-fold Stratified Cross-Validation on the training partition.\n"
            "4. Serialize champion models and pipeline transformers to `models/`."
        ),
        code_cell(
            "import os\n"
            "import sys\n"
            "sys.path.append('..')\n\n"
            "from src.train import train_and_benchmark_models\n"
            "meta = train_and_benchmark_models(\n"
            "    data_path='../dataset/raw/wheat_hyperspectral_signatures.csv',\n"
            "    metadata_path='../dataset/raw/metadata.json',\n"
            "    models_dir='../models',\n"
            "    processed_dir='../dataset/processed',\n"
            ")"
        ),
        code_cell(
            "import pandas as pd\n"
            "clf_df = pd.DataFrame(meta['all_classifiers_benchmark'])\n"
            "print('--- CLASSIFIER BENCHMARK SUMMARY ---')\n"
            "display(clf_df)"
        ),
        code_cell(
            "reg_df = pd.DataFrame(meta['all_regressors_benchmark'])\n"
            "print('--- SEVERITY REGRESSOR BENCHMARK SUMMARY ---')\n"
            "display(reg_df)"
        ),
    ]

    # -------------------------------------------------------------
    # Notebook 06: Model Evaluation
    # -------------------------------------------------------------
    nb06_cells = [
        md_cell(
            "# TerraSpectra: 06. Model Evaluation & Diagnostic Visualizations\n\n"
            "### Objectives:\n"
            "1. Evaluate champion models on the unseen holdout test set (240 samples).\n"
            "2. Inspect Confusion Matrix heatmap and Multi-Class ROC Curves.\n"
            "3. Assess continuous Disease Severity Index (DSI %) actual vs predicted parity scatter plot."
        ),
        code_cell(
            "import os\n"
            "import sys\n"
            "sys.path.append('..')\n\n"
            "from src.evaluate import evaluate_system\n"
            "from IPython.display import Image, display\n\n"
            "results = evaluate_system(\n"
            "    data_path='../dataset/raw/wheat_hyperspectral_signatures.csv',\n"
            "    processed_dir='../dataset/processed',\n"
            "    models_dir='../models',\n"
            "    figures_dir='../reports/figures',\n"
            ")"
        ),
        code_cell(
            "# Display Confusion Matrix\n"
            "print('Confusion Matrix of Champion Classifier:')\n"
            "Image(filename='../reports/figures/confusion_matrix_best_model.png')"
        ),
        code_cell(
            "# Display Multi-Class ROC Curves\n"
            "print('Multi-Class ROC Curves:')\n"
            "Image(filename='../reports/figures/roc_curves.png')"
        ),
        code_cell(
            "# Display Actual vs Predicted DSI\n"
            "print('Disease Severity Index (DSI %) Actual vs Predicted Parity Plot:')\n"
            "Image(filename='../reports/figures/dsi_actual_vs_predicted.png')"
        ),
    ]

    notebook_map = {
        "notebooks/01_data_understanding.ipynb": nb01_cells,
        "notebooks/02_data_preprocessing.ipynb": nb02_cells,
        "notebooks/03_exploratory_data_analysis.ipynb": nb03_cells,
        "notebooks/04_feature_extraction.ipynb": nb04_cells,
        "notebooks/05_model_training.ipynb": nb05_cells,
        "notebooks/06_model_evaluation.ipynb": nb06_cells,
    }

    for path, cells in notebook_map.items():
        nb = make_notebook(cells)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)
        print(f"Generated notebook: {path}")


if __name__ == "__main__":
    generate_all_notebooks()

