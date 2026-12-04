"""TerraSpectra: Centralized Repository Path Resolution.

Resolves dataset, model, report, and configuration paths relative to the
repository root so modules and Streamlit work regardless of working directory.
"""

from pathlib import Path


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATASET_DIR: Path = PROJECT_ROOT / "dataset"
RAW_DATA_DIR: Path = DATASET_DIR / "raw"
RAW_DATA_PATH: Path = RAW_DATA_DIR / "wheat_hyperspectral_signatures.csv"
RAW_METADATA_PATH: Path = RAW_DATA_DIR / "metadata.json"
PROCESSED_DIR: Path = DATASET_DIR / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
EVALUATION_RESULTS_PATH: Path = MODELS_DIR / "evaluation_results.json"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

APP_PATH: Path = PROJECT_ROOT / "app" / "streamlit_app.py"
REQUIREMENTS_PATH: Path = PROJECT_ROOT / "requirements.txt"
