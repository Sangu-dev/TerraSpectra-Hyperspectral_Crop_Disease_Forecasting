"""TerraSpectra: Hyperspectral Data Loader and Validation Module.

Provides robust loading, schema validation, wavelength extraction, and integrity
checks for hyperspectral crop disease data cubes and spectral signature matrices.
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


class HyperspectralDataLoader:
    """Loads and validates hyperspectral crop disease datasets."""

    def __init__(self, data_path: str, metadata_path: Optional[str] = None):
        """Initialize data loader with file paths.

        Args:
            data_path: Path to the raw CSV containing spectral signatures and metadata.
            metadata_path: Optional path to JSON metadata catalog.
        """
        self.data_path = data_path
        self.metadata_path = metadata_path
        self.raw_df: Optional[pd.DataFrame] = None
        self.metadata: Optional[Dict] = None
        self.wavelengths: Optional[np.ndarray] = None
        self.band_columns: List[str] = []

    def load_data(self) -> pd.DataFrame:
        """Load CSV data and metadata with integrity validation.

        Returns:
            Validated pandas DataFrame.

        Raises:
            FileNotFoundError: If the data file does not exist.
            ValueError: If validation checks fail.
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Hyperspectral data file not found at: {self.data_path}")

        self.raw_df = pd.read_csv(self.data_path)

        if self.metadata_path and os.path.exists(self.metadata_path):
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        self._extract_band_columns()
        self.validate_dataset()
        return self.raw_df

    def _extract_band_columns(self) -> None:
        """Identify spectral band columns and parse integer wavelengths."""
        if self.raw_df is None:
            raise ValueError("Data has not been loaded yet. Call load_data() first.")

        self.band_columns = [col for col in self.raw_df.columns if col.startswith("band_")]
        if not self.band_columns:
            raise ValueError("No spectral band columns starting with 'band_' found in dataset.")

        wavelength_list = []
        for col in self.band_columns:
            try:
                wl = int(col.split("_")[1])
                wavelength_list.append(wl)
            except (IndexError, ValueError) as e:
                raise ValueError(f"Invalid band column name '{col}'. Expected format 'band_<wavelength>'.") from e

        self.wavelengths = np.array(sorted(wavelength_list))
        # Ensure band columns are strictly ordered by ascending wavelength
        self.band_columns = [f"band_{wl}" for wl in self.wavelengths]

    def validate_dataset(self) -> Dict[str, Any]:
        """Perform comprehensive data integrity and domain validation.

        Checks:
        1. Spectral band count (must be hyperspectral: >= 50 contiguous bands).
        2. Non-RGB confirmation: wavelength span across VNIR (400-1000 nm).
        3. No missing or NaN values.
        4. Reflectance values strictly within physical boundaries [0.0, 1.0].
        5. Required target labels present: 'condition', 'disease_severity_index'.

        Returns:
            Dictionary summarizing dataset validation metrics.
        """
        if self.raw_df is None:
            self.load_data()

        if self.raw_df.empty:
            raise ValueError("Dataset is empty; at least one sample is required.")

        # 1. Band count check
        n_bands = len(self.band_columns)
        if n_bands < 50:
            raise ValueError(
                f"Dataset only has {n_bands} bands. Hyperspectral data requires at least 50 continuous narrow bands."
            )

        # 2. Wavelength range check
        min_wl, max_wl = self.wavelengths[0], self.wavelengths[-1]
        if min_wl > 450 or max_wl < 850:
            raise ValueError(
                f"Wavelength range {min_wl}-{max_wl} nm is insufficient for VNIR crop pathology diagnostics."
            )

        # 3. Missing values check
        missing_count = self.raw_df[self.band_columns].isnull().sum().sum()
        if missing_count > 0:
            raise ValueError(f"Dataset contains {missing_count} missing or NaN values in spectral bands.")

        # 4. Physical boundaries check (reflectance must be in [0.0, 1.0])
        spectra_matrix = self.raw_df[self.band_columns].values
        if np.any(spectra_matrix < 0.0) or np.any(spectra_matrix > 1.0):
            raise ValueError("Spectral reflectance contains non-physical values outside [0.0, 1.0].")

        # 5. Required target columns check
        required_targets = ["condition", "disease_severity_index"]
        for target in required_targets:
            if target not in self.raw_df.columns:
                raise ValueError(f"Required target column '{target}' is missing from the dataset.")

        summary = {
            "total_samples": len(self.raw_df),
            "total_bands": n_bands,
            "wavelength_min": int(min_wl),
            "wavelength_max": int(max_wl),
            "spectral_resolution_nm": int(self.wavelengths[1] - self.wavelengths[0]),
            "classes": self.raw_df["condition"].value_counts().to_dict(),
            "mean_dsi": float(self.raw_df["disease_severity_index"].mean()),
            "status": "VALIDATED",
        }
        return summary

    def get_spectra_matrix(self) -> Tuple[np.ndarray, np.ndarray]:
        """Extract spectral reflectance array X and wavelength vector.

        Returns:
            Tuple of (X array of shape [n_samples, n_bands], wavelengths array).
        """
        if self.raw_df is None:
            self.load_data()
        return np.array(self.raw_df[self.band_columns].to_numpy(), dtype=np.float64), self.wavelengths

    def get_targets(self) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Extract target variables for classification and forecasting.

        Returns:
            Tuple of (condition series, DSI percentage series, risk level series).
        """
        if self.raw_df is None:
            self.load_data()
        risk_series = self.raw_df.get("pre_symptomatic_risk", pd.Series(dtype=object))
        return self.raw_df["condition"], self.raw_df["disease_severity_index"], risk_series


def load_raw_dataset(
    data_path: str = "dataset/raw/wheat_hyperspectral_signatures.csv",
    metadata_path: str = "dataset/raw/metadata.json",
) -> Tuple[pd.DataFrame, np.ndarray, List[str], Dict]:
    """Convenience helper to load raw dataset and validation report."""
    loader = HyperspectralDataLoader(data_path, metadata_path)
    df = loader.load_data()
    summary = loader.validate_dataset()
    return df, loader.wavelengths, loader.band_columns, summary
