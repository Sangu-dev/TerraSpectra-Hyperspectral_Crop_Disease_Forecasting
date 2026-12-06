"""TerraSpectra: Hyperspectral Data Loader and Validation Module.

Provides robust loading, schema validation, wavelength extraction, and integrity
checks for hyperspectral crop disease data cubes and spectral signature matrices.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from src.paths import RAW_DATA_PATH, RAW_METADATA_PATH

try:
    import spectral.io.envi as envi
except ImportError:  # pragma: no cover - optional runtime guard
    envi = None


STANDARD_VNIR_WAVELENGTHS = np.arange(400, 1004, 4, dtype=np.float64)


def parse_band_columns(columns: List[str]) -> Tuple[List[str], np.ndarray]:
    """Parse spectral band column names (e.g. 'band_400', 'band_402.5') ordered by wavelength.

    Returns:
        Tuple of (sorted band column names, sorted float64 wavelength array).
    """
    band_pairs: List[Tuple[float, str]] = []
    band_pattern = re.compile(r"^band_(\d+(?:\.\d+)?)$", re.IGNORECASE)
    for col in columns:
        match = band_pattern.match(str(col).strip())
        if match:
            band_pairs.append((float(match.group(1)), col))

    if not band_pairs:
        raise ValueError("No spectral band columns matching 'band_<wavelength>' found in dataset.")

    band_pairs.sort(key=lambda item: item[0])
    wavelengths = np.array([item[0] for item in band_pairs], dtype=np.float64)
    ordered_cols = [item[1] for item in band_pairs]

    if len(np.unique(wavelengths)) != len(wavelengths):
        raise ValueError("Duplicate wavelength band columns detected.")

    return ordered_cols, wavelengths


def normalize_reflectance_scale(
    spectra: np.ndarray, scale_mode: str = "auto"
) -> Tuple[np.ndarray, float]:
    """Scale reflectance values from percentage (0-100) or DN (0-10000) into [0.0, 1.0].

    In 'auto' mode, uses the 95th percentile of finite values so isolated corrupted
    outliers (e.g., 1.45 in a single band of a [0, 1] spectrum) are NOT rescaled
    and remain catchable by downstream physical bounds validation.
    """
    arr = np.asarray(spectra, dtype=np.float64)
    mode = scale_mode.strip().lower()

    if mode == "unit":
        return arr.copy(), 1.0
    if mode == "percent":
        return arr / 100.0, 100.0
    if mode == "dn_10000":
        return arr / 10000.0, 10000.0
    if mode != "auto":
        raise ValueError(
            f"Unknown reflectance scale mode '{scale_mode}'. Expected 'auto', 'unit', 'percent', or 'dn_10000'."
        )

    finite_vals = arr[np.isfinite(arr)]
    if finite_vals.size == 0:
        return arr.copy(), 1.0

    p95 = float(np.percentile(finite_vals, 95))
    if p95 <= 1.05:
        scale_factor = 1.0
    elif p95 <= 105.0:
        scale_factor = 100.0
    elif p95 <= 10500.0:
        scale_factor = 10000.0
    else:
        scale_factor = 1.0

    return arr / scale_factor, scale_factor


def resample_spectra_to_grid(
    spectra: np.ndarray,
    source_wavelengths: Union[np.ndarray, List[float]],
    target_wavelengths: Union[np.ndarray, List[float]] = STANDARD_VNIR_WAVELENGTHS,
    kind: str = "linear",
    edge_tolerance_nm: float = 10.0,
) -> np.ndarray:
    """Resample hyperspectral reflectance matrix onto a target VNIR wavelength grid.

    Args:
        spectra: 1D [n_bands] or 2D [n_samples, n_bands] reflectance array.
        source_wavelengths: Wavelength centers (nm) corresponding to input bands.
        target_wavelengths: Target calibrated wavelength grid (nm).
        kind: Interpolation mode passed to scipy.interpolate.interp1d.
        edge_tolerance_nm: Maximum allowed boundary gap (nm) clamped at grid edges.

    Returns:
        Resampled spectral array matching target_wavelengths length.
    """
    arr = np.asarray(spectra, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr.reshape(1, -1)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D spectra array, got {arr.ndim}D.")

    src_wl = np.asarray(source_wavelengths, dtype=np.float64).ravel()
    tgt_wl = np.asarray(target_wavelengths, dtype=np.float64).ravel()

    if len(src_wl) != arr.shape[1]:
        raise ValueError(
            f"Source wavelengths length ({len(src_wl)}) does not match spectra band count ({arr.shape[1]})."
        )
    if len(src_wl) < 10:
        raise ValueError(f"At least 10 source spectral bands are required for resampling; got {len(src_wl)}.")

    # Sort ascending by wavelength if needed
    order = np.argsort(src_wl)
    src_wl = src_wl[order]
    arr = arr[:, order]

    if np.any(np.diff(src_wl) <= 0):
        raise ValueError("Source wavelengths must be strictly unique.")

    if src_wl[0] > tgt_wl[0] + edge_tolerance_nm or src_wl[-1] < tgt_wl[-1] - edge_tolerance_nm:
        raise ValueError(
            f"Source wavelength coverage ({src_wl[0]:.1f}-{src_wl[-1]:.1f} nm) does not adequately cover "
            f"target VNIR grid ({tgt_wl[0]:.1f}-{tgt_wl[-1]:.1f} nm)."
        )

    # Return directly if source grid already matches target grid
    if len(src_wl) == len(tgt_wl) and np.allclose(src_wl, tgt_wl, atol=1e-6):
        return arr[0] if was_1d else arr.copy()

    # Clamp query wavelengths within source endpoints (within tolerance) to prevent edge blowup
    clamped_tgt = np.clip(tgt_wl, src_wl[0], src_wl[-1])
    interpolator = interp1d(src_wl, arr, kind=kind, axis=1, assume_sorted=True)
    resampled = interpolator(clamped_tgt)
    return resampled[0] if was_1d else resampled


def load_hyperspectral_file(
    file_path: str,
    source_wavelengths: Optional[Union[np.ndarray, List[float]]] = None,
    target_wavelengths: Union[np.ndarray, List[float]] = STANDARD_VNIR_WAVELENGTHS,
    reflectance_scale: str = "auto",
    resample: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load CSV, NumPy (.npy), or ENVI (.hdr) hyperspectral data into a standardized DataFrame.

    Returns:
        Tuple of (DataFrame with 'sample_id' and 'band_<wl>' columns, ingestion metadata dict).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Hyperspectral file not found at: {file_path}")

    ext = os.path.splitext(file_path.lower())[1]
    tgt_wl = np.asarray(target_wavelengths, dtype=np.float64).ravel()
    tgt_cols = [f"band_{int(round(w))}" if float(w).is_integer() else f"band_{w:g}" for w in tgt_wl]

    extra_cols: Dict[str, Any] = {}
    meta: Dict[str, Any] = {"source_format": ext.lstrip("."), "resampled": False}

    if ext == ".csv":
        df = pd.read_csv(file_path)
        if df.empty:
            raise ValueError("CSV file is empty.")
        src_cols, src_wl = parse_band_columns(list(df.columns))
        spectra = df[src_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        for col in df.columns:
            if col not in src_cols:
                extra_cols[col] = df[col].values
        sample_ids = (
            df["sample_id"].astype(str).tolist()
            if "sample_id" in df.columns
            else [f"CSV_{i + 1:04d}" for i in range(len(df))]
        )

    elif ext == ".npy":
        raw_arr = np.load(file_path, allow_pickle=False)
        if raw_arr.ndim == 1:
            spectra = raw_arr.reshape(1, -1).astype(np.float64)
            sample_ids = [os.path.basename(file_path)]
        elif raw_arr.ndim == 2:
            spectra = raw_arr.astype(np.float64)
            sample_ids = [f"NPY_{i + 1:04d}" for i in range(spectra.shape[0])]
        elif raw_arr.ndim == 3:
            h, w, b = raw_arr.shape
            spectra = raw_arr.reshape(h * w, b).astype(np.float64)
            rows_idx, cols_idx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
            extra_cols["pixel_row"] = rows_idx.ravel()
            extra_cols["pixel_col"] = cols_idx.ravel()
            sample_ids = [f"PX_{r}_{c}" for r, c in zip(rows_idx.ravel(), cols_idx.ravel())]
            meta["cube_shape"] = [int(h), int(w), int(b)]
        else:
            raise ValueError(f"NumPy array must be 1D, 2D, or 3D; got {raw_arr.ndim}D.")

        if source_wavelengths is not None:
            src_wl = np.asarray(source_wavelengths, dtype=np.float64).ravel()
        elif spectra.shape[1] == len(tgt_wl):
            src_wl = tgt_wl.copy()
        else:
            raise ValueError(
                f".npy file has {spectra.shape[1]} bands (expected {len(tgt_wl)}); "
                "provide source_wavelengths to resample onto the calibrated grid."
            )

    elif ext == ".hdr":
        if envi is None:
            raise ImportError("The 'spectral' package is required to read ENVI .hdr files.")
        img = envi.open(file_path)
        cube = np.asarray(img.load(), dtype=np.float64)
        if cube.ndim == 2:
            spectra = cube
            sample_ids = [f"ENVI_{i + 1:04d}" for i in range(spectra.shape[0])]
        elif cube.ndim == 3:
            h, w, b = cube.shape
            spectra = cube.reshape(h * w, b)
            rows_idx, cols_idx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
            extra_cols["pixel_row"] = rows_idx.ravel()
            extra_cols["pixel_col"] = cols_idx.ravel()
            sample_ids = [f"PX_{r}_{c}" for r, c in zip(rows_idx.ravel(), cols_idx.ravel())]
            meta["cube_shape"] = [int(h), int(w), int(b)]
        else:
            raise ValueError(f"Unexpected ENVI cube dimensionality: {cube.ndim}D.")

        if source_wavelengths is not None:
            src_wl = np.asarray(source_wavelengths, dtype=np.float64).ravel()
        elif getattr(img, "bands", None) is not None and getattr(img.bands, "centers", None):
            src_wl = np.asarray(img.bands.centers, dtype=np.float64).ravel()
            # Convert micrometers (e.g. 0.400 - 1.000 um) to nanometers if detected
            if np.max(src_wl) < 10.0:
                src_wl = src_wl * 1000.0
        elif spectra.shape[1] == len(tgt_wl):
            src_wl = tgt_wl.copy()
        else:
            raise ValueError(
                f"ENVI header lacks wavelength centers and has {spectra.shape[1]} bands; "
                "provide source_wavelengths explicitly."
            )
    else:
        raise ValueError(f"Unsupported hyperspectral file format '{ext}'. Supported: .csv, .npy, .hdr")

    if len(src_wl) != spectra.shape[1]:
        raise ValueError(
            f"Source wavelengths length ({len(src_wl)}) does not match spectra band count ({spectra.shape[1]})."
        )

    meta["source_bands"] = int(spectra.shape[1])
    meta["source_wavelength_range_nm"] = [float(np.min(src_wl)), float(np.max(src_wl))]

    spectra_scaled, scale_factor = normalize_reflectance_scale(spectra, scale_mode=reflectance_scale)
    meta["scale_factor_applied"] = float(scale_factor)

    if resample:
        needs_resample = len(src_wl) != len(tgt_wl) or not np.allclose(src_wl, tgt_wl, atol=1e-6)
        if needs_resample:
            spectra_out = resample_spectra_to_grid(spectra_scaled, src_wl, tgt_wl)
            meta["resampled"] = True
        else:
            spectra_out = spectra_scaled
        out_cols = tgt_cols
    else:
        spectra_out = spectra_scaled
        out_cols = [f"band_{int(round(w))}" if float(w).is_integer() else f"band_{w:g}" for w in src_wl]

    out_df = pd.DataFrame(spectra_out, columns=out_cols)
    for k, v in extra_cols.items():
        if k != "sample_id":
            out_df[k] = v
    out_df.insert(0, "sample_id", sample_ids)
    meta["output_samples"] = int(len(out_df))
    meta["output_bands"] = int(len(out_cols))
    return out_df, meta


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
    data_path: str = str(RAW_DATA_PATH),
    metadata_path: str = str(RAW_METADATA_PATH),
) -> Tuple[pd.DataFrame, np.ndarray, List[str], Dict]:
    """Convenience helper to load raw dataset and validation report."""
    loader = HyperspectralDataLoader(data_path, metadata_path)
    df = loader.load_data()
    summary = loader.validate_dataset()
    return df, loader.wavelengths, loader.band_columns, summary
