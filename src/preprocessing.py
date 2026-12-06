"""TerraSpectra: Chemometric & Spectral Preprocessing Pipeline.

Implements physics-informed spectral signal processing:
1. Savitzky-Golay (SG) smoothing and derivatives (1st and 2nd derivatives).
2. Standard Normal Variate (SNV) transformation.
3. Multiplicative Scatter Correction (MSC).
4. Leakage-free feature scaling and stratified partitioning.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def savitzky_golay_smooth(
    spectra: np.ndarray, window_length: int = 11, polyorder: int = 2, deriv: int = 0
) -> np.ndarray:
    """Apply Savitzky-Golay filtering across spectral axis.

    Args:
        spectra: 2D array of shape [n_samples, n_bands].
        window_length: Length of the filter window (odd integer).
        polyorder: Order of polynomial used to fit samples.
        deriv: Derivative order (0=smoothing, 1=first derivative, 2=second derivative).

    Returns:
        Filtered spectral array of same shape.
    """
    spectra = np.asarray(spectra, dtype=np.float64)
    if spectra.ndim != 2:
        raise ValueError(f"Expected 2D spectra array of shape [n_samples, n_bands], got {spectra.ndim}D.")
    n_bands = spectra.shape[1]
    if window_length % 2 == 0:
        window_length += 1
    if window_length <= polyorder:
        window_length = polyorder + 2 if (polyorder + 2) % 2 != 0 else polyorder + 3
    if window_length > n_bands:
        window_length = n_bands if n_bands % 2 == 1 else n_bands - 1
    if window_length <= polyorder:
        raise ValueError(
            f"Spectral band count ({n_bands}) must exceed SG polynomial order ({polyorder})."
        )

    return savgol_filter(spectra, window_length=window_length, polyorder=polyorder, deriv=deriv, axis=1)


def standard_normal_variate(spectra: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Apply Standard Normal Variate (SNV) transformation to each spectrum.

    Removes slope variation and scatter caused by surface morphology:
    z_i = (x_i - mean(x_i)) / (std(x_i) + eps)

    Args:
        spectra: 2D array of shape [n_samples, n_bands].
        eps: Small epsilon to prevent division by zero.

    Returns:
        Scatter-corrected spectral array.
    """
    spectra = np.asarray(spectra, dtype=np.float64)
    if spectra.ndim != 2:
        raise ValueError(f"Expected 2D spectra array of shape [n_samples, n_bands], got {spectra.ndim}D.")
    mean_s = np.mean(spectra, axis=1, keepdims=True)
    std_s = np.std(spectra, axis=1, keepdims=True)
    return (spectra - mean_s) / (std_s + eps)


def multiplicative_scatter_correction(
    spectra: np.ndarray, reference: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Multiplicative Scatter Correction (MSC) using a reference spectrum.

    Args:
        spectra: 2D array of shape [n_samples, n_bands].
        reference: Reference spectrum (1D array). If None, the mean spectrum is computed.

    Returns:
        Tuple of (corrected spectra array, reference spectrum array).
    """
    spectra = np.asarray(spectra, dtype=np.float64)
    if spectra.ndim != 2:
        raise ValueError(f"Expected 2D spectra array of shape [n_samples, n_bands], got {spectra.ndim}D.")
    if reference is None:
        reference = np.mean(spectra, axis=0)
    else:
        reference = np.asarray(reference, dtype=np.float64)

    corrected = np.zeros_like(spectra)
    for i in range(spectra.shape[0]):
        fit = np.polyfit(reference, spectra[i, :], 1, full=True)
        slope, intercept = fit[0][0], fit[0][1]
        if np.isclose(slope, 0.0):
            raise ValueError(f"Zero slope encountered during MSC fitting at sample index {i}.")
        corrected[i, :] = (spectra[i, :] - intercept) / slope

    return corrected, reference


class SpectralPreprocessor:
    """Leakage-free Scikit-Learn compatible preprocessor for hyperspectral data."""

    def __init__(
        self,
        use_sg: bool = True,
        sg_window: int = 11,
        sg_poly: int = 2,
        use_derivative: bool = True,
        use_snv: bool = True,
        standardize: bool = True,
        clip_range: Optional[Tuple[float, float]] = None,
    ):
        """Initialize preprocessor configuration.

        Args:
            use_sg: Whether to apply Savitzky-Golay smoothing.
            sg_window: SG filter window length.
            sg_poly: SG polynomial order.
            use_derivative: Whether to include 1st spectral derivative as additional features.
            use_snv: Whether to apply Standard Normal Variate transform.
            standardize: Whether to apply StandardScaler fitted on train data.
            clip_range: Optional (min, max) tuple to bound transformed spectra (e.g. (1e-6, 1.0) for VI-safe smoothing).
        """
        if clip_range is not None and (len(clip_range) != 2 or clip_range[0] > clip_range[1]):
            raise ValueError("clip_range must be a (min, max) tuple with min <= max.")

        self.use_sg = use_sg
        self.sg_window = sg_window
        self.sg_poly = sg_poly
        self.use_derivative = use_derivative
        self.use_snv = use_snv
        self.standardize = standardize
        self.clip_range = clip_range

        self.scaler: Optional[StandardScaler] = None
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "SpectralPreprocessor":
        """Fit preprocessor parameters on training spectra (prevents data leakage)."""
        processed_x = self._transform_spectral(X)
        if self.standardize:
            self.scaler = StandardScaler()
            self.scaler.fit(processed_x)
        self.is_fitted = True
        return self

    def _transform_spectral(self, X: np.ndarray) -> np.ndarray:
        """Internal spectral transformations without feature scaling."""
        raw_x = np.asarray(X, dtype=np.float64)
        transformed = raw_x.copy()

        if self.use_sg:
            smoothed = savitzky_golay_smooth(
                transformed, window_length=self.sg_window, polyorder=self.sg_poly, deriv=0
            )
            transformed = smoothed

        if self.use_snv:
            transformed = standard_normal_variate(transformed)

        if self.use_derivative:
            deriv1 = savitzky_golay_smooth(
                raw_x, window_length=self.sg_window, polyorder=self.sg_poly, deriv=1
            )
            transformed = np.hstack([transformed, deriv1])

        if self.clip_range is not None:
            transformed = np.clip(transformed, self.clip_range[0], self.clip_range[1])

        return transformed

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform spectra using fitted parameters."""
        if not self.is_fitted and self.standardize:
            raise RuntimeError("Preprocessor must be fitted on training data before transform().")

        processed = self._transform_spectral(X)
        if self.standardize and self.scaler is not None:
            processed = self.scaler.transform(processed)

        return processed

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit on training data and return transformed representation."""
        return self.fit(X, y).transform(X)


def split_and_partition_data(
    df: pd.DataFrame,
    band_columns: List[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Perform stratified train/test split on the hyperspectral DataFrame.

    Args:
        df: Raw DataFrame containing spectral bands and metadata.
        band_columns: Ordered list of band column names.
        test_size: Fraction of samples for test partition.
        random_state: Reproducibility seed.

    Returns:
        Dictionary containing train/test splits for X, y_class, y_dsi, y_risk.
    """
    X = np.array(df[band_columns].to_numpy(), dtype=np.float64)
    y_class = np.array(df["condition"].to_numpy(), dtype=str)
    y_dsi = np.array(df["disease_severity_index"].to_numpy(), dtype=np.float64)
    y_risk = np.array(df["pre_symptomatic_risk"].to_numpy(), dtype=str)
    sample_ids = np.array(df["sample_id"].to_numpy(), dtype=str)
    y_dpi = (
        np.array(df["dpi"].to_numpy(), dtype=np.int64)
        if "dpi" in df.columns
        else np.zeros(len(df), dtype=np.int64)
    )
    y_stage = (
        np.array(df["severity_stage"].to_numpy(), dtype=str)
        if "severity_stage" in df.columns
        else np.array(["Unknown"] * len(df), dtype=str)
    )

    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=random_state, stratify=y_class
    )

    return {
        "train_indices": train_idx,
        "test_indices": test_idx,
        "X_train_raw": X[train_idx],
        "X_test_raw": X[test_idx],
        "y_class_train": y_class[train_idx],
        "y_class_test": y_class[test_idx],
        "y_dsi_train": y_dsi[train_idx],
        "y_dsi_test": y_dsi[test_idx],
        "y_risk_train": y_risk[train_idx],
        "y_risk_test": y_risk[test_idx],
        "y_dpi_train": y_dpi[train_idx],
        "y_dpi_test": y_dpi[test_idx],
        "y_stage_train": y_stage[train_idx],
        "y_stage_test": y_stage[test_idx],
        "sample_ids_train": sample_ids[train_idx],
        "sample_ids_test": sample_ids[test_idx],
    }
