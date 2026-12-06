"""TerraSpectra: Hyperspectral Feature Engineering & Dimensionality Reduction.

Extracts biophysically grounded narrowband vegetation indices, Red Edge inflection
metrics, and performs leakage-free dimensionality reduction (PCA and band selection).
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from scipy.signal import savgol_filter


SPECTRAL_REGIONS = [
    ("Blue Chlorophyll (400-500 nm)", 400.0, 500.0),
    ("Green Peak (530-570 nm)", 530.0, 570.0),
    ("Red Chlorophyll Abs (650-680 nm)", 650.0, 680.0),
    ("Red Edge Transition (690-750 nm)", 690.0, 750.0),
    ("NIR Mesophyll Plateau (750-900 nm)", 750.0, 900.0),
    ("Water Absorption (940-990 nm)", 940.0, 990.0),
]


def find_nearest_band_idx(wavelengths: np.ndarray, target_wl: float) -> int:
    """Find index of band closest to target wavelength."""
    return int(np.argmin(np.abs(wavelengths - target_wl)))


def compute_vegetation_indices(spectra: np.ndarray, wavelengths: np.ndarray) -> pd.DataFrame:
    """Compute biophysical narrowband vegetative indices from continuous spectra.

    Args:
        spectra: 2D array of shape [n_samples, n_bands].
        wavelengths: 1D array of band center wavelengths.

    Returns:
        DataFrame of calculated vegetation indices for each sample.
    """
    spectra = np.asarray(spectra, dtype=np.float64)
    wavelengths = np.asarray(wavelengths, dtype=np.float64)
    if spectra.ndim != 2:
        raise ValueError(f"Expected 2D spectra array of shape [n_samples, n_bands], got {spectra.ndim}D array.")
    if wavelengths.ndim != 1:
        raise ValueError(f"Expected 1D wavelengths array, got {wavelengths.ndim}D array.")
    if len(wavelengths) != spectra.shape[1]:
        raise ValueError(
            f"Dimension mismatch: wavelengths length ({len(wavelengths)}) != spectra band count ({spectra.shape[1]})."
        )
    # Find nearest band indices
    idx_500 = find_nearest_band_idx(wavelengths, 500)
    idx_531 = find_nearest_band_idx(wavelengths, 531)
    idx_550 = find_nearest_band_idx(wavelengths, 550)
    idx_570 = find_nearest_band_idx(wavelengths, 570)
    idx_670 = find_nearest_band_idx(wavelengths, 670)
    idx_680 = find_nearest_band_idx(wavelengths, 680)
    idx_700 = find_nearest_band_idx(wavelengths, 700)
    idx_705 = find_nearest_band_idx(wavelengths, 705)
    idx_750 = find_nearest_band_idx(wavelengths, 750)
    idx_800 = find_nearest_band_idx(wavelengths, 800)
    idx_900 = find_nearest_band_idx(wavelengths, 900)
    idx_970 = find_nearest_band_idx(wavelengths, 970)

    r_500 = spectra[:, idx_500]
    r_531 = spectra[:, idx_531]
    r_550 = spectra[:, idx_550]
    r_570 = spectra[:, idx_570]
    r_670 = spectra[:, idx_670]
    r_680 = spectra[:, idx_680]
    r_700 = spectra[:, idx_700]
    r_705 = spectra[:, idx_705]
    r_750 = spectra[:, idx_750]
    r_800 = spectra[:, idx_800]
    r_900 = spectra[:, idx_900]
    r_970 = spectra[:, idx_970]

    eps = 1e-9

    # 1. NDVI (Normalized Difference Vegetation Index): (R800 - R670) / (R800 + R670)
    ndvi = (r_800 - r_670) / (r_800 + r_670 + eps)

    # 2. RENDVI (Red Edge NDVI): (R750 - R705) / (R750 + R705)
    rendvi = (r_750 - r_705) / (r_750 + r_705 + eps)

    # 3. PRI (Photochemical Reflectance Index): (R531 - R570) / (R531 + R570)
    pri = (r_531 - r_570) / (r_531 + r_570 + eps)

    # 4. WI (Water Index): R900 / R970
    wi = r_900 / (r_970 + eps)

    # 5. ARI (Anthocyanin Reflectance Index): (1 / R550) - (1 / R700)
    ari = (1.0 / (r_550 + eps)) - (1.0 / (r_700 + eps))

    # 6. PSRI (Plant Senescence Reflectance Index): (R680 - R500) / R750
    psri = (r_680 - r_500) / (r_750 + eps)

    # 7. MCARI (Modified Chlorophyll Absorption Ratio Index)
    mcari = ((r_700 - r_670) - 0.2 * (r_700 - r_550)) * (r_700 / (r_670 + eps))

    # 8. Red Edge inflection point and amplitude via 1st derivative peak
    deriv1 = savgol_filter(spectra, window_length=11, polyorder=2, deriv=1, axis=1)
    re_mask = (wavelengths >= 690) & (wavelengths <= 750)
    re_indices = np.where(re_mask)[0]
    if len(re_indices) == 0:
        raise ValueError("Wavelength range must include the Red Edge region (690-750 nm).")

    re_inflection_wl = []
    re_amplitude = []
    for i in range(len(spectra)):
        re_slice = deriv1[i, re_indices]
        max_idx = re_indices[np.argmax(re_slice)]
        re_inflection_wl.append(wavelengths[max_idx])
        re_amplitude.append(deriv1[i, max_idx])

    return pd.DataFrame({
        "vi_ndvi": ndvi,
        "vi_rendvi": rendvi,
        "vi_pri": pri,
        "vi_wi": wi,
        "vi_ari": ari,
        "vi_psri": psri,
        "vi_mcari": mcari,
        "red_edge_pos": np.array(re_inflection_wl, dtype=float),
        "red_edge_amp": np.array(re_amplitude, dtype=float),
    })


class HyperspectralFeatureExtractor:
    """Consolidated feature extraction combining domain VIs and fitted PCA."""

    def __init__(self, n_components: int = 10, random_state: int = 42):
        """Initialize feature extractor.

        Args:
            n_components: Number of PCA components to retain.
            random_state: Random state for deterministic PCA.
        """
        self.n_components = n_components
        self.random_state = random_state
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.is_fitted = False
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.top_band_indices: Optional[np.ndarray] = None
        self.top_band_wavelengths: Optional[np.ndarray] = None
        self.band_importances_: Optional[np.ndarray] = None
        self.healthy_mean_spectrum_: Optional[np.ndarray] = None
        self.healthy_std_spectrum_: Optional[np.ndarray] = None
        self.feature_mean_: Optional[np.ndarray] = None
        self.feature_std_: Optional[np.ndarray] = None
        self.healthy_feature_mean_: Optional[np.ndarray] = None
        self.healthy_feature_std_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray, y_train: Optional[np.ndarray] = None, wavelengths: Optional[np.ndarray] = None) -> "HyperspectralFeatureExtractor":
        """Fit PCA, rank discriminative bands, and record healthy reference statistics on training data only."""
        self.pca.fit(X_train)
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        self.is_fitted = True

        # Rank bands using a quick Random Forest classifier if labels provided
        if y_train is not None and wavelengths is not None:
            rf = RandomForestClassifier(n_estimators=50, random_state=self.random_state, max_depth=8)
            rf.fit(X_train, y_train)
            importances = rf.feature_importances_
            self.band_importances_ = importances
            # Top 10 diagnostic bands
            self.top_band_indices = np.argsort(importances)[::-1][:10]
            self.top_band_wavelengths = wavelengths[self.top_band_indices]

        if wavelengths is not None:
            feats_train = self.transform(X_train, wavelengths)
            self.feature_mean_ = np.mean(feats_train, axis=0)
            self.feature_std_ = np.maximum(np.std(feats_train, axis=0), 1e-6)

            if y_train is not None:
                y_arr = np.asarray(y_train, dtype=str)
                healthy_mask = y_arr == "Healthy"
                if np.any(healthy_mask):
                    h_spectra = X_train[healthy_mask]
                    h_feats = feats_train[healthy_mask]
                    self.healthy_mean_spectrum_ = np.mean(h_spectra, axis=0)
                    self.healthy_std_spectrum_ = np.maximum(np.std(h_spectra, axis=0), 1e-6)
                    self.healthy_feature_mean_ = np.mean(h_feats, axis=0)
                    self.healthy_feature_std_ = np.maximum(np.std(h_feats, axis=0), 1e-6)

        return self

    def compute_spectral_residual(
        self, spectrum: np.ndarray, wavelengths: np.ndarray
    ) -> Dict[str, object]:
        """Compute per-band and region-level residuals vs. the fitted Healthy baseline."""
        spec_1d = np.asarray(spectrum, dtype=np.float64).ravel()
        ref_mean = getattr(self, "healthy_mean_spectrum_", None)
        ref_std = getattr(self, "healthy_std_spectrum_", None)
        if ref_mean is None or ref_std is None:
            return {
                "available": False,
                "wavelengths_nm": wavelengths.tolist(),
                "delta": np.zeros_like(spec_1d).tolist(),
                "z_score": np.zeros_like(spec_1d).tolist(),
                "regions": [],
            }

        delta = spec_1d - ref_mean
        z_score = delta / np.maximum(ref_std, 1e-6)

        regions = []
        for name, lo_nm, hi_nm in SPECTRAL_REGIONS:
            mask = (wavelengths >= lo_nm) & (wavelengths <= hi_nm)
            if not np.any(mask):
                continue
            regions.append({
                "region": name,
                "mean_delta": round(float(np.mean(delta[mask])), 4),
                "mean_z_score": round(float(np.mean(z_score[mask])), 2),
                "max_abs_z": round(float(np.max(np.abs(z_score[mask]))), 2),
            })

        regions.sort(key=lambda r: r["max_abs_z"], reverse=True)
        return {
            "available": True,
            "wavelengths_nm": wavelengths.tolist(),
            "delta": np.round(delta, 5).tolist(),
            "z_score": np.round(z_score, 3).tolist(),
            "regions": regions,
        }

    def transform(self, X: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
        """Transform spectra into engineered feature matrix (VIs + PCA components).

        Returns:
            2D numpy array of shape [n_samples, n_vi_features + n_pca_components].
        """
        if not self.is_fitted:
            raise RuntimeError("Feature extractor must be fitted on training data before transform().")
        if wavelengths is None:
            raise ValueError("Wavelengths array must be provided for vegetation index extraction.")

        vi_df = compute_vegetation_indices(X, wavelengths)
        pca_features = self.pca.transform(X)

        vi_features = vi_df.values
        return np.hstack([vi_features, pca_features])

    def fit_transform(self, X_train: np.ndarray, y_train: Optional[np.ndarray] = None, wavelengths: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit on train and transform."""
        if wavelengths is None:
            raise ValueError("Wavelengths array must be provided for feature extraction.")
        return self.fit(X_train, y_train, wavelengths).transform(X_train, wavelengths)


def get_feature_names(n_pca: int = 10) -> List[str]:
    """Return ordered list of engineered feature names."""
    vi_names = [
        "vi_ndvi",
        "vi_rendvi",
        "vi_pri",
        "vi_wi",
        "vi_ari",
        "vi_psri",
        "vi_mcari",
        "red_edge_pos",
        "red_edge_amp",
    ]
    pca_names = [f"pca_component_{i+1}" for i in range(n_pca)]
    return vi_names + pca_names

