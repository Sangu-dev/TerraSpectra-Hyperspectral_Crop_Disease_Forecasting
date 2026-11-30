"""TerraSpectra: End-to-End Inference & Disease Forecasting Engine.

Loads serialized pipeline artifacts and delivers real-time disease diagnosis,
calibrated probabilities, continuous severity index (DSI %), and pre-symptomatic risk rating.
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd

from src.feature_extraction import HyperspectralFeatureExtractor, compute_vegetation_indices


class TerraSpectraInferenceEngine:
    """Production inference engine for hyperspectral crop disease diagnosis."""

    def __init__(self, models_dir: str = "models"):
        """Initialize engine and load serialized model artifacts.

        Args:
            models_dir: Directory containing trained model artifacts.
        """
        self.models_dir = models_dir
        self.classifier = None
        self.regressor = None
        self.feature_extractor: Optional[HyperspectralFeatureExtractor] = None
        self.wavelengths: Optional[np.ndarray] = None
        self.band_columns: Optional[List[str]] = None
        self.classes: Optional[List[str]] = None
        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Load serialized models, feature transformers, and band configurations."""
        clf_path = os.path.join(self.models_dir, "best_disease_classifier.joblib")
        reg_path = os.path.join(self.models_dir, "severity_forecaster.joblib")
        feat_path = os.path.join(self.models_dir, "feature_extractor.joblib")
        wl_path = os.path.join(self.models_dir, "wavelengths.joblib")
        bands_path = os.path.join(self.models_dir, "band_columns.joblib")

        for path in [clf_path, reg_path, feat_path, wl_path, bands_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Model artifact '{path}' not found. Please train models first using 'src/train.py'."
                )

        self.classifier = joblib.load(clf_path)
        self.regressor = joblib.load(reg_path)
        self.feature_extractor = joblib.load(feat_path)
        self.wavelengths = joblib.load(wl_path)
        self.band_columns = joblib.load(bands_path)
        self.classes = list(self.classifier.classes_)

    def _determine_risk_level(self, dsi_percent: float) -> Tuple[str, str, str]:
        """Categorize DSI into 4-tier agricultural risk rating with actionable guidance.

        Returns:
            Tuple of (Risk Level, Severity Stage, Action Recommendation).
        """
        if dsi_percent <= 12.0:
            return (
                "Low",
                "Asymptomatic / Healthy",
                "Canopy healthy or in latent pre-infection. Maintain standard preventative scouting.",
            )
        elif dsi_percent <= 30.0:
            return (
                "Moderate",
                "Pre-Symptomatic / Early Stress",
                "Critical intervention window! Pathogen colonization detected via Red Edge blue shift. Apply targeted fungicide or biocontrol before visible lesion expansion.",
            )
        elif dsi_percent <= 60.0:
            return (
                "High",
                "Moderate Infection",
                "Active mycelial proliferation and sporulation. Immediate curative chemical treatment required to contain canopy spread.",
            )
        else:
            return (
                "Critical",
                "Severe Necrosis",
                "Severe tissue breakdown and mesophyll collapse. Isolate affected plot; yield loss imminent.",
            )

    def predict_single_spectrum(self, spectrum: Union[np.ndarray, List[float]]) -> Dict[str, Any]:
        """Run complete inference on a single 151-band hyperspectral reflectance signature.

        Args:
            spectrum: 1D array or list of calibrated reflectance values (400-1000 nm).

        Returns:
            Dictionary containing disease diagnosis, confidence, DSI, risk rating, and VIs.
        """
        spectrum_arr = np.asarray(spectrum, dtype=np.float64).reshape(1, -1)
        expected_bands = len(self.wavelengths)

        if spectrum_arr.shape[1] != expected_bands:
            raise ValueError(
                f"Input spectrum has {spectrum_arr.shape[1]} bands; expected {expected_bands} bands."
            )

        if np.isnan(spectrum_arr).any() or np.isinf(spectrum_arr).any():
            raise ValueError("Input spectrum contains NaN or infinite values.")

        if np.any(spectrum_arr < 0.0) or np.any(spectrum_arr > 1.0):
            raise ValueError("Reflectance values must be bounded between 0.0 and 1.0.")

        # 1. Feature extraction (VIs + PCA)
        X_feats = self.feature_extractor.transform(spectrum_arr, self.wavelengths)

        # 2. Disease Classification
        pred_class = self.classifier.predict(X_feats)[0]
        pred_probs = self.classifier.predict_proba(X_feats)[0]
        confidence = float(np.max(pred_probs))

        prob_dict = {cls_name: round(float(prob), 4) for cls_name, prob in zip(self.classes, pred_probs)}

        # 3. Severity Forecasting (DSI %)
        raw_dsi = self.regressor.predict(X_feats)[0]
        # Force healthy samples to near-zero severity if classified as Healthy
        if pred_class == "Healthy" and raw_dsi < 10.0:
            predicted_dsi = max(0.0, raw_dsi)
        else:
            predicted_dsi = float(np.clip(raw_dsi, 0.0, 100.0))

        risk_level, stage, recommendation = self._determine_risk_level(predicted_dsi)

        # 4. Biophysical Vegetation Indices
        vi_df = compute_vegetation_indices(spectrum_arr, self.wavelengths)
        vi_dict = {k: round(float(v[0]), 4) for k, v in vi_df.to_dict(orient="list").items()}

        return {
            "predicted_condition": pred_class,
            "confidence_score": round(confidence, 4),
            "class_probabilities": prob_dict,
            "predicted_disease_severity_index": round(predicted_dsi, 2),
            "pre_symptomatic_risk_level": risk_level,
            "disease_stage": stage,
            "agronomic_recommendation": recommendation,
            "vegetation_indices": vi_dict,
            "wavelengths_nm": self.wavelengths.tolist(),
            "reflectance_values": spectrum_arr[0].tolist(),
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run batch inference on multiple samples from a dataframe."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected input to be a pandas DataFrame.")
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        missing_cols = [c for c in self.band_columns if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Input dataframe is missing {len(missing_cols)} required band columns (e.g. {missing_cols[:3]})."
            )

        spectra = df[self.band_columns].values.astype(np.float64)

        if np.isnan(spectra).any() or np.isinf(spectra).any():
            raise ValueError("Input spectral bands contain NaN or infinite values.")
        if np.any(spectra < 0.0) or np.any(spectra > 1.0):
            raise ValueError("Reflectance values must be bounded between 0.0 and 1.0.")

        X_feats = self.feature_extractor.transform(spectra, self.wavelengths)

        preds = self.classifier.predict(X_feats)
        probs = self.classifier.predict_proba(X_feats)
        confidences = np.max(probs, axis=1)
        dsi_preds = np.clip(self.regressor.predict(X_feats), 0.0, 100.0)

        results_df = df.copy()
        results_df["predicted_condition"] = preds
        results_df["confidence"] = np.round(confidences, 4)
        results_df["predicted_dsi"] = np.round(dsi_preds, 2)

        risk_levels = [self._determine_risk_level(dsi)[0] for dsi in dsi_preds]
        results_df["predicted_risk_level"] = risk_levels
        return results_df
