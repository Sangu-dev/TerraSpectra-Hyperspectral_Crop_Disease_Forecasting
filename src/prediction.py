"""TerraSpectra: End-to-End Inference & Disease Forecasting Engine.

Loads serialized pipeline artifacts and delivers real-time disease diagnosis,
calibrated probabilities, continuous severity index (DSI %), and pre-symptomatic risk rating.
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd

from src.data_loader import (
    load_hyperspectral_file,
    normalize_reflectance_scale,
    parse_band_columns,
    resample_spectra_to_grid,
)
from src.feature_extraction import (
    HyperspectralFeatureExtractor,
    compute_vegetation_indices,
    get_feature_names,
)
from src.paths import MODELS_DIR
from src.preprocessing import SpectralPreprocessor


class TerraSpectraInferenceEngine:
    """Production inference engine for hyperspectral crop disease diagnosis."""

    LOW_CONFIDENCE_THRESHOLD = 0.65
    HEALTHY_DSI_CONFLICT_THRESHOLD = 12.0
    HEALTHY_DSI_CLAMP_THRESHOLD = 10.0

    def __init__(self, models_dir: str = str(MODELS_DIR)):
        """Initialize engine and load serialized model artifacts.

        Args:
            models_dir: Directory containing trained model artifacts.
        """
        self.models_dir = models_dir
        self.classifier = None
        self.regressor = None
        self.preprocessor: Optional[SpectralPreprocessor] = None
        self.feature_extractor: Optional[HyperspectralFeatureExtractor] = None
        self.wavelengths: Optional[np.ndarray] = None
        self.band_columns: Optional[List[str]] = None
        self.classes: Optional[List[str]] = None
        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Load serialized models, preprocessor, feature transformers, and band configurations."""
        clf_path = os.path.join(self.models_dir, "best_disease_classifier.joblib")
        reg_path = os.path.join(self.models_dir, "severity_forecaster.joblib")
        prep_path = os.path.join(self.models_dir, "spectral_preprocessor.joblib")
        feat_path = os.path.join(self.models_dir, "feature_extractor.joblib")
        wl_path = os.path.join(self.models_dir, "wavelengths.joblib")
        bands_path = os.path.join(self.models_dir, "band_columns.joblib")

        for path in [clf_path, reg_path, prep_path, feat_path, wl_path, bands_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Model artifact '{path}' not found. Please train models first using 'src/train.py'."
                )

        self.classifier = joblib.load(clf_path)
        self.regressor = joblib.load(reg_path)
        self.preprocessor = joblib.load(prep_path)
        self.feature_extractor = joblib.load(feat_path)
        self.wavelengths = joblib.load(wl_path)
        self.band_columns = joblib.load(bands_path)
        self.classes = list(self.classifier.classes_)

    def _preprocess_and_extract(self, spectra: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply serialized spectral preprocessing followed by feature extraction."""
        spectra_proc = self.preprocessor.transform(spectra) if self.preprocessor is not None else spectra
        X_feats = self.feature_extractor.transform(spectra_proc, self.wavelengths)
        return spectra_proc, X_feats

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

    def _apply_decision_guardrails(
        self, pred_class: str, confidence: float, raw_dsi: float
    ) -> Dict[str, Any]:
        """Apply unified DSI bounds/Healthy clamping and uncertainty/conflict checks."""
        clipped_dsi = float(np.clip(raw_dsi, 0.0, 100.0))
        if pred_class == "Healthy" and clipped_dsi < self.HEALTHY_DSI_CLAMP_THRESHOLD:
            predicted_dsi = max(0.0, clipped_dsi)
        else:
            predicted_dsi = clipped_dsi

        risk_level, stage, recommendation = self._determine_risk_level(predicted_dsi)

        reasons: List[str] = []
        if confidence < self.LOW_CONFIDENCE_THRESHOLD:
            reasons.append(
                f"Low classification confidence ({confidence * 100:.1f}% < {self.LOW_CONFIDENCE_THRESHOLD * 100:.0f}%)"
            )
        if pred_class == "Healthy" and predicted_dsi > self.HEALTHY_DSI_CONFLICT_THRESHOLD:
            reasons.append(
                f"Classifier predicts Healthy while DSI regressor indicates {predicted_dsi:.2f}% (> {self.HEALTHY_DSI_CONFLICT_THRESHOLD:.0f}%)"
            )

        uncertainty_flag = len(reasons) > 0
        review_status = "Manual Scouting Recommended" if uncertainty_flag else "Clear"

        return {
            "predicted_dsi": round(predicted_dsi, 2),
            "risk_level": risk_level,
            "disease_stage": stage,
            "agronomic_recommendation": recommendation,
            "uncertainty_flag": uncertainty_flag,
            "review_status": review_status,
            "uncertainty_reason": "; ".join(reasons),
        }

    def _compute_local_explanation(
        self,
        spectra_proc: np.ndarray,
        X_feats: np.ndarray,
        pred_class: str,
        confidence: float,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """Compute local feature attributions (baseline occlusion) and spectral residuals."""
        n_feats = X_feats.shape[1]
        n_pca = getattr(self.feature_extractor, "n_components", max(0, n_feats - 9))
        feat_names = get_feature_names(n_pca=n_pca)
        if len(feat_names) != n_feats:
            feat_names = [f"feature_{i}" for i in range(n_feats)]

        baseline = getattr(self.feature_extractor, "healthy_feature_mean_", None)
        baseline_std = getattr(self.feature_extractor, "healthy_feature_std_", None)
        if baseline is None:
            baseline = getattr(self.feature_extractor, "feature_mean_", None)
            baseline_std = getattr(self.feature_extractor, "feature_std_", None)
        if baseline is None:
            baseline = np.zeros(n_feats, dtype=np.float64)
        if baseline_std is None:
            baseline_std = np.ones(n_feats, dtype=np.float64)

        # Vectorized baseline-occlusion sensitivity across all engineered features
        X_occ = np.repeat(X_feats, n_feats, axis=0)
        idx = np.arange(n_feats)
        X_occ[idx, idx] = baseline[idx]

        pred_idx = self.classes.index(pred_class)
        occ_probs = self.classifier.predict_proba(X_occ)[:, pred_idx]
        deltas = confidence - occ_probs

        attributions = []
        for j, name in enumerate(feat_names):
            z_shift = (X_feats[0, j] - baseline[j]) / max(float(baseline_std[j]), 1e-6)
            attributions.append({
                "feature": name,
                "value": round(float(X_feats[0, j]), 4),
                "healthy_baseline": round(float(baseline[j]), 4),
                "prob_impact": round(float(deltas[j]), 4),
                "z_shift": round(float(z_shift), 2),
            })

        attributions.sort(key=lambda item: abs(item["prob_impact"]), reverse=True)

        spectral_residual = (
            self.feature_extractor.compute_spectral_residual(spectra_proc[0], self.wavelengths)
            if hasattr(self.feature_extractor, "compute_spectral_residual")
            else {"available": False, "wavelengths_nm": self.wavelengths.tolist(), "delta": [], "z_score": [], "regions": []}
        )

        diagnostic_bands = []
        top_wls = getattr(self.feature_extractor, "top_band_wavelengths", None)
        top_idx = getattr(self.feature_extractor, "top_band_indices", None)
        z_scores = spectral_residual.get("z_score", [])
        if top_wls is not None and top_idx is not None:
            for wl_nm, band_i in zip(top_wls[:6], top_idx[:6]):
                b_idx = int(band_i)
                diagnostic_bands.append({
                    "wavelength_nm": int(wl_nm),
                    "reflectance": round(float(spectra_proc[0, b_idx]), 4),
                    "z_score": round(float(z_scores[b_idx]), 2) if b_idx < len(z_scores) else 0.0,
                })

        top_region_text = ""
        regions = spectral_residual.get("regions", [])
        if regions:
            top_regs = [f"{r['region']} (mean z={r['mean_z_score']:+.2f})" for r in regions[:2]]
            top_region_text = "; ".join(top_regs)
        top_driver_names = ", ".join(item["feature"] for item in attributions[:3])

        summary = (
            f"Top model drivers for {pred_class.replace('_', ' ')}: {top_driver_names}."
            + (f" Largest spectral departures vs. Healthy: {top_region_text}." if top_region_text else "")
        )

        return {
            "top_features": attributions[:top_k],
            "all_features": attributions,
            "spectral_residual": spectral_residual,
            "diagnostic_bands": diagnostic_bands,
            "biophysical_summary": summary,
        }

    def _adapt_single_spectrum(
        self,
        spectrum: Union[np.ndarray, List[float]],
        source_wavelengths: Optional[Union[np.ndarray, List[float]]] = None,
        reflectance_scale: str = "auto",
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Validate, unit-scale, and optionally resample a single spectrum onto the trained VNIR grid."""
        raw_arr = np.asarray(spectrum, dtype=np.float64)
        if raw_arr.size == 0:
            raise ValueError("Input spectrum is empty.")
        if raw_arr.ndim > 2 or (raw_arr.ndim == 2 and raw_arr.shape[0] != 1):
            raise ValueError(
                f"Expected a 1D spectrum or 2D array with 1 sample, got shape {raw_arr.shape}."
            )
        spectrum_arr = raw_arr.reshape(1, -1)
        source_bands = int(spectrum_arr.shape[1])

        if np.isnan(spectrum_arr).any() or np.isinf(spectrum_arr).any():
            raise ValueError("Input spectrum contains NaN or infinite values.")

        if source_wavelengths is None and source_bands != len(self.wavelengths):
            raise ValueError(
                f"Input spectrum has {source_bands} bands; expected {len(self.wavelengths)} bands "
                "(or provide source_wavelengths for resampling)."
            )

        scaled_arr, scale_factor = normalize_reflectance_scale(spectrum_arr, scale_mode=reflectance_scale)
        if np.any(scaled_arr < 0.0) or np.any(scaled_arr > 1.0):
            raise ValueError("Reflectance values must be bounded between 0.0 and 1.0.")

        resampled = False
        if source_wavelengths is not None:
            src_wl = np.asarray(source_wavelengths, dtype=np.float64).ravel()
            if len(src_wl) != len(self.wavelengths) or not np.allclose(src_wl, self.wavelengths, atol=1e-6):
                scaled_arr = resample_spectra_to_grid(scaled_arr, src_wl, self.wavelengths)
                scaled_arr = np.clip(scaled_arr, 0.0, 1.0)
                resampled = True

        adapter_meta = {
            "source_bands": source_bands,
            "target_bands": len(self.wavelengths),
            "scale_factor_applied": float(scale_factor),
            "resampled": resampled,
        }
        return scaled_arr, adapter_meta

    def explain_single_spectrum(
        self,
        spectrum: Union[np.ndarray, List[float]],
        top_k: int = 8,
        source_wavelengths: Optional[Union[np.ndarray, List[float]]] = None,
        reflectance_scale: str = "auto",
    ) -> Dict[str, Any]:
        """Return per-sample local feature attributions and spectral residuals for a single spectrum."""
        spectrum_arr, _ = self._adapt_single_spectrum(
            spectrum, source_wavelengths=source_wavelengths, reflectance_scale=reflectance_scale
        )
        spectra_proc, X_feats = self._preprocess_and_extract(spectrum_arr)
        pred_class = self.classifier.predict(X_feats)[0]
        confidence = float(np.max(self.classifier.predict_proba(X_feats)[0]))
        return self._compute_local_explanation(spectra_proc, X_feats, pred_class, confidence, top_k=top_k)

    def predict_single_spectrum(
        self,
        spectrum: Union[np.ndarray, List[float]],
        source_wavelengths: Optional[Union[np.ndarray, List[float]]] = None,
        reflectance_scale: str = "auto",
    ) -> Dict[str, Any]:
        """Run complete inference on a single VNIR hyperspectral reflectance signature.

        Args:
            spectrum: 1D array or list of reflectance values (0-1, 0-100%, or 0-10000 DN).
            source_wavelengths: Optional wavelength array (nm) for sensor resampling onto trained grid.
            reflectance_scale: Scaling mode ('auto', 'unit', 'percent', or 'dn_10000').

        Returns:
            Dictionary containing disease diagnosis, confidence, DSI, risk rating, VIs, and explanation.
        """
        spectrum_arr, adapter_meta = self._adapt_single_spectrum(
            spectrum, source_wavelengths=source_wavelengths, reflectance_scale=reflectance_scale
        )

        # 1. Preprocess spectra & extract features (VIs + PCA)
        spectra_proc, X_feats = self._preprocess_and_extract(spectrum_arr)

        # 2. Disease Classification
        pred_class = self.classifier.predict(X_feats)[0]
        pred_probs = self.classifier.predict_proba(X_feats)[0]
        confidence = float(np.max(pred_probs))

        prob_dict = {cls_name: round(float(prob), 4) for cls_name, prob in zip(self.classes, pred_probs)}

        # 3. Severity Forecasting (DSI %) & Unified Decision Guardrails
        raw_dsi = float(self.regressor.predict(X_feats)[0])
        guardrail = self._apply_decision_guardrails(pred_class, confidence, raw_dsi)

        # 4. Biophysical Vegetation Indices (computed on matching preprocessed spectrum)
        vi_df = compute_vegetation_indices(spectra_proc, self.wavelengths)
        vi_dict = {k: round(float(v[0]), 4) for k, v in vi_df.to_dict(orient="list").items()}

        # 5. Local Spectral Explainability & Band Attribution
        explanation = self._compute_local_explanation(spectra_proc, X_feats, pred_class, confidence)

        return {
            "predicted_condition": pred_class,
            "confidence_score": round(confidence, 4),
            "class_probabilities": prob_dict,
            "predicted_disease_severity_index": guardrail["predicted_dsi"],
            "pre_symptomatic_risk_level": guardrail["risk_level"],
            "disease_stage": guardrail["disease_stage"],
            "agronomic_recommendation": guardrail["agronomic_recommendation"],
            "uncertainty_flag": guardrail["uncertainty_flag"],
            "review_status": guardrail["review_status"],
            "uncertainty_reason": guardrail["uncertainty_reason"],
            "vegetation_indices": vi_dict,
            "explanation": explanation,
            "adapter_metadata": adapter_meta,
            "wavelengths_nm": self.wavelengths.tolist(),
            "reflectance_values": spectrum_arr[0].tolist(),
        }

    def predict_batch(
        self,
        df: pd.DataFrame,
        source_wavelengths: Optional[Union[np.ndarray, List[float]]] = None,
        reflectance_scale: str = "auto",
    ) -> pd.DataFrame:
        """Run resilient batch inference on multiple samples from a DataFrame.

        Supports sensor unit auto-scaling (0-1, 0-100%, 0-10000 DN), arbitrary VNIR
        band_<wl> grids via interpolation resampling, and row-level quarantine of
        non-numeric, NaN, infinite, or out-of-bounds spectra.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected input to be a pandas DataFrame.")
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        missing_cols = [c for c in self.band_columns if c not in df.columns]
        if not missing_cols and source_wavelengths is None:
            numeric_bands = df[self.band_columns].apply(pd.to_numeric, errors="coerce")
            spectra = numeric_bands.to_numpy(dtype=np.float64)
            src_wl = self.wavelengths
        else:
            try:
                parsed_cols, parsed_wl = parse_band_columns(list(df.columns))
            except ValueError as exc:
                raise ValueError(
                    f"Input dataframe is missing {len(missing_cols)} required band columns (e.g. {missing_cols[:3]})."
                ) from exc

            src_wl = (
                np.asarray(source_wavelengths, dtype=np.float64).ravel()
                if source_wavelengths is not None
                else parsed_wl
            )
            if len(src_wl) != len(parsed_cols):
                raise ValueError(
                    f"source_wavelengths length ({len(src_wl)}) does not match detected band columns ({len(parsed_cols)})."
                )
            if len(src_wl) < 10:
                raise ValueError(
                    f"At least 10 spectral band columns are required for resampling; got {len(src_wl)} "
                    f"(missing {len(missing_cols)} required band columns, e.g. {missing_cols[:3]})."
                )
            numeric_bands = df[parsed_cols].apply(pd.to_numeric, errors="coerce")
            spectra = numeric_bands.to_numpy(dtype=np.float64)

        spectra, _ = normalize_reflectance_scale(spectra, scale_mode=reflectance_scale)

        non_finite_mask = ~np.isfinite(spectra).all(axis=1)
        finite_only = np.where(np.isfinite(spectra), spectra, 0.5)
        out_of_bounds_mask = ((finite_only < 0.0) | (finite_only > 1.0)).any(axis=1)
        valid_mask = (~non_finite_mask) & (~out_of_bounds_mask)

        # Resample valid rows if source wavelength grid differs from trained grid
        if np.any(valid_mask) and (
            len(src_wl) != len(self.wavelengths) or not np.allclose(src_wl, self.wavelengths, atol=1e-6)
        ):
            resampled_valid = resample_spectra_to_grid(spectra[valid_mask], src_wl, self.wavelengths)
            resampled_valid = np.clip(resampled_valid, 0.0, 1.0)
            target_spectra = np.full((len(df), len(self.wavelengths)), np.nan, dtype=np.float64)
            target_spectra[valid_mask] = resampled_valid
            spectra = target_spectra

        validation_errors: List[str] = []
        for idx in range(len(df)):
            reasons = []
            if non_finite_mask[idx]:
                reasons.append("Contains NaN, non-numeric, or infinite values")
            if out_of_bounds_mask[idx]:
                reasons.append("Reflectance outside physical bounds [0.0, 1.0]")
            validation_errors.append("; ".join(reasons))

        results_df = df.copy()
        results_df["validation_status"] = np.where(valid_mask, "VALID", "QUARANTINED")
        results_df["validation_error"] = validation_errors
        results_df["predicted_condition"] = pd.Series([None] * len(df), index=df.index, dtype=object)
        results_df["confidence"] = np.nan
        for cls_name in self.classes:
            results_df[f"prob_{cls_name}"] = np.nan
        results_df["predicted_dsi"] = np.nan
        results_df["predicted_risk_level"] = pd.Series([None] * len(df), index=df.index, dtype=object)
        results_df["disease_stage"] = pd.Series([None] * len(df), index=df.index, dtype=object)
        results_df["agronomic_recommendation"] = pd.Series([None] * len(df), index=df.index, dtype=object)
        results_df["uncertainty_flag"] = pd.Series([pd.NA] * len(df), index=df.index, dtype="boolean")
        results_df["review_status"] = pd.Series([None] * len(df), index=df.index, dtype=object)
        results_df["uncertainty_reason"] = pd.Series([""] * len(df), index=df.index, dtype=object)

        if np.any(valid_mask):
            valid_spectra = spectra[valid_mask]
            _, X_feats = self._preprocess_and_extract(valid_spectra)

            preds = self.classifier.predict(X_feats)
            probs = self.classifier.predict_proba(X_feats)
            confidences = np.max(probs, axis=1)
            raw_dsi_preds = self.regressor.predict(X_feats)

            guardrails = [
                self._apply_decision_guardrails(str(pred), float(conf), float(raw_dsi))
                for pred, conf, raw_dsi in zip(preds, confidences, raw_dsi_preds)
            ]

            results_df.loc[valid_mask, "predicted_condition"] = preds
            results_df.loc[valid_mask, "confidence"] = np.round(confidences, 4)
            for cls_idx, cls_name in enumerate(self.classes):
                results_df.loc[valid_mask, f"prob_{cls_name}"] = np.round(probs[:, cls_idx], 4)
            results_df.loc[valid_mask, "predicted_dsi"] = [g["predicted_dsi"] for g in guardrails]
            results_df.loc[valid_mask, "predicted_risk_level"] = [g["risk_level"] for g in guardrails]
            results_df.loc[valid_mask, "disease_stage"] = [g["disease_stage"] for g in guardrails]
            results_df.loc[valid_mask, "agronomic_recommendation"] = [g["agronomic_recommendation"] for g in guardrails]
            results_df.loc[valid_mask, "uncertainty_flag"] = [g["uncertainty_flag"] for g in guardrails]
            results_df.loc[valid_mask, "review_status"] = [g["review_status"] for g in guardrails]
            results_df.loc[valid_mask, "uncertainty_reason"] = [g["uncertainty_reason"] for g in guardrails]

        return results_df

    def predict_from_file(
        self,
        file_path: str,
        source_wavelengths: Optional[Union[np.ndarray, List[float]]] = None,
        reflectance_scale: str = "auto",
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Load a CSV, NumPy (.npy), or ENVI (.hdr) hyperspectral file and run batch inference."""
        standardized_df, ingestion_meta = load_hyperspectral_file(
            file_path,
            source_wavelengths=source_wavelengths,
            target_wavelengths=self.wavelengths,
            reflectance_scale=reflectance_scale,
            resample=True,
        )
        # Reflectance scaling was already applied during ingestion; run batch with 'unit' to avoid double-scaling
        results_df = self.predict_batch(standardized_df, reflectance_scale="unit")
        return results_df, ingestion_meta
