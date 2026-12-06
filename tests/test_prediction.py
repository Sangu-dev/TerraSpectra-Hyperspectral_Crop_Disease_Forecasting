"""Unit tests for TerraSpectra inference engine and predictions."""

import os
import numpy as np
import pandas as pd
import pytest
from src.prediction import TerraSpectraInferenceEngine


@pytest.fixture
def engine():
    if not os.path.exists("models/best_disease_classifier.joblib"):
        pytest.skip("Trained model artifact not found. Run train.py first.")
    return TerraSpectraInferenceEngine()


def test_inference_engine_initialization(engine):
    assert engine.classifier is not None
    assert engine.regressor is not None
    assert engine.preprocessor is not None
    assert engine.feature_extractor is not None
    assert len(engine.wavelengths) == 151
    assert "Healthy" in engine.classes
    assert "Stripe_Rust" in engine.classes


def test_single_spectrum_prediction(engine):
    # Load one actual healthy sample
    df = pd.read_csv("dataset/raw/wheat_hyperspectral_signatures.csv")
    band_cols = [c for c in df.columns if c.startswith("band_")]
    sample_spectrum = df.iloc[0][band_cols].values.astype(float)

    result = engine.predict_single_spectrum(sample_spectrum)
    assert isinstance(result, dict)
    assert "predicted_condition" in result
    assert "confidence_score" in result
    assert "predicted_disease_severity_index" in result
    assert "pre_symptomatic_risk_level" in result
    assert "uncertainty_flag" in result
    assert "review_status" in result
    assert "uncertainty_reason" in result
    assert "explanation" in result
    assert "vegetation_indices" in result

    expl = result["explanation"]
    assert len(expl["top_features"]) > 0
    assert expl["spectral_residual"]["available"] is True
    assert len(expl["diagnostic_bands"]) > 0
    assert isinstance(expl["biophysical_summary"], str) and len(expl["biophysical_summary"]) > 0

    direct_expl = engine.explain_single_spectrum(sample_spectrum, top_k=5)
    assert len(direct_expl["top_features"]) == 5

    # Check value bounds
    assert 0.0 <= result["confidence_score"] <= 1.0
    assert 0.0 <= result["predicted_disease_severity_index"] <= 100.0
    assert result["pre_symptomatic_risk_level"] in ["Low", "Moderate", "High", "Critical"]
    assert result["predicted_condition"] in engine.classes
    assert isinstance(result["uncertainty_flag"], bool)
    assert result["review_status"] in ["Clear", "Manual Scouting Recommended"]


def test_invalid_input_spectrum_raises_error(engine):
    # Invalid band length (e.g. 50 instead of 151)
    invalid_spectrum = np.random.uniform(0.1, 0.5, 50)
    with pytest.raises(ValueError):
        engine.predict_single_spectrum(invalid_spectrum)


def test_nan_input_spectrum_raises_error(engine):
    # NaN value in spectrum should be rejected
    invalid_spectrum = np.random.uniform(0.1, 0.5, 151)
    invalid_spectrum[10] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        engine.predict_single_spectrum(invalid_spectrum)


def test_batch_prediction(engine):
    df = pd.read_csv("dataset/raw/wheat_hyperspectral_signatures.csv").head(10)
    batch_results = engine.predict_batch(df)

    assert len(batch_results) == 10
    assert "validation_status" in batch_results.columns
    assert (batch_results["validation_status"] == "VALID").all()
    assert "predicted_condition" in batch_results.columns
    assert "predicted_dsi" in batch_results.columns
    assert "predicted_risk_level" in batch_results.columns
    assert "disease_stage" in batch_results.columns
    assert "agronomic_recommendation" in batch_results.columns
    assert "uncertainty_flag" in batch_results.columns
    assert "review_status" in batch_results.columns
    assert "uncertainty_reason" in batch_results.columns
    for cls_name in engine.classes:
        assert f"prob_{cls_name}" in batch_results.columns
    assert batch_results["disease_stage"].notna().all()
    assert batch_results["agronomic_recommendation"].notna().all()


def test_single_vs_batch_parity_and_guardrails(engine):
    df = pd.read_csv("dataset/raw/wheat_hyperspectral_signatures.csv").iloc[[0, 310, 620, 930]]
    batch_results = engine.predict_batch(df)

    for row_idx in range(len(df)):
        spectrum = df.iloc[row_idx][engine.band_columns].values.astype(float)
        single = engine.predict_single_spectrum(spectrum)
        b_row = batch_results.iloc[row_idx]

        assert single["predicted_condition"] == b_row["predicted_condition"]
        assert single["confidence_score"] == b_row["confidence"]
        assert single["predicted_disease_severity_index"] == b_row["predicted_dsi"]
        assert single["pre_symptomatic_risk_level"] == b_row["predicted_risk_level"]
        assert single["uncertainty_flag"] == bool(b_row["uncertainty_flag"])
        assert single["review_status"] == b_row["review_status"]
        for cls_name, prob_val in single["class_probabilities"].items():
            assert prob_val == b_row[f"prob_{cls_name}"]


def test_decision_guardrails_uncertainty_flags(engine):
    clear = engine._apply_decision_guardrails("Healthy", 0.92, 2.5)
    assert not clear["uncertainty_flag"]
    assert clear["review_status"] == "Clear"
    assert clear["uncertainty_reason"] == ""

    low_conf = engine._apply_decision_guardrails("Stripe_Rust", 0.58, 18.0)
    assert low_conf["uncertainty_flag"]
    assert low_conf["review_status"] == "Manual Scouting Recommended"
    assert "confidence" in low_conf["uncertainty_reason"].lower()

    conflict = engine._apply_decision_guardrails("Healthy", 0.85, 16.5)
    assert conflict["uncertainty_flag"]
    assert conflict["review_status"] == "Manual Scouting Recommended"
    assert "Healthy" in conflict["uncertainty_reason"]


def test_batch_prediction_quarantines_corrupted_rows(engine):
    df = pd.read_csv("dataset/raw/wheat_hyperspectral_signatures.csv").head(5).copy()
    band_col = engine.band_columns[0]
    df[band_col] = df[band_col].astype(object)
    # Row 1: NaN, Row 2: out-of-range > 1.0, Row 3: non-numeric string
    df.loc[df.index[1], band_col] = np.nan
    df.loc[df.index[2], band_col] = 1.45
    df.loc[df.index[3], band_col] = "bad_sensor"

    batch_results = engine.predict_batch(df)
    assert len(batch_results) == 5
    assert list(batch_results["validation_status"]) == ["VALID", "QUARANTINED", "QUARANTINED", "QUARANTINED", "VALID"]
    assert batch_results.loc[df.index[0], "predicted_condition"] in engine.classes
    assert batch_results.loc[df.index[4], "predicted_condition"] in engine.classes
    assert pd.isna(batch_results.loc[df.index[1], "predicted_dsi"])
    assert "NaN" in batch_results.loc[df.index[1], "validation_error"]
    assert "bounds" in batch_results.loc[df.index[2], "validation_error"]
    assert "NaN" in batch_results.loc[df.index[3], "validation_error"]


def test_batch_prediction_all_invalid_rows_quarantined(engine):
    df = pd.read_csv("dataset/raw/wheat_hyperspectral_signatures.csv").head(2).copy()
    df[engine.band_columns[0]] = -0.2
    df.loc[df.index[1], engine.band_columns[1]] = np.inf

    batch_results = engine.predict_batch(df)
    assert (batch_results["validation_status"] == "QUARANTINED").all()
    assert batch_results["predicted_dsi"].isna().all()


def test_batch_prediction_missing_columns_raises_error(engine):
    df = pd.DataFrame({"dummy_col": [1, 2, 3]})
    with pytest.raises(ValueError, match="missing .* required band columns"):
        engine.predict_batch(df)


def test_sensor_adapter_resampling_and_scaling_single_and_batch(engine, tmp_path):
    df = pd.read_csv("dataset/raw/wheat_hyperspectral_signatures.csv")
    base_spec = df.iloc[0][engine.band_columns].to_numpy(dtype=np.float64)

    # Upsample to 2nm (301 bands) and convert to 0-100% reflectance
    wl_2nm = np.arange(400, 1002, 2, dtype=np.float64)
    spec_2nm_pct = np.interp(wl_2nm, engine.wavelengths, base_spec) * 100.0

    res = engine.predict_single_spectrum(spec_2nm_pct, source_wavelengths=wl_2nm, reflectance_scale="auto")
    assert res["predicted_condition"] == "Healthy"
    assert res["adapter_metadata"]["resampled"] is True
    assert res["adapter_metadata"]["scale_factor_applied"] == 100.0

    # Batch on 5nm DN (0-10000) CSV DataFrame
    wl_5nm = np.arange(400, 1005, 5, dtype=np.float64)
    spec_5nm_dn = np.interp(wl_5nm, engine.wavelengths, base_spec) * 10000.0
    batch_5nm = pd.DataFrame([{f"band_{int(w)}": float(v) for w, v in zip(wl_5nm, spec_5nm_dn)}])
    batch_out = engine.predict_batch(batch_5nm, reflectance_scale="auto")
    assert batch_out.loc[0, "validation_status"] == "VALID"
    assert batch_out.loc[0, "predicted_condition"] == "Healthy"

    # End-to-end predict_from_file on .npy
    npy_path = tmp_path / "sensor_samples.npy"
    np.save(npy_path, np.vstack([spec_5nm_dn, spec_5nm_dn]))
    file_df, ingest_meta = engine.predict_from_file(str(npy_path), source_wavelengths=wl_5nm)
    assert len(file_df) == 2
    assert ingest_meta["resampled"] is True
    assert (file_df["predicted_condition"] == "Healthy").all()


def test_empty_and_multidim_single_spectrum_raises_error(engine):
    with pytest.raises(ValueError, match="empty"):
        engine.predict_single_spectrum([])

    multi_row = np.full((2, 151), 0.3)
    with pytest.raises(ValueError, match="Expected a 1D spectrum"):
        engine.predict_single_spectrum(multi_row)


def test_batch_prediction_mismatched_source_wavelengths_raises_error(engine):
    df = pd.read_csv("dataset/raw/wheat_hyperspectral_signatures.csv").head(2)
    wrong_wl = np.arange(400, 900, 10, dtype=np.float64)
    with pytest.raises(ValueError, match="source_wavelengths length"):
        engine.predict_batch(df, source_wavelengths=wrong_wl)

