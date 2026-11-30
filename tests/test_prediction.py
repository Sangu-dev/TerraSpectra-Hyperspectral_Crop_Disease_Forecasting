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
    assert "vegetation_indices" in result

    # Check value bounds
    assert 0.0 <= result["confidence_score"] <= 1.0
    assert 0.0 <= result["predicted_disease_severity_index"] <= 100.0
    assert result["pre_symptomatic_risk_level"] in ["Low", "Moderate", "High", "Critical"]
    assert result["predicted_condition"] in engine.classes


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
    assert "predicted_condition" in batch_results.columns
    assert "predicted_dsi" in batch_results.columns
    assert "predicted_risk_level" in batch_results.columns


def test_batch_prediction_missing_columns_raises_error(engine):
    df = pd.DataFrame({"dummy_col": [1, 2, 3]})
    with pytest.raises(ValueError, match="missing .* required band columns"):
        engine.predict_batch(df)

