"""Unit tests for HyperspectralDataLoader and data integrity."""

import os
import pytest
import numpy as np
import pandas as pd
from src.data_loader import HyperspectralDataLoader, load_raw_dataset


@pytest.fixture
def sample_dataset_path():
    path = "dataset/raw/wheat_hyperspectral_signatures.csv"
    if not os.path.exists(path):
        pytest.skip("Dataset file not found. Run dataset generator first.")
    return path


def test_data_loader_initialization(sample_dataset_path):
    loader = HyperspectralDataLoader(sample_dataset_path)
    df = loader.load_data()
    assert df is not None
    assert len(df) == 1200
    assert len(loader.wavelengths) == 151
    assert loader.wavelengths[0] == 400
    assert loader.wavelengths[-1] == 1000


def test_validation_rules(sample_dataset_path):
    loader = HyperspectralDataLoader(sample_dataset_path)
    summary = loader.validate_dataset()
    assert summary["status"] == "VALIDATED"
    assert summary["total_bands"] >= 50
    assert summary["wavelength_min"] == 400
    assert summary["wavelength_max"] == 1000
    assert summary["total_samples"] == 1200
    assert "Healthy" in summary["classes"]
    assert "Stripe_Rust" in summary["classes"]


def test_get_spectra_matrix(sample_dataset_path):
    loader = HyperspectralDataLoader(sample_dataset_path)
    X, wavelengths = loader.get_spectra_matrix()
    assert isinstance(X, np.ndarray)
    assert X.shape == (1200, 151)
    assert len(wavelengths) == 151
    # Ensure physical reflectance bounds
    assert np.all(X >= 0.0)
    assert np.all(X <= 1.0)


def test_missing_file_raises_error():
    loader = HyperspectralDataLoader("non_existent_file.csv")
    with pytest.raises(FileNotFoundError):
        loader.load_data()

