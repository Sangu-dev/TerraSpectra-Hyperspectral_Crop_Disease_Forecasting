"""Unit tests for vegetation indices and feature extraction."""

import numpy as np
import pytest
from src.feature_extraction import (
    HyperspectralFeatureExtractor,
    compute_vegetation_indices,
    get_feature_names,
)


@pytest.fixture
def mock_spectra_and_wl():
    wl = np.arange(400, 1004, 4)
    rng = np.random.default_rng(42)
    # Generate realistic healthy-like curve
    spectra = np.zeros((10, len(wl)))
    for i in range(10):
        spectra[i, :] = 0.05 + 0.45 / (1.0 + np.exp(-(wl - 715) / 10)) + rng.normal(0, 0.005, len(wl))
    return np.clip(spectra, 0.01, 0.85), wl


def test_vegetation_indices_calculation(mock_spectra_and_wl):
    spectra, wl = mock_spectra_and_wl
    vi_df = compute_vegetation_indices(spectra, wl)
    assert len(vi_df) == 10
    assert "vi_ndvi" in vi_df.columns
    assert "vi_rendvi" in vi_df.columns
    assert "vi_pri" in vi_df.columns
    assert "vi_wi" in vi_df.columns
    assert "red_edge_pos" in vi_df.columns

    # NDVI must be between -1.0 and 1.0
    assert (vi_df["vi_ndvi"] >= -1.0).all() and (vi_df["vi_ndvi"] <= 1.0).all()
    # Red edge inflection position should be near 700-730 nm
    assert (vi_df["red_edge_pos"] >= 690).all() and (vi_df["red_edge_pos"] <= 750).all()


def test_hyperspectral_feature_extractor(mock_spectra_and_wl):
    spectra, wl = mock_spectra_and_wl
    extractor = HyperspectralFeatureExtractor(n_components=5, random_state=42)
    features = extractor.fit_transform(spectra, wavelengths=wl)

    # 9 VIs + 5 PCA components = 14 features
    assert features.shape == (10, 14)
    assert extractor.is_fitted
    assert len(extractor.explained_variance_ratio_) == 5
    assert not np.isnan(features).any()


def test_spectral_residual_and_healthy_baseline(mock_spectra_and_wl):
    spectra, wl = mock_spectra_and_wl
    labels = np.array(["Healthy"] * 5 + ["Stripe_Rust"] * 5)
    extractor = HyperspectralFeatureExtractor(n_components=4, random_state=42)
    extractor.fit(spectra, y_train=labels, wavelengths=wl)

    assert extractor.healthy_mean_spectrum_ is not None
    assert extractor.healthy_feature_mean_ is not None
    res = extractor.compute_spectral_residual(spectra[6], wl)
    assert res["available"] is True
    assert len(res["z_score"]) == len(wl)
    assert len(res["regions"]) >= 4


def test_feature_names():
    names = get_feature_names(n_pca=10)
    assert len(names) == 19
    assert names[0] == "vi_ndvi"
    assert "pca_component_10" in names

