"""Unit tests for chemometric and spectral preprocessing pipeline."""

import numpy as np
import pytest
from src.preprocessing import (
    SpectralPreprocessor,
    multiplicative_scatter_correction,
    savitzky_golay_smooth,
    standard_normal_variate,
)


@pytest.fixture
def dummy_spectra():
    # 20 samples across 151 spectral bands
    rng = np.random.default_rng(42)
    return rng.uniform(0.05, 0.70, size=(20, 151))


def test_savitzky_golay_smooth(dummy_spectra):
    smoothed = savitzky_golay_smooth(dummy_spectra, window_length=11, polyorder=2, deriv=0)
    assert smoothed.shape == dummy_spectra.shape
    # Check that smoothing suppresses variance
    assert not np.isnan(smoothed).any()


def test_savitzky_golay_derivative(dummy_spectra):
    deriv1 = savitzky_golay_smooth(dummy_spectra, window_length=11, polyorder=2, deriv=1)
    assert deriv1.shape == dummy_spectra.shape
    assert not np.isnan(deriv1).any()


def test_standard_normal_variate(dummy_spectra):
    snv_spectra = standard_normal_variate(dummy_spectra)
    assert snv_spectra.shape == dummy_spectra.shape
    # Each spectrum should have zero mean and unit std
    means = np.mean(snv_spectra, axis=1)
    stds = np.std(snv_spectra, axis=1)
    np.testing.assert_allclose(means, 0.0, atol=1e-5)
    np.testing.assert_allclose(stds, 1.0, atol=1e-5)


def test_spectral_preprocessor_pipeline(dummy_spectra):
    preprocessor = SpectralPreprocessor(
        use_sg=True, sg_window=11, sg_poly=2, use_derivative=True, use_snv=True, standardize=True
    )
    # Fit strictly on train samples
    train_x = dummy_spectra[:15]
    test_x = dummy_spectra[15:]

    transformed_train = preprocessor.fit_transform(train_x)
    assert preprocessor.is_fitted
    # Features doubled due to 1st derivative addition
    assert transformed_train.shape == (15, 151 * 2)

    transformed_test = preprocessor.transform(test_x)
    assert transformed_test.shape == (5, 151 * 2)
    assert not np.isnan(transformed_test).any()


def test_spectral_preprocessor_denoising_vi_safe(dummy_spectra):
    preprocessor = SpectralPreprocessor(
        use_sg=True,
        sg_window=11,
        sg_poly=2,
        use_derivative=False,
        use_snv=False,
        standardize=False,
        clip_range=(1e-6, 1.0),
    )
    transformed = preprocessor.fit_transform(dummy_spectra)
    assert preprocessor.is_fitted
    assert transformed.shape == dummy_spectra.shape
    assert np.all(transformed >= 1e-6)
    assert np.all(transformed <= 1.0)
    # Savitzky-Golay smoothing reduces high-frequency variance
    assert np.var(transformed) < np.var(dummy_spectra)


def test_spectral_preprocessor_unfitted_and_invalid_clip(dummy_spectra):
    with pytest.raises(ValueError, match="clip_range"):
        SpectralPreprocessor(clip_range=(1.0, 0.0))

    unfitted = SpectralPreprocessor(standardize=True)
    with pytest.raises(RuntimeError, match="must be fitted"):
        unfitted.transform(dummy_spectra)


def test_multiplicative_scatter_correction(dummy_spectra):
    corrected, ref = multiplicative_scatter_correction(dummy_spectra)
    assert corrected.shape == dummy_spectra.shape
    assert ref.shape == (dummy_spectra.shape[1],)
    assert not np.isnan(corrected).any()

    flat_spectra = np.ones((3, 151)) * 0.5
    with pytest.raises(ValueError, match="Zero slope"):
        multiplicative_scatter_correction(flat_spectra, reference=ref)


def test_preprocessing_accepts_list_input(dummy_spectra):
    spectra_list = dummy_spectra[:4].tolist()
    smoothed = savitzky_golay_smooth(spectra_list, window_length=11, polyorder=2, deriv=0)
    snv = standard_normal_variate(spectra_list)
    prep = SpectralPreprocessor(use_sg=True, use_derivative=True, use_snv=True, standardize=True)
    transformed = prep.fit_transform(spectra_list)

    assert smoothed.shape == (4, 151)
    assert snv.shape == (4, 151)
    assert transformed.shape == (4, 151 * 2)

