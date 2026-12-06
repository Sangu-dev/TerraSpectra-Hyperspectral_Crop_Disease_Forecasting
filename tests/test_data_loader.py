"""Unit tests for HyperspectralDataLoader and data integrity."""

import os
import pytest
import numpy as np
import spectral.io.envi as envi
from src.data_loader import (
    STANDARD_VNIR_WAVELENGTHS,
    HyperspectralDataLoader,
    load_hyperspectral_file,
    normalize_reflectance_scale,
    parse_band_columns,
    resample_spectra_to_grid,
)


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


def test_normalize_reflectance_scale_auto_and_explicit():
    unit_spec = np.full((2, 151), 0.45)
    scaled_u, f_u = normalize_reflectance_scale(unit_spec, "auto")
    assert f_u == 1.0
    np.testing.assert_allclose(scaled_u, 0.45)

    pct_spec = np.full((2, 151), 45.0)
    scaled_p, f_p = normalize_reflectance_scale(pct_spec, "auto")
    assert f_p == 100.0
    np.testing.assert_allclose(scaled_p, 0.45)

    dn_spec = np.full((2, 151), 4500.0)
    scaled_d, f_d = normalize_reflectance_scale(dn_spec, "auto")
    assert f_d == 10000.0
    np.testing.assert_allclose(scaled_d, 0.45)

    # Single-band outlier should NOT rescale the entire spectrum
    corrupt_spec = np.full((1, 151), 0.4)
    corrupt_spec[0, 0] = 1.45
    scaled_c, f_c = normalize_reflectance_scale(corrupt_spec, "auto")
    assert f_c == 1.0
    assert scaled_c[0, 0] == 1.45


def test_resample_spectra_to_grid_2nm_and_5nm():
    wl_2nm = np.arange(400, 1002, 2, dtype=np.float64)  # 301 bands
    sig_2nm = 0.05 + 0.45 / (1.0 + np.exp(-(wl_2nm - 715.0) / 10.0))
    resampled = resample_spectra_to_grid(sig_2nm.reshape(1, -1), wl_2nm, STANDARD_VNIR_WAVELENGTHS)
    assert resampled.shape == (1, 151)

    expected = 0.05 + 0.45 / (1.0 + np.exp(-(STANDARD_VNIR_WAVELENGTHS - 715.0) / 10.0))
    np.testing.assert_allclose(resampled[0], expected, atol=1e-3)

    # Insufficient coverage raises ValueError
    narrow_wl = np.arange(500, 705, 5, dtype=np.float64)
    with pytest.raises(ValueError, match="does not adequately cover"):
        resample_spectra_to_grid(np.ones((1, len(narrow_wl))) * 0.3, narrow_wl, STANDARD_VNIR_WAVELENGTHS)


def test_parse_band_columns_sorts_ascending():
    cols, wl = parse_band_columns(["sample_id", "band_800", "band_400", "band_550.5"])
    assert cols == ["band_400", "band_550.5", "band_800"]
    np.testing.assert_allclose(wl, [400.0, 550.5, 800.0])


def test_load_hyperspectral_npy_cube_and_envi(tmp_path):
    # 1. 3D NumPy cube (2x3 pixels x 121 bands at 5nm, scaled 0-100%)
    wl_5nm = np.arange(400, 1005, 5, dtype=np.float64)
    base_curve = (0.05 + 0.45 / (1.0 + np.exp(-(wl_5nm - 715.0) / 10.0))) * 100.0
    cube = np.tile(base_curve, (2, 3, 1)).astype(np.float32)
    npy_path = tmp_path / "field_cube.npy"
    np.save(npy_path, cube)

    df_npy, meta_npy = load_hyperspectral_file(str(npy_path), source_wavelengths=wl_5nm)
    assert len(df_npy) == 6
    assert meta_npy["resampled"] is True
    assert meta_npy["scale_factor_applied"] == 100.0
    assert "pixel_row" in df_npy.columns and "pixel_col" in df_npy.columns
    assert f"band_{int(STANDARD_VNIR_WAVELENGTHS[0])}" in df_npy.columns

    # 2. ENVI .hdr + .bil with micrometer wavelengths (0.400 - 1.000 um)
    hdr_path = tmp_path / "envi_cube.hdr"
    envi.save_image(
        str(hdr_path),
        (cube / 100.0).astype(np.float32),
        dtype=np.float32,
        interleave="bil",
        metadata={"wavelength": (wl_5nm / 1000.0).tolist(), "wavelength units": "Micrometers"},
        force=True,
    )
    df_envi, meta_envi = load_hyperspectral_file(str(hdr_path))
    assert len(df_envi) == 6
    assert meta_envi["source_format"] == "hdr"
    assert meta_envi["resampled"] is True
    assert meta_envi["output_bands"] == 151


def test_load_hyperspectral_mismatched_wavelengths_raises_error(tmp_path):
    npy_path = tmp_path / "mismatch.npy"
    np.save(npy_path, np.full((2, 151), 0.3))
    wrong_wl = np.arange(400, 900, 10, dtype=np.float64)
    with pytest.raises(ValueError, match="does not match spectra band count"):
        load_hyperspectral_file(str(npy_path), source_wavelengths=wrong_wl, resample=False)

