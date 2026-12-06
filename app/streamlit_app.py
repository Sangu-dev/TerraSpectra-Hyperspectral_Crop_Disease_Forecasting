"""TerraSpectra: Hyperspectral Crop Disease Forecasting Interactive Application.

A professional Streamlit web platform for precision agriculture:
- Live hyperspectral reflectance curve analysis
- Disease diagnosis & multi-class probability scoring
- Continuous Disease Severity Index (DSI %) estimation
- 4-Tier Pre-symptomatic agricultural risk forecasting
- Batch CSV file processing & export
- Interactive spectral curves and benchmark visualization
"""

import io
import json
import os
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.generate_hyperspectral_dataset import (
    generate_healthy_spectrum,
    simulate_leaf_blight,
    simulate_powdery_mildew,
    simulate_stripe_rust,
)
from src.data_loader import (
    load_hyperspectral_file,
    normalize_reflectance_scale,
    parse_band_columns,
    resample_spectra_to_grid,
)
from src.paths import (
    EVALUATION_RESULTS_PATH,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    RAW_DATA_PATH,
)
from src.prediction import TerraSpectraInferenceEngine
from src.preprocessing import savitzky_golay_smooth


SCALE_MODE_OPTIONS: Dict[str, str] = {
    "Auto-detect": "auto",
    "Unit [0.0 – 1.0]": "unit",
    "Percent [0 – 100%]": "percent",
    "Scaled DN [0 – 10,000]": "dn_10000",
}


# Page configuration
st.set_page_config(
    page_title="TerraSpectra | Hyperspectral Crop Disease Forecasting",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern agronomic styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1b5e20;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #455a64;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f1f8e9;
        border-radius: 8px;
        padding: 15px;
        border-left: 5px solid #2e7d32;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .risk-badge-low {
        background-color: #e8f5e9;
        color: #2e7d32;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }
    .risk-badge-moderate {
        background-color: #fff8e1;
        color: #f57f17;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }
    .risk-badge-high {
        background-color: #fbe9e7;
        color: #d84315;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }
    .risk-badge-critical {
        background-color: #ffebee;
        color: #c62828;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_inference_engine():
    """Load and cache the trained inference engine."""
    return TerraSpectraInferenceEngine()


@st.cache_data
def load_sample_dataset():
    """Load benchmark dataset for interactive demo."""
    if RAW_DATA_PATH.exists():
        return pd.read_csv(RAW_DATA_PATH)
    return None


@st.cache_data
def load_model_metadata() -> Optional[Dict[str, Any]]:
    """Load serialized model training metadata for sidebar and benchmark display."""
    if MODEL_METADATA_PATH.exists():
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def compute_healthy_envelope(
    raw_df: Optional[pd.DataFrame], band_cols: Tuple[str, ...]
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Compute Healthy class mean and +/- 1 SD spectral envelope from benchmark data."""
    if raw_df is None or raw_df.empty or "condition" not in raw_df.columns:
        return None
    if not all(col in raw_df.columns for col in band_cols):
        return None

    healthy_df = raw_df[raw_df["condition"] == "Healthy"]
    if healthy_df.empty:
        return None

    spectra = healthy_df[list(band_cols)].to_numpy(dtype=np.float64)
    return np.mean(spectra, axis=0), np.std(spectra, axis=0)


def simulate_canopy_spectrum(
    wavelengths: np.ndarray,
    condition: str,
    severity: float,
    extra_noise_std: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate a synthetic canopy spectrum using TerraSpectra radiative perturbation functions."""
    rng = np.random.default_rng(seed)
    spectrum = generate_healthy_spectrum(wavelengths, rng)

    if condition == "Stripe_Rust":
        spectrum = simulate_stripe_rust(spectrum, wavelengths, severity, rng)
    elif condition == "Powdery_Mildew":
        spectrum = simulate_powdery_mildew(spectrum, wavelengths, severity, rng)
    elif condition == "Leaf_Blight":
        spectrum = simulate_leaf_blight(spectrum, wavelengths, severity, rng)

    if extra_noise_std > 0.0:
        spectrum = spectrum + rng.normal(0.0, extra_noise_std, size=len(wavelengths))

    return np.clip(spectrum, 0.0, 1.0).astype(np.float64)


def parse_uploaded_single_spectrum(
    file_bytes: bytes,
    filename: str,
    expected_bands: list[str],
    expected_wavelengths: np.ndarray,
    reflectance_scale: str = "auto",
    custom_wl_bounds: Tuple[float, float] = (400.0, 1000.0),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Parse an uploaded CSV, JSON, or NPY spectrum with unit scaling and VNIR resampling.

    Returns a tuple of (normalized DataFrame with `sample_label` and `expected_bands`, adapter metadata).
    """
    if custom_wl_bounds[0] >= custom_wl_bounds[1]:
        raise ValueError("Wavelength grid minimum must be strictly less than grid maximum.")
    ext = os.path.splitext(filename.lower())[1]
    src_wl: Optional[np.ndarray] = None
    labels: List[str] = []
    spectra: Optional[np.ndarray] = None

    if ext == ".csv":
        try:
            df = pd.read_csv(io.BytesIO(file_bytes))
        except Exception as exc:
            raise ValueError(f"Could not parse CSV file: {exc}") from exc

        if df.empty:
            raise ValueError("Uploaded CSV file is empty.")

        lower_map = {c.strip().lower(): c for c in df.columns}
        if "wavelength" in lower_map and "reflectance" in lower_map:
            wl_col = lower_map["wavelength"]
            ref_col = lower_map["reflectance"]
            tall = df[[wl_col, ref_col]].apply(pd.to_numeric, errors="coerce")
            if tall.isna().any().any():
                raise ValueError("Uploaded wavelength/reflectance CSV contains non-numeric or missing values.")
            tall = tall.sort_values(wl_col)
            src_wl = tall[wl_col].to_numpy(dtype=np.float64)
            spectra = tall[ref_col].to_numpy(dtype=np.float64).reshape(1, -1)
            labels = [filename]
        else:
            src_cols, src_wl = parse_band_columns(list(df.columns))
            band_df = df[src_cols].apply(pd.to_numeric, errors="coerce")
            if band_df.isna().any().any():
                raise ValueError("Uploaded CSV contains non-numeric or missing values in spectral band columns.")
            spectra = band_df.to_numpy(dtype=np.float64)
            labels = (
                df["sample_id"].astype(str).tolist()
                if "sample_id" in df.columns
                else [f"Row {i + 1}" for i in range(len(df))]
            )

    elif ext == ".json":
        try:
            payload = json.loads(file_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Could not parse JSON file: {exc}") from exc

        if isinstance(payload, list) and payload and all(isinstance(v, (int, float)) for v in payload):
            spectra = np.asarray(payload, dtype=np.float64).reshape(1, -1)
            src_wl = (
                expected_wavelengths.copy()
                if spectra.shape[1] == len(expected_wavelengths)
                else np.linspace(custom_wl_bounds[0], custom_wl_bounds[1], spectra.shape[1])
            )
            labels = [filename]
        else:
            items = payload if isinstance(payload, list) else [payload]
            if not items or not all(isinstance(item, dict) for item in items):
                raise ValueError("JSON must be an object, a list of objects, or a numeric reflectance array.")

            rows_list: List[np.ndarray] = []
            for idx, item in enumerate(items):
                label = str(item.get("sample_id", f"{filename} [{idx + 1}]"))
                labels.append(label)
                if any(str(k).lower().startswith("band_") for k in item.keys()):
                    src_cols, item_wl = parse_band_columns(list(item.keys()))
                    if src_wl is None:
                        src_wl = item_wl
                    try:
                        rows_list.append(np.array([float(item[col]) for col in src_cols], dtype=np.float64))
                    except (TypeError, ValueError) as exc:
                        raise ValueError("JSON band values must be numeric.") from exc
                elif "reflectance_values" in item or "reflectance" in item:
                    vals = item.get("reflectance_values", item.get("reflectance"))
                    if not isinstance(vals, list) or not vals:
                        raise ValueError("JSON 'reflectance' / 'reflectance_values' must be a non-empty list.")
                    try:
                        row_arr = np.array([float(v) for v in vals], dtype=np.float64)
                    except (TypeError, ValueError) as exc:
                        raise ValueError("JSON reflectance values must be numeric.") from exc
                    if "wavelengths_nm" in item and isinstance(item["wavelengths_nm"], list):
                        src_wl = np.asarray(item["wavelengths_nm"], dtype=np.float64)
                    elif src_wl is None:
                        src_wl = (
                            expected_wavelengths.copy()
                            if len(row_arr) == len(expected_wavelengths)
                            else np.linspace(custom_wl_bounds[0], custom_wl_bounds[1], len(row_arr))
                        )
                    rows_list.append(row_arr)
                else:
                    raise ValueError(
                        "JSON object must contain 'band_<wl>' keys or a 'reflectance' / 'reflectance_values' array."
                    )
            spectra = np.vstack(rows_list)

    elif ext == ".npy":
        try:
            raw_arr = np.load(io.BytesIO(file_bytes), allow_pickle=False)
        except Exception as exc:
            raise ValueError(f"Could not parse NumPy .npy file: {exc}") from exc

        if raw_arr.ndim == 1:
            spectra = raw_arr.reshape(1, -1).astype(np.float64)
            labels = [filename]
        elif raw_arr.ndim == 2:
            spectra = raw_arr.astype(np.float64)
            labels = [f"{filename} [{i + 1}]" for i in range(spectra.shape[0])]
        elif raw_arr.ndim == 3:
            h, w, b = raw_arr.shape
            spectra = raw_arr.reshape(h * w, b).astype(np.float64)
            labels = [f"PX_{r}_{c}" for r in range(h) for c in range(w)]
        else:
            raise ValueError(f"NumPy array must be 1D, 2D, or 3D; got {raw_arr.ndim}D.")

        if np.isnan(spectra).any() or np.isinf(spectra).any():
            raise ValueError("Uploaded .npy array contains NaN or infinite values.")

        src_wl = (
            expected_wavelengths.copy()
            if spectra.shape[1] == len(expected_wavelengths)
            else np.linspace(custom_wl_bounds[0], custom_wl_bounds[1], spectra.shape[1])
        )
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Please upload a .csv, .json, or .npy file.")

    assert spectra is not None and src_wl is not None
    source_bands = int(spectra.shape[1])
    scaled_spectra, scale_factor = normalize_reflectance_scale(spectra, scale_mode=reflectance_scale)
    needs_resample = len(src_wl) != len(expected_wavelengths) or not np.allclose(src_wl, expected_wavelengths, atol=1e-6)
    if needs_resample:
        calibrated = resample_spectra_to_grid(scaled_spectra, src_wl, expected_wavelengths)
        calibrated = np.clip(calibrated, 0.0, 1.0)
    else:
        calibrated = scaled_spectra

    out_df = pd.DataFrame(calibrated, columns=expected_bands)
    out_df.insert(0, "sample_label", labels)
    adapter_info = {
        "source_format": ext.lstrip("."),
        "source_bands": source_bands,
        "target_bands": len(expected_bands),
        "scale_factor_applied": float(scale_factor),
        "resampled": bool(needs_resample),
    }
    return out_df, adapter_info


def parse_uploaded_batch_files(
    uploaded_files: list,
    expected_wavelengths: np.ndarray,
    reflectance_scale: str = "auto",
    custom_wl_bounds: Tuple[float, float] = (400.0, 1000.0),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Parse uploaded CSV, NumPy (.npy), or ENVI (.hdr + companion binary) files for batch inference."""
    if not uploaded_files:
        raise ValueError("No files uploaded.")
    if custom_wl_bounds[0] >= custom_wl_bounds[1]:
        raise ValueError("Wavelength grid minimum must be strictly less than grid maximum.")

    file_map = {os.path.basename(f.name): f.getvalue() for f in uploaded_files}
    exts = {os.path.splitext(name.lower())[1]: name for name in file_map.keys()}

    if ".hdr" in exts:
        hdr_name = exts[".hdr"]
        if len(file_map) < 2:
            raise ValueError(
                "ENVI ingestion requires both the `.hdr` header file and its companion binary data file "
                "(`.bil`, `.bsq`, `.bip`, `.dat`, or `.raw`). Select both files together."
            )
        with tempfile.TemporaryDirectory() as tmpdir:
            for fname, fbytes in file_map.items():
                with open(os.path.join(tmpdir, fname), "wb") as handle:
                    handle.write(fbytes)
            hdr_path = os.path.join(tmpdir, hdr_name)
            df, meta = load_hyperspectral_file(
                hdr_path,
                target_wavelengths=expected_wavelengths,
                reflectance_scale=reflectance_scale,
                resample=True,
            )
            meta["already_scaled"] = True
            return df, meta

    if len(uploaded_files) > 1:
        raise ValueError("Multiple files are only supported for ENVI pairs (`.hdr` + binary cube).")

    fname, fbytes = next(iter(file_map.items()))
    ext = os.path.splitext(fname.lower())[1]

    if ext == ".csv":
        try:
            df = pd.read_csv(io.BytesIO(fbytes))
        except Exception as exc:
            raise ValueError(f"Could not parse uploaded CSV file: {exc}") from exc
        if df.empty:
            raise ValueError("Uploaded CSV contains no data rows.")
        src_cols, src_wl = parse_band_columns(list(df.columns))
        meta = {
            "source_format": "csv",
            "source_bands": len(src_cols),
            "target_bands": len(expected_wavelengths),
            "resampled": len(src_wl) != len(expected_wavelengths)
            or not np.allclose(src_wl, expected_wavelengths, atol=1e-6),
            "already_scaled": False,
        }
        return df, meta

    if ext == ".npy":
        with tempfile.TemporaryDirectory() as tmpdir:
            npy_path = os.path.join(tmpdir, fname)
            with open(npy_path, "wb") as handle:
                handle.write(fbytes)
            arr_peek = np.load(io.BytesIO(fbytes), allow_pickle=False)
            n_bands = arr_peek.shape[-1] if arr_peek.ndim >= 1 else 0
            src_wl = (
                None
                if n_bands == len(expected_wavelengths)
                else np.linspace(custom_wl_bounds[0], custom_wl_bounds[1], n_bands)
            )
            df, meta = load_hyperspectral_file(
                npy_path,
                source_wavelengths=src_wl,
                target_wavelengths=expected_wavelengths,
                reflectance_scale=reflectance_scale,
                resample=True,
            )
            meta["already_scaled"] = True
            return df, meta

    raise ValueError(f"Unsupported batch format '{ext}'. Supported: `.csv`, `.npy`, or ENVI `.hdr` + data binary.")


def render_batch_results(results_df: pd.DataFrame, download_filename: str, key_prefix: str) -> None:
    """Render quarantine diagnostics, field-level KPIs, triage charts, and CSV exports."""
    valid_df = results_df[results_df["validation_status"] == "VALID"]
    quarantined_df = results_df[results_df["validation_status"] == "QUARANTINED"]

    total_rows = len(results_df)
    valid_count = len(valid_df)
    quarantined_count = len(quarantined_df)

    if quarantined_count == 0:
        st.success(f"Batch processing completed successfully across all **{valid_count}** records!")
    elif valid_count > 0:
        st.warning(
            f"Processed **{valid_count} / {total_rows}** valid records. "
            f"**{quarantined_count}** corrupted/out-of-bounds row(s) were quarantined."
        )
    else:
        st.error(f"All **{total_rows}** rows failed spectral validation and were quarantined.")

    if quarantined_count > 0:
        with st.expander(f"⚠️ View Quarantined Rows ({quarantined_count})", expanded=True):
            q_cols = [c for c in ["sample_id", "validation_status", "validation_error"] if c in quarantined_df.columns]
            q_display = quarantined_df[q_cols].copy()
            q_display.insert(0, "row_index", quarantined_df.index)
            st.dataframe(q_display, use_container_width=True)

            q_csv = quarantined_df.to_csv(index=True).encode("utf-8")
            st.download_button(
                label="📥 Download Quarantined Rows Report (CSV)",
                data=q_csv,
                file_name=f"quarantined_{download_filename}",
                mime="text/csv",
                key=f"{key_prefix}_quarantine_dl",
            )

    if valid_count > 0:
        infected_count = int((valid_df["predicted_condition"] != "Healthy").sum())
        infected_pct = (infected_count / valid_count) * 100.0
        high_critical_count = int(valid_df["predicted_risk_level"].isin(["High", "Critical"]).sum())
        moderate_count = int((valid_df["predicted_risk_level"] == "Moderate").sum())
        mean_dsi = float(valid_df["predicted_dsi"].mean())
        uncertain_count = (
            int(valid_df["uncertainty_flag"].fillna(False).astype(bool).sum())
            if "uncertainty_flag" in valid_df.columns
            else 0
        )

        st.markdown("#### Field Triage Summary")
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.metric("Valid Spectra", f"{valid_count} / {total_rows}")
        with k2:
            st.metric("Infected Plots", f"{infected_pct:.1f}%", delta=f"{infected_count} plots", delta_color="inverse")
        with k3:
            st.metric(
                "High / Critical Alerts",
                f"{high_critical_count}",
                delta=f"{moderate_count} Moderate (early)",
                delta_color="off",
            )
        with k4:
            st.metric("Mean Forecasted DSI", f"{mean_dsi:.2f}%")
        with k5:
            st.metric(
                "Manual Scouting Flags",
                f"{uncertain_count}",
                delta="Low conf / conflict" if uncertain_count > 0 else "All clear",
                delta_color="inverse" if uncertain_count > 0 else "normal",
            )

        if uncertain_count > 0:
            st.warning(
                f"⚠️ **Manual Scouting Recommended:** **{uncertain_count}** valid plot(s) had top-class confidence < 65% "
                "or a Healthy classification paired with DSI > 12%."
            )

        c_chart1, c_chart2, c_chart3 = st.columns(3)
        with c_chart1:
            st.markdown("**Disease Class Distribution**")
            class_counts = valid_df["predicted_condition"].value_counts().rename_axis("Condition").to_frame("Count")
            st.bar_chart(class_counts)
        with c_chart2:
            st.markdown("**Agronomic Risk Breakdown**")
            risk_order = ["Low", "Moderate", "High", "Critical"]
            risk_counts = (
                valid_df["predicted_risk_level"]
                .value_counts()
                .reindex(risk_order, fill_value=0)
                .rename_axis("Risk Level")
                .to_frame("Count")
            )
            st.bar_chart(risk_counts)
        with c_chart3:
            st.markdown("**DSI Severity Distribution (%)**")
            fig, ax = plt.subplots(figsize=(5, 3.2), dpi=160)
            ax.hist(valid_df["predicted_dsi"].dropna(), bins=12, range=(0, 100), color="#1565c0", alpha=0.82, edgecolor="white")
            ax.axvline(12, color="#f57f17", linestyle="--", linewidth=1.2, label="12% Mod")
            ax.axvline(30, color="#d84315", linestyle="--", linewidth=1.2, label="30% High")
            ax.axvline(60, color="#c62828", linestyle="--", linewidth=1.2, label="60% Crit")
            ax.set_xlabel("Forecasted DSI (%)", fontsize=8)
            ax.set_ylabel("Plots", fontsize=8)
            ax.legend(fontsize=7, loc="upper right")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.markdown("#### Detailed Batch Predictions")
    prob_cols = sorted([c for c in results_df.columns if c.startswith("prob_")])
    preferred_cols = [
        "sample_id",
        "condition",
        "validation_status",
        "predicted_condition",
        "confidence",
        "predicted_dsi",
        "predicted_risk_level",
        "review_status",
        "uncertainty_reason",
        *prob_cols,
        "disease_stage",
        "agronomic_recommendation",
        "validation_error",
    ]
    display_cols = [c for c in preferred_cols if c in results_df.columns]

    f_col1, f_col2 = st.columns([2, 1])
    with f_col1:
        risk_filter = st.multiselect(
            "Filter Displayed Rows by Risk Level:",
            options=["Low", "Moderate", "High", "Critical"],
            default=["Low", "Moderate", "High", "Critical"],
            key=f"{key_prefix}_risk_filter",
        )
    with f_col2:
        only_flagged = st.checkbox(
            "Only Manual Scouting / Uncertain Rows",
            value=False,
            key=f"{key_prefix}_only_uncertain",
        )

    filtered_view = results_df[
        results_df["predicted_risk_level"].isin(risk_filter) | (results_df["validation_status"] == "QUARANTINED")
    ]
    if only_flagged and "uncertainty_flag" in filtered_view.columns:
        filtered_view = filtered_view[filtered_view["uncertainty_flag"].fillna(False).astype(bool)]
    st.dataframe(filtered_view[display_cols].head(100), use_container_width=True)

    csv_data = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Enriched Predictions (CSV)",
        data=csv_data,
        file_name=download_filename,
        mime="text/csv",
        key=f"{key_prefix}_full_dl",
    )


def render_offline_sidebar_brand() -> None:
    """Render a self-contained offline SVG brand banner in the sidebar (zero external URLs)."""
    st.sidebar.markdown(
        """
        <div style="background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 60%, #00695c 100%);
                    border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; color: #ffffff;
                    box-shadow: 0 2px 6px rgba(0,0,0,0.12);">
            <svg viewBox="0 0 260 56" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="TerraSpectra Logo">
                <rect x="2" y="2" width="256" height="52" rx="8" fill="rgba(255,255,255,0.08)" stroke="rgba(255,255,255,0.22)" />
                <path d="M16 42 Q40 39 58 34 T88 38 T118 14 T158 14 T192 22 T242 18"
                      fill="none" stroke="#a5d6a7" stroke-width="2.6" stroke-linecap="round" />
                <circle cx="118" cy="14" r="3.5" fill="#ffca28" />
                <text x="18" y="24" fill="#ffffff" font-family="sans-serif" font-size="14" font-weight="700">TerraSpectra</text>
                <text x="18" y="50" fill="#c8e6c9" font-family="sans-serif" font-size="9">VNIR 400–1000 nm | Offline Ready</text>
            </svg>
            <div style="font-size: 0.78rem; color: #e8f5e9; margin-top: 6px; text-align: center;">
                TerraSpectra Agri-Remote Sensing
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    try:
        engine = load_inference_engine()
    except FileNotFoundError as exc:
        st.error(
            f"**Model artifacts are missing:** {exc}\n\n"
            "Run `python run.py --train` (or `python -m src.train`) from the project root to train and serialize the models."
        )
        st.stop()
    raw_df = load_sample_dataset()

    # Sidebar (air-gapped local SVG badge)
    render_offline_sidebar_brand()
    st.sidebar.title("Navigation")
    menu = st.sidebar.radio(
        "Select Module:",
        [
            "🌾 Live Spectrum Diagnosis & Forecasting",
            "📊 Batch Spectral Analysis",
            "📈 Spectral Signature Explorer",
            "🏆 Model Benchmark Dashboard",
            "📖 Scientific Background & Methodology",
        ],
    )

    model_meta = load_model_metadata() or {}
    clf_acc = model_meta.get("champion_classifier_metrics", {}).get("Test_Accuracy")
    reg_r2 = model_meta.get("champion_regressor_metrics", {}).get("Test_R2")
    acc_str = f"{clf_acc * 100:.2f}%" if isinstance(clf_acc, (int, float)) else "N/A"
    r2_str = f"{reg_r2:.4f}" if isinstance(reg_r2, (int, float)) else "N/A"

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"""
        **Project Information**  
        • **Project:** TerraSpectra  
        • **Target Crop:** Winter Wheat (*Triticum aestivum*)  
        • **Bands:** 151 Bands (400–1000 nm)  
        • **Accuracy:** {acc_str} | **$R^2$:** {r2_str}  
        """
    )

    # Header
    st.markdown('<div class="main-header">TerraSpectra: Hyperspectral Crop Disease Forecasting</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">AI-Powered Precision Agriculture Platform for Pre-Symptomatic Crop Disease Identification & Severity Forecasting</div>',
        unsafe_allow_html=True,
    )

    # -------------------------------------------------------------
    # MODULE 1: LIVE SPECTRUM DIAGNOSIS & FORECASTING
    # -------------------------------------------------------------
    if menu == "🌾 Live Spectrum Diagnosis & Forecasting":
        st.subheader("Single Canopy Spectral Diagnosis")
        st.write(
            "Select a pre-loaded field sample, simulate pathogen stress interactively, or upload a single-sample CSV, JSON, or NPY spectrum to run real-time inference."
        )

        healthy_envelope = (
            compute_healthy_envelope(raw_df, tuple(engine.band_columns))
            if engine.band_columns is not None
            else None
        )

        input_mode = st.radio(
            "Spectrum Input Source:",
            [
                "📂 Preset Benchmark Sample",
                "🧪 Interactive Disease Simulator",
                "📤 Upload Single Spectrum (CSV / JSON / NPY)",
            ],
            horizontal=True,
        )

        spectrum: Optional[np.ndarray] = None
        plot_subtitle = ""

        if input_mode == "📂 Preset Benchmark Sample":
            if raw_df is not None:
                col_sel1, col_sel2 = st.columns([1, 2])
                with col_sel1:
                    class_filter = st.selectbox(
                        "Filter Preset Samples by Class:",
                        ["Healthy", "Stripe_Rust", "Powdery_Mildew", "Leaf_Blight"],
                    )
                with col_sel2:
                    filtered_df = raw_df[raw_df["condition"] == class_filter]
                    sample_options = filtered_df["sample_id"].tolist()
                    selected_sample_id = st.selectbox("Select Sample ID:", sample_options)

                sample_row = raw_df[raw_df["sample_id"] == selected_sample_id].iloc[0]
                spectrum = sample_row[engine.band_columns].values.astype(float)
                actual_cond = sample_row["condition"]
                actual_dsi = sample_row["disease_severity_index"]
                actual_dpi = sample_row.get("dpi", "N/A")
                plot_subtitle = f"Sample: {selected_sample_id} | Actual: {actual_cond} (DSI: {actual_dsi}%, DPI: {actual_dpi})"
            else:
                st.warning("Benchmark dataset not found at `dataset/raw/wheat_hyperspectral_signatures.csv`.")

        elif input_mode == "🧪 Interactive Disease Simulator":
            s_col1, s_col2, s_col3, s_col4 = st.columns([1.2, 1.1, 1.4, 1.1])
            with s_col1:
                sim_condition = st.selectbox(
                    "Simulated Condition:",
                    ["Healthy", "Stripe_Rust", "Powdery_Mildew", "Leaf_Blight"],
                    index=1,
                )
            with s_col2:
                stress_param_mode = st.radio(
                    "Parameterize By:",
                    ["Severity (%)", "DPI (Days)"],
                    horizontal=True,
                )
            with s_col3:
                if sim_condition == "Healthy":
                    sim_severity = 0.0
                    sim_dpi = 0
                    st.slider(
                        "Simulated Severity (DSI %):",
                        min_value=0.0,
                        max_value=95.0,
                        value=0.0,
                        disabled=True,
                    )
                elif stress_param_mode == "Severity (%)":
                    sim_dsi_pct = st.slider(
                        "Simulated Severity (DSI %):",
                        min_value=4.0,
                        max_value=95.0,
                        value=18.0,
                        step=1.0,
                    )
                    sim_severity = sim_dsi_pct / 100.0
                    sim_dpi = max(1, min(14, round((sim_severity / 0.85) * 14)))
                else:
                    sim_dpi = st.slider(
                        "Days Post-Inoculation (DPI):",
                        min_value=1,
                        max_value=14,
                        value=4,
                        step=1,
                    )
                    sim_severity = float(np.clip((sim_dpi / 14.0) * 0.85, 0.04, 0.95))
            with s_col4:
                extra_noise = st.slider(
                    "Extra Sensor Noise (σ):",
                    min_value=0.0,
                    max_value=0.030,
                    value=0.0,
                    step=0.002,
                    format="%.3f",
                )
                sim_seed = int(
                    st.number_input("Random Seed:", min_value=0, max_value=99999, value=42, step=1)
                )

            spectrum = simulate_canopy_spectrum(
                engine.wavelengths,
                condition=sim_condition,
                severity=sim_severity,
                extra_noise_std=extra_noise,
                seed=sim_seed,
            )
            plot_subtitle = (
                f"Simulated: {sim_condition.replace('_', ' ')} | "
                f"Target Severity: {sim_severity * 100:.1f}% (~DPI {sim_dpi}, Noise σ+: {extra_noise:.3f})"
            )

            sim_export = {"sample_id": f"SIM_{sim_condition.upper()}_{sim_seed}", "simulated_condition": sim_condition}
            sim_export.update({col: round(float(val), 5) for col, val in zip(engine.band_columns, spectrum)})
            sim_csv = pd.DataFrame([sim_export]).to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Simulated Spectrum (CSV)",
                data=sim_csv,
                file_name=f"simulated_{sim_condition.lower()}_spectrum.csv",
                mime="text/csv",
            )

        else:  # Upload Single Spectrum (CSV / JSON / NPY)
            with st.expander("Accepted Sensor Formats (CSV / JSON / NPY + Auto-Resampling & Scaling)"):
                st.markdown(
                    """
                    - **Wide CSV:** Contains `band_<wl>` columns on any VNIR grid (e.g. 2 nm, 4 nm, or 5 nm steps from 400–1000 nm).
                    - **Tall CSV:** Contains `wavelength` and `reflectance` columns across VNIR (auto-resampled onto the calibrated 4 nm grid).
                    - **JSON:** Float array, `band_<wl>` object, or `reflectance` / `reflectance_values` object (optional `wavelengths_nm`).
                    - **NumPy (`.npy`):** 1D, 2D, or 3D cube array; if band count differs from 151, specify the sensor's wavelength range below.
                    """
                )

            ad_col1, ad_col2, ad_col3 = st.columns([1.4, 1.0, 1.0])
            with ad_col1:
                single_scale_label = st.selectbox(
                    "Reflectance Scale:",
                    list(SCALE_MODE_OPTIONS.keys()),
                    key="single_scale_mode",
                )
            with ad_col2:
                single_wl_min = st.number_input("Grid Min (nm, if headerless)", value=400.0, step=10.0, key="single_wl_min")
            with ad_col3:
                single_wl_max = st.number_input("Grid Max (nm, if headerless)", value=1000.0, step=10.0, key="single_wl_max")

            uploaded_single = st.file_uploader(
                "Upload Single-Sample Spectrum (.csv, .json, or .npy)",
                type=["csv", "json", "npy"],
                key="single_spectrum_uploader",
            )
            if uploaded_single is not None:
                try:
                    parsed_df, adapter_info = parse_uploaded_single_spectrum(
                        uploaded_single.getvalue(),
                        uploaded_single.name,
                        engine.band_columns,
                        engine.wavelengths,
                        reflectance_scale=SCALE_MODE_OPTIONS[single_scale_label],
                        custom_wl_bounds=(float(single_wl_min), float(single_wl_max)),
                    )
                except ValueError as exc:
                    st.error(f"Upload validation error: {exc}")
                else:
                    if adapter_info["resampled"] or adapter_info["scale_factor_applied"] != 1.0:
                        st.caption(
                            f"Sensor Adapter: {adapter_info['source_format'].upper()} | "
                            f"{adapter_info['source_bands']} -> {adapter_info['target_bands']} bands "
                            f"({'resampled' if adapter_info['resampled'] else 'native grid'}) | "
                            f"Scale ÷{adapter_info['scale_factor_applied']:g}"
                        )
                    if len(parsed_df) > 1:
                        selected_idx = st.selectbox(
                            "Multiple spectra detected — select sample to inspect:",
                            options=list(range(len(parsed_df))),
                            format_func=lambda idx: parsed_df.iloc[idx]["sample_label"],
                        )
                    else:
                        selected_idx = 0

                    chosen_row = parsed_df.iloc[selected_idx]
                    spectrum = chosen_row[engine.band_columns].to_numpy(dtype=np.float64)
                    plot_subtitle = f"Uploaded Sample: {chosen_row['sample_label']}"
            else:
                st.info("Upload a `.csv`, `.json`, or `.npy` spectrum file above to diagnose a custom canopy measurement.")

        if spectrum is not None:
            try:
                result = engine.predict_single_spectrum(spectrum)
            except ValueError as exc:
                st.error(f"Spectrum validation error: {exc}")
            else:
                st.markdown("---")
                # Metric cards banner
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    pred_cond = result["predicted_condition"]
                    st.metric("Predicted Condition", pred_cond.replace("_", " "))
                with m2:
                    conf = result["confidence_score"] * 100.0
                    st.metric(
                        "Classification Confidence",
                        f"{conf:.1f}%",
                        delta=result["review_status"],
                        delta_color="inverse" if result["uncertainty_flag"] else "normal",
                    )
                with m3:
                    dsi = result["predicted_disease_severity_index"]
                    st.metric("Forecasted DSI (%)", f"{dsi:.2f}%")
                with m4:
                    risk = result["pre_symptomatic_risk_level"]
                    risk_class = f"risk-badge-{risk.lower()}"
                    st.markdown(f"**Risk Level:**<br><span class='{risk_class}'>{risk} Risk</span>", unsafe_allow_html=True)

                # Diagnostic guidance & uncertainty alerts
                st.markdown("<br>", unsafe_allow_html=True)
                if result["uncertainty_flag"]:
                    st.warning(
                        f"⚠️ **{result['review_status']}:** {result['uncertainty_reason']}. "
                        "Verify canopy conditions via manual field scouting before intervention."
                    )

                if risk == "Low":
                    st.success(f"**Agronomic Assessment ({result['disease_stage']}):** {result['agronomic_recommendation']}")
                elif risk == "Moderate":
                    st.warning(f"**Agronomic Assessment ({result['disease_stage']}):** {result['agronomic_recommendation']}")
                else:
                    st.error(f"**Agronomic Assessment ({result['disease_stage']}):** {result['agronomic_recommendation']}")

                # Spectral Curve Plot & Biophysical Indicators
                c_plot, c_vi = st.columns([1.5, 1])
                with c_plot:
                    st.markdown("#### Hyperspectral Reflectance Profile")
                    show_healthy_overlay = st.checkbox(
                        "Overlay Healthy Baseline (Mean ± 1 SD)",
                        value=True,
                        disabled=healthy_envelope is None,
                    )

                    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
                    wl = np.array(result["wavelengths_nm"])

                    if show_healthy_overlay and healthy_envelope is not None:
                        h_mean, h_std = healthy_envelope
                        ax.plot(
                            wl,
                            h_mean,
                            color="#2e7d32",
                            linestyle="--",
                            linewidth=1.6,
                            label="Healthy Mean",
                        )
                        ax.fill_between(
                            wl,
                            np.clip(h_mean - h_std, 0.0, 1.0),
                            np.clip(h_mean + h_std, 0.0, 1.0),
                            color="#66bb6a",
                            alpha=0.22,
                            label="Healthy ±1 SD",
                        )

                    ax.plot(wl, spectrum, color="#0d47a1", linewidth=2.4, label="Input Canopy Spectrum")

                    # Highlight bands
                    re_pos = result["vegetation_indices"]["red_edge_pos"]
                    ax.axvline(re_pos, color="#e65100", linestyle=":", linewidth=1.6, label=f"Red Edge (λre = {re_pos:.0f} nm)")
                    ax.axvspan(650, 680, color="#f44336", alpha=0.08, label="Chlorophyll Abs")
                    ax.axvspan(700, 750, color="#ff9800", alpha=0.08, label="Red Edge Slope")
                    ax.axvspan(940, 990, color="#00bcd4", alpha=0.08, label="Water Dip (970 nm)")

                    y_upper = min(1.05, max(0.75, float(np.max(spectrum)) + 0.08))
                    ax.set_title(plot_subtitle, fontsize=10, fontweight="bold")
                    ax.set_xlabel("Wavelength (nm)", fontsize=9, fontweight="bold")
                    ax.set_ylabel("Reflectance (0.0 - 1.0)", fontsize=9, fontweight="bold")
                    ax.set_ylim(0.0, y_upper)
                    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.88, ncol=2)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                with c_vi:
                    st.markdown("#### Biophysical Vegetative Indices (All 9)")
                    vis = result["vegetation_indices"]
                    vi_df = pd.DataFrame([
                        {"Index": "NDVI (Vigor)", "Value": f"{vis['vi_ndvi']:.4f}", "Reference": "> 0.65 Healthy"},
                        {"Index": "RENDVI (Red Edge)", "Value": f"{vis['vi_rendvi']:.4f}", "Reference": "Early Chlorophyll Stress"},
                        {"Index": "PRI (Photochemical)", "Value": f"{vis['vi_pri']:.4f}", "Reference": "Photosynthetic Efficiency"},
                        {"Index": "WI (Water Index)", "Value": f"{vis['vi_wi']:.4f}", "Reference": "Tissue Hydration"},
                        {"Index": "ARI (Anthocyanin)", "Value": f"{vis['vi_ari']:.4f}", "Reference": "Secondary Defense"},
                        {"Index": "PSRI (Senescence)", "Value": f"{vis['vi_psri']:.4f}", "Reference": "Carotenoid / Chlorophyll"},
                        {"Index": "MCARI (Chlorophyll Abs)", "Value": f"{vis['vi_mcari']:.4f}", "Reference": "Pigment Concentration"},
                        {"Index": "Red Edge λre", "Value": f"{vis['red_edge_pos']:.1f} nm", "Reference": "715-720 nm (Blue shift in disease)"},
                        {"Index": "Red Edge Amp (dR/dλ)", "Value": f"{vis['red_edge_amp']:.4f}", "Reference": "Peak Inflection Slope"},
                    ])
                    st.table(vi_df)

                    st.markdown("#### Class Probabilities")
                    prob_data = pd.DataFrame(list(result["class_probabilities"].items()), columns=["Disease", "Probability"])
                    st.bar_chart(prob_data.set_index("Disease"))

                # Spectral Explainability & Band Attribution Panel
                expl = result.get("explanation")
                if expl:
                    st.markdown("---")
                    st.markdown("#### 🔍 Spectral Explainability & Band Attribution")
                    st.info(expl["biophysical_summary"])

                    ex_col1, ex_col2 = st.columns([1.3, 1.0])
                    with ex_col1:
                        res_data = expl["spectral_residual"]
                        if res_data.get("available"):
                            z_arr = np.array(res_data["z_score"], dtype=float)
                            res_wl = np.array(res_data["wavelengths_nm"], dtype=float)
                            fig_res, ax_res = plt.subplots(figsize=(8, 4.0), dpi=180)
                            ax_res.axhspan(-2.0, 2.0, color="#c8e6c9", alpha=0.35, label="Healthy ±2 SD Zone")
                            ax_res.axhline(0.0, color="#2e7d32", linestyle="--", linewidth=1.1)
                            ax_res.plot(res_wl, z_arr, color="#1565c0", linewidth=2.0, label="Sample Residual Z-Score")
                            ax_res.fill_between(res_wl, 0.0, z_arr, where=(z_arr >= 0), color="#ef5350", alpha=0.18)
                            ax_res.fill_between(res_wl, 0.0, z_arr, where=(z_arr < 0), color="#42a5f5", alpha=0.18)

                            diag_bands = expl.get("diagnostic_bands", [])
                            if diag_bands:
                                d_wls = [b["wavelength_nm"] for b in diag_bands]
                                d_zs = [b["z_score"] for b in diag_bands]
                                ax_res.scatter(d_wls, d_zs, color="#e65100", s=45, zorder=5, label="Top Diagnostic Bands")

                            ax_res.set_title("Spectral Residual vs. Healthy Baseline: (Sample - Mean) / SD", fontsize=9.5, fontweight="bold")
                            ax_res.set_xlabel("Wavelength (nm)", fontsize=9, fontweight="bold")
                            ax_res.set_ylabel("Standardized Residual (z)", fontsize=9, fontweight="bold")
                            ax_res.set_xlim(res_wl[0], res_wl[-1])
                            ax_res.legend(loc="best", fontsize=8, framealpha=0.88)
                            plt.tight_layout()
                            st.pyplot(fig_res)
                            plt.close(fig_res)
                        else:
                            st.caption("Healthy baseline statistics unavailable in serialized extractor; retrain via `src/train.py`.")

                        if expl.get("diagnostic_bands"):
                            st.markdown("**Top Diagnostic Wavelengths (Sample Readings)**")
                            diag_df = pd.DataFrame(expl["diagnostic_bands"]).rename(
                                columns={
                                    "wavelength_nm": "Wavelength (nm)",
                                    "reflectance": "Reflectance",
                                    "z_score": "Z-Score vs Healthy",
                                }
                            )
                            st.dataframe(diag_df, use_container_width=True, hide_index=True)

                    with ex_col2:
                        top_feats = expl.get("top_features", [])
                        if top_feats:
                            st.markdown("**Local Feature Attribution (ΔP vs. Healthy Baseline)**")
                            rev_feats = list(reversed(top_feats))
                            f_names = [f["feature"] for f in rev_feats]
                            f_impacts = [f["prob_impact"] for f in rev_feats]
                            f_colors = ["#2e7d32" if v >= 0 else "#c62828" for v in f_impacts]

                            fig_attr, ax_attr = plt.subplots(figsize=(6.2, 4.0), dpi=180)
                            ax_attr.barh(f_names, f_impacts, color=f_colors, alpha=0.88)
                            ax_attr.axvline(0.0, color="#455a64", linestyle="--", linewidth=1.0)
                            ax_attr.set_title(f"Drivers of '{result['predicted_condition'].replace('_', ' ')}' Probability", fontsize=9.5, fontweight="bold")
                            ax_attr.set_xlabel("Probability Contribution (ΔP)", fontsize=9, fontweight="bold")
                            plt.tight_layout()
                            st.pyplot(fig_attr)
                            plt.close(fig_attr)

                        regions = res_data.get("regions", []) if res_data.get("available") else []
                        if regions:
                            st.markdown("**Biophysical Region Anomalies**")
                            reg_df = pd.DataFrame(regions).rename(
                                columns={
                                    "region": "Spectral Region",
                                    "mean_delta": "Mean ΔR",
                                    "mean_z_score": "Mean Z",
                                    "max_abs_z": "Max |Z|",
                                }
                            )
                            st.dataframe(reg_df, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------
    # MODULE 2: BATCH SPECTRAL ANALYSIS
    # -------------------------------------------------------------
    elif menu == "📊 Batch Spectral Analysis":
        st.subheader("Batch Multi-Sensor Hyperspectral Processing")
        st.write(
            "Upload a `.csv` (any VNIR `band_<wl>` spacing), NumPy `.npy` matrix/cube, or ENVI `.hdr` + binary data pair "
            "(`.img`/`.bil`/`.bsq`/`.bip`/`.dat`/`.raw`) for unit normalization, resampling, and resilient triage."
        )

        b_col1, b_col2, b_col3 = st.columns([1.4, 1.0, 1.0])
        with b_col1:
            batch_scale_label = st.selectbox(
                "Reflectance Scale Mode:",
                list(SCALE_MODE_OPTIONS.keys()),
                key="batch_scale_mode",
            )
        with b_col2:
            batch_wl_min = st.number_input("NPY Min (nm, if headerless)", value=400.0, step=10.0, key="batch_wl_min")
        with b_col3:
            batch_wl_max = st.number_input("NPY Max (nm, if headerless)", value=1000.0, step=10.0, key="batch_wl_max")

        uploaded_files = st.file_uploader(
            "Upload Hyperspectral File(s) (.csv, .npy, or ENVI .hdr + binary)",
            type=["csv", "npy", "hdr", "img", "bil", "bsq", "bip", "dat", "raw"],
            accept_multiple_files=True,
            key="batch_multi_uploader",
        )
        if uploaded_files:
            try:
                batch_df, ingest_meta = parse_uploaded_batch_files(
                    uploaded_files,
                    engine.wavelengths,
                    reflectance_scale=SCALE_MODE_OPTIONS[batch_scale_label],
                    custom_wl_bounds=(float(batch_wl_min), float(batch_wl_max)),
                )
            except (ValueError, TypeError, ImportError) as exc:
                st.error(f"Batch ingestion error: {exc}")
            else:
                st.write(
                    f"Loaded **{len(batch_df)}** record(s) from `{ingest_meta['source_format'].upper()}` "
                    f"({ingest_meta['source_bands']} → {ingest_meta['target_bands']} bands"
                    f"{', resampled' if ingest_meta.get('resampled') else ''})."
                )
                try:
                    with st.spinner("Processing batch inference..."):
                        scale_arg = "unit" if ingest_meta.get("already_scaled") else SCALE_MODE_OPTIONS[batch_scale_label]
                        results_df = engine.predict_batch(batch_df, reflectance_scale=scale_arg)
                except (ValueError, TypeError) as exc:
                    st.error(f"Batch validation error: {exc}")
                else:
                    render_batch_results(
                        results_df,
                        download_filename="terraspectra_batch_predictions.csv",
                        key_prefix="uploaded_batch",
                    )
        else:
            st.info("No file uploaded. You can test batch processing using a sample batch from the benchmark dataset:")
            if st.button("Process Benchmark Sample Batch (50 Samples)"):
                if RAW_DATA_PATH.exists():
                    sample_batch = pd.read_csv(RAW_DATA_PATH).sample(50, random_state=42)
                    st.session_state["demo_batch_results"] = engine.predict_batch(sample_batch)
                else:
                    st.warning("Benchmark dataset not found at `dataset/raw/wheat_hyperspectral_signatures.csv`.")

            if "demo_batch_results" in st.session_state:
                render_batch_results(
                    st.session_state["demo_batch_results"],
                    download_filename="terraspectra_benchmark_50_predictions.csv",
                    key_prefix="demo_batch",
                )

    # -------------------------------------------------------------
    # MODULE 3: SPECTRAL SIGNATURE EXPLORER
    # -------------------------------------------------------------
    elif menu == "📈 Spectral Signature Explorer":
        st.subheader("Interactive Phenotypic Spectral Signatures & Red Edge Dynamics")
        st.write(
            "Interactively filter disease classes, severity risk stages, spectral derivatives, and VNIR wavelength windows."
        )

        if raw_df is not None:
            e_col1, e_col2 = st.columns([1.2, 1.2])
            with e_col1:
                grouping_mode = st.radio(
                    "Exploration Mode:",
                    ["Compare Disease Classes", "Track Severity Progression (by Risk Stage)"],
                    horizontal=True,
                )
            with e_col2:
                deriv_mode = st.selectbox(
                    "Signal / Derivative Order:",
                    [
                        "Raw Reflectance",
                        "SG Smoothed Reflectance (w=11, p=2)",
                        "1st Spectral Derivative (dR/dλ)",
                        "2nd Spectral Derivative (d²R/dλ²)",
                    ],
                )

            f_col1, f_col2, f_col3 = st.columns([1.4, 1.2, 1.2])
            with f_col1:
                if grouping_mode == "Compare Disease Classes":
                    selected_classes = st.multiselect(
                        "Disease Classes:",
                        options=["Healthy", "Stripe_Rust", "Powdery_Mildew", "Leaf_Blight"],
                        default=["Healthy", "Stripe_Rust", "Powdery_Mildew", "Leaf_Blight"],
                    )
                else:
                    prog_class = st.selectbox(
                        "Disease Class for Progression:",
                        options=["Stripe_Rust", "Powdery_Mildew", "Leaf_Blight"],
                    )
            with f_col2:
                selected_stages = st.multiselect(
                    "Risk Stages:",
                    options=["Low", "Moderate", "High", "Critical"],
                    default=["Low", "Moderate", "High", "Critical"],
                )
            with f_col3:
                spectral_window = st.selectbox(
                    "Spectral Window:",
                    [
                        "Full VNIR (400–1000 nm)",
                        "Visible Pigments (400–700 nm)",
                        "Red Edge Transition (680–760 nm)",
                        "Near-Infrared Plateau (750–900 nm)",
                        "Water Absorption Band (900–1000 nm)",
                    ],
                )

            show_std_band = st.checkbox("Show ±1 SD Envelope", value=True)

            window_bounds = {
                "Full VNIR (400–1000 nm)": (400, 1000),
                "Visible Pigments (400–700 nm)": (400, 700),
                "Red Edge Transition (680–760 nm)": (680, 760),
                "Near-Infrared Plateau (750–900 nm)": (750, 900),
                "Water Absorption Band (900–1000 nm)": (900, 1000),
            }[spectral_window]

            wl = engine.wavelengths
            band_cols = engine.band_columns
            win_mask = (wl >= window_bounds[0]) & (wl <= window_bounds[1])
            wl_win = wl[win_mask]

            def _transform_curves(spectra_2d: np.ndarray) -> np.ndarray:
                if deriv_mode == "SG Smoothed Reflectance (w=11, p=2)":
                    return savitzky_golay_smooth(spectra_2d, window_length=11, polyorder=2, deriv=0)
                if deriv_mode == "1st Spectral Derivative (dR/dλ)":
                    return savitzky_golay_smooth(spectra_2d, window_length=11, polyorder=2, deriv=1)
                if deriv_mode == "2nd Spectral Derivative (d²R/dλ²)":
                    return savitzky_golay_smooth(spectra_2d, window_length=11, polyorder=2, deriv=2)
                return spectra_2d

            fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)
            plotted_any = False

            if grouping_mode == "Compare Disease Classes":
                class_colors = {
                    "Healthy": "#2e7d32",
                    "Stripe_Rust": "#f57f17",
                    "Powdery_Mildew": "#7b1fa2",
                    "Leaf_Blight": "#c62828",
                }
                for cond in selected_classes:
                    sub = raw_df[
                        (raw_df["condition"] == cond)
                        & (raw_df["pre_symptomatic_risk"].isin(selected_stages))
                    ]
                    if sub.empty:
                        continue
                    proc = _transform_curves(sub[band_cols].to_numpy(dtype=np.float64))[:, win_mask]
                    mean_c = np.mean(proc, axis=0)
                    std_c = np.std(proc, axis=0)
                    color = class_colors.get(cond, "#333333")
                    label = f"{cond.replace('_', ' ')} (n={len(sub)})"
                    if "1st Spectral Derivative" in deriv_mode and (wl_win[0] <= 740 and wl_win[-1] >= 690):
                        peak_wl = wl_win[int(np.argmax(mean_c))]
                        label = f"{label} | Peak: {peak_wl} nm"
                        ax.scatter([peak_wl], [np.max(mean_c)], color=color, s=45, zorder=5)
                    ax.plot(wl_win, mean_c, color=color, linewidth=2.2, label=label)
                    if show_std_band:
                        ax.fill_between(wl_win, mean_c - std_c, mean_c + std_c, color=color, alpha=0.14)
                    plotted_any = True
            else:
                stage_colors = {
                    "Low": "#43a047",
                    "Moderate": "#f57f17",
                    "High": "#e65100",
                    "Critical": "#b71c1c",
                }
                # Reference healthy baseline curve
                healthy_sub = raw_df[raw_df["condition"] == "Healthy"]
                if not healthy_sub.empty:
                    h_proc = _transform_curves(healthy_sub[band_cols].to_numpy(dtype=np.float64))[:, win_mask]
                    ax.plot(
                        wl_win,
                        np.mean(h_proc, axis=0),
                        color="#1b5e20",
                        linestyle="--",
                        linewidth=1.8,
                        label=f"Healthy Baseline (n={len(healthy_sub)})",
                    )
                    plotted_any = True

                for stage in selected_stages:
                    sub = raw_df[
                        (raw_df["condition"] == prog_class)
                        & (raw_df["pre_symptomatic_risk"] == stage)
                    ]
                    if sub.empty:
                        continue
                    proc = _transform_curves(sub[band_cols].to_numpy(dtype=np.float64))[:, win_mask]
                    mean_c = np.mean(proc, axis=0)
                    std_c = np.std(proc, axis=0)
                    color = stage_colors.get(stage, "#333333")
                    label = f"{prog_class.replace('_', ' ')} — {stage} (n={len(sub)})"
                    if "1st Spectral Derivative" in deriv_mode and (wl_win[0] <= 740 and wl_win[-1] >= 690):
                        peak_wl = wl_win[int(np.argmax(mean_c))]
                        label = f"{label} | Peak: {peak_wl} nm"
                        ax.scatter([peak_wl], [np.max(mean_c)], color=color, s=45, zorder=5)
                    ax.plot(wl_win, mean_c, color=color, linewidth=2.2, label=label)
                    if show_std_band:
                        ax.fill_between(wl_win, mean_c - std_c, mean_c + std_c, color=color, alpha=0.12)
                    plotted_any = True

            if plotted_any:
                for z_lo, z_hi, z_color, z_label in [
                    (400, 500, "#2196f3", "Blue Chl"),
                    (650, 680, "#f44336", "Red Chl"),
                    (700, 740, "#ff9800", "Red Edge"),
                    (940, 990, "#00bcd4", "Water 970 nm"),
                ]:
                    if window_bounds[0] <= z_hi and window_bounds[1] >= z_lo:
                        ax.axvspan(max(z_lo, window_bounds[0]), min(z_hi, window_bounds[1]), color=z_color, alpha=0.07)

                y_label_map = {
                    "Raw Reflectance": "Reflectance (0.0 - 1.0)",
                    "SG Smoothed Reflectance (w=11, p=2)": "Smoothed Reflectance (0.0 - 1.0)",
                    "1st Spectral Derivative (dR/dλ)": "First Derivative (dR/dλ)",
                    "2nd Spectral Derivative (d²R/dλ²)": "Second Derivative (d²R/dλ²)",
                }
                ax.set_title(f"{deriv_mode} — {spectral_window}", fontsize=11, fontweight="bold")
                ax.set_xlabel("Wavelength (nm)", fontsize=10, fontweight="bold")
                ax.set_ylabel(y_label_map[deriv_mode], fontsize=10, fontweight="bold")
                ax.set_xlim(window_bounds[0], window_bounds[1])
                ax.legend(loc="best", fontsize=8, framealpha=0.9)
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.info("No samples match the current Class / Risk Stage filter selection.")
            plt.close(fig)
        else:
            st.warning("Benchmark dataset not found at `dataset/raw/wheat_hyperspectral_signatures.csv`.")

        with st.expander("Reference Static Diagnostic Figures (Generated by src/evaluate.py)"):
            fig_mean = FIGURES_DIR / "mean_spectral_signatures.png"
            fig_re = FIGURES_DIR / "red_edge_derivative_shift.png"
            c1, c2 = st.columns(2)
            with c1:
                if fig_mean.exists():
                    st.image(str(fig_mean), caption="Figure 1: Mean Hyperspectral Reflectance Signatures (±1 Std Dev)", use_container_width=True)
                else:
                    st.warning("Figure not generated yet. Run 'src/evaluate.py' to generate figures.")
            with c2:
                if fig_re.exists():
                    st.image(str(fig_re), caption="Figure 2: Red Edge First Derivative (Blue-shift Inflection Point)", use_container_width=True)
                else:
                    st.warning("Figure not generated yet. Run 'src/evaluate.py' to generate figures.")

        st.markdown(
            """
            ### Physical Interpretation of Spectral Profiles:
            1. **Visible Spectrum (400–700 nm):** Driven by photosynthetic pigments. Chlorophyll-a/b strongly absorbs red (670 nm) and blue (450 nm). Stripe Rust destroys chlorophyll, dramatically increasing red reflectance. Powdery Mildew coats the surface with white mycelia, increasing diffuse reflection uniformly.
            2. **Red Edge (700–750 nm):** The boundary between pigment absorption and cellular scattering. The inflection point ($\lambda_{re}$) shifts from 718 nm down to 700–705 nm during early stress ("blue shift"), providing a pre-symptomatic warning.
            3. **Near-Infrared (750–900 nm):** Driven by internal spongy mesophyll cell structure. Leaf Blight collapses mesophyll walls, causing a massive decline in NIR reflectance.
            4. **Water Band (970 nm):** Reflects tissue hydration. Pathogen-induced cellular rupture accelerates desiccation, deepening the 970 nm absorption trough.
            """
        )

    # -------------------------------------------------------------
    # MODULE 4: MODEL BENCHMARK DASHBOARD
    # -------------------------------------------------------------
    elif menu == "🏆 Model Benchmark Dashboard":
        st.subheader("Model Evaluation & Diagnostic Benchmarks")
        st.write("Comprehensive benchmarking across 6 classification model configurations and 2 disease severity regressors.")

        if MODEL_METADATA_PATH.exists():
            with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)

            st.markdown("#### Classifier Benchmark (5-Fold Stratified Cross-Validation)")
            clf_df = pd.DataFrame(meta["all_classifiers_benchmark"])
            clf_fmt = {
                "CV_F1_Mean": "{:.4f}",
                "CV_F1_Std": "{:.4f}",
                "Test_Accuracy": "{:.4f}",
                "Test_F1_Macro": "{:.4f}",
                "Test_LogLoss": "{:.4f}",
                "Early_DPI_1_4_Detection_Recall": "{:.4f}",
                "Train_Time_Sec": "{:.3f}s",
            }
            st.dataframe(
                clf_df.style.format({k: v for k, v in clf_fmt.items() if k in clf_df.columns}),
                use_container_width=True,
            )

            hgb_tuning = meta.get("hgb_tuning_summary")
            if hgb_tuning:
                st.caption(
                    f"HistGradientBoosting RandomizedSearchCV Best CV F1: **{hgb_tuning['cv_best_f1_macro']:.4f}** | "
                    f"Calibration: `{hgb_tuning['calibration_method']}` | Params: `{hgb_tuning['best_params']}`"
                )

            st.markdown("#### Disease Severity Regressor Benchmark (DSI %)")
            reg_df = pd.DataFrame(meta["all_regressors_benchmark"])
            reg_fmt = {
                "CV_MAE_Mean": "{:.2f}%",
                "CV_MAE_Std": "{:.2f}%",
                "CV_RMSE_Mean": "{:.2f}%",
                "CV_R2_Mean": "{:.4f}",
                "CV_R2_Std": "{:.4f}",
                "Test_MAE": "{:.2f}%",
                "Test_RMSE": "{:.2f}%",
                "Test_R2": "{:.4f}",
                "Train_Time_Sec": "{:.3f}s",
            }
            st.dataframe(
                reg_df.style.format({k: v for k, v in reg_fmt.items() if k in reg_df.columns}),
                use_container_width=True,
            )

        c1, c2 = st.columns(2)
        with c1:
            fig_cm = FIGURES_DIR / "confusion_matrix_best_model.png"
            if fig_cm.exists():
                st.image(str(fig_cm), caption="Figure 3: Confusion Matrix of Champion Classifier", use_container_width=True)
        with c2:
            fig_roc = FIGURES_DIR / "roc_curves.png"
            if fig_roc.exists():
                st.image(str(fig_roc), caption="Figure 4: Multi-Class ROC Curves", use_container_width=True)

        fig_dsi = FIGURES_DIR / "dsi_actual_vs_predicted.png"
        if fig_dsi.exists():
            st.image(str(fig_dsi), caption="Figure 5: Disease Severity Index Actual vs Predicted Parity Plot", use_container_width=True)

        eval_data: Dict[str, Any] = {}
        if EVALUATION_RESULTS_PATH.exists():
            with open(EVALUATION_RESULTS_PATH, "r", encoding="utf-8") as f:
                eval_data = json.load(f)

        st.markdown("#### Global Permutation Feature Importance")
        col_fi1, col_fi2 = st.columns([1.3, 1.0])
        with col_fi1:
            fig_fi = FIGURES_DIR / "feature_importance_classifier.png"
            if fig_fi.exists():
                st.image(str(fig_fi), caption="Figure 6: Global Permutation Feature Importance (Classifier)", use_container_width=True)
            else:
                st.info("Run `python -m src.evaluate` to generate permutation feature importance.")
        with col_fi2:
            perm_clf = eval_data.get("permutation_importance_classifier", [])
            if perm_clf:
                perm_df = pd.DataFrame(perm_clf[:10]).rename(
                    columns={
                        "feature": "Feature",
                        "importance_mean": "F1 Drop (Mean)",
                        "importance_std": "Std Dev",
                    }
                )
                st.dataframe(perm_df, use_container_width=True, hide_index=True)

        # Stratified Early-Stage (DPI 1-4) Performance
        stage_metrics = eval_data.get("stage_stratified_metrics", [])
        if stage_metrics:
            st.markdown("#### Lifecycle Stage Stratified Performance (Pre-Symptomatic DPI 1–4 Focus)")
            stage_df = pd.DataFrame(stage_metrics).rename(
                columns={
                    "stage": "Infection Stage",
                    "samples": "Test Samples",
                    "exact_pathogen_accuracy": "Pathogen Accuracy",
                    "detection_or_specificity": "Detection / Specificity",
                    "detection_metric_label": "Metric Definition",
                }
            )
            st.dataframe(
                stage_df.style.format({"Pathogen Accuracy": "{:.2%}", "Detection / Specificity": "{:.2%}"}),
                use_container_width=True,
                hide_index=True,
            )

        # 151-Band HSI vs 3-Band RGB Ablation Study
        rgb_comp = eval_data.get("rgb_ablation_comparison", {})
        if rgb_comp:
            st.markdown("#### Hyperspectral (151-Band) vs. Broadband RGB (3-Band) Ablation Study")
            r1, r2, r3, r4 = st.columns(4)
            with r1:
                st.metric("HSI Macro F1", f"{rgb_comp['hsi_f1_macro'] * 100:.2f}%", delta=f"+{rgb_comp['f1_macro_gain'] * 100:.1f} pp vs RGB")
            with r2:
                st.metric("RGB Best Macro F1", f"{rgb_comp['rgb_f1_macro'] * 100:.2f}%", delta=rgb_comp.get("best_rgb_model", "RGB"), delta_color="off")
            with r3:
                st.metric(
                    "HSI DPI 1–4 Early Recall",
                    f"{rgb_comp['hsi_dpi_1_4_detection_recall'] * 100:.1f}%",
                    delta=f"+{rgb_comp['early_detection_recall_gain'] * 100:.1f} pp vs RGB",
                )
            with r4:
                st.metric("RGB DPI 1–4 Early Recall", f"{rgb_comp['rgb_dpi_1_4_detection_recall'] * 100:.1f}%")

            rc1, rc2 = st.columns(2)
            with rc1:
                fig_rgb_cmp = FIGURES_DIR / "rgb_experiment" / "hsi_vs_rgb_comparison.png"
                if fig_rgb_cmp.exists():
                    st.image(str(fig_rgb_cmp), caption="Figure 7: 151-Band HSI vs 3-Band RGB Ablation", use_container_width=True)
            with rc2:
                fig_rgb_cm = FIGURES_DIR / "rgb_experiment" / "rgb_confusion_matrix.png"
                if fig_rgb_cm.exists():
                    st.image(str(fig_rgb_cm), caption="Figure 8: 3-Band RGB Baseline Confusion Matrix", use_container_width=True)

    # -------------------------------------------------------------
    # MODULE 5: SCIENTIFIC BACKGROUND & METHODOLOGY
    # -------------------------------------------------------------
    elif menu == "📖 Scientific Background & Methodology":
        st.subheader("Scientific Background & Radiative Transfer Principles")
        st.markdown(
            """
            ### Precision Agriculture & Spectroscopy
            Conventional agricultural disease diagnosis relies either on visual field inspection or 3-band RGB imaging. However, both only capture macroscopic necrosis after significant irreversible damage has occurred.

            **Hyperspectral Imaging (HSI)** records continuous narrow contiguous wavelength bands. By parsing the biophysical interactions between light and cellular plant tissue, TerraSpectra achieves:
            - **Early Detection:** Identifies spectral shifts 3–7 days before visible symptoms emerge.
            - **Quantitative Progression:** Models continuous Disease Severity Index (DSI %) rather than coarse binary buckets.
            - **Actionable Risk Rating:** Connects model outputs directly to 4 agronomic intervention stages (Low, Moderate, High, Critical).

            ---
            ### Preprocessing & Chemometric Techniques
            - **Savitzky-Golay (SG) Filtering:** Smooths instrument noise while preserving narrow physiological absorption peaks.
            - **First Spectral Derivative ($dR/d\lambda$):** Isolates the Red Edge inflection point ($\lambda_{re}$) and removes additive baseline shifts.
            - **Standard Normal Variate (SNV):** Eliminates light scattering variations caused by surface morphology.
            - **Leakage-Free Standard Normalization:** All scalers and transformers are fitted solely on $D_{train}$.

            ---
            ### Target Crops & Pathogens
            - **Wheat (*Triticum aestivum* L.)**
            - **Stripe Rust (*Puccinia striiformis* f. sp. *tritici*)**
            - **Powdery Mildew (*Blumeria graminis* f. sp. *tritici*)**
            - **Leaf Blight (*Bipolaris sorokiniana* / *Fusarium*)**
            """
        )


if __name__ == "__main__":
    main()

