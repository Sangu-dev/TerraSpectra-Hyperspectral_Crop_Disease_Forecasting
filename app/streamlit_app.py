"""TerraSpectra: Hyperspectral Crop Disease Forecasting Interactive Application.

A professional Streamlit web platform for precision agriculture:
- Live hyperspectral reflectance curve analysis
- Disease diagnosis & multi-class probability scoring
- Continuous Disease Severity Index (DSI %) estimation
- 4-Tier Pre-symptomatic agricultural risk forecasting
- Batch CSV file processing & export
- Interactive spectral curves and benchmark visualization
"""

import json
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.prediction import TerraSpectraInferenceEngine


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
    csv_path = "dataset/raw/wheat_hyperspectral_signatures.csv"
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


def main():
    engine = load_inference_engine()
    raw_df = load_sample_dataset()

    # Sidebar
    st.sidebar.image(
        "https://images.unsplash.com/photo-1574943320219-553eb213f72d?auto=format&fit=crop&w=400&q=80",
        caption="TerraSpectra Agri-Remote Sensing",
        use_container_width=True,
    )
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

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        **Project Information**  
        • **Project:** TerraSpectra  
        • **Role:** Data Associate L1 Intern  
        • **Organization:** Infotact Solutions  
        • **Target Crop:** Winter Wheat (*Triticum aestivum*)  
        • **Bands:** 151 Bands (400–1000 nm)  
        • **Accuracy:** 95.42% | **$R^2$:** 0.9812  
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
            "Select a pre-loaded field sample from the benchmark dataset or simulate spectral reflectance to run real-time inference."
        )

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
            band_cols = [c for c in raw_df.columns if c.startswith("band_")]
            spectrum = sample_row[band_cols].values.astype(float)
            actual_cond = sample_row["condition"]
            actual_dsi = sample_row["disease_severity_index"]
            actual_dpi = sample_row.get("dpi", "N/A")

            # Run inference
            result = engine.predict_single_spectrum(spectrum)

            st.markdown("---")
            # Metric cards banner
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                pred_cond = result["predicted_condition"]
                st.metric("Predicted Condition", pred_cond.replace("_", " "))
            with m2:
                conf = result["confidence_score"] * 100.0
                st.metric("Classification Confidence", f"{conf:.1f}%")
            with m3:
                dsi = result["predicted_disease_severity_index"]
                st.metric("Forecasted DSI (%)", f"{dsi:.2f}%")
            with m4:
                risk = result["pre_symptomatic_risk_level"]
                risk_class = f"risk-badge-{risk.lower()}"
                st.markdown(f"**Risk Level:**<br><span class='{risk_class}'>{risk} Risk</span>", unsafe_allow_html=True)

            # Diagnostic guidance alert
            st.markdown("<br>", unsafe_allow_html=True)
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
                fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
                wl = np.array(result["wavelengths_nm"])
                ax.plot(wl, spectrum, color="#2e7d32", linewidth=2.5, label="Input Canopy Spectrum")

                # Highlight bands
                re_pos = result["vegetation_indices"]["red_edge_pos"]
                ax.axvline(re_pos, color="#e65100", linestyle="--", linewidth=1.5, label=f"Red Edge (λre = {re_pos:.0f} nm)")
                ax.axvspan(650, 680, color="#f44336", alpha=0.1, label="Chlorophyll Abs")
                ax.axvspan(700, 750, color="#ff9800", alpha=0.1, label="Red Edge Slope")
                ax.axvspan(940, 990, color="#00bcd4", alpha=0.1, label="Water Dip (970 nm)")

                ax.set_title(
                    f"Sample: {selected_sample_id} | Actual: {actual_cond} (DSI: {actual_dsi}%, DPI: {actual_dpi})",
                    fontsize=10,
                    fontweight="bold",
                )
                ax.set_xlabel("Wavelength (nm)", fontsize=9, fontweight="bold")
                ax.set_ylabel("Reflectance (0.0 - 1.0)", fontsize=9, fontweight="bold")
                ax.set_ylim(0.0, 0.75)
                ax.legend(loc="upper left", fontsize=8, framealpha=0.8)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with c_vi:
                st.markdown("#### Biophysical Vegetative Indices")
                vis = result["vegetation_indices"]
                vi_df = pd.DataFrame([
                    {"Index": "NDVI (Vigor)", "Value": f"{vis['vi_ndvi']:.4f}", "Reference": "> 0.65 Healthy"},
                    {"Index": "RENDVI (Red Edge)", "Value": f"{vis['vi_rendvi']:.4f}", "Reference": "Early Chlorophyll Stress"},
                    {"Index": "PRI (Photochemical)", "Value": f"{vis['vi_pri']:.4f}", "Reference": "Photosynthetic Efficiency"},
                    {"Index": "WI (Water Index)", "Value": f"{vis['vi_wi']:.4f}", "Reference": "Tissue Hydration"},
                    {"Index": "ARI (Anthocyanin)", "Value": f"{vis['vi_ari']:.4f}", "Reference": "Secondary Defense"},
                    {"Index": "Red Edge λre", "Value": f"{vis['red_edge_pos']:.1f} nm", "Reference": "715-720 nm (Blue shift in disease)"},
                ])
                st.table(vi_df)

                st.markdown("#### Class Probabilities")
                prob_data = pd.DataFrame(list(result["class_probabilities"].items()), columns=["Disease", "Probability"])
                st.bar_chart(prob_data.set_index("Disease"))
        else:
            st.warning("Benchmark dataset not found at `dataset/raw/wheat_hyperspectral_signatures.csv`.")

    # -------------------------------------------------------------
    # MODULE 2: BATCH SPECTRAL ANALYSIS
    # -------------------------------------------------------------
    elif menu == "📊 Batch Spectral Analysis":
        st.subheader("Batch Hyperspectral CSV Processing")
        st.write("Upload a CSV file containing continuous hyperspectral bands (`band_400`, `band_404`, ..., `band_1000`) for batch forecasting.")

        uploaded_file = st.file_uploader("Upload Hyperspectral CSV File", type=["csv"])
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"Uploaded dataset contains **{len(batch_df)}** records.")
            band_cols = [c for c in batch_df.columns if c.startswith("band_")]

            if len(band_cols) != len(engine.wavelengths):
                st.error(f"Uploaded file has {len(band_cols)} bands, expected {len(engine.wavelengths)} bands.")
            else:
                try:
                    with st.spinner("Processing batch inference..."):
                        results_df = engine.predict_batch(batch_df)
                except (ValueError, TypeError) as exc:
                    st.error(f"Batch validation error: {exc}")
                else:
                    st.success("Batch processing completed successfully!")
                    display_cols = [c for c in ["sample_id", "condition", "predicted_condition", "confidence", "predicted_dsi", "predicted_risk_level"] if c in results_df.columns]
                    st.dataframe(results_df[display_cols].head(50), use_container_width=True)

                    csv_data = results_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📥 Download Enriched Predictions (CSV)",
                        data=csv_data,
                        file_name="terraspectra_batch_predictions.csv",
                        mime="text/csv",
                    )
        else:
            st.info("No file uploaded. You can test batch processing using a sample batch from the benchmark dataset:")
            if st.button("Process Benchmark Sample Batch (50 Samples)"):
                test_csv = "dataset/raw/wheat_hyperspectral_signatures.csv"
                if os.path.exists(test_csv):
                    sample_batch = pd.read_csv(test_csv).sample(50, random_state=42)
                    results_df = engine.predict_batch(sample_batch)
                    display_cols = ["sample_id", "condition", "predicted_condition", "confidence", "predicted_dsi", "predicted_risk_level"]
                    st.dataframe(results_df[display_cols], use_container_width=True)
                else:
                    st.warning("Benchmark dataset not found at `dataset/raw/wheat_hyperspectral_signatures.csv`.")

    # -------------------------------------------------------------
    # MODULE 3: SPECTRAL SIGNATURE EXPLORER
    # -------------------------------------------------------------
    elif menu == "📈 Spectral Signature Explorer":
        st.subheader("Phenotypic Spectral Signatures & Red Edge Dynamics")
        st.write(
            "Explore how plant-pathogen interactions alter reflectance across the Visible, Red Edge, and NIR spectrum."
        )

        fig_mean = "reports/figures/mean_spectral_signatures.png"
        fig_re = "reports/figures/red_edge_derivative_shift.png"

        c1, c2 = st.columns(2)
        with c1:
            if os.path.exists(fig_mean):
                st.image(fig_mean, caption="Figure 1: Mean Hyperspectral Reflectance Signatures (±1 Std Dev)", use_container_width=True)
            else:
                st.warning("Figure not generated yet. Run 'src/evaluate.py' to generate figures.")

        with c2:
            if os.path.exists(fig_re):
                st.image(fig_re, caption="Figure 2: Red Edge First Derivative (Blue-shift Inflection Point)", use_container_width=True)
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
        st.write("Comprehensive benchmarking across 5 classification algorithms and 2 disease severity regressors.")

        meta_path = "models/model_metadata.json"
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

            st.markdown("#### Classifier Benchmark (5-Fold Stratified Cross-Validation)")
            clf_df = pd.DataFrame(meta["all_classifiers_benchmark"])
            st.dataframe(
                clf_df.style.format({
                    "CV_F1_Mean": "{:.4f}",
                    "CV_F1_Std": "{:.4f}",
                    "Test_Accuracy": "{:.4f}",
                    "Test_F1_Macro": "{:.4f}",
                    "Train_Time_Sec": "{:.3f}s",
                }),
                use_container_width=True,
            )

            st.markdown("#### Disease Severity Regressor Benchmark (DSI %)")
            reg_df = pd.DataFrame(meta["all_regressors_benchmark"])
            st.dataframe(
                reg_df.style.format({
                    "Test_MAE": "{:.2f}%",
                    "Test_RMSE": "{:.2f}%",
                    "Test_R2": "{:.4f}",
                    "Train_Time_Sec": "{:.3f}s",
                }),
                use_container_width=True,
            )

        c1, c2 = st.columns(2)
        with c1:
            fig_cm = "reports/figures/confusion_matrix_best_model.png"
            if os.path.exists(fig_cm):
                st.image(fig_cm, caption="Figure 3: Confusion Matrix of Champion Classifier", use_container_width=True)
        with c2:
            fig_roc = "reports/figures/roc_curves.png"
            if os.path.exists(fig_roc):
                st.image(fig_roc, caption="Figure 4: Multi-Class ROC Curves", use_container_width=True)

        fig_dsi = "reports/figures/dsi_actual_vs_predicted.png"
        if os.path.exists(fig_dsi):
            st.image(fig_dsi, caption="Figure 5: Disease Severity Index Actual vs Predicted Parity Plot", use_container_width=True)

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

