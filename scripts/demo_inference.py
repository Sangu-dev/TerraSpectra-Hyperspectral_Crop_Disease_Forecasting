"""TerraSpectra: Interactive Live Feature & Prediction Demonstration Script."""
# -*- coding: utf-8 -*-

import os
import sys

# Force UTF-8 output on Windows to support Unicode characters
if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from src.paths import RAW_DATA_PATH
from src.prediction import TerraSpectraInferenceEngine


def run_demo():
    engine = TerraSpectraInferenceEngine()
    df = pd.read_csv(RAW_DATA_PATH)
    bands = [c for c in df.columns if c.startswith("band_")]

    test_indices = [
        0,    # Healthy Control
        310,  # Stripe Rust (Puccinia striiformis)
        620,  # Powdery Mildew (Blumeria graminis)
        930,  # Leaf Blight (Bipolaris sorokiniana)
    ]

    print("=" * 80)
    print("TERRASPECTRA: HYPERSPECTRAL PREDICTION & FEATURE EXTRACTION DEMO")
    print("=" * 80)

    for idx in test_indices:
        row = df.iloc[idx]
        spectrum = row[bands].values
        result = engine.predict_single_spectrum(spectrum)

        print(f"\n[Sample {row['sample_id']}]")
        print(f"  Ground Truth Condition : {row['condition']} (DSI: {row['disease_severity_index']}%, DPI: {row.get('dpi', 'N/A')})")
        print(f"  Predicted Condition    : {result['predicted_condition']}")
        print(f"  Diagnosis Confidence   : {result['confidence_score']*100:.2f}%")
        print(f"  Predicted DSI Severity : {result['predicted_disease_severity_index']:.2f}%")
        print(f"  Risk Category          : {result['pre_symptomatic_risk_level']} Risk ({result['disease_stage']})")
        print("  Biophysical Indices    :")
        vis = result["vegetation_indices"]
        print(f"    - NDVI (Canopy Vigor)        : {vis['vi_ndvi']:.4f}")
        print(f"    - RENDVI (Early Chlorophyll) : {vis['vi_rendvi']:.4f}")
        print(f"    - PRI (Photochemical Eff.)   : {vis['vi_pri']:.4f}")
        print(f"    - WI (Tissue Hydration)      : {vis['vi_wi']:.4f}")
        print(f"    - ARI (Anthocyanin Defense)  : {vis['vi_ari']:.4f}")
        print(f"    - Red Edge Position (λre)    : {vis['red_edge_pos']:.1f} nm")
        print(f"  Agronomic Guidance     : {result['agronomic_recommendation']}")
        print("-" * 80)


if __name__ == "__main__":
    run_demo()
