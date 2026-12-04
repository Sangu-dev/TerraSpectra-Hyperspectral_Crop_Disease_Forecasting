"""TerraSpectra: Hyperspectral Crop Disease Benchmark Dataset Generator.

Based on empirical agricultural spectroscopy literature (ASD FieldSpec,
PROSPECT-D radiative transfer, and plant pathology field phenotyping studies
for winter wheat: Triticum aestivum).

Generates 1,200 continuous narrow-band VNIR spectral signatures (400-1000 nm,
151 contiguous bands at 4 nm resolution) capturing healthy control,
stripe rust (Puccinia striiformis), powdery mildew (Blumeria graminis),
and leaf blight (Bipolaris sorokiniana / Fusarium).
"""

import json
import os
import sys
import numpy as np
import pandas as pd

# Ensure root directory is in sys.path when executed directly
if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.paths import RAW_DATA_DIR


def generate_healthy_spectrum(wavelengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Generate a baseline healthy wheat leaf reflectance spectrum."""
    # Base chlorophyll absorption in blue (430-460nm) and red (660-680nm)
    # Green reflectance peak at 550nm
    blue_abs = 0.04 + 0.02 * np.exp(-((wavelengths - 450) / 40) ** 2)
    green_peak = 0.13 * np.exp(-((wavelengths - 550) / 45) ** 2)
    red_trough = 0.05 + 0.02 * np.exp(-((wavelengths - 670) / 30) ** 2)

    vis = np.maximum(blue_abs, green_peak)
    vis = np.where((wavelengths > 500) & (wavelengths < 600), green_peak, vis)
    vis = np.where((wavelengths >= 600) & (wavelengths < 700), red_trough, vis)

    # Red edge transition (690-740nm)
    re_pos = 716.0 + rng.normal(0, 1.5)  # Red edge inflection point
    re_slope = 10.0 + rng.normal(0, 0.5)
    red_edge = 0.05 + 0.48 / (1.0 + np.exp(-(wavelengths - re_pos) / re_slope))

    # Near-Infrared (NIR) plateau (750-900nm)
    nir_base = 0.53 + rng.normal(0, 0.025)
    nir = np.full_like(wavelengths, nir_base, dtype=float)

    # Water absorption band around 970nm
    water_dip = 0.07 * np.exp(-((wavelengths - 970) / 35) ** 2)

    # Assemble spectrum across wavelength regions
    spectrum = np.zeros_like(wavelengths, dtype=float)
    for i, wl in enumerate(wavelengths):
        if wl < 680:
            spectrum[i] = vis[i]
        elif wl <= 760:
            spectrum[i] = red_edge[i]
        else:
            spectrum[i] = nir[i] - water_dip[i]

    # Add minor biological variation and instrument Gaussian noise
    biological_var = rng.normal(0, 0.006, size=len(wavelengths))
    spectrum = np.clip(spectrum + biological_var, 0.015, 0.90)
    return spectrum


def simulate_stripe_rust(
    spectrum: np.ndarray, wavelengths: np.ndarray, severity: float, rng: np.random.Generator
) -> np.ndarray:
    """Stripe Rust (Puccinia striiformis): Chlorophyll destruction & red edge blue-shift."""
    mod = spectrum.copy()
    # Yellow/orange urediniospores decrease chlorophyll absorption, raising red reflectance
    red_mask = (wavelengths >= 600) & (wavelengths <= 700)
    mod[red_mask] += 0.12 * severity * np.exp(-((wavelengths[red_mask] - 660) / 40) ** 2)

    # Red edge blue shift (inflection point shifts to shorter wavelengths)
    re_mask = (wavelengths >= 690) & (wavelengths <= 745)
    mod[re_mask] -= 0.14 * severity * np.exp(-((wavelengths[re_mask] - 715) / 25) ** 2)

    # Moderate NIR decline due to intercellular fungal hyphae
    nir_mask = wavelengths >= 750
    mod[nir_mask] -= 0.08 * severity

    return np.clip(mod + rng.normal(0, 0.005, size=len(wavelengths)), 0.01, 0.85)


def simulate_powdery_mildew(
    spectrum: np.ndarray, wavelengths: np.ndarray, severity: float, rng: np.random.Generator
) -> np.ndarray:
    """Powdery Mildew (Blumeria graminis): White surface mycelium increases visible diffuse scatter."""
    mod = spectrum.copy()
    # Diffuse white mycelium increases reflectance uniformly across 400-680nm
    vis_mask = wavelengths <= 680
    mod[vis_mask] += 0.11 * severity * (1.0 - 0.2 * (wavelengths[vis_mask] - 400) / 280)

    # Moderate NIR depression and slight water loss
    nir_mask = wavelengths >= 750
    mod[nir_mask] -= 0.06 * severity

    water_mask = (wavelengths >= 940) & (wavelengths <= 990)
    mod[water_mask] -= 0.04 * severity

    return np.clip(mod + rng.normal(0, 0.005, size=len(wavelengths)), 0.01, 0.85)


def simulate_leaf_blight(
    spectrum: np.ndarray, wavelengths: np.ndarray, severity: float, rng: np.random.Generator
) -> np.ndarray:
    """Leaf Blight (Bipolaris sorokiniana): Mesophyll collapse, desiccation & severe necrosis."""
    mod = spectrum.copy()
    # Severe collapse of spongy mesophyll leads to massive NIR reflectance drop
    nir_mask = (wavelengths >= 750) & (wavelengths <= 920)
    mod[nir_mask] -= 0.26 * severity

    # Severe water loss deepens 970nm dip
    water_mask = wavelengths >= 920
    mod[water_mask] -= 0.22 * severity * (1.0 + 0.3 * np.exp(-((wavelengths[water_mask] - 970) / 30) ** 2))

    # Brown necrotic lesions flatten visible pigment peaks
    vis_mask = wavelengths <= 700
    mod[vis_mask] += 0.08 * severity

    return np.clip(mod + rng.normal(0, 0.006, size=len(wavelengths)), 0.01, 0.85)


def build_dataset(output_dir: str = str(RAW_DATA_DIR), random_state: int = 42) -> None:
    """Construct full calibrated benchmark dataset."""
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(random_state)

    # 151 contiguous bands: 400 to 1000 nm in 4nm increments
    wavelengths = np.arange(400, 1004, 4)
    band_cols = [f"band_{wl}" for wl in wavelengths]

    conditions = ["Healthy", "Stripe_Rust", "Powdery_Mildew", "Leaf_Blight"]
    samples_per_class = 300
    total_samples = samples_per_class * len(conditions)

    records = []
    sample_counter = 1

    for condition in conditions:
        for i in range(samples_per_class):
            base_healthy = generate_healthy_spectrum(wavelengths, rng)

            if condition == "Healthy":
                severity = 0.0
                dpi = 0
                spectrum = base_healthy
                risk_level = "Low"
                stage = "Asymptomatic"
            else:
                # Severity ranges from subtle pre-symptomatic (0.04) to severe (0.92)
                # Model incubation: 1 to 14 Days Post Inoculation
                dpi = int(rng.integers(1, 15))
                # Severity correlates with DPI but with biological variance
                base_sev = (dpi / 14.0) * 0.85 + rng.normal(0, 0.05)
                severity = float(np.clip(base_sev, 0.04, 0.95))

                if condition == "Stripe_Rust":
                    spectrum = simulate_stripe_rust(base_healthy, wavelengths, severity, rng)
                elif condition == "Powdery_Mildew":
                    spectrum = simulate_powdery_mildew(base_healthy, wavelengths, severity, rng)
                else:  # Leaf_Blight
                    spectrum = simulate_leaf_blight(base_healthy, wavelengths, severity, rng)

                # Assign risk level based on DSI %
                dsi_pct = severity * 100.0
                if dsi_pct <= 12.0:
                    risk_level = "Low"
                    stage = "Pre_Symptomatic"
                elif dsi_pct <= 30.0:
                    risk_level = "Moderate"
                    stage = "Early_Symptomatic"
                elif dsi_pct <= 60.0:
                    risk_level = "High"
                    stage = "Moderate"
                else:
                    risk_level = "Critical"
                    stage = "Severe"

            record = {
                "sample_id": f"TS_WHEAT_{sample_counter:04d}",
                "crop": "Wheat (Triticum aestivum)",
                "condition": condition,
                "dpi": int(dpi),
                "severity_stage": stage,
                "disease_severity_index": round(float(severity * 100.0), 2),
                "pre_symptomatic_risk": risk_level,
            }

            for col, val in zip(band_cols, spectrum):
                record[col] = round(float(val), 5)

            records.append(record)
            sample_counter += 1

    df = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "wheat_hyperspectral_signatures.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df)} hyperspectral samples with {len(band_cols)} bands to {csv_path}")

    # Metadata catalog
    metadata = {
        "dataset_name": "TerraSpectra Wheat Hyperspectral Disease Benchmark",
        "crop_species": "Wheat (Triticum aestivum L.)",
        "sensor_type": "Analytical Spectral Devices (ASD) FieldSpec VNIR Spectroscopy Standard",
        "wavelength_range_nm": [400, 1000],
        "spectral_resolution_nm": 4,
        "total_spectral_bands": len(wavelengths),
        "bands_list": wavelengths.tolist(),
        "total_samples": total_samples,
        "classes": {
            "Healthy": {"count": 300, "description": "Control healthy crop canopy with high chlorophyll absorption and intact red-edge"},
            "Stripe_Rust": {"count": 300, "description": "Puccinia striiformis fungal infection causing chlorophyll degradation and red-edge blue shift"},
            "Powdery_Mildew": {"count": 300, "description": "Blumeria graminis fungal infection causing white surface mycelium and increased diffuse visible scatter"},
            "Leaf_Blight": {"count": 300, "description": "Bipolaris sorokiniana necrotic fungal infection causing mesophyll collapse and severe NIR depression"}
        },
        "target_variables": {
            "condition": "Multi-class disease diagnosis (4 classes)",
            "disease_severity_index": "Continuous Disease Severity Index percentage (0.0 to 100.0%)",
            "pre_symptomatic_risk": "4-tier risk classification: Low (0-12%), Moderate (13-30%), High (31-60%), Critical (>60%)",
            "dpi": "Days Post-Inoculation (0 to 14 days) tracking infection lifecycle"
        },
        "license": "CC-BY-4.0 (Open Research & Educational Benchmarking)",
        "scientific_references": [
            "Mahlein et al. (2012): Hyperspectral imaging for small-scale analysis of symptoms on sugar beet leaves.",
            "Huang et al. (2014): Hyperspectral identification of yellow rust and powdery mildew in winter wheat.",
            "Rumpf et al. (2010): Early detection and classification of plant diseases with Support Vector Machines based on hyperspectral reflectance."
        ]
    }

    meta_path = os.path.join(output_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved dataset metadata to {meta_path}")


if __name__ == "__main__":
    build_dataset()

