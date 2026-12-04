"""TerraSpectra: Comprehensive Evaluation & Diagnostics Module.

Generates classification reports, confusion matrices, multi-class ROC curves,
regression scatter plots, and publication-quality spectral figures saved to reports/figures/.
"""

import json
import os
import sys
from typing import Any, Dict, List
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Ensure project root is in sys.path when executed directly as a script
if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.data_loader import HyperspectralDataLoader
from src.paths import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, RAW_DATA_PATH
from src.preprocessing import savitzky_golay_smooth


# Set clean aesthetic styling for scientific figures
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def plot_mean_spectral_signatures(
    df: pd.DataFrame, band_cols: List[str], wavelengths: np.ndarray, save_path: str
) -> None:
    """Plot mean reflectance spectrum for each disease class with +/- 1 std shade."""
    plt.figure(figsize=(10, 6), dpi=300)
    classes = sorted(df["condition"].unique())
    colors = {
        "Healthy": "#2e7d32",        # Green
        "Stripe_Rust": "#f57f17",    # Amber/Yellow
        "Powdery_Mildew": "#7b1fa2", # Purple
        "Leaf_Blight": "#c62828",    # Deep Red
    }

    for cond in classes:
        sub_df = df[df["condition"] == cond]
        spectra = sub_df[band_cols].values
        mean_spec = np.mean(spectra, axis=0)
        std_spec = np.std(spectra, axis=0)

        color = colors.get(cond, "#333333")
        label_text = cond.replace("_", " ")
        plt.plot(wavelengths, mean_spec, label=label_text, color=color, linewidth=2.2)
        plt.fill_between(
            wavelengths,
            np.clip(mean_spec - std_spec, 0, 1),
            np.clip(mean_spec + std_spec, 0, 1),
            color=color,
            alpha=0.15,
        )

    # Highlight key spectral physiological zones
    plt.axvspan(400, 500, color="#2196f3", alpha=0.06, label="Chlorophyll Blue Abs")
    plt.axvspan(650, 680, color="#f44336", alpha=0.06, label="Chlorophyll Red Abs")
    plt.axvspan(700, 740, color="#ff9800", alpha=0.10, label="Red Edge Transition")
    plt.axvspan(940, 990, color="#00bcd4", alpha=0.06, label="Water Absorption (970nm)")

    plt.title("TerraSpectra: Mean Hyperspectral Reflectance Signatures in Wheat", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Wavelength (nm)", fontsize=11, fontweight="bold")
    plt.ylabel("Hemispherical Reflectance Factor (0.0 - 1.0)", fontsize=11, fontweight="bold")
    plt.ylim(0.0, 0.75)
    plt.xlim(wavelengths[0], wavelengths[-1])
    plt.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  [Saved Figure] Mean spectral signatures -> {save_path}")


def plot_red_edge_derivatives(
    df: pd.DataFrame, band_cols: List[str], wavelengths: np.ndarray, save_path: str
) -> None:
    """Plot first derivative (dR/dlambda) highlighting Red Edge inflection shift."""
    plt.figure(figsize=(9, 5.5), dpi=300)
    classes = sorted(df["condition"].unique())
    colors = {
        "Healthy": "#2e7d32",
        "Stripe_Rust": "#f57f17",
        "Powdery_Mildew": "#7b1fa2",
        "Leaf_Blight": "#c62828",
    }

    re_mask = (wavelengths >= 680) & (wavelengths <= 760)
    re_wl = wavelengths[re_mask]

    for cond in classes:
        sub_df = df[df["condition"] == cond]
        spectra = sub_df[band_cols].values
        # Compute first derivative
        deriv1 = savitzky_golay_smooth(spectra, window_length=11, polyorder=2, deriv=1)
        mean_deriv = np.mean(deriv1[:, re_mask], axis=0)

        peak_idx = np.argmax(mean_deriv)
        peak_wl = re_wl[peak_idx]

        color = colors.get(cond, "#333333")
        label = f"{cond.replace('_', ' ')} (Peak: {peak_wl} nm)"
        plt.plot(re_wl, mean_deriv, label=label, color=color, linewidth=2.2)
        plt.scatter([peak_wl], [mean_deriv[peak_idx]], color=color, s=60, zorder=5)

    plt.title("TerraSpectra: Red Edge Inflection Point (1st Spectral Derivative)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Wavelength (nm)", fontsize=11, fontweight="bold")
    plt.ylabel("First Derivative dR/dλ", fontsize=11, fontweight="bold")
    plt.xlim(680, 760)
    plt.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  [Saved Figure] Red Edge derivative profile -> {save_path}")


def plot_confusion_matrix_heatmap(
    y_true: np.ndarray, y_pred: np.ndarray, classes: List[str], save_path: str
) -> None:
    """Plot formatted confusion matrix with counts and percentages."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.divide(cm.astype("float"), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    annot = np.empty_like(cm).astype(str)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    clean_labels = [c.replace("_", " ") for c in classes]
    plt.figure(figsize=(7.5, 6.5), dpi=300)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=clean_labels,
        yticklabels=clean_labels,
        cbar=True,
        linewidths=1.0,
        linecolor="#ffffff",
    )
    plt.title("TerraSpectra: Disease Classification Confusion Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Disease Class", fontsize=11, fontweight="bold")
    plt.ylabel("Actual Ground Truth", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  [Saved Figure] Confusion matrix heatmap -> {save_path}")


def plot_multiclass_roc(
    y_true: np.ndarray, y_prob: np.ndarray, classes: List[str], save_path: str
) -> Dict[str, float]:
    """Plot multi-class ROC curves and compute AUC for each disease."""
    y_bin = label_binarize(y_true, classes=classes)
    n_classes = len(classes)
    auc_scores = {}

    plt.figure(figsize=(8, 6.5), dpi=300)
    colors = ["#2e7d32", "#c62828", "#7b1fa2", "#f57f17"]

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = roc_auc_score(y_bin[:, i], y_prob[:, i])
        cls_name = classes[i].replace("_", " ")
        auc_scores[classes[i]] = float(roc_auc)
        plt.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=2.0, label=f"{cls_name} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.7, label="Chance Level (AUC = 0.500)")
    plt.title("TerraSpectra: Multi-Class ROC Curves", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  [Saved Figure] Multi-class ROC curves -> {save_path}")
    return auc_scores


def plot_dsi_regression(
    y_true: np.ndarray, y_pred: np.ndarray, save_path: str, r2: float, mae: float
) -> None:
    """Plot actual vs predicted Disease Severity Index (DSI %) scatter plot."""
    plt.figure(figsize=(7.5, 6), dpi=300)
    plt.scatter(y_true, y_pred, alpha=0.6, color="#0288d1", edgecolors="#01579b", s=45, label="Test Samples")

    # Parity line (1:1)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.8, label="Ideal 1:1 Line")

    plt.title(
        f"Disease Severity Index (DSI %) Forecasting\n$R^2 = {r2:.4f}$ | MAE = {mae:.2f}%",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    plt.xlabel("Actual Disease Severity Index (%)", fontsize=11, fontweight="bold")
    plt.ylabel("Predicted Disease Severity Index (%)", fontsize=11, fontweight="bold")
    plt.xlim(0, 100)
    plt.ylim(0, 100)
    plt.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  [Saved Figure] DSI actual vs predicted -> {save_path}")


def plot_permutation_importance(
    importance_records: List[Dict[str, Any]], save_path: str, title: str, xlabel: str
) -> None:
    """Plot horizontal bar chart of permutation feature importances with +/- 1 SD error bars."""
    top_records = list(reversed(importance_records[:12]))
    names = [r["feature"] for r in top_records]
    means = [r["importance_mean"] for r in top_records]
    stds = [r["importance_std"] for r in top_records]

    plt.figure(figsize=(8.5, 5.5), dpi=300)
    colors = ["#2e7d32" if not n.startswith("pca_") else "#1565c0" for n in names]
    plt.barh(names, means, xerr=stds, color=colors, alpha=0.88, ecolor="#455a64", capsize=3)
    plt.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9)
    plt.title(title, fontsize=12, fontweight="bold", pad=10)
    plt.xlabel(xlabel, fontsize=10, fontweight="bold")
    plt.ylabel("Engineered Feature", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  [Saved Figure] Permutation importance -> {save_path}")


def compute_stage_stratified_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_dpi: np.ndarray, y_dsi: np.ndarray
) -> List[Dict[str, Any]]:
    """Compute disease identification metrics stratified across infection lifecycle stages."""
    stage_masks = [
        ("Healthy Control (DPI 0)", y_true == "Healthy"),
        ("Pre-Symptomatic (DPI 1-4)", (y_true != "Healthy") & (y_dpi >= 1) & (y_dpi <= 4)),
        ("Early-Moderate (DPI 5-9)", (y_true != "Healthy") & (y_dpi >= 5) & (y_dpi <= 9)),
        ("Late / Severe (DPI 10-14)", (y_true != "Healthy") & (y_dpi >= 10)),
        ("Low DSI <= 12% (Diseased)", (y_true != "Healthy") & (y_dsi <= 12.0)),
    ]

    records = []
    for stage_name, mask in stage_masks:
        count = int(np.sum(mask))
        if count == 0:
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        exact_acc = float(accuracy_score(yt, yp))
        if "Healthy Control" in stage_name:
            non_healthy_recall = float(np.mean(yp == "Healthy"))
            metric_label = "Specificity (True Healthy Rate)"
        else:
            non_healthy_recall = float(np.mean(yp != "Healthy"))
            metric_label = "Disease Detection Recall (vs Healthy)"
        records.append({
            "stage": stage_name,
            "samples": count,
            "exact_pathogen_accuracy": round(exact_acc, 4),
            "detection_or_specificity": round(non_healthy_recall, 4),
            "detection_metric_label": metric_label,
        })
    return records


def plot_hsi_vs_rgb_comparison(comparison: Dict[str, Any], save_path: str) -> None:
    """Plot side-by-side comparison of 151-band HSI vs 3-band RGB baseline."""
    labels = [
        "Overall\nAccuracy",
        "Overall\nMacro F1",
        "DPI 1-4\nPathogen Acc",
        "DPI 1-4 Early\nDetection Recall",
    ]
    hsi_vals = [
        comparison["hsi_accuracy"],
        comparison["hsi_f1_macro"],
        comparison["hsi_dpi_1_4_accuracy"],
        comparison["hsi_dpi_1_4_detection_recall"],
    ]
    rgb_vals = [
        comparison["rgb_accuracy"],
        comparison["rgb_f1_macro"],
        comparison["rgb_dpi_1_4_accuracy"],
        comparison["rgb_dpi_1_4_detection_recall"],
    ]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(9, 5.2), dpi=300)
    bars_hsi = plt.bar(x - width / 2, [v * 100 for v in hsi_vals], width, label="TerraSpectra HSI (151 Bands)", color="#2e7d32")
    bars_rgb = plt.bar(x + width / 2, [v * 100 for v in rgb_vals], width, label="3-Band RGB Baseline", color="#90a4ae")

    for bar in list(bars_hsi) + list(bars_rgb):
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.title("Hyperspectral (151-Band) vs. Broadband RGB (3-Band) Ablation", fontsize=12.5, fontweight="bold", pad=12)
    plt.ylabel("Score (%)", fontsize=10, fontweight="bold")
    plt.xticks(x, labels, fontsize=9.5, fontweight="bold")
    plt.ylim(0, 112)
    plt.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  [Saved Figure] HSI vs RGB ablation chart -> {save_path}")


def evaluate_system(
    data_path: str = str(RAW_DATA_PATH),
    processed_dir: str = str(PROCESSED_DIR),
    models_dir: str = str(MODELS_DIR),
    figures_dir: str = str(FIGURES_DIR),
) -> Dict[str, Any]:
    """Execute complete diagnostic evaluation and figure generation workflow."""
    os.makedirs(figures_dir, exist_ok=True)
    print("=" * 70)
    print("TERRASPECTRA: SYSTEM EVALUATION & DIAGNOSTICS")
    print("=" * 70)

    # 1. Load raw data for spectral curves
    loader = HyperspectralDataLoader(data_path)
    df = loader.load_data()
    wavelengths = loader.wavelengths
    band_cols = loader.band_columns

    # 2. Generate spectral figures
    plot_mean_spectral_signatures(
        df, band_cols, wavelengths, os.path.join(figures_dir, "mean_spectral_signatures.png")
    )
    plot_red_edge_derivatives(
        df, band_cols, wavelengths, os.path.join(figures_dir, "red_edge_derivative_shift.png")
    )

    # 3. Load processed test data and models
    test_df = pd.read_csv(os.path.join(processed_dir, "test_features.csv"))
    metadata_cols = ["condition", "disease_severity_index", "pre_symptomatic_risk", "dpi", "severity_stage"]
    feature_cols = [c for c in test_df.columns if c not in metadata_cols]
    X_test_feats = test_df[feature_cols].values
    y_test_class = test_df["condition"].values
    y_test_dsi = test_df["disease_severity_index"].values
    y_test_dpi = test_df["dpi"].values if "dpi" in test_df.columns else np.zeros(len(test_df), dtype=int)

    classifier = joblib.load(os.path.join(models_dir, "best_disease_classifier.joblib"))
    regressor = joblib.load(os.path.join(models_dir, "severity_forecaster.joblib"))

    # 4. Evaluate Classifier
    y_pred_class = classifier.predict(X_test_feats)
    y_pred_prob = classifier.predict_proba(X_test_feats)
    classes = list(classifier.classes_)

    clf_report = classification_report(y_test_class, y_pred_class, output_dict=True)
    print("\n--- DISEASE CLASSIFICATION REPORT ---")
    print(classification_report(y_test_class, y_pred_class))

    # Confusion matrix & ROC plots
    plot_confusion_matrix_heatmap(
        y_test_class, y_pred_class, classes, os.path.join(figures_dir, "confusion_matrix_best_model.png")
    )
    auc_scores = plot_multiclass_roc(
        y_test_class, y_pred_prob, classes, os.path.join(figures_dir, "roc_curves.png")
    )

    # 5. Evaluate Regressor (Severity DSI)
    y_pred_dsi = regressor.predict(X_test_feats)
    mae = mean_absolute_error(y_test_dsi, y_pred_dsi)
    rmse = np.sqrt(mean_squared_error(y_test_dsi, y_pred_dsi))
    r2 = r2_score(y_test_dsi, y_pred_dsi)

    print("\n--- DISEASE SEVERITY FORECASTING REPORT ---")
    print(f"  Mean Absolute Error (MAE): {mae:.2f}%")
    print(f"  Root Mean Squared Error (RMSE): {rmse:.2f}%")
    print(f"  Coefficient of Determination (R^2): {r2:.4f}")

    plot_dsi_regression(
        y_test_dsi, y_pred_dsi, os.path.join(figures_dir, "dsi_actual_vs_predicted.png"), r2, mae
    )

    # 6. Global Permutation Feature Importance (Classifier & Regressor)
    clf_perm = permutation_importance(
        classifier, X_test_feats, y_test_class, n_repeats=15, random_state=42, scoring="f1_macro"
    )
    clf_perm_records = sorted(
        [
            {
                "feature": feat,
                "importance_mean": round(float(mean_val), 5),
                "importance_std": round(float(std_val), 5),
            }
            for feat, mean_val, std_val in zip(feature_cols, clf_perm.importances_mean, clf_perm.importances_std)
        ],
        key=lambda r: r["importance_mean"],
        reverse=True,
    )

    reg_perm = permutation_importance(
        regressor, X_test_feats, y_test_dsi, n_repeats=15, random_state=42, scoring="neg_mean_absolute_error"
    )
    reg_perm_records = sorted(
        [
            {
                "feature": feat,
                "importance_mean": round(float(mean_val), 5),
                "importance_std": round(float(std_val), 5),
            }
            for feat, mean_val, std_val in zip(feature_cols, reg_perm.importances_mean, reg_perm.importances_std)
        ],
        key=lambda r: r["importance_mean"],
        reverse=True,
    )

    plot_permutation_importance(
        clf_perm_records,
        os.path.join(figures_dir, "feature_importance_classifier.png"),
        title="TerraSpectra: Global Permutation Feature Importance (Classifier)",
        xlabel="Macro F1 Drop When Permuted",
    )

    print("\n--- TOP 5 DIAGNOSTIC FEATURES (PERMUTATION IMPORTANCE) ---")
    for rec in clf_perm_records[:5]:
        print(f"  {rec['feature']:<20} | F1 Drop: {rec['importance_mean']:.4f} (+/- {rec['importance_std']:.4f})")

    # 7. Stratified Lifecycle Stage Evaluation (Healthy vs Pre-Symptomatic DPI 1-4 vs Symptomatic)
    stage_metrics = compute_stage_stratified_metrics(y_test_class, y_pred_class, y_test_dpi, y_test_dsi)
    print("\n--- LIFECYCLE STAGE STRATIFIED PERFORMANCE (HSI) ---")
    for sm in stage_metrics:
        print(
            f"  {sm['stage']:<28} (n={sm['samples']:>3}) | Pathogen Acc: {sm['exact_pathogen_accuracy']:.4f} | "
            f"{sm['detection_metric_label']}: {sm['detection_or_specificity']:.4f}"
        )

    # 8. RGB 3-Band Ablation Evaluation & Figures (reports/figures/rgb_experiment/)
    rgb_ablation_comparison: Dict[str, Any] = {}
    rgb_pred_path = os.path.join(models_dir, "rgb_experiment", "rgb_test_predictions.csv")
    rgb_bench_path = os.path.join(models_dir, "rgb_experiment", "rgb_benchmark.json")
    if os.path.exists(rgb_pred_path):
        rgb_fig_dir = os.path.join(figures_dir, "rgb_experiment")
        os.makedirs(rgb_fig_dir, exist_ok=True)
        rgb_df = pd.read_csv(rgb_pred_path)
        y_rgb_true = rgb_df["condition"].values
        y_rgb_pred = rgb_df["predicted_condition"].values
        y_rgb_dpi = rgb_df["dpi"].values
        y_rgb_dsi = rgb_df["disease_severity_index"].values

        rgb_stage_metrics = compute_stage_stratified_metrics(y_rgb_true, y_rgb_pred, y_rgb_dpi, y_rgb_dsi)
        plot_confusion_matrix_heatmap(
            y_rgb_true,
            y_rgb_pred,
            classes,
            os.path.join(rgb_fig_dir, "rgb_confusion_matrix.png"),
        )

        hsi_dpi14 = next((s for s in stage_metrics if "DPI 1-4" in s["stage"]), None)
        rgb_dpi14 = next((s for s in rgb_stage_metrics if "DPI 1-4" in s["stage"]), None)

        hsi_acc = float(accuracy_score(y_test_class, y_pred_class))
        hsi_f1 = float(f1_score(y_test_class, y_pred_class, average="macro"))
        rgb_acc = float(accuracy_score(y_rgb_true, y_rgb_pred))
        rgb_f1 = float(f1_score(y_rgb_true, y_rgb_pred, average="macro"))

        best_rgb_name = "3-Band RGB Baseline"
        if os.path.exists(rgb_bench_path):
            with open(rgb_bench_path, "r", encoding="utf-8") as f:
                best_rgb_name = json.load(f).get("best_rgb_model", best_rgb_name)

        rgb_ablation_comparison = {
            "best_rgb_model": best_rgb_name,
            "hsi_accuracy": hsi_acc,
            "hsi_f1_macro": hsi_f1,
            "hsi_dpi_1_4_accuracy": hsi_dpi14["exact_pathogen_accuracy"] if hsi_dpi14 else 0.0,
            "hsi_dpi_1_4_detection_recall": hsi_dpi14["detection_or_specificity"] if hsi_dpi14 else 0.0,
            "rgb_accuracy": rgb_acc,
            "rgb_f1_macro": rgb_f1,
            "rgb_dpi_1_4_accuracy": rgb_dpi14["exact_pathogen_accuracy"] if rgb_dpi14 else 0.0,
            "rgb_dpi_1_4_detection_recall": rgb_dpi14["detection_or_specificity"] if rgb_dpi14 else 0.0,
            "f1_macro_gain": round(hsi_f1 - rgb_f1, 4),
            "early_detection_recall_gain": round(
                (hsi_dpi14["detection_or_specificity"] if hsi_dpi14 else 0.0)
                - (rgb_dpi14["detection_or_specificity"] if rgb_dpi14 else 0.0),
                4,
            ),
            "rgb_stage_stratified_metrics": rgb_stage_metrics,
        }
        plot_hsi_vs_rgb_comparison(
            rgb_ablation_comparison,
            os.path.join(rgb_fig_dir, "hsi_vs_rgb_comparison.png"),
        )
        print("\n--- HSI vs. 3-BAND RGB ABLATION ---")
        print(
            f"  HSI Macro F1: {hsi_f1:.4f} vs RGB ({best_rgb_name}) Macro F1: {rgb_f1:.4f} "
            f"(+{rgb_ablation_comparison['f1_macro_gain']*100:.1f} pp)"
        )
        print(
            f"  DPI 1-4 Detection Recall: HSI {rgb_ablation_comparison['hsi_dpi_1_4_detection_recall']:.4f} vs "
            f"RGB {rgb_ablation_comparison['rgb_dpi_1_4_detection_recall']:.4f} "
            f"(+{rgb_ablation_comparison['early_detection_recall_gain']*100:.1f} pp)"
        )

    results = {
        "classification_metrics": clf_report,
        "auc_per_class": auc_scores,
        "regression_metrics": {"mae": float(mae), "rmse": float(rmse), "r2": float(r2)},
        "permutation_importance_classifier": clf_perm_records,
        "permutation_importance_regressor": reg_perm_records,
        "stage_stratified_metrics": stage_metrics,
        "rgb_ablation_comparison": rgb_ablation_comparison,
    }

    results_path = os.path.join(models_dir, "evaluation_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nEvaluation summary saved to {results_path}")
    print("=" * 70)
    return results


if __name__ == "__main__":
    evaluate_system()

