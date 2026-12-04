"""TerraSpectra: Model Training, Cross-Validation & Serialization Pipeline.

Benchmarks multiple classifiers and severity regressors:
- Classifiers: Logistic Regression, Decision Tree, Random Forest, SVM (RBF), HistGradientBoosting.
- Regressors: Random Forest Regressor, HistGradientBoosting Regressor.
Performs 5-fold Stratified Cross-Validation, selects champion models, and serializes artifacts.
"""

import json
import os
import sys
import time
from typing import Any, Dict
import joblib
import numpy as np
import pandas as pd

# Ensure project root is in sys.path when executed directly as a script
if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import HyperspectralDataLoader
from src.feature_extraction import HyperspectralFeatureExtractor, get_feature_names
from src.paths import MODELS_DIR, PROCESSED_DIR, RAW_DATA_PATH, RAW_METADATA_PATH
from src.preprocessing import SpectralPreprocessor, split_and_partition_data


def extract_rgb_equivalent_features(spectra: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
    """Simulate a 3-band broadband RGB camera by integrating VNIR reflectance across Blue, Green, and Red bands.

    Bands:
      - Blue:  430-490 nm (~460 nm)
      - Green: 510-580 nm (~550 nm)
      - Red:   620-680 nm (~650 nm)
    """
    blue_mask = (wavelengths >= 430) & (wavelengths <= 490)
    green_mask = (wavelengths >= 510) & (wavelengths <= 580)
    red_mask = (wavelengths >= 620) & (wavelengths <= 680)

    if not (np.any(blue_mask) and np.any(green_mask) and np.any(red_mask)):
        raise ValueError("Wavelength grid must span Blue (430-490 nm), Green (510-580 nm), and Red (620-680 nm).")

    rgb_blue = np.mean(spectra[:, blue_mask], axis=1)
    rgb_green = np.mean(spectra[:, green_mask], axis=1)
    rgb_red = np.mean(spectra[:, red_mask], axis=1)
    return np.column_stack([rgb_red, rgb_green, rgb_blue])


def compute_early_detection_recall(
    y_true: np.ndarray, y_pred: np.ndarray, y_dpi: np.ndarray, y_dsi: np.ndarray
) -> float:
    """Compute fraction of pre-symptomatic diseased samples (DPI 1-4 or DSI <= 12%) detected as non-Healthy."""
    pre_symptomatic_diseased = (y_true != "Healthy") & ((y_dpi >= 1) & (y_dpi <= 4) | (y_dsi <= 12.0))
    if not np.any(pre_symptomatic_diseased):
        return 0.0
    detected = y_pred[pre_symptomatic_diseased] != "Healthy"
    return float(np.mean(detected))


def train_and_benchmark_models(
    data_path: str = str(RAW_DATA_PATH),
    metadata_path: str = str(RAW_METADATA_PATH),
    models_dir: str = str(MODELS_DIR),
    processed_dir: str = str(PROCESSED_DIR),
    random_state: int = 42,
) -> Dict[str, Any]:
    """Execute complete training, benchmarking, and model serialization workflow.

    Returns:
        Dictionary containing benchmark tables and metadata.
    """
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    print("=" * 70)
    print("TERRASPECTRA: HYPERSPECTRAL MODEL TRAINING PIPELINE")
    print("=" * 70)

    # 1. Ingest and validate data
    loader = HyperspectralDataLoader(data_path, metadata_path)
    df = loader.load_data()
    wavelengths = loader.wavelengths
    band_cols = loader.band_columns
    print(f"[1/7] Data loaded: {len(df)} samples across {len(band_cols)} bands ({wavelengths[0]}-{wavelengths[-1]} nm).")

    # 2. Partition dataset
    splits = split_and_partition_data(df, band_cols, test_size=0.2, random_state=random_state)
    X_train_raw = splits["X_train_raw"]
    X_test_raw = splits["X_test_raw"]
    y_class_train = splits["y_class_train"]
    y_class_test = splits["y_class_test"]
    y_dsi_train = splits["y_dsi_train"]
    y_dsi_test = splits["y_dsi_test"]
    y_risk_train = splits["y_risk_train"]
    y_risk_test = splits["y_risk_test"]
    y_dpi_train = splits["y_dpi_train"]
    y_dpi_test = splits["y_dpi_test"]
    y_stage_train = splits["y_stage_train"]
    y_stage_test = splits["y_stage_test"]
    print(f"[2/7] Stratified split: {len(X_train_raw)} train samples, {len(X_test_raw)} test samples.")

    # 3. Fit spectral denoiser strictly on train partition (keeps physical [1e-6, 1.0] reflectance for VIs)
    preprocessor = SpectralPreprocessor(
        use_sg=True,
        sg_window=11,
        sg_poly=2,
        use_derivative=False,
        use_snv=False,
        standardize=False,
        clip_range=(1e-6, 1.0),
    )
    preprocessor.fit(X_train_raw)
    X_train_proc = preprocessor.transform(X_train_raw)
    X_test_proc = preprocessor.transform(X_test_raw)
    print("[3/7] Spectral Preprocessing completed: Savitzky-Golay denoising (VI-safe reflectance) applied.")

    # 4. Fit feature extractor (Vegetation Indices + PCA) on preprocessed spectra
    n_pca = 10
    feature_extractor = HyperspectralFeatureExtractor(n_components=n_pca, random_state=random_state)
    feature_extractor.fit(X_train_proc, y_class_train, wavelengths)
    X_train_feats = feature_extractor.transform(X_train_proc, wavelengths)
    X_test_feats = feature_extractor.transform(X_test_proc, wavelengths)

    feature_names = get_feature_names(n_pca)
    print(f"[4/7] Feature extraction completed: {X_train_feats.shape[1]} engineered features (VIs + PCA).")
    print(f"      Top 5 diagnostic bands: {feature_extractor.top_band_wavelengths[:5]} nm")

    # Save processed tabular datasets (including DPI & severity stage for stratified evaluation)
    train_df = pd.DataFrame(X_train_feats, columns=feature_names)
    train_df["condition"] = y_class_train
    train_df["disease_severity_index"] = y_dsi_train
    train_df["pre_symptomatic_risk"] = y_risk_train
    train_df["dpi"] = y_dpi_train
    train_df["severity_stage"] = y_stage_train
    train_df.to_csv(os.path.join(processed_dir, "train_features.csv"), index=False)

    test_df = pd.DataFrame(X_test_feats, columns=feature_names)
    test_df["condition"] = y_class_test
    test_df["disease_severity_index"] = y_dsi_test
    test_df["pre_symptomatic_risk"] = y_risk_test
    test_df["dpi"] = y_dpi_test
    test_df["severity_stage"] = y_stage_test
    test_df.to_csv(os.path.join(processed_dir, "test_features.csv"), index=False)
    print(f"      Saved processed train and test sets to {processed_dir}/")

    # 5. Define candidate classification algorithms & tune/calibrate HistGradientBoosting
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    hgb_param_dist = {
        "learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
        "max_iter": [100, 150, 200],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [10, 20, 30],
        "l2_regularization": [0.0, 0.1, 1.0],
    }
    hgb_search = RandomizedSearchCV(
        HistGradientBoostingClassifier(random_state=random_state),
        param_distributions=hgb_param_dist,
        n_iter=8,
        cv=cv,
        scoring="f1_macro",
        random_state=random_state,
        n_jobs=1,
    )
    hgb_search.fit(X_train_feats, y_class_train)
    best_hgb_params = hgb_search.best_params_
    tuned_hgb = HistGradientBoostingClassifier(**best_hgb_params, random_state=random_state)
    calibrated_hgb = CalibratedClassifierCV(tuned_hgb, method="sigmoid", cv=3)

    classifiers = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state, C=1.0)),
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state),
        "Support Vector Machine (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=random_state)),
        ]),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=100, random_state=random_state),
        "HistGradientBoosting (Tuned & Calibrated)": calibrated_hgb,
    }

    # 6. Train and benchmark classifiers with 5-fold CV
    print("\n[5/7] Benchmarking Disease Classification Models (5-Fold Stratified CV)...")
    classifier_results = []
    trained_classifiers = {}

    for name, clf in classifiers.items():
        t0 = time.time()
        cv_scores = cross_val_score(clf, X_train_feats, y_class_train, cv=cv, scoring="f1_macro")
        clf.fit(X_train_feats, y_class_train)
        fit_time = time.time() - t0

        y_pred = clf.predict(X_test_feats)
        y_prob = clf.predict_proba(X_test_feats)
        test_acc = accuracy_score(y_class_test, y_pred)
        test_f1 = f1_score(y_class_test, y_pred, average="macro")
        test_logloss = log_loss(y_class_test, y_prob, labels=clf.classes_)
        early_recall = compute_early_detection_recall(y_class_test, y_pred, y_dpi_test, y_dsi_test)

        trained_classifiers[name] = clf
        classifier_results.append({
            "Model": name,
            "CV_F1_Mean": float(np.mean(cv_scores)),
            "CV_F1_Std": float(np.std(cv_scores)),
            "Test_Accuracy": float(test_acc),
            "Test_F1_Macro": float(test_f1),
            "Test_LogLoss": float(test_logloss),
            "Early_DPI_1_4_Detection_Recall": float(early_recall),
            "Train_Time_Sec": round(fit_time, 3),
        })
        print(
            f"  -> {name:<42} | CV F1: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f}) | "
            f"Test F1: {test_f1:.4f} | Acc: {test_acc:.4f} | Early Det: {early_recall:.4f}"
        )

    clf_summary_df = pd.DataFrame(classifier_results).sort_values(by="Test_F1_Macro", ascending=False)

    # Select champion classifier
    best_clf_name = clf_summary_df.iloc[0]["Model"]
    best_classifier = trained_classifiers[best_clf_name]
    print(f"\nChampion Classifier Selected: {best_clf_name} (Test Macro F1: {clf_summary_df.iloc[0]['Test_F1_Macro']:.4f})")

    # 7. Train Disease Severity Regressors (for DSI % forecasting) with 5-fold CV
    print("\n[6/7] Training Disease Severity & Progression Regressors (5-Fold CV + Holdout DSI %)...")
    regressors = {
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=random_state),
        "HistGradientBoosting Regressor": HistGradientBoostingRegressor(max_iter=100, random_state=random_state),
    }

    reg_cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    reg_scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    regressor_results = []
    trained_regressors = {}

    for name, reg in regressors.items():
        t0 = time.time()
        cv_out = cross_validate(reg, X_train_feats, y_dsi_train, cv=reg_cv, scoring=reg_scoring)
        reg.fit(X_train_feats, y_dsi_train)
        fit_time = time.time() - t0

        y_dsi_pred = reg.predict(X_test_feats)
        mae = mean_absolute_error(y_dsi_test, y_dsi_pred)
        rmse = np.sqrt(mean_squared_error(y_dsi_test, y_dsi_pred))
        r2 = r2_score(y_dsi_test, y_dsi_pred)

        cv_mae_scores = -cv_out["test_mae"]
        cv_rmse_scores = -cv_out["test_rmse"]
        cv_r2_scores = cv_out["test_r2"]

        trained_regressors[name] = reg
        regressor_results.append({
            "Model": name,
            "CV_MAE_Mean": float(np.mean(cv_mae_scores)),
            "CV_MAE_Std": float(np.std(cv_mae_scores)),
            "CV_RMSE_Mean": float(np.mean(cv_rmse_scores)),
            "CV_R2_Mean": float(np.mean(cv_r2_scores)),
            "CV_R2_Std": float(np.std(cv_r2_scores)),
            "Test_MAE": float(mae),
            "Test_RMSE": float(rmse),
            "Test_R2": float(r2),
            "Train_Time_Sec": round(fit_time, 3),
        })
        print(
            f"  -> {name:<30} | CV R2: {np.mean(cv_r2_scores):.4f} (+/- {np.std(cv_r2_scores):.4f}) | "
            f"CV MAE: {np.mean(cv_mae_scores):.2f}% | Test MAE: {mae:.2f}% | RMSE: {rmse:.2f}% | R2: {r2:.4f}"
        )

    reg_summary_df = pd.DataFrame(regressor_results).sort_values(by="Test_R2", ascending=False)
    best_reg_name = reg_summary_df.iloc[0]["Model"]
    best_regressor = trained_regressors[best_reg_name]
    print(f"Champion Severity Regressor Selected: {best_reg_name} (R2: {reg_summary_df.iloc[0]['Test_R2']:.4f})")

    # 8. Train 3-Band RGB-Equivalent Baseline (Ablation Study -> models/rgb_experiment/)
    print("\n[7/8] Running 3-Band RGB-Equivalent Baseline Ablation Experiment...")
    rgb_dir = os.path.join(models_dir, "rgb_experiment")
    os.makedirs(rgb_dir, exist_ok=True)

    X_train_rgb = extract_rgb_equivalent_features(X_train_raw, wavelengths)
    X_test_rgb = extract_rgb_equivalent_features(X_test_raw, wavelengths)

    rgb_candidates = {
        "RGB Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
        "RGB Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state),
        "RGB HistGradientBoosting": HistGradientBoostingClassifier(max_iter=100, random_state=random_state),
    }

    rgb_results = []
    trained_rgb = {}
    for rgb_name, rgb_clf in rgb_candidates.items():
        rgb_cv = cross_val_score(rgb_clf, X_train_rgb, y_class_train, cv=cv, scoring="f1_macro")
        rgb_clf.fit(X_train_rgb, y_class_train)
        rgb_pred = rgb_clf.predict(X_test_rgb)
        rgb_acc = accuracy_score(y_class_test, rgb_pred)
        rgb_f1 = f1_score(y_class_test, rgb_pred, average="macro")
        rgb_early = compute_early_detection_recall(y_class_test, rgb_pred, y_dpi_test, y_dsi_test)

        trained_rgb[rgb_name] = rgb_clf
        rgb_results.append({
            "Model": rgb_name,
            "CV_F1_Mean": float(np.mean(rgb_cv)),
            "Test_Accuracy": float(rgb_acc),
            "Test_F1_Macro": float(rgb_f1),
            "Early_DPI_1_4_Detection_Recall": float(rgb_early),
        })
        print(f"  -> {rgb_name:<28} | Test F1: {rgb_f1:.4f} | Acc: {rgb_acc:.4f} | Early Det: {rgb_early:.4f}")

    rgb_summary_df = pd.DataFrame(rgb_results).sort_values(by="Test_F1_Macro", ascending=False)
    best_rgb_name = rgb_summary_df.iloc[0]["Model"]
    best_rgb_clf = trained_rgb[best_rgb_name]
    best_rgb_pred = best_rgb_clf.predict(X_test_rgb)

    joblib.dump(best_rgb_clf, os.path.join(rgb_dir, "rgb_classifier.joblib"))
    rgb_pred_df = pd.DataFrame({
        "condition": y_class_test,
        "predicted_condition": best_rgb_pred,
        "dpi": y_dpi_test,
        "disease_severity_index": y_dsi_test,
        "pre_symptomatic_risk": y_risk_test,
    })
    rgb_pred_df.to_csv(os.path.join(rgb_dir, "rgb_test_predictions.csv"), index=False)

    rgb_meta = {
        "experiment": "3-Band Broadband RGB vs 151-Band Hyperspectral Ablation",
        "rgb_bands_nm": {"Red": "620-680", "Green": "510-580", "Blue": "430-490"},
        "best_rgb_model": best_rgb_name,
        "best_rgb_metrics": rgb_summary_df.iloc[0].to_dict(),
        "all_rgb_models": rgb_results,
    }
    with open(os.path.join(rgb_dir, "rgb_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(rgb_meta, f, indent=2)

    # 9. Serialize artifacts to models/
    print("\n[8/8] Serializing models, transformers, and experimental configuration...")
    joblib.dump(best_classifier, os.path.join(models_dir, "best_disease_classifier.joblib"))
    joblib.dump(best_regressor, os.path.join(models_dir, "severity_forecaster.joblib"))
    joblib.dump(preprocessor, os.path.join(models_dir, "spectral_preprocessor.joblib"))
    joblib.dump(feature_extractor, os.path.join(models_dir, "feature_extractor.joblib"))
    joblib.dump(wavelengths, os.path.join(models_dir, "wavelengths.joblib"))
    joblib.dump(band_cols, os.path.join(models_dir, "band_columns.joblib"))

    # Export metadata and benchmark tables
    meta_record = {
        "project": "TerraSpectra",
        "training_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "champion_classifier": best_clf_name,
        "champion_classifier_metrics": clf_summary_df.iloc[0].to_dict(),
        "champion_regressor": best_reg_name,
        "champion_regressor_metrics": reg_summary_df.iloc[0].to_dict(),
        "hgb_tuning_summary": {
            "best_params": best_hgb_params,
            "cv_best_f1_macro": float(hgb_search.best_score_),
            "calibration_method": "sigmoid",
        },
        "rgb_ablation_summary": rgb_meta["best_rgb_metrics"],
        "n_samples_train": len(X_train_raw),
        "n_samples_test": len(X_test_raw),
        "n_features_engineered": X_train_feats.shape[1],
        "preprocessor_config": {
            "use_sg": preprocessor.use_sg,
            "sg_window": preprocessor.sg_window,
            "sg_poly": preprocessor.sg_poly,
            "use_derivative": preprocessor.use_derivative,
            "use_snv": preprocessor.use_snv,
            "standardize": preprocessor.standardize,
            "clip_range": list(preprocessor.clip_range) if preprocessor.clip_range is not None else None,
        },
        "top_diagnostic_bands_nm": feature_extractor.top_band_wavelengths.tolist(),
        "classes": list(np.unique(y_class_train)),
        "all_classifiers_benchmark": classifier_results,
        "all_regressors_benchmark": regressor_results,
    }

    with open(os.path.join(models_dir, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta_record, f, indent=2)

    print(f"All artifacts and metadata saved to {models_dir}/")
    print("=" * 70)
    return meta_record


if __name__ == "__main__":
    train_and_benchmark_models()

