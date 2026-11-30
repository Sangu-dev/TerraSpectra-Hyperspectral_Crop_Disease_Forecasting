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
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import HyperspectralDataLoader
from src.feature_extraction import HyperspectralFeatureExtractor, get_feature_names
from src.preprocessing import SpectralPreprocessor, split_and_partition_data


def train_and_benchmark_models(
    data_path: str = "dataset/raw/wheat_hyperspectral_signatures.csv",
    metadata_path: str = "dataset/raw/metadata.json",
    models_dir: str = "models",
    processed_dir: str = "dataset/processed",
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
    print(f"[2/7] Stratified split: {len(X_train_raw)} train samples, {len(X_test_raw)} test samples.")

    # 3. Fit preprocessing strictly on train partition (zero data leakage)
    preprocessor = SpectralPreprocessor(
        use_sg=True, sg_window=11, sg_poly=2, use_derivative=True, use_snv=True, standardize=True
    )
    preprocessor.fit(X_train_raw)
    X_train_proc = preprocessor.transform(X_train_raw)
    X_test_proc = preprocessor.transform(X_test_raw)
    print(f"[3/7] Spectral Preprocessing completed: SG smoothing, 1st deriv, SNV, and standardization applied.")

    # 4. Fit feature extractor (Vegetation Indices + PCA)
    n_pca = 10
    feature_extractor = HyperspectralFeatureExtractor(n_components=n_pca, random_state=random_state)
    feature_extractor.fit(X_train_raw, y_class_train, wavelengths)
    X_train_feats = feature_extractor.transform(X_train_raw, wavelengths)
    X_test_feats = feature_extractor.transform(X_test_raw, wavelengths)

    feature_names = get_feature_names(n_pca)
    print(f"[4/7] Feature extraction completed: {X_train_feats.shape[1]} engineered features (VIs + PCA).")
    print(f"      Top 5 diagnostic bands: {feature_extractor.top_band_wavelengths[:5]} nm")

    # Save processed tabular datasets
    train_df = pd.DataFrame(X_train_feats, columns=feature_names)
    train_df["condition"] = y_class_train
    train_df["disease_severity_index"] = y_dsi_train
    train_df["pre_symptomatic_risk"] = y_risk_train
    train_df.to_csv(os.path.join(processed_dir, "train_features.csv"), index=False)

    test_df = pd.DataFrame(X_test_feats, columns=feature_names)
    test_df["condition"] = y_class_test
    test_df["disease_severity_index"] = y_dsi_test
    test_df["pre_symptomatic_risk"] = y_risk_test
    test_df.to_csv(os.path.join(processed_dir, "test_features.csv"), index=False)
    print(f"      Saved processed train and test sets to {processed_dir}/")

    # 5. Define candidate classification algorithms
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state, C=1.0),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state),
        "Support Vector Machine (RBF)": SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=random_state),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=100, random_state=random_state),
    }

    # 6. Train and benchmark classifiers with 5-fold CV
    print("\n[5/7] Benchmarking Disease Classification Models (5-Fold Stratified CV)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    classifier_results = []
    trained_classifiers = {}

    for name, clf in classifiers.items():
        t0 = time.time()
        cv_scores = cross_val_score(clf, X_train_feats, y_class_train, cv=cv, scoring="f1_macro")
        clf.fit(X_train_feats, y_class_train)
        fit_time = time.time() - t0

        y_pred = clf.predict(X_test_feats)
        test_acc = accuracy_score(y_class_test, y_pred)
        test_f1 = f1_score(y_class_test, y_pred, average="macro")

        trained_classifiers[name] = clf
        classifier_results.append({
            "Model": name,
            "CV_F1_Mean": float(np.mean(cv_scores)),
            "CV_F1_Std": float(np.std(cv_scores)),
            "Test_Accuracy": float(test_acc),
            "Test_F1_Macro": float(test_f1),
            "Train_Time_Sec": round(fit_time, 3),
        })
        print(f"  -> {name:<30} | CV F1: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f}) | Test F1: {test_f1:.4f} | Acc: {test_acc:.4f}")

    clf_summary_df = pd.DataFrame(classifier_results).sort_values(by="Test_F1_Macro", ascending=False)

    # Select champion classifier
    best_clf_name = clf_summary_df.iloc[0]["Model"]
    best_classifier = trained_classifiers[best_clf_name]
    print(f"\nChampion Classifier Selected: {best_clf_name} (Test Macro F1: {clf_summary_df.iloc[0]['Test_F1_Macro']:.4f})")

    # 7. Train Disease Severity Regressors (for DSI % forecasting)
    print("\n[6/7] Training Disease Severity & Progression Regressors (DSI %)...")
    regressors = {
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=random_state),
        "HistGradientBoosting Regressor": HistGradientBoostingRegressor(max_iter=100, random_state=random_state),
    }

    regressor_results = []
    trained_regressors = {}

    for name, reg in regressors.items():
        t0 = time.time()
        reg.fit(X_train_feats, y_dsi_train)
        fit_time = time.time() - t0

        y_dsi_pred = reg.predict(X_test_feats)
        mae = mean_absolute_error(y_dsi_test, y_dsi_pred)
        rmse = np.sqrt(mean_squared_error(y_dsi_test, y_dsi_pred))
        r2 = r2_score(y_dsi_test, y_dsi_pred)

        trained_regressors[name] = reg
        regressor_results.append({
            "Model": name,
            "Test_MAE": float(mae),
            "Test_RMSE": float(rmse),
            "Test_R2": float(r2),
            "Train_Time_Sec": round(fit_time, 3),
        })
        print(f"  -> {name:<30} | MAE: {mae:.2f}% | RMSE: {rmse:.2f}% | R2: {r2:.4f}")

    reg_summary_df = pd.DataFrame(regressor_results).sort_values(by="Test_R2", ascending=False)
    best_reg_name = reg_summary_df.iloc[0]["Model"]
    best_regressor = trained_regressors[best_reg_name]
    print(f"Champion Severity Regressor Selected: {best_reg_name} (R2: {reg_summary_df.iloc[0]['Test_R2']:.4f})")

    # 8. Serialize artifacts to models/
    print("\n[7/7] Serializing models, transformers, and experimental configuration...")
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
        "n_samples_train": len(X_train_raw),
        "n_samples_test": len(X_test_raw),
        "n_features_engineered": X_train_feats.shape[1],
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

