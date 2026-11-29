"""
Resume Engine — Supervised Model Training & Hyperparameter Optimization
======================================================================
Trains and compares 3 supervised architectures on leakage-free splits:
  1. Logistic Regression (L2-regularized, class-balanced)
  2. Linear SVM (LinearSVC + Platt/Sigmoid probability calibration)
  3. HistGradientBoostingClassifier (native GBDT with sample balancing)

Combines:
  - 18 interpretable hybrid features (Phase 6)
  - PCA-compressed semantic interaction features from all-MiniLM-L6-v2
    fitted strictly on the training split (0 data leakage).

Run:
  python -m src.models.train
"""

from __future__ import annotations

import os

# Guard against Windows OpenMP thread contention between PyTorch and scikit-learn
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from src.features.feature_engineering import FEATURE_NAMES
from src.models.baseline import TfidfCosineBaseline
from src.models.projector import SemanticInteractionProjector
from src.nlp.semantic_matcher import SemanticMatcher
from src.utils.helpers import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    ensure_directory,
    get_logger,
    save_json,
)

logger = get_logger(__name__)


def _cv_macro_f1(
    estimator_fn,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    use_sample_weights: bool = False,
    n_splits: int = 5,
) -> float:
    """Run StratifiedGroupKFold CV grouped by resume_hash and return mean Macro F1."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores: List[float] = []
    for tr_idx, va_idx in sgkf.split(X, y, groups=groups):
        est = estimator_fn()
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]
        if use_sample_weights:
            sw = compute_sample_weight("balanced", y_tr)
            est.fit(X_tr, y_tr, sample_weight=sw)
        else:
            est.fit(X_tr, y_tr)
        preds = est.predict(X_va)
        scores.append(f1_score(y_va, preds, average="macro", zero_division=0))
    return float(np.mean(scores))


def train_all_models(
    processed_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Full Phase 7 training & CV hyperparameter selection workflow.
    Returns paths and validation Macro F1 summary.
    """
    p_dir = Path(processed_dir) if processed_dir else PROCESSED_DATA_DIR
    m_dir = ensure_directory(Path(models_dir) if models_dir else MODELS_DIR)

    # Load raw texts (for semantic projector) & 18 engineered features
    train_raw = pd.read_csv(p_dir / "train.csv")
    val_raw = pd.read_csv(p_dir / "val.csv")
    test_raw = pd.read_csv(p_dir / "test.csv")

    f_train = pd.read_csv(p_dir / "features_train.csv")
    f_val = pd.read_csv(p_dir / "features_val.csv")
    f_test = pd.read_csv(p_dir / "features_test.csv")

    y_train = f_train["label_id"].to_numpy()
    y_val = f_val["label_id"].to_numpy()
    groups_train = f_train["resume_hash"].to_numpy()

    proj_path = m_dir / "semantic_projector.joblib"
    h_train_path = p_dir / "hybrid_train.csv"
    h_val_path = p_dir / "hybrid_val.csv"
    h_test_path = p_dir / "hybrid_test.csv"

    # 1. Fit (or load cached) SemanticInteractionProjector strictly on train_raw
    if h_train_path.exists() and h_val_path.exists() and h_test_path.exists():
        logger.info("Loading cached hybrid feature matrices...")
        X_train = pd.read_csv(h_train_path).drop(columns=["label", "label_id", "resume_hash", "jd_hash"])
        X_val = pd.read_csv(h_val_path).drop(columns=["label", "label_id", "resume_hash", "jd_hash"])
        X_test = pd.read_csv(h_test_path).drop(columns=["label", "label_id", "resume_hash", "jd_hash"])
        X_train_eng = f_train[FEATURE_NAMES].copy()
        X_val_eng = f_val[FEATURE_NAMES].copy()
        if proj_path.exists():
            projector = joblib.load(proj_path)
        else:
            matcher = SemanticMatcher(use_embeddings=True)
            projector = SemanticInteractionProjector().fit(train_raw, matcher=matcher)
            joblib.dump(projector, proj_path)
    else:
        matcher = SemanticMatcher(use_embeddings=True)
        projector = SemanticInteractionProjector().fit(train_raw, matcher=matcher)
        joblib.dump(projector, proj_path)

        sem_train = projector.transform(train_raw, matcher=matcher)
        sem_val = projector.transform(val_raw, matcher=matcher)
        sem_test = projector.transform(test_raw, matcher=matcher)

        X_train_eng = f_train[FEATURE_NAMES].copy()
        X_val_eng = f_val[FEATURE_NAMES].copy()

        X_train = pd.concat([X_train_eng, sem_train], axis=1)
        X_val = pd.concat([X_val_eng, sem_val], axis=1)
        X_test = pd.concat([f_test[FEATURE_NAMES].copy(), sem_test], axis=1)

        for name, X_mat, f_df in [
            ("train", X_train, f_train),
            ("val", X_val, f_val),
            ("test", X_test, f_test),
        ]:
            out_df = X_mat.copy()
            out_df["label"] = f_df["label"].values
            out_df["label_id"] = f_df["label_id"].values
            out_df["resume_hash"] = f_df["resume_hash"].values
            out_df["jd_hash"] = f_df["jd_hash"].values
            out_df.to_csv(p_dir / f"hybrid_{name}.csv", index=False)

    # 2. Baseline: TF-IDF + Cosine Similarity
    baseline = TfidfCosineBaseline().fit(X_val_eng, y_val)
    baseline.save(m_dir / "baseline_tfidf.joblib")

    experiment_log: List[Dict[str, Any]] = []
    trained_models: Dict[str, Any] = {}

    # 3. Model 1 — Logistic Regression (Hyperparameter tuning via StratifiedGroupKFold)
    best_lr_c, best_lr_cv = 1.0, -1.0
    for c_val in [0.05, 0.25, 1.0, 4.0]:
        cv_score = _cv_macro_f1(
            lambda c=c_val: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=42)),
            ]),
            X_train,
            y_train,
            groups_train,
        )
        experiment_log.append({"model": "LogisticRegression", "params": f"C={c_val}", "cv_macro_f1": round(cv_score, 4)})
        if cv_score > best_lr_cv:
            best_lr_cv, best_lr_c = cv_score, c_val

    lr_model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=best_lr_c, max_iter=2000, class_weight="balanced", random_state=42)),
    ]).fit(X_train, y_train)
    trained_models["LogisticRegression"] = lr_model
    logger.info(f"LogisticRegression best C={best_lr_c} | CV Macro F1={best_lr_cv:.4f}")

    # 4. Model 2 — Calibrated Linear SVM
    best_svm_c, best_svm_cv = 0.5, -1.0
    for c_val in [0.05, 0.25, 1.0, 2.5]:
        cv_score = _cv_macro_f1(
            lambda c=c_val: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", CalibratedClassifierCV(
                    LinearSVC(C=c, class_weight="balanced", dual="auto", max_iter=5000, random_state=42),
                    cv=3,
                    method="sigmoid",
                )),
            ]),
            X_train,
            y_train,
            groups_train,
        )
        experiment_log.append({"model": "LinearSVM_Calibrated", "params": f"C={c_val}", "cv_macro_f1": round(cv_score, 4)})
        if cv_score > best_svm_cv:
            best_svm_cv, best_svm_c = cv_score, c_val

    svm_model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=best_svm_c, class_weight="balanced", dual="auto", max_iter=5000, random_state=42),
            cv=3,
            method="sigmoid",
        )),
    ]).fit(X_train, y_train)
    trained_models["LinearSVM_Calibrated"] = svm_model
    logger.info(f"LinearSVM_Calibrated best C={best_svm_c} | CV Macro F1={best_svm_cv:.4f}")

    # 5. Model 3 — HistGradientBoostingClassifier (Hybrid, regularized to curb overfitting) & Engineered-only Ablation
    hgb_grid = [
        {"max_depth": 4, "learning_rate": 0.05, "max_iter": 160, "min_samples_leaf": 35, "l2_regularization": 3.0, "max_features": 0.75},
        {"max_depth": 5, "learning_rate": 0.05, "max_iter": 160, "min_samples_leaf": 30, "l2_regularization": 3.0, "max_features": 0.75},
        {"max_depth": 5, "learning_rate": 0.05, "max_iter": 180, "min_samples_leaf": 40, "l2_regularization": 5.0, "max_features": 0.70},
        {"max_depth": 4, "learning_rate": 0.06, "max_iter": 220, "min_samples_leaf": 30, "l2_regularization": 5.0, "max_features": 0.75},
    ]
    best_hgb_params: Dict[str, Any] = dict(hgb_grid[1])
    best_hgb_cv = -1.0
    for params in hgb_grid:
        cv_score = _cv_macro_f1(
            lambda p=params: HistGradientBoostingClassifier(**p, random_state=42),
            X_train,
            y_train,
            groups_train,
            use_sample_weights=True,
            n_splits=3,
        )
        experiment_log.append({
            "model": "HistGradientBoosting",
            "params": (
                f"depth={params['max_depth']},lr={params['learning_rate']},"
                f"iter={params['max_iter']},leaf={params['min_samples_leaf']},"
                f"l2={params['l2_regularization']},mf={params['max_features']}"
            ),
            "cv_macro_f1": round(cv_score, 4),
        })
        logger.info(
            f"  HGB CV depth={params['max_depth']} leaf={params['min_samples_leaf']} "
            f"l2={params['l2_regularization']} -> CV Macro F1={cv_score:.4f}"
        )
        if cv_score > best_hgb_cv:
            best_hgb_cv = cv_score
            best_hgb_params = dict(params)

    sw_train = compute_sample_weight("balanced", y_train)
    hgb_model = HistGradientBoostingClassifier(
        **best_hgb_params,
        random_state=42,
    ).fit(X_train, y_train, sample_weight=sw_train)
    trained_models["HistGradientBoosting"] = hgb_model
    logger.info(f"HistGradientBoosting best {best_hgb_params} | CV Macro F1={best_hgb_cv:.4f}")

    # Ablation: HistGradientBoosting on 18 engineered features ONLY (without semantic PCA)
    hgb_eng_only = HistGradientBoostingClassifier(
        **best_hgb_params,
        random_state=42,
    ).fit(X_train_eng, y_train, sample_weight=sw_train)
    trained_models["HistGB_EngineeredOnly"] = hgb_eng_only

    # 6. Select best model on uncalibrated validation Macro F1
    val_scores: Dict[str, float] = {}
    for name, mdl in trained_models.items():
        Xv = X_val_eng if name == "HistGB_EngineeredOnly" else X_val
        val_preds = mdl.predict(Xv)
        val_scores[name] = round(float(f1_score(y_val, val_preds, average="macro", zero_division=0)), 4)

    # Pick best full hybrid model
    best_name = max(["LogisticRegression", "LinearSVM_Calibrated", "HistGradientBoosting"], key=lambda k: val_scores[k])
    best_model = trained_models[best_name]

    # Post-hoc Platt/Sigmoid probability calibration on validation split for HistGradientBoosting
    if best_name == "HistGradientBoosting":
        calibrated_hgb = CalibratedClassifierCV(FrozenEstimator(hgb_model), method="sigmoid").fit(X_val, y_val)
        trained_models["HistGradientBoosting"] = calibrated_hgb
        best_model = calibrated_hgb
        logger.info("Applied post-hoc sigmoid probability calibration on validation split for HistGradientBoosting.")

    # Save artifacts
    bundle = {
        "best_model_name": best_name,
        "best_model": best_model,
        "projector": projector,
        "feature_columns": list(X_train.columns),
        "engineered_columns": FEATURE_NAMES,
        "val_macro_f1": val_scores,
    }
    joblib.dump(bundle, m_dir / "best_model.joblib")
    joblib.dump(trained_models, m_dir / "all_trained_models.joblib")

    exp_dir = ensure_directory(REPORTS_DIR / "experiments")
    pd.DataFrame(experiment_log).to_csv(exp_dir / "cv_tuning_log.csv", index=False)
    save_json({"val_macro_f1": val_scores, "best_model_name": best_name}, exp_dir / "training_summary.json")

    logger.info(f"Validation Macro F1: {val_scores} | Selected best model: {best_name}")
    return {"best_model_name": best_name, "val_macro_f1": val_scores}


if __name__ == "__main__":
    train_all_models()
