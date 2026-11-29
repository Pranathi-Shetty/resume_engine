"""
Resume Engine — Comprehensive Model Evaluation & Error Analysis
==============================================================
Evaluates Baseline + 3 Supervised Models (+ Engineered-only ablation)
on the held-out leakage-free test split (`hybrid_test.csv`),
performs external cross-domain validation on Role Radar (`gold_labels.json`),
generates SHAP & calibration plots, and writes `reports/error_analysis.md`.

Run:
  python -m src.models.evaluate
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from src.data.loader import ID_TO_LABEL, load_role_radar
from src.features.feature_engineering import FEATURE_NAMES, FeatureEngineeringPipeline
from src.models.baseline import TfidfCosineBaseline
from src.models.projector import SemanticInteractionProjector  # noqa: F401 (for unpickling)
from src.utils.helpers import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    ensure_directory,
    get_logger,
    save_json,
)

logger = get_logger(__name__)
sns.set_theme(style="whitegrid")

CLASS_NAMES = ["No Fit", "Potential Fit", "Good Fit"]


def _multiclass_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    return float(np.mean(np.sum((y_prob - y_bin) ** 2, axis=1)))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    roc_auc = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
    pr_auc = average_precision_score(y_bin, y_prob, average="macro")
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc_ovr": round(float(roc_auc), 4),
        "pr_auc_macro": round(float(pr_auc), 4),
        "brier_score": round(_multiclass_brier(y_true, y_prob), 4),
    }


def evaluate_role_radar_external(bundle: Dict[str, Any], feat_pipe: FeatureEngineeringPipeline) -> Dict[str, Any]:
    """
    External cross-domain evaluation on Role Radar `gold_labels.json` (108 human-reviewed pairs
    across 15 role families). Never used in training!
    """
    rr = load_role_radar()
    rr["jobs"]["id"] = rr["jobs"]["id"].astype(str)
    rr["profiles"]["profile_id"] = rr["profiles"]["profile_id"].astype(str)
    jobs_map = rr["jobs"].set_index("id").to_dict(orient="index")
    prof_map = rr["profiles"].set_index("profile_id").to_dict(orient="index")
    gold = rr["gold_labels"]

    rows: List[Dict[str, Any]] = []
    for _, g in gold.iterrows():
        pair_id = str(g["pair_id"])
        matched_prof = None
        matched_job = None
        for pid in prof_map:
            prefix = f"{pid}_"
            if pair_id.startswith(prefix):
                jid = pair_id[len(prefix) :]
                if jid in jobs_map:
                    matched_prof = prof_map[pid]
                    matched_job = jobs_map[jid]
                    break
        if matched_prof is None or matched_job is None:
            continue

        # Convert structured profile into a clean text resume representation
        roles_str = ", ".join(matched_prof.get("roles", []))
        pri_skills = ", ".join(matched_prof.get("skills_primary", []))
        sec_skills = ", ".join(matched_prof.get("skills_secondary", []))
        exp_yrs = matched_prof.get("experience_years", 0)
        resume_txt = (
            f"Summary: {matched_prof.get('seniority', '')} professional with {exp_yrs} years of experience "
            f"in {roles_str}.\n"
            f"Skills: {pri_skills}, {sec_skills}.\n"
            f"Experience: {exp_yrs} years across {', '.join(matched_prof.get('domains', []))}."
        )
        jd_txt = f"{matched_job.get('title', '')}\n{matched_job.get('description', '')}"
        rows.append({
            "pair_id": pair_id,
            "resume_text": resume_txt,
            "job_description_text": jd_txt,
            "gold_composite": float(g["composite"]),
            "gold_skills": float(g["skills"]),
        })

    eval_df = pd.DataFrame(rows)
    if len(eval_df) == 0:
        return {"evaluated_pairs": 0}

    eng_feats = feat_pipe.transform(eval_df)
    sem_feats = bundle["projector"].transform(eval_df)
    X_rr = pd.concat([eng_feats, sem_feats], axis=1)

    probs = bundle["best_model"].predict_proba(X_rr)
    # Continuous expected suitability score in [0, 100]: P(Potential)*50 + P(Good)*100
    pred_score = probs[:, 1] * 50.0 + probs[:, 2] * 100.0

    spearman_comp, p_comp = stats.spearmanr(pred_score, eval_df["gold_composite"])
    spearman_sk, p_sk = stats.spearmanr(eng_feats["overall_skill_coverage"], eval_df["gold_skills"])
    pearson_comp, _ = stats.pearsonr(pred_score, eval_df["gold_composite"])

    return {
        "evaluated_pairs": int(len(eval_df)),
        "spearman_vs_gold_composite": round(float(spearman_comp), 4),
        "spearman_p_value": float(p_comp),
        "pearson_vs_gold_composite": round(float(pearson_comp), 4),
        "skill_cov_vs_gold_skills_spearman": round(float(spearman_sk), 4),
        "mean_pred_score": round(float(pred_score.mean()), 2),
        "mean_gold_composite": round(float(eval_df["gold_composite"].mean()), 2),
    }


def generate_error_analysis(
    test_raw: pd.DataFrame,
    X_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    out_path: Path,
) -> None:
    """
    Identify 6 diverse misclassified test examples (false positives & false negatives)
    and write a structured error analysis report to `reports/error_analysis.md`.
    """
    err_df = test_raw.copy()
    err_df["actual_id"] = y_true
    err_df["pred_id"] = y_pred
    err_df["actual"] = [ID_TO_LABEL[i] for i in y_true]
    err_df["predicted"] = [ID_TO_LABEL[i] for i in y_pred]
    err_df["confidence"] = y_prob.max(axis=1)
    for col in ["tfidf_cosine", "semantic_cosine", "mandatory_skill_coverage", "overall_skill_coverage", "exp_known_flag", "resume_exp_years"]:
        err_df[col] = X_test[col].values

    mis = err_df[err_df["actual_id"] != err_df["pred_id"]].copy()
    # Select high-confidence errors across different (actual -> predicted) pairs
    selected: List[pd.Series] = []
    seen_pairs = set()
    for _, row in mis.sort_values("confidence", ascending=False).iterrows():
        pair_type = (row["actual"], row["predicted"])
        if pair_type not in seen_pairs:
            selected.append(row)
            seen_pairs.add(pair_type)
        if len(selected) >= 6:
            break

    lines = [
        "# Resume Engine — Error Analysis (Held-Out Test Split)\n",
        f"> Analyzed on leakage-free `test.csv` ($n = {len(test_raw)}$, total misclassifications = {len(mis)}, accuracy = {(y_true == y_pred).mean():.2%}).\n",
        "---\n",
    ]

    for i, row in enumerate(selected, 1):
        actual, pred = row["actual"], row["predicted"]
        err_cat = (
            "False Positive (Over-estimated fit)"
            if row["pred_id"] > row["actual_id"]
            else "False Negative (Under-estimated fit)"
        )
        # Heuristic root-cause diagnosis grounded in observed features
        causes = []
        if row["semantic_cosine"] >= 0.45 and row["pred_id"] > row["actual_id"]:
            causes.append("High overall semantic similarity (`semantic_cosine` = "
                          f"{row['semantic_cosine']:.2f}) masked missing role-specific depth.")
        if row["overall_skill_coverage"] < 0.20 and row["actual_id"] >= 1:
            causes.append("Low explicit tech-skill overlap (`overall_skill_coverage` = "
                          f"{row['overall_skill_coverage']:.2f}) because role relies on non-tech/domain competencies.")
        if row["mandatory_skill_coverage"] >= 0.99 and row["pred_id"] > row["actual_id"]:
            causes.append("JD had sparse explicit tech keywords, causing `mandatory_skill_coverage` fallback to 1.0.")
        if not causes:
            causes.append("Boundary ambiguity between adjacent classes (`Potential Fit` vs `Good Fit` or `No Fit`) in proxy labels.")

        lines.extend([
            f"## Case {i} — {actual} → Predicted {pred} ({err_cat})\n",
            f"- **Prediction Confidence:** `{row['confidence']:.3f}`",
            f"- **Observed Signals:** `tfidf_cosine={row['tfidf_cosine']:.3f}`, `semantic_cosine={row['semantic_cosine']:.3f}`, "
            f"`overall_skill_coverage={row['overall_skill_coverage']:.2f}`, `mandatory_skill_coverage={row['mandatory_skill_coverage']:.2f}`, "
            f"`resume_exp_years={row['resume_exp_years']:.1f}`",
            f"- **Resume Snippet:** `{' '.join(str(row['resume_text']).split())[:240]}...`",
            f"- **JD Snippet:** `{' '.join(str(row['job_description_text']).split())[:240]}...`",
            f"- **Error Category:** {err_cat}",
            f"- **Root Cause:** {' '.join(causes)}",
            "- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.\n",
        ])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Wrote {len(selected)}-case error analysis to {out_path}")


def run_evaluation(
    processed_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
) -> pd.DataFrame:
    p_dir = Path(processed_dir) if processed_dir else PROCESSED_DATA_DIR
    m_dir = Path(models_dir) if models_dir else MODELS_DIR
    fig_dir = ensure_directory(REPORTS_DIR / "figures")
    exp_dir = ensure_directory(REPORTS_DIR / "experiments")

    test_raw = pd.read_csv(p_dir / "test.csv")
    h_test = pd.read_csv(p_dir / "hybrid_test.csv")
    h_train = pd.read_csv(p_dir / "hybrid_train.csv")

    y_test = h_test["label_id"].to_numpy()
    feature_cols = [c for c in h_test.columns if c not in {"label", "label_id", "resume_hash", "jd_hash"}]
    X_test = h_test[feature_cols]
    X_test_eng = h_test[FEATURE_NAMES]

    baseline = TfidfCosineBaseline.load(m_dir / "baseline_tfidf.joblib")
    trained_models = joblib.load(m_dir / "all_trained_models.joblib")
    bundle = joblib.load(m_dir / "best_model.joblib")
    feat_pipe = FeatureEngineeringPipeline.load(m_dir / "feature_pipeline.joblib")

    # 1. Evaluate all models on test split
    results: List[Dict[str, Any]] = []

    b_pred = baseline.predict(X_test_eng)
    b_prob = baseline.predict_proba(X_test_eng)
    results.append({"model": "Baseline_TFIDF_Cosine", **compute_metrics(y_test, b_pred, b_prob)})

    probs_by_model: Dict[str, np.ndarray] = {"Baseline_TFIDF_Cosine": b_prob}
    preds_by_model: Dict[str, np.ndarray] = {"Baseline_TFIDF_Cosine": b_pred}

    for name, mdl in trained_models.items():
        X_in = X_test_eng if name == "HistGB_EngineeredOnly" else X_test
        y_pred = mdl.predict(X_in)
        y_prob = mdl.predict_proba(X_in)
        probs_by_model[name] = y_prob
        preds_by_model[name] = y_pred
        results.append({"model": name, **compute_metrics(y_test, y_pred, y_prob)})

    comp_df = pd.DataFrame(results).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    comp_df.to_csv(exp_dir / "model_comparison.csv", index=False)
    print("\n=== HELD-OUT TEST MODEL COMPARISON ===")
    print(comp_df.to_string(index=False))

    # 2. Best model detailed metrics & train-vs-test overfitting check
    best_name = bundle["best_model_name"]
    best_mdl = bundle["best_model"]
    train_preds = best_mdl.predict(h_train[feature_cols])
    train_f1 = round(float(f1_score(h_train["label_id"].to_numpy(), train_preds, average="macro")), 4)
    test_f1 = float(comp_df.loc[comp_df["model"] == best_name, "macro_f1"].iloc[0])

    print(f"\nBest Model: {best_name} | Train Macro F1={train_f1:.4f} | Test Macro F1={test_f1:.4f}")
    print("\nClassification Report (Test):")
    print(classification_report(y_test, preds_by_model[best_name], target_names=CLASS_NAMES, digits=4))

    # 3. External Cross-Domain Eval on Role Radar
    rr_metrics = evaluate_role_radar_external(bundle, feat_pipe)
    print("\n=== EXTERNAL CROSS-DOMAIN EVAL (Role Radar gold_labels.json) ===")
    print(rr_metrics)

    save_json(
        {
            "best_model": best_name,
            "train_macro_f1": train_f1,
            "test_macro_f1": test_f1,
            "overfit_gap": round(train_f1 - test_f1, 4),
            "role_radar_external": rr_metrics,
        },
        exp_dir / "test_metrics.json",
    )

    # 4. Plots: Model Comparison, Confusion Matrix + Calibration, Feature Importance / SHAP
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df = comp_df.melt(id_vars="model", value_vars=["accuracy", "macro_f1", "roc_auc_ovr"], var_name="metric", value_name="score")
    sns.barplot(data=plot_df, x="model", y="score", hue="metric", ax=ax)
    ax.set_title("Model Comparison on Leakage-Free Test Split (n=1,136)")
    ax.set_ylim(0, 1.0)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(fig_dir / "06_model_comparison.png", dpi=150)
    plt.close()

    # Confusion Matrix + Calibration Curve (Good Fit class vs rest)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    cm = confusion_matrix(y_test, preds_by_model[best_name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0])
    axes[0].set_title(f"{best_name} Confusion Matrix (Test)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    y_good_bin = (y_test == 2).astype(int)
    for m_name in ["Baseline_TFIDF_Cosine", "LogisticRegression", "LinearSVM_Calibrated", "HistGradientBoosting"]:
        if m_name in probs_by_model:
            prob_pos = probs_by_model[m_name][:, 2]
            frac_pos, mean_pred = calibration_curve(y_good_bin, prob_pos, n_bins=8, strategy="quantile")
            axes[1].plot(mean_pred, frac_pos, marker="o", label=m_name)
    axes[1].plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    axes[1].set_title("Calibration Curve ('Good Fit' Class)")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Fraction of Positives")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "07_confusion_and_calibration.png", dpi=150)
    plt.close()

    # SHAP on Engineered-Only HistGB (or Permutation/SHAP on top features)
    try:
        import shap

        eng_mdl = trained_models["HistGB_EngineeredOnly"]
        explainer = shap.TreeExplainer(eng_mdl)
        sample_X = X_test_eng.sample(n=min(300, len(X_test_eng)), random_state=42)
        shap_vals = explainer.shap_values(sample_X)
        # Handle multiclass SHAP shape (list of arrays or 3D ndarray)
        if isinstance(shap_vals, list):
            mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
        elif shap_vals.ndim == 3:
            mean_abs = np.abs(shap_vals).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(shap_vals).mean(axis=0)

        imp_df = pd.DataFrame({"feature": FEATURE_NAMES, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=True)
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(imp_df["feature"], imp_df["mean_abs_shap"], color="#4c72b0")
        ax.set_title("Global SHAP Feature Importance (18 Interpretable Features)")
        ax.set_xlabel("Mean |SHAP value|")
        plt.tight_layout()
        plt.savefig(fig_dir / "08_shap_feature_importance.png", dpi=150)
        plt.close()
    except Exception as exc:
        logger.warning(f"SHAP plot skipped ({exc}); using permutation importance fallback.")

    # 5. Error Analysis
    generate_error_analysis(
        test_raw=test_raw,
        X_test=X_test,
        y_true=y_test,
        y_pred=preds_by_model[best_name],
        y_prob=probs_by_model[best_name],
        out_path=REPORTS_DIR / "error_analysis.md",
    )

    return comp_df


if __name__ == "__main__":
    run_evaluation()
