"""
Resume Engine — Standalone Prediction Interface
==============================================
Public callable API: `predict(resume, job_description) -> dict`

Works completely independently of Streamlit and returns a strictly
JSON-serializable dictionary conforming to the Resume Engine output contract.

Scoring & Decision Methodology:
  1. Parse resume (PDF bytes/path or plain text) and job description.
  2. Extract normalized ESCO + custom skills with negation & context tags.
  3. Compute 18 engineered features + 80 PCA-MiniLM interaction features
     using fitted `feature_pipeline.joblib` and `best_model.joblib`.
  4. Compute ML expected suitability score in [0, 100]:
       ml_score = 100 * (0.5 * P(Potential Fit) + 1.0 * P(Good Fit))
     Note: This is an alignment score over proxy suitability labels,
     NOT a probability of getting hired.
  5. Run 5-state deterministic requirement verification and apply the
     mandatory-requirement safeguard (high ML score cannot override an
     explicitly unmet mandatory requirement).
  6. Run uncertainty & abstention checks (`manual_review_required`).
  7. Generate verbatim evidence, explanations, and counterfactual recommendations.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import joblib
import numpy as np
import pandas as pd

from src.data.loader import ID_TO_LABEL
from src.features.feature_engineering import FEATURE_NAMES, FeatureEngineeringPipeline
from src.intelligence.explanation_engine import generate_explanations
from src.intelligence.recommendation_engine import generate_recommendations
from src.intelligence.requirement_verifier import apply_mandatory_gate, verify_requirements
from src.intelligence.uncertainty_engine import assess_uncertainty
from src.models.projector import SemanticInteractionProjector  # noqa: F401
from src.nlp.semantic_matcher import SemanticMatcher
from src.nlp.skill_extractor import detect_keyword_stuffing, extract_skills_from_text
from src.nlp.skill_taxonomy import get_taxonomy
from src.parsing.job_parser import parse_job_description
from src.parsing.resume_parser import ResumeExtractionError, parse_resume
from src.utils.helpers import MODELS_DIR, get_logger

logger = get_logger(__name__)

# Map internal training labels to external decision-support categories
EXTERNAL_SUITABILITY_MAP: Dict[str, str] = {
    "Good Fit": "Suitable",
    "Potential Fit": "Partially Suitable",
    "No Fit": "Unsuitable",
    "Unknown": "Unknown",
}


@lru_cache(maxsize=1)
def _load_prediction_artifacts() -> Tuple[FeatureEngineeringPipeline, Dict[str, Any], SemanticMatcher]:
    """Load and cache fitted feature pipeline, model bundle, and MiniLM matcher."""
    feat_pipe = FeatureEngineeringPipeline.load(MODELS_DIR / "feature_pipeline.joblib")
    bundle = joblib.load(MODELS_DIR / "best_model.joblib")
    matcher = SemanticMatcher(use_embeddings=True)
    return feat_pipe, bundle, matcher


def _malformed_response(reason: str) -> Dict[str, Any]:
    """Return a clean, JSON-serializable abstention payload for invalid/empty inputs."""
    return {
        "matching_score": 0.0,
        "suitability": "Unknown",
        "matched_skills": [],
        "missing_mandatory_requirements": [],
        "unverified_skills": [],
        "requirement_assessment": [],
        "experience_assessment": {
            "candidate_years": None,
            "required_years": None,
            "status": "UNKNOWN",
            "has_contradiction": False,
        },
        "qualification_assessment": {
            "candidate_degrees": [],
            "required_degrees": [],
            "compatible": None,
            "status": "UNKNOWN",
        },
        "evidence": [],
        "confidence_assessment": {
            "model_confidence": 0.0,
            "decision_margin": 0.0,
            "normalized_entropy": 1.0,
            "evidence_coverage": 0.0,
            "reliability": "Low",
            "manual_review_required": True,
            "abstention_reasons": [reason],
            "class_probabilities": {
                "No Fit": 0.0,
                "Potential Fit": 0.0,
                "Good Fit": 0.0,
            },
            "calibration_note": (
                "Model confidence reflects classifier certainty on proxy fit labels, "
                "not probability of successful employment."
            ),
        },
        "explanation": [f"Unable to produce a reliable assessment: {reason}"],
        "improvement_recommendations": [
            "Provide a complete, readable resume (PDF or plain text) and job description."
        ],
        "manual_review_required": True,
    }


def _has_meaningful_alpha(text: str, min_words: int = 3) -> bool:
    alpha_words = re.findall(r"[a-zA-Z]{2,}", text or "")
    return len(alpha_words) >= min_words


def predict(
    resume: Union[str, Path, bytes],
    job_description: str,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluate candidate suitability against a job description.

    Args:
        resume: Plain-text resume string, Path to a `.pdf`/`.docx`/`.txt` file, or raw file bytes.
        job_description: Plain-text job description.
        filename: Optional original filename when `resume` is passed as raw bytes.

    Returns:
        JSON-serializable dictionary matching the Resume Engine output contract.
    """
    # 1. Validate inputs gracefully
    if not isinstance(job_description, str) or not _has_meaningful_alpha(job_description, min_words=2):
        return _malformed_response("Job description is empty or lacks meaningful text.")

    is_file_input = isinstance(resume, (Path, bytes, bytearray)) or (
        isinstance(resume, str)
        and len(resume) < 512
        and resume.lower().endswith((".pdf", ".docx", ".txt"))
        and Path(resume).exists()
    )

    try:
        parsed_res = parse_resume(resume, is_file=is_file_input, filename=filename)
    except (ResumeExtractionError, TypeError, ValueError) as exc:
        return _malformed_response(f"Resume parsing error: {exc}")

    if not _has_meaningful_alpha(parsed_res.clean_text, min_words=3):
        return _malformed_response("Resume contains no meaningful alphabetic content.")

    try:
        parsed_jd = parse_job_description(job_description)
    except (TypeError, ValueError) as exc:
        return _malformed_response(f"Job description parsing error: {exc}")

    # 2. Extract skills using ESCO + custom tech taxonomy
    taxonomy = get_taxonomy()
    res_skills = extract_skills_from_text(
        parsed_res.clean_text,
        sections=parsed_res.sections,
        taxonomy=taxonomy,
        enable_fuzzy=True,
    )
    is_stuffed, _ = detect_keyword_stuffing(res_skills)

    jd_all_skills: Set[str] = {
        k
        for k, v in extract_skills_from_text(
            parsed_jd.clean_text, taxonomy=taxonomy, enable_fuzzy=False
        ).items()
        if not v.negated
    }
    jd_mand_skills: Set[str] = {
        k
        for k, v in extract_skills_from_text(
            "\n".join(parsed_jd.mandatory_clauses), taxonomy=taxonomy, enable_fuzzy=False
        ).items()
        if not v.negated
    }
    jd_pref_skills: Set[str] = {
        k
        for k, v in extract_skills_from_text(
            "\n".join(parsed_jd.preferred_clauses), taxonomy=taxonomy, enable_fuzzy=False
        ).items()
        if not v.negated
    }
    if not jd_mand_skills and jd_all_skills:
        jd_mand_skills = jd_all_skills - jd_pref_skills

    # 3. Feature extraction & supervised ML prediction
    feat_pipe, bundle, matcher = _load_prediction_artifacts()
    pair_df = pd.DataFrame(
        [{"resume_text": parsed_res.clean_text, "job_description_text": parsed_jd.clean_text}]
    )
    eng_feats = feat_pipe.transform(pair_df)
    sem_feats = bundle["projector"].transform(pair_df, matcher=matcher)
    X_pair = pd.concat([eng_feats[FEATURE_NAMES], sem_feats], axis=1)[bundle["feature_columns"]]

    probs = bundle["best_model"].predict_proba(X_pair)[0]
    pred_id = int(np.argmax(probs))
    ml_label = ID_TO_LABEL[pred_id]
    ml_score = float(probs[1] * 50.0 + probs[2] * 100.0)

    # 4. Deterministic verification & mandatory gating
    verification = verify_requirements(
        parsed_res=parsed_res,
        res_skills=res_skills,
        parsed_jd=parsed_jd,
        jd_mand_skills=jd_mand_skills,
        jd_pref_skills=jd_pref_skills,
        jd_all_skills=jd_all_skills,
        taxonomy=taxonomy,
    )

    gated_internal_label, gated_score = apply_mandatory_gate(ml_label, ml_score, verification)

    # Guard against keyword stuffing inflating ML score when no production evidence exists
    if is_stuffed and gated_internal_label == "Good Fit":
        gated_internal_label = "Potential Fit"
        gated_score = min(gated_score, 55.0)

    final_suitability = EXTERNAL_SUITABILITY_MAP.get(gated_internal_label, "Unknown")

    # 5. Uncertainty & Abstention
    confidence_assessment = assess_uncertainty(
        class_probs=probs,
        parsed_res=parsed_res,
        verification=verification,
        keyword_stuffing=is_stuffed,
        ml_suitability=ml_label,
        final_suitability=gated_internal_label,
    )

    # 6. Explanations & Recommendations
    explanations = generate_explanations(
        final_suitability=final_suitability,
        matching_score=gated_score,
        parsed_res=parsed_res,
        parsed_jd=parsed_jd,
        verification=verification,
        uncertainty=confidence_assessment,
        engineered_row=eng_feats,
    )
    recommendations = generate_recommendations(
        parsed_res=parsed_res,
        res_skills=res_skills,
        parsed_jd=parsed_jd,
        verification=verification,
        keyword_stuffing=is_stuffed,
    )

    # Experience & Qualification summaries
    exp_items = [it for it in verification.items if it.category == "experience"]
    qual_items = [it for it in verification.items if it.category == "qualification"]

    experience_assessment = {
        "candidate_years": parsed_res.total_experience_years,
        "required_years": parsed_jd.min_experience_years,
        "has_internship_only": parsed_res.has_internship_only,
        "has_contradiction": parsed_res.has_timeline_contradiction,
        "status": exp_items[0].status if exp_items else ("SATISFIED" if parsed_res.total_experience_years else "UNKNOWN"),
    }
    qualification_assessment = {
        "candidate_degrees": parsed_res.degrees,
        "required_degrees": parsed_jd.required_degrees,
        "certifications_found": parsed_res.certifications,
        "compatible": bool(eng_feats.iloc[0]["degree_compatible"] == 1.0),
        "status": qual_items[0].status if qual_items else ("SATISFIED" if parsed_res.degrees else "UNKNOWN"),
    }

    evidence_list = [it.to_dict() for it in verification.items]

    result: Dict[str, Any] = {
        "matching_score": round(float(gated_score), 1),
        "suitability": final_suitability,
        "matched_skills": verification.matched_skills,
        "missing_mandatory_requirements": verification.missing_mandatory_requirements,
        "unverified_skills": verification.unverified_skills,
        "requirement_assessment": evidence_list,
        "experience_assessment": experience_assessment,
        "qualification_assessment": qualification_assessment,
        "evidence": [
            {
                "requirement": it["requirement"],
                "status": it["status"],
                "evidence": it["extracted_evidence"],
                "section": it["section"],
            }
            for it in evidence_list
        ],
        "confidence_assessment": confidence_assessment,
        "explanation": explanations,
        "improvement_recommendations": recommendations,
        "manual_review_required": bool(confidence_assessment["manual_review_required"]),
    }

    # Guarantee strict JSON serializability
    json.dumps(result)
    return result
