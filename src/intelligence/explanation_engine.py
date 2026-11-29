"""
Resume Engine — Explanation Engine
=================================
Generates human-readable, evidence-backed explanations combining:
  1. Deterministic requirement & evidence reasoning
  2. Local feature-driver contributions (SHAP / standardized deviations)
     clearly framed as model behavior, not factual proof.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.features.feature_engineering import FEATURE_NAMES
from src.intelligence.requirement_verifier import VerificationSummary
from src.parsing.job_parser import ParsedJobDescription
from src.parsing.resume_parser import ParsedResume


def generate_explanations(
    final_suitability: str,
    matching_score: float,
    parsed_res: ParsedResume,
    parsed_jd: ParsedJobDescription,
    verification: VerificationSummary,
    uncertainty: Dict[str, Any],
    engineered_row: Optional[pd.DataFrame] = None,
) -> List[str]:
    """
    Produce concise, traceable bullet-point explanations for the recruiter/candidate.
    """
    explanations: List[str] = [
        f"Overall assessment: '{final_suitability}' (score: {matching_score:.1f}/100) for role '{parsed_jd.job_title}' [{parsed_jd.job_category}]."
    ]

    if verification.matched_skills:
        explanations.append(
            f"Matched or partially matched skills ({len(verification.matched_skills)}): "
            f"{', '.join(verification.matched_skills[:8])}."
        )
    if verification.related_skills_matched:
        explanations.append(
            f"Transferable related skills (not counted as exact matches): {', '.join(verification.related_skills_matched[:5])}."
        )
    if verification.missing_mandatory_requirements:
        explanations.append(
            f"Unmet or unverified mandatory requirements: {', '.join(verification.missing_mandatory_requirements)}."
        )
    if verification.unverified_skills:
        explanations.append(
            f"Unverified JD skills (not found in resume; treated as UNKNOWN, not absent): {', '.join(verification.unverified_skills[:6])}."
        )

    # Experience & Education summary
    if parsed_res.total_experience_years is not None:
        req_str = f" vs {parsed_jd.min_experience_years:g}+ yrs required" if parsed_jd.min_experience_years else ""
        explanations.append(f"Documented experience: {parsed_res.total_experience_years:g} yrs{req_str}.")
    else:
        explanations.append("Experience duration: UNKNOWN (no explicit years or date ranges parsed).")

    if parsed_res.degrees:
        explanations.append(f"Education identified: {', '.join(parsed_res.degrees)}.")
    elif parsed_jd.required_degree_rank > 0:
        explanations.append("Education qualification: UNKNOWN (missing from resume).")

    if verification.mandatory_gate_triggered:
        explanations.append(
            "Mandatory-requirement safeguard applied: high text similarity cannot override missing or contradicted mandatory requirements."
        )

    # Quantitative model drivers (explicitly framed as signals, not factual proof)
    if engineered_row is not None and len(engineered_row) > 0:
        row = engineered_row.iloc[0]
        explanations.append(
            f"Model signal drivers (statistical indicators, not factual proof): "
            f"semantic_cosine={row.get('semantic_cosine', 0):.2f}, "
            f"tfidf_cosine={row.get('tfidf_cosine', 0):.2f}, "
            f"mandatory_skill_coverage={row.get('mandatory_skill_coverage', 0):.2f}."
        )

    if uncertainty.get("manual_review_required"):
        explanations.append(
            f"Manual review recommended ({'; '.join(uncertainty.get('abstention_reasons', []))})."
        )

    return explanations
