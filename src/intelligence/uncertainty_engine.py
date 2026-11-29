"""
Resume Engine — Uncertainty & Abstention Engine
==============================================
Evaluates prediction reliability, distinguishes confidence from hiring probability,
and flags `manual_review_required=True` when evidence is sparse, conflicting,
manipulated (keyword stuffing), or near decision boundaries.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from src.intelligence.requirement_verifier import VerificationSummary
from src.parsing.resume_parser import ParsedResume


def assess_uncertainty(
    class_probs: np.ndarray,
    parsed_res: ParsedResume,
    verification: VerificationSummary,
    keyword_stuffing: bool,
    ml_suitability: str,
    final_suitability: str,
) -> Dict:
    """
    Compute prediction confidence, normalized entropy, and abstention triggers.

    Note: Model confidence measures classifier certainty over proxy suitability
    labels — NOT the real-world probability of employment.
    """
    probs = np.clip(np.asarray(class_probs, dtype=float), 1e-6, 1.0)
    probs = probs / probs.sum()
    sorted_p = np.sort(probs)[::-1]
    top1 = float(sorted_p[0])
    margin = float(sorted_p[0] - sorted_p[1])

    # Normalized Shannon entropy in [0, 1] (0 = certain, 1 = uniform uncertainty)
    entropy = float(-np.sum(probs * np.log(probs)) / np.log(len(probs)))

    reasons: List[str] = []
    word_count = len(parsed_res.clean_text.split())

    if word_count < 25:
        reasons.append(f"Very sparse resume ({word_count} words); insufficient evidence.")
    if keyword_stuffing:
        reasons.append("Potential keyword stuffing detected without supporting production context.")
    if parsed_res.has_timeline_contradiction:
        reasons.append("Contradictory experience timeline detected.")
    if margin < 0.15 or top1 < 0.50:
        reasons.append(f"Low decision margin (top_prob={top1:.2f}, margin={margin:.2f}).")
    if ml_suitability != final_suitability:
        reasons.append(
            f"ML prediction ('{ml_suitability}') conflicted with mandatory requirement gate ('{final_suitability}')."
        )
    if verification.related_skills_matched and verification.missing_mandatory_requirements:
        reasons.append("Transferable/related skills found instead of exact mandatory requirements.")
    unextracted_mandatory = [
        it for it in verification.items
        if it.category == "requirement" and it.priority == "mandatory" and it.status == "UNKNOWN"
    ]
    if unextracted_mandatory:
        reasons.append(
            f"{len(unextracted_mandatory)} mandatory JD requirement clause(s) could not be automatically verified."
        )

    # Evidence completeness across verified items
    if verification.items:
        known_items = sum(1 for it in verification.items if it.status != "UNKNOWN")
        evidence_coverage = round(known_items / len(verification.items), 2)
        if evidence_coverage < 0.40 and len(verification.items) >= 2:
            reasons.append(f"Low verifiable evidence coverage ({evidence_coverage:.0%}).")
    else:
        evidence_coverage = 1.0 if word_count >= 25 else 0.0

    manual_review_required = len(reasons) > 0
    reliability = (
        "Low" if (manual_review_required and (word_count < 25 or parsed_res.has_timeline_contradiction or keyword_stuffing))
        else ("Moderate" if manual_review_required else "High")
    )

    return {
        "model_confidence": round(top1, 4),
        "decision_margin": round(margin, 4),
        "normalized_entropy": round(entropy, 4),
        "evidence_coverage": evidence_coverage,
        "reliability": reliability,
        "manual_review_required": manual_review_required,
        "abstention_reasons": reasons,
        "class_probabilities": {
            "No Fit": round(float(probs[0]), 6),
            "Potential Fit": round(float(probs[1]), 6),
            "Good Fit": round(float(probs[2]), 6),
        },
        "calibration_note": (
            "Model confidence reflects classifier certainty on proxy fit labels, "
            "not probability of successful employment."
        ),
    }
