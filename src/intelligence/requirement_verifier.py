"""
Resume Engine — Requirement Verifier & Mandatory Gating
======================================================
Implements 5-state verification:
  - SATISFIED
  - PARTIALLY_SATISFIED
  - NOT_SATISFIED
  - UNKNOWN (distinguishes unmentioned info from confirmed failure)
  - CONFLICTING_EVIDENCE

Critical Safeguard (§5.5):
  A high ML / semantic similarity score can NEVER override an
  explicitly unmet mandatory requirement (`NOT_SATISFIED` or
  `CONFLICTING_EVIDENCE` on mandatory requirements).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from src.intelligence.evidence_engine import (
    EvidenceItem,
    build_experience_and_qualification_evidence,
    build_skill_evidence,
    build_unextracted_requirement_evidence,
    extract_mandatory_or_groups,
)
from src.nlp.skill_extractor import ExtractedSkill
from src.nlp.skill_taxonomy import SkillTaxonomy
from src.parsing.job_parser import ParsedJobDescription
from src.parsing.resume_parser import ParsedResume


@dataclass
class VerificationSummary:
    """Aggregated deterministic verification result."""

    items: List[EvidenceItem]
    matched_skills: List[str]
    missing_mandatory_requirements: List[str]
    unverified_skills: List[str]
    related_skills_matched: List[str]
    mandatory_gate_triggered: bool
    mandatory_gate_reasons: List[str]


def verify_requirements(
    parsed_res: ParsedResume,
    res_skills: Dict[str, ExtractedSkill],
    parsed_jd: ParsedJobDescription,
    jd_mand_skills: Set[str],
    jd_pref_skills: Set[str],
    jd_all_skills: Set[str],
    taxonomy: Optional[SkillTaxonomy] = None,
) -> VerificationSummary:
    """
    Verify all JD requirements against parsed resume evidence, adjusting
    academic-only skill status when professional experience is demanded.
    """
    or_groups = extract_mandatory_or_groups(parsed_jd.mandatory_clauses, taxonomy=taxonomy)
    skill_items = build_skill_evidence(
        jd_mand_skills=jd_mand_skills,
        jd_pref_skills=jd_pref_skills,
        jd_all_skills=jd_all_skills,
        res_skills=res_skills,
        taxonomy=taxonomy,
        mandatory_or_groups=or_groups,
    )

    # Downgrade academic-only mandatory skills to PARTIALLY_SATISFIED if JD asks for >= 2 yrs prod experience
    requires_prod_exp = (parsed_jd.min_experience_years or 0.0) >= 2.0
    for item in skill_items:
        if item.status == "SATISFIED" and item.requirement in res_skills:
            if res_skills[item.requirement].context_type == "academic_only" and requires_prod_exp:
                item.status = "PARTIALLY_SATISFIED"
                item.extracted_evidence = f"[Academic/Project Only] {item.extracted_evidence}"
                item.confidence = min(item.confidence, 0.65)

    exp_qual_items = build_experience_and_qualification_evidence(parsed_res, parsed_jd)
    unextracted_items = build_unextracted_requirement_evidence(parsed_jd, taxonomy=taxonomy)
    all_items = skill_items + exp_qual_items + unextracted_items

    matched_skills = [
        it.requirement for it in skill_items if it.status in {"SATISFIED", "PARTIALLY_SATISFIED"}
    ]
    unverified_skills = [it.requirement for it in skill_items if it.status == "UNKNOWN"]
    related_skills = [
        f"{it.requirement} (via {it.related_skill_found})"
        for it in skill_items
        if it.related_skill_found
    ]

    missing_mandatory: List[str] = []
    gate_reasons: List[str] = []

    for it in all_items:
        if it.priority == "mandatory":
            if it.status in {"NOT_SATISFIED", "CONFLICTING_EVIDENCE"}:
                missing_mandatory.append(it.requirement)
                gate_reasons.append(f"Mandatory requirement '{it.requirement}' is {it.status}.")
            elif it.status == "UNKNOWN" and it.category in {"skill", "certification"}:
                missing_mandatory.append(it.requirement)
                gate_reasons.append(f"Mandatory {it.category} '{it.requirement}' has no supporting evidence (UNKNOWN).")
            elif it.status == "PARTIALLY_SATISFIED" and it.category == "skill":
                gate_reasons.append(f"Mandatory skill '{it.requirement}' is only PARTIALLY_SATISFIED.")

    if parsed_res.has_timeline_contradiction:
        gate_reasons.append("Resume contains contradictory experience timeline claims.")

    return VerificationSummary(
        items=all_items,
        matched_skills=matched_skills,
        missing_mandatory_requirements=missing_mandatory,
        unverified_skills=unverified_skills,
        related_skills_matched=related_skills,
        mandatory_gate_triggered=len(gate_reasons) > 0,
        mandatory_gate_reasons=gate_reasons,
    )


def apply_mandatory_gate(
    ml_suitability: str,
    ml_score: float,
    verification: VerificationSummary,
) -> tuple[str, float]:
    """
    Combine ML prediction with deterministic mandatory verification.
    A high ML/similarity score NEVER overrides explicitly unmet mandatory requirements.
    """
    if not verification.mandatory_gate_triggered:
        return ml_suitability, round(ml_score, 1)

    has_explicit_failure = any(
        it.priority == "mandatory" and it.status in {"NOT_SATISFIED", "CONFLICTING_EVIDENCE"}
        for it in verification.items
    )
    n_missing_mand = len(verification.missing_mandatory_requirements)

    # Explicit contradiction or confirmed negation/shortfall -> cannot be Good Fit
    if has_explicit_failure or n_missing_mand >= 2:
        capped_label = "No Fit" if (has_explicit_failure and n_missing_mand >= 2) else "Potential Fit"
        if ml_suitability == "No Fit":
            capped_label = "No Fit"
        capped_score = min(ml_score, 44.0 if capped_label == "No Fit" else 64.0)
        return capped_label, round(capped_score, 1)

    # Single unverified mandatory skill -> cap at Potential Fit
    if ml_suitability == "Good Fit":
        return "Potential Fit", round(min(ml_score, 68.0), 1)
    return ml_suitability, round(ml_score, 1)
