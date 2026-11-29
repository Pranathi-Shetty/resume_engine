"""
MATCHMIND AI — Evidence Engine
==============================
Traces every job requirement (skills, experience, education, certifications)
back to verbatim evidence in the candidate's resume.
Never fabricates evidence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Set

from src.nlp.skill_extractor import ExtractedSkill
from src.nlp.skill_taxonomy import SkillTaxonomy, get_taxonomy
from src.parsing.job_parser import ParsedJobDescription
from src.parsing.resume_parser import ParsedResume


@dataclass
class EvidenceItem:
    """Grounded evidence record linking one job requirement to resume text."""

    requirement: str
    category: str          # skill | experience | qualification | certification
    priority: str          # mandatory | preferred
    status: str            # populated by requirement_verifier
    extracted_evidence: str
    section: str
    confidence: float
    related_skill_found: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


def build_skill_evidence(
    jd_mand_skills: Set[str],
    jd_pref_skills: Set[str],
    jd_all_skills: Set[str],
    res_skills: Dict[str, ExtractedSkill],
    taxonomy: Optional[SkillTaxonomy] = None,
) -> List[EvidenceItem]:
    """
    Create evidence items for every skill requested by the job description.
    """
    tax = taxonomy or get_taxonomy()
    items: List[EvidenceItem] = []

    valid_res_skills = {
        k: v for k, v in res_skills.items() if not v.negated and v.context_type != "unrelated"
    }

    ordered_skills = sorted(jd_mand_skills) + sorted((jd_all_skills - jd_mand_skills))
    for req_skill in ordered_skills:
        priority = "mandatory" if req_skill in jd_mand_skills else "preferred"

        if req_skill in res_skills:
            info = res_skills[req_skill]
            if info.negated:
                items.append(EvidenceItem(
                    requirement=req_skill,
                    category="skill",
                    priority=priority,
                    status="NOT_SATISFIED",
                    extracted_evidence=info.evidence_sentence,
                    section=info.section,
                    confidence=0.95,
                ))
            elif info.context_type == "unrelated":
                items.append(EvidenceItem(
                    requirement=req_skill,
                    category="skill",
                    priority=priority,
                    status="UNKNOWN",
                    extracted_evidence=f"Mentioned only in unrelated context: {info.evidence_sentence}",
                    section=info.section,
                    confidence=0.20,
                ))
            else:
                items.append(EvidenceItem(
                    requirement=req_skill,
                    category="skill",
                    priority=priority,
                    status="SATISFIED",
                    extracted_evidence=info.evidence_sentence,
                    section=info.section,
                    confidence=round(info.confidence, 2),
                ))
        else:
            # Check for related / transferable skill in resume
            related_hits = [
                cand for cand in valid_res_skills if tax.are_related(req_skill, cand)
            ]
            if related_hits:
                rel = sorted(related_hits)[0]
                rel_info = valid_res_skills[rel]
                items.append(EvidenceItem(
                    requirement=req_skill,
                    category="skill",
                    priority=priority,
                    status="PARTIALLY_SATISFIED",
                    extracted_evidence=f"Related skill '{rel}' found: {rel_info.evidence_sentence}",
                    section=rel_info.section,
                    confidence=0.60,
                    related_skill_found=rel,
                ))
            else:
                items.append(EvidenceItem(
                    requirement=req_skill,
                    category="skill",
                    priority=priority,
                    status="UNKNOWN",
                    extracted_evidence="No explicit supporting evidence",
                    section="none",
                    confidence=0.0,
                ))

    return items


def build_experience_and_qualification_evidence(
    parsed_res: ParsedResume,
    parsed_jd: ParsedJobDescription,
) -> List[EvidenceItem]:
    """Create grounded evidence items for experience years, degrees, and certifications."""
    items: List[EvidenceItem] = []

    # 1. Experience requirement
    if parsed_jd.min_experience_years is not None:
        req_yrs = parsed_jd.min_experience_years
        cand_yrs = parsed_res.total_experience_years
        if parsed_res.has_timeline_contradiction:
            items.append(EvidenceItem(
                requirement=f"{req_yrs:g}+ years of experience",
                category="experience",
                priority="mandatory",
                status="CONFLICTING_EVIDENCE",
                extracted_evidence=(
                    f"Claimed {parsed_res.explicit_claimed_years:g} yrs, "
                    f"but parsed work timeline shows {parsed_res.timeline_experience_years:g} yrs"
                ),
                section="experience",
                confidence=0.85,
            ))
        elif cand_yrs is None:
            items.append(EvidenceItem(
                requirement=f"{req_yrs:g}+ years of experience",
                category="experience",
                priority="mandatory",
                status="UNKNOWN",
                extracted_evidence="No explicit experience duration or date ranges found",
                section="none",
                confidence=0.0,
            ))
        elif cand_yrs >= req_yrs and not parsed_res.has_internship_only:
            items.append(EvidenceItem(
                requirement=f"{req_yrs:g}+ years of experience",
                category="experience",
                priority="mandatory",
                status="SATISFIED",
                extracted_evidence=f"Documented {cand_yrs:g} years of experience",
                section="experience",
                confidence=0.90,
            ))
        elif cand_yrs >= 0.5 * req_yrs and not parsed_res.has_internship_only:
            items.append(EvidenceItem(
                requirement=f"{req_yrs:g}+ years of experience",
                category="experience",
                priority="mandatory",
                status="PARTIALLY_SATISFIED",
                extracted_evidence=f"{cand_yrs:g} years of documented experience (below {req_yrs:g} yrs required)",
                section="experience",
                confidence=0.85,
            ))
        else:
            items.append(EvidenceItem(
                requirement=f"{req_yrs:g}+ years of experience",
                category="experience",
                priority="mandatory",
                status="NOT_SATISFIED",
                extracted_evidence=f"Only {cand_yrs:g} years documented (internship/academic: {parsed_res.has_internship_only})",
                section="experience",
                confidence=0.90,
            ))

    # 2. Degree requirement
    if parsed_jd.required_degree_rank > 0:
        req_deg_label = "/".join(parsed_jd.required_degrees)
        if parsed_res.highest_degree_rank == 0:
            items.append(EvidenceItem(
                requirement=f"Degree ({req_deg_label})",
                category="qualification",
                priority="mandatory",
                status="UNKNOWN",
                extracted_evidence="No education degree information found in resume",
                section="none",
                confidence=0.0,
            ))
        elif parsed_res.highest_degree_rank >= parsed_jd.required_degree_rank:
            items.append(EvidenceItem(
                requirement=f"Degree ({req_deg_label})",
                category="qualification",
                priority="mandatory",
                status="SATISFIED",
                extracted_evidence=f"Candidate holds: {', '.join(parsed_res.degrees)}",
                section="education",
                confidence=0.90,
            ))
        else:
            items.append(EvidenceItem(
                requirement=f"Degree ({req_deg_label})",
                category="qualification",
                priority="mandatory",
                status="NOT_SATISFIED",
                extracted_evidence=f"Candidate lists {', '.join(parsed_res.degrees)}, below required {req_deg_label}",
                section="education",
                confidence=0.85,
            ))

    # 3. Certifications
    cand_certs_lower = {c.lower() for c in parsed_res.certifications}
    for req_cert in parsed_jd.required_certifications:
        if req_cert.lower() in cand_certs_lower:
            items.append(EvidenceItem(
                requirement=f"Certification: {req_cert}",
                category="certification",
                priority="preferred",
                status="SATISFIED",
                extracted_evidence=f"Found certification '{req_cert}'",
                section="certifications",
                confidence=0.90,
            ))
        else:
            items.append(EvidenceItem(
                requirement=f"Certification: {req_cert}",
                category="certification",
                priority="preferred",
                status="UNKNOWN",
                extracted_evidence="No explicit supporting evidence",
                section="none",
                confidence=0.0,
            ))

    return items
