"""
Resume Engine — Evidence Engine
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


def extract_mandatory_or_groups(
    mandatory_clauses: List[str],
    taxonomy: Optional[SkillTaxonomy] = None,
) -> List[Set[str]]:
    """
    Detect skill disjunctions like 'FastAPI or Docker' / 'RTOS (FreeRTOS or Zephyr)'
    inside mandatory clauses so satisfying any alternative meets the requirement.
    """
    import re
    from src.nlp.skill_extractor import extract_skills_from_text

    tax = taxonomy or get_taxonomy()
    groups: List[Set[str]] = []
    # Split clauses into short fragments keeping parentheses content inspectable
    frag_split_re = re.compile(r"[,;:\(\)]|\band\b|\bwith\b", re.IGNORECASE)
    or_split_re = re.compile(r"\s+(?:or|/)\s+", re.IGNORECASE)

    for clause in mandatory_clauses:
        for frag in frag_split_re.split(clause):
            if not or_split_re.search(frag):
                continue
            parts = [p.strip() for p in or_split_re.split(frag) if p.strip()]
            if len(parts) < 2:
                continue
            alt_skills: Set[str] = set()
            populated_parts = 0
            for part in parts:
                part_sk = {
                    k
                    for k, v in extract_skills_from_text(part, taxonomy=tax, enable_fuzzy=False).items()
                    if not v.negated
                }
                if part_sk:
                    populated_parts += 1
                    alt_skills.update(part_sk)
            if populated_parts >= 2 and len(alt_skills) >= 2:
                groups.append(alt_skills)
    return groups


def build_skill_evidence(
    jd_mand_skills: Set[str],
    jd_pref_skills: Set[str],
    jd_all_skills: Set[str],
    res_skills: Dict[str, ExtractedSkill],
    taxonomy: Optional[SkillTaxonomy] = None,
    mandatory_or_groups: Optional[List[Set[str]]] = None,
) -> List[EvidenceItem]:
    """
    Create evidence items for every skill requested by the job description,
    respecting mandatory OR-alternative groups when any alternative is satisfied.
    """
    tax = taxonomy or get_taxonomy()
    items: List[EvidenceItem] = []

    valid_res_skills = {
        k: v for k, v in res_skills.items() if not v.negated and v.context_type != "unrelated"
    }

    # Any unmet skill belonging to an already-satisfied mandatory OR-group becomes an optional alternative
    satisfied_or_alt_map: Dict[str, str] = {}
    for grp in mandatory_or_groups or []:
        matched_in_grp = sorted(grp & set(valid_res_skills.keys()))
        if matched_in_grp:
            winner = matched_in_grp[0]
            for alt in grp:
                if alt != winner:
                    satisfied_or_alt_map[alt] = winner

    ordered_skills = sorted(jd_mand_skills) + sorted((jd_all_skills - jd_mand_skills))
    for req_skill in ordered_skills:
        is_alt_satisfied = req_skill in satisfied_or_alt_map
        priority = "alternative" if is_alt_satisfied else ("mandatory" if req_skill in jd_mand_skills else "preferred")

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
        elif is_alt_satisfied:
            winner = satisfied_or_alt_map[req_skill]
            items.append(EvidenceItem(
                requirement=req_skill,
                category="skill",
                priority="alternative",
                status="SATISFIED",
                extracted_evidence=f"Mandatory OR-alternative satisfied via '{winner}'",
                section=valid_res_skills[winner].section,
                confidence=round(valid_res_skills[winner].confidence, 2),
                related_skill_found=winner,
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

    # 3. Certifications (determine mandatory vs preferred from parsed JD clauses)
    mand_blob = "\n".join(parsed_jd.mandatory_clauses).lower()
    pref_blob = "\n".join(parsed_jd.preferred_clauses).lower()
    cand_certs_lower = {c.lower() for c in parsed_res.certifications}
    for req_cert in parsed_jd.required_certifications:
        cert_low = req_cert.lower()
        cert_priority = (
            "mandatory"
            if cert_low in mand_blob
            else ("preferred" if cert_low in pref_blob else "preferred")
        )
        if cert_low in cand_certs_lower:
            items.append(EvidenceItem(
                requirement=f"Certification: {req_cert}",
                category="certification",
                priority=cert_priority,
                status="SATISFIED",
                extracted_evidence=f"Found certification '{req_cert}'",
                section="certifications",
                confidence=0.90,
            ))
        else:
            items.append(EvidenceItem(
                requirement=f"Certification: {req_cert}",
                category="certification",
                priority=cert_priority,
                status="UNKNOWN",
                extracted_evidence="No explicit supporting evidence",
                section="none",
                confidence=0.0,
            ))

    return items


def build_unextracted_requirement_evidence(
    parsed_jd: ParsedJobDescription,
    taxonomy: Optional[SkillTaxonomy] = None,
) -> List[EvidenceItem]:
    """
    Represent mandatory or preferred JD clauses (and mixed sub-phrases) that
    yielded zero structured skill, experience, degree, or certification items
    as explicit `UNKNOWN` items rather than silently omitting them.
    """
    import re
    from src.nlp.skill_extractor import extract_skills_from_text
    from src.parsing.job_parser import MIN_YEARS_RE
    from src.parsing.resume_parser import CERT_RE, DEGREE_LEVELS

    tax = taxonomy or get_taxonomy()
    items: List[EvidenceItem] = []
    seen_reqs: Set[str] = set()

    def _has_structured_match(fragment: str) -> bool:
        if extract_skills_from_text(fragment, taxonomy=tax, enable_fuzzy=False):
            return True
        if MIN_YEARS_RE.search(fragment):
            return True
        if any(pat.search(fragment) for _, _, pat in DEGREE_LEVELS):
            return True
        if CERT_RE.search(fragment):
            return True
        return False

    cue_prefix_re = re.compile(
        r"^(?:(?:mandatory|required|preferred|nice\s+to\s+have|bonus|desired|desirable|optional)\s*:\s*|"
        r"(?:must\s+have|need(?:ed)?\s+to\s+have|strong\s+experience\s+(?:in|with)|"
        r"proficiency\s+in|familiarity\s+with|experience\s+(?:in|with)|knowledge\s+of|strong|proven)\s+)+",
        re.IGNORECASE,
    )
    cue_suffix_re = re.compile(
        r"\s+(?:is\s+an\s+advantage|is\s+a\s+plus|required|preferred|optional|mandatory|desired)\.?$",
        re.IGNORECASE,
    )
    boilerplate_re = re.compile(
        r"^(?:must\s+have|required|preferred|bonus|plus|advantage|skills?|requirements?|qualifications?|experience|etc\.?)\.?$",
        re.IGNORECASE,
    )
    hr_noise_re = re.compile(
        r"\b(?:equal\s+opportunity|401k|dental|vision|medical\s+insurance|parental\s+leave|salary|compensation|about\s+us|who\s+we\s+are)\b",
        re.IGNORECASE,
    )
    # Split outside parentheses on comma, semicolon, or ' and '
    sub_split_re = re.compile(r"(?:[,;]|\s+\band\b\s+)(?![^()]*\))", re.IGNORECASE)

    for priority, clauses in [
        ("mandatory", parsed_jd.mandatory_clauses),
        ("preferred", parsed_jd.preferred_clauses),
    ]:
        for clause in clauses:
            if hr_noise_re.search(clause):
                continue
            # Split mixed clauses (e.g. "Python, FastAPI, MLOps, and stakeholder alignment")
            fragments = [f.strip() for f in sub_split_re.split(clause) if f.strip()]
            # If the clause is a single cohesive requirement sentence, check sub-phrases cleanly
            for frag in fragments:
                cleaned = cue_suffix_re.sub("", cue_prefix_re.sub("", frag)).strip(" ,;:-•*\t.")
                words = cleaned.split()
                if not cleaned or boilerplate_re.match(cleaned) or hr_noise_re.search(cleaned):
                    continue
                # Allow concise technical acronyms (e.g., "MLOps", "CI/CD") or multi-word phrases (>= 2 words)
                is_single_tech_term = len(words) == 1 and len(cleaned) >= 3 and (cleaned.isupper() or any(c.isupper() for c in cleaned[1:]))
                if len(words) < 2 and not is_single_tech_term:
                    continue
                # Skip long prose paragraphs (> 14 words) that weren't directly framed as a concise requirement
                if len(words) > 14 and len(fragments) == 1 and not cue_prefix_re.search(frag):
                    continue
                if not _has_structured_match(frag):
                    norm_key = cleaned.lower()
                    if norm_key in seen_reqs:
                        continue
                    seen_reqs.add(norm_key)
                    items.append(EvidenceItem(
                        requirement=cleaned[:120] + ("..." if len(cleaned) > 120 else ""),
                        category="requirement",
                        priority=priority,
                        status="UNKNOWN",
                        extracted_evidence="Unextracted JD requirement (outside skill/experience/degree taxonomy); verify manually",
                        section="none",
                        confidence=0.0,
                    ))

    return items
