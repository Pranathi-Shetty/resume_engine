"""
Resume Engine — Counterfactual Candidate Improvement Engine
========================================================
Generates actionable, honest improvement recommendations grounded
strictly in verified gaps. Never encourages fabricating skills
or keyword stuffing.
"""

from __future__ import annotations

from typing import Dict, List

from src.intelligence.requirement_verifier import VerificationSummary
from src.nlp.skill_extractor import ExtractedSkill
from src.parsing.job_parser import ParsedJobDescription
from src.parsing.resume_parser import ParsedResume


def generate_recommendations(
    parsed_res: ParsedResume,
    res_skills: Dict[str, ExtractedSkill],
    parsed_jd: ParsedJobDescription,
    verification: VerificationSummary,
    keyword_stuffing: bool,
) -> List[str]:
    """
    Suggest genuine evidence-building steps for missing or under-evidenced requirements.
    """
    recs: List[str] = []

    if keyword_stuffing:
        recs.append(
            "Replace repeated standalone skill keywords with concrete project or role descriptions demonstrating how each tool was used."
        )

    if parsed_res.has_timeline_contradiction:
        recs.append(
            "Clarify employment start/end dates and summary years of experience so your timeline is consistent and verifiable."
        )

    for item in verification.items:
        if item.category == "skill":
            if item.status == "NOT_SATISFIED":
                recs.append(
                    f"Build and document hands-on experience with {item.requirement} (currently explicitly absent) if targeting this role."
                )
            elif item.status == "UNKNOWN" and item.priority == "mandatory":
                recs.append(
                    f"If you have genuine experience with {item.requirement}, provide verifiable project or work evidence demonstrating proficiency."
                )
            elif item.status == "PARTIALLY_SATISFIED":
                if item.related_skill_found:
                    recs.append(
                        f"Highlight transferable experience from {item.related_skill_found} and gain direct production evidence with {item.requirement}."
                    )
                else:
                    recs.append(
                        f"Demonstrate production or deployment experience with {item.requirement} beyond academic coursework."
                    )
        elif item.category == "experience" and item.status in {"NOT_SATISFIED", "PARTIALLY_SATISFIED", "UNKNOWN"}:
            if item.status == "UNKNOWN":
                recs.append(
                    "Include clear employment dates (month/year) for roles and internships so total relevant experience can be verified."
                )
            else:
                req_yrs = parsed_jd.min_experience_years or 0
                recs.append(
                    f"Gain additional relevant professional experience toward the {req_yrs:g}+ year requirement, or highlight applicable internships/production work."
                )
        elif item.category == "qualification" and item.status == "UNKNOWN":
            recs.append(
                f"Document your educational qualifications clearly (role requests {item.requirement})."
            )

    if not recs:
        recs.append(
            "Profile aligns well with stated requirements; quantify measurable project impact (latency, accuracy, scale) to strengthen your application."
        )

    # Deduplicate while preserving order
    return list(dict.fromkeys(recs))[:8]
