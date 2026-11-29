"""
Resume Engine — Phase 8 Intelligence & Uncertainty Tests
=======================================================
Validates:
  - Evidence grounding (no fabricated evidence)
  - 5-state verification (SATISFIED, PARTIALLY_SATISFIED, NOT_SATISFIED, UNKNOWN, CONFLICTING_EVIDENCE)
  - Mandatory requirement gating (high ML score cannot override missing mandatory skills)
  - Uncertainty & abstention triggers (sparse, stuffed, contradictory, low margin)
  - Counterfactual recommendations (never advise keyword stuffing or fake skills)
"""

import numpy as np

from src.intelligence.explanation_engine import generate_explanations
from src.intelligence.recommendation_engine import generate_recommendations
from src.intelligence.requirement_verifier import apply_mandatory_gate, verify_requirements
from src.intelligence.uncertainty_engine import assess_uncertainty
from src.nlp.skill_extractor import detect_keyword_stuffing, extract_skills_from_text
from src.nlp.skill_taxonomy import SkillTaxonomy
from src.parsing.job_parser import parse_job_description
from src.parsing.resume_parser import parse_resume


def test_evidence_never_fabricated_and_unknown_distinguished():
    resume = "Senior ML Engineer with 4 years experience.\nExperience\nJan 2021 - Dec 2024: Built models in Python and FastAPI."
    jd = "ML Engineer. Mandatory: Python, TensorFlow, FastAPI, 3+ years experience."

    pr = parse_resume(resume)
    pj = parse_job_description(jd)
    tax = SkillTaxonomy(load_esco=False)
    r_sk = extract_skills_from_text(pr.clean_text, sections=pr.sections, taxonomy=tax, enable_fuzzy=False)

    ver = verify_requirements(
        pr, r_sk, pj,
        jd_mand_skills={"Python", "TensorFlow", "FastAPI"},
        jd_pref_skills=set(),
        jd_all_skills={"Python", "TensorFlow", "FastAPI"},
        taxonomy=tax,
    )

    by_req = {it.requirement: it for it in ver.items}
    assert by_req["Python"].status == "SATISFIED"
    assert by_req["Python"].extracted_evidence in resume
    # Unmentioned skill -> UNKNOWN, NOT fabricated and NOT marked NOT_SATISFIED
    assert by_req["TensorFlow"].status == "UNKNOWN"
    assert by_req["TensorFlow"].extracted_evidence == "No explicit supporting evidence"


def test_mandatory_gate_overrides_high_ml_score():
    resume = "Backend Engineer with 4 years in Java.\nNo experience with TensorFlow."
    jd = "Deep Learning Engineer. Mandatory: TensorFlow and Python."
    pr = parse_resume(resume)
    pj = parse_job_description(jd)
    tax = SkillTaxonomy(load_esco=False)
    r_sk = extract_skills_from_text(pr.clean_text, sections=pr.sections, taxonomy=tax, enable_fuzzy=False)

    ver = verify_requirements(
        pr, r_sk, pj,
        jd_mand_skills={"TensorFlow", "Python"},
        jd_pref_skills=set(),
        jd_all_skills={"TensorFlow", "Python"},
        taxonomy=tax,
    )

    gated_label, gated_score = apply_mandatory_gate("Good Fit", 91.0, ver)
    assert gated_label != "Good Fit"
    assert gated_score < 65.0


def test_uncertainty_abstains_on_contradiction_and_low_margin():
    resume = (
        "Summary: 10+ years of experience as Lead Cloud Architect.\n"
        "Education: B.S. CS.\n"
        "Experience: Cloud Intern, Jun 2024 - Aug 2024 (AWS)."
    )
    jd = "Lead Cloud Architect. Mandatory: 7+ years AWS."
    pr = parse_resume(resume)
    pj = parse_job_description(jd)
    tax = SkillTaxonomy(load_esco=False)
    r_sk = extract_skills_from_text(pr.clean_text, sections=pr.sections, taxonomy=tax, enable_fuzzy=False)

    ver = verify_requirements(
        pr, r_sk, pj,
        jd_mand_skills={"AWS"},
        jd_pref_skills=set(),
        jd_all_skills={"AWS"},
        taxonomy=tax,
    )
    unc = assess_uncertainty(
        class_probs=np.array([0.36, 0.34, 0.30]),
        parsed_res=pr,
        verification=ver,
        keyword_stuffing=False,
        ml_suitability="Potential Fit",
        final_suitability="Potential Fit",
    )
    assert unc["manual_review_required"] is True
    assert any("Contradictory" in r for r in unc["abstention_reasons"])
    assert any("margin" in r.lower() for r in unc["abstention_reasons"])


def test_recommendations_never_encourage_stuffing():
    stuffed = "Skills: Python Python Python AWS AWS AWS Docker Kubernetes Spark SQL"
    jd = "ML Engineer. Mandatory: Python, TensorFlow, 3+ years."
    pr = parse_resume(stuffed)
    pj = parse_job_description(jd)
    tax = SkillTaxonomy(load_esco=False)
    r_sk = extract_skills_from_text(pr.clean_text, sections={"skills": stuffed}, taxonomy=tax, enable_fuzzy=False)
    is_stuffed, _ = detect_keyword_stuffing(r_sk)
    ver = verify_requirements(
        pr, r_sk, pj,
        jd_mand_skills={"Python", "TensorFlow"},
        jd_pref_skills=set(),
        jd_all_skills={"Python", "TensorFlow"},
        taxonomy=tax,
    )
    recs = generate_recommendations(pr, r_sk, pj, ver, is_stuffed)
    joined = " ".join(recs).lower()
    assert "concrete project" in joined or "verifiable" in joined
    assert "stuff" not in joined


def test_mandatory_certification_priority_and_gating():
    resume = "Senior Project Manager with 5 years experience leading agile software teams."
    jd = "Program Manager\nMandatory: Must have PMP certification and 3+ years experience."
    pr = parse_resume(resume)
    pj = parse_job_description(jd)
    tax = SkillTaxonomy(load_esco=False)
    r_sk = extract_skills_from_text(pr.clean_text, sections=pr.sections, taxonomy=tax, enable_fuzzy=False)

    ver = verify_requirements(
        pr, r_sk, pj,
        jd_mand_skills=set(),
        jd_pref_skills=set(),
        jd_all_skills=set(),
        taxonomy=tax,
    )
    cert_items = [it for it in ver.items if it.category == "certification"]
    assert len(cert_items) == 1
    assert cert_items[0].priority == "mandatory"
    assert cert_items[0].status == "UNKNOWN"
    assert cert_items[0].requirement in ver.missing_mandatory_requirements
    assert ver.mandatory_gate_triggered is True


def test_preferred_certification_priority_does_not_gate():
    resume = "Cloud Engineer with 4 years experience.\nExperience\nJan 2021 - Dec 2024: Built Python and AWS services."
    jd = (
        "Cloud Engineer\n"
        "Mandatory: Must have Python and AWS.\n"
        "Preferred: AWS Certified Solutions Architect is a plus."
    )
    pr = parse_resume(resume)
    pj = parse_job_description(jd)
    tax = SkillTaxonomy(load_esco=False)
    r_sk = extract_skills_from_text(pr.clean_text, sections=pr.sections, taxonomy=tax, enable_fuzzy=False)

    ver = verify_requirements(
        pr, r_sk, pj,
        jd_mand_skills={"Python", "AWS"},
        jd_pref_skills=set(),
        jd_all_skills={"Python", "AWS"},
        taxonomy=tax,
    )
    cert_items = [it for it in ver.items if it.category == "certification"]
    assert len(cert_items) == 1
    assert cert_items[0].priority == "preferred"
    assert cert_items[0].status == "UNKNOWN"
    assert cert_items[0].requirement not in ver.missing_mandatory_requirements
    assert ver.mandatory_gate_triggered is False


def test_unextracted_jd_requirements_marked_unknown():
    resume = "Software Engineer with 4 years experience in Python and PostgreSQL."
    jd = (
        "Senior Engineer\n"
        "Mandatory: Python and PostgreSQL.\n"
        "Mandatory: Strong cross-functional stakeholder alignment and on-call incident leadership.\n"
        "Preferred: Experience mentoring junior staff."
    )
    pr = parse_resume(resume)
    pj = parse_job_description(jd)
    tax = SkillTaxonomy(load_esco=False)
    r_sk = extract_skills_from_text(pr.clean_text, sections=pr.sections, taxonomy=tax, enable_fuzzy=False)

    ver = verify_requirements(
        pr, r_sk, pj,
        jd_mand_skills={"Python", "PostgreSQL"},
        jd_pref_skills=set(),
        jd_all_skills={"Python", "PostgreSQL"},
        taxonomy=tax,
    )
    unext = [it for it in ver.items if it.category == "requirement"]
    assert len(unext) >= 2
    assert all(it.status == "UNKNOWN" for it in unext)
    assert any(it.priority == "mandatory" and "stakeholder" in it.requirement.lower() for it in unext)
    assert any(it.priority == "preferred" and "mentoring" in it.requirement.lower() for it in unext)


def test_mandatory_or_group_and_mixed_clause_extraction():
    resume = (
        "ML Engineer with 4 years experience.\n"
        "Experience\nJan 2021 - Dec 2024: Built Python, scikit-learn, and FastAPI services."
    )
    jd = (
        "ML Engineer\n"
        "Mandatory: Must have Python, scikit-learn, model deployment (FastAPI or Docker), and executive board reporting."
    )
    pr = parse_resume(resume)
    pj = parse_job_description(jd)
    tax = SkillTaxonomy(load_esco=False)
    r_sk = extract_skills_from_text(pr.clean_text, sections=pr.sections, taxonomy=tax, enable_fuzzy=False)

    ver = verify_requirements(
        pr, r_sk, pj,
        jd_mand_skills={"Python", "scikit-learn", "FastAPI", "Docker"},
        jd_pref_skills=set(),
        jd_all_skills={"Python", "scikit-learn", "FastAPI", "Docker"},
        taxonomy=tax,
    )
    # FastAPI satisfies 'FastAPI or Docker' -> Docker must NOT be flagged missing mandatory
    assert ver.missing_mandatory_requirements == []
    # Unextracted 'executive board reporting' inside mixed clause must appear as UNKNOWN
    unext = [it for it in ver.items if it.category == "requirement"]
    assert any("executive board reporting" in it.requirement.lower() and it.status == "UNKNOWN" for it in unext)

    expl = generate_explanations("No Fit", 35.0, pr, pj, ver, {"manual_review_required": True, "abstention_reasons": ["Keyword stuffing"]})
    assert len(expl) >= 3
