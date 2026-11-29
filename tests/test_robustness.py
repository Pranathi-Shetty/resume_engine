"""
MATCHMIND AI — Phase 11 Robustness & Adversarial Test Suite
===========================================================
Covers all §10 & §3.3 robustness requirements:
  - Empty / malformed resume & JD, invalid PDF, very short & large documents
  - Keyword stuffing & repeated skill spam
  - Skill negation & unrelated context ("Python reptile exhibit")
  - Academic-only vs production experience
  - Alias equivalence & related-not-identical distinction
  - Unseen skills & unseen job domains (Embedded Systems)
  - Contradictory timelines & missing experience information
  - Similarity consistency, repeatability, and mandatory requirement gating
  - All 12 cases in data/challenge/challenge_set.json
"""

from src.data.loader import load_challenge_set
from src.models.predict import predict


def test_empty_and_malformed_inputs():
    for bad in ["", "   \n\t", "--- ### @@@ 12345", b"", b"not-a-pdf"]:
        out = predict(bad, "Data Scientist. Mandatory: Python, SQL.")
        assert out["suitability"] == "Unknown"
        assert out["manual_review_required"] is True

    out_bad_jd = predict("Python developer with 4 years experience.", "   ")
    assert out_bad_jd["suitability"] == "Unknown"
    assert out_bad_jd["manual_review_required"] is True


def test_large_document_handled_gracefully():
    filler = "Managed distributed cloud microservices and database migrations. " * 600  # ~4,800 words
    resume = (
        "Summary\nSenior Backend Engineer with 5 years experience.\n"
        "Experience\nJan 2020 - Dec 2024: Python, PostgreSQL, Docker.\n" + filler
    )
    jd = "Backend Engineer. Mandatory: Python, PostgreSQL, Docker, 3+ years."
    out = predict(resume, jd)
    assert out["suitability"] != "Unknown"
    assert "Python" in out["matched_skills"]


def test_keyword_stuffing_prevented_from_suitable():
    stuffed = (
        "Skills: Python Python Python TensorFlow TensorFlow TensorFlow "
        "AWS AWS Docker Kubernetes Spark React SQL ML AI NLP.\n"
        "Summary: Hardworking graduate looking for opportunities."
    )
    jd = "Machine Learning Engineer. Mandatory: 3+ years production experience with Python, TensorFlow, AWS."
    out = predict(stuffed, jd)
    assert out["suitability"] != "Suitable"
    assert out["manual_review_required"] is True


def test_skill_negation_blocks_match():
    resume = "Backend Engineer with 4 years in Java and Spring Boot. No experience with Python or TensorFlow."
    jd = "Python ML Engineer. Mandatory: Python and TensorFlow."
    out = predict(resume, jd)
    assert out["suitability"] != "Suitable"
    assert "Python" in out["missing_mandatory_requirements"]
    assert "TensorFlow" in out["missing_mandatory_requirements"]
    statuses = {it["requirement"]: it["status"] for it in out["requirement_assessment"]}
    assert statuses["Python"] == "NOT_SATISFIED"
    assert statuses["TensorFlow"] == "NOT_SATISFIED"


def test_unrelated_context_and_academic_only():
    unrelated = "Retail Store Manager with 6 years inventory management. Organized Python reptile exhibit for science fair."
    jd = "Backend Python Developer. Mandatory: 2+ years writing Python web services with FastAPI."
    out_unrel = predict(unrelated, jd)
    assert out_unrel["suitability"] != "Suitable"
    assert "Python" not in out_unrel["matched_skills"]

    academic = "Recent B.S. CS graduate (2025). Academic Capstone Project: Trained a CNN image classifier using PyTorch and Python."
    jd_sr = "Senior CV Engineer. Mandatory: 4+ years industry experience deploying PyTorch models."
    out_acad = predict(academic, jd_sr)
    assert out_acad["suitability"] != "Suitable"
    statuses = {it["requirement"]: it["status"] for it in out_acad["requirement_assessment"]}
    assert statuses["PyTorch"] == "PARTIALLY_SATISFIED"


def test_alias_equivalence_and_related_distinction():
    resume_alias = (
        "Full-Stack ML Developer with 3 years experience.\n"
        "Experience\nJan 2022 - Dec 2024: Built UI in ReactJS, stored data in Postgres, "
        "trained models with sklearn deployed on k8s."
    )
    jd = "ML Software Engineer. Mandatory: React, PostgreSQL, scikit-learn, Kubernetes, 2+ years experience."
    out_alias = predict(resume_alias, jd)
    for sk in ["React", "PostgreSQL", "scikit-learn", "Kubernetes"]:
        assert sk in out_alias["matched_skills"]
    assert out_alias["missing_mandatory_requirements"] == []

    # PyTorch vs TensorFlow: related, NOT identical
    resume_pt = "Deep Learning Engineer with 4 years experience.\nExperience\nJan 2021 - Dec 2024: Python, PyTorch, Docker."
    jd_tf = "Deep Learning Engineer. Mandatory: Python, TensorFlow, Docker."
    out_pt = predict(resume_pt, jd_tf)
    statuses = {it["requirement"]: it["status"] for it in out_pt["requirement_assessment"]}
    assert statuses["TensorFlow"] == "PARTIALLY_SATISFIED"
    assert out_pt["suitability"] != "Suitable"


def test_contradictory_timeline_and_missing_experience():
    contradict = (
        "Summary: 10+ years of experience as Lead Cloud Architect.\n"
        "Education: B.S. CS, graduated 2025.\n"
        "Experience: Cloud Intern, Jun 2024 - Aug 2024 (AWS EC2)."
    )
    out_c = predict(contradict, "Lead Cloud Architect. Mandatory: 7+ years AWS.")
    assert out_c["experience_assessment"]["has_contradiction"] is True
    assert out_c["manual_review_required"] is True
    assert out_c["suitability"] != "Suitable"

    missing_exp = "Software Engineer skilled in Python, Docker, and PostgreSQL."
    out_m = predict(missing_exp, "Backend Engineer. Mandatory: Python, Docker, 3+ years experience.")
    assert out_m["experience_assessment"]["status"] == "UNKNOWN"


def test_unseen_skill_and_unseen_domain():
    resume = (
        "Firmware Engineer with 5 years experience.\n"
        "Experience\nJan 2020 - Dec 2024: Developed C, C++, FreeRTOS, STM32 drivers, SPI, I2C, and QuantumFooBar99."
    )
    jd = "Embedded Systems Engineer. Mandatory: C++, FreeRTOS, STM32, SPI, I2C, 3+ years experience."
    out = predict(resume, jd)
    assert "FreeRTOS" in out["matched_skills"]
    assert "STM32" in out["matched_skills"]
    assert out["missing_mandatory_requirements"] == []


def test_similarity_consistency_and_repeatability():
    jd = "Senior ML Engineer. Mandatory: Python, scikit-learn, FastAPI, 3+ years experience."
    strong = (
        "Senior ML Engineer with 5 years experience.\n"
        "Experience\nJan 2020 - Dec 2024: Production ML models using Python, scikit-learn, FastAPI."
    )
    weak = "Pastry Chef with 6 years of artisan sourdough baking and kitchen management."
    out_strong = predict(strong, jd)
    out_weak = predict(weak, jd)
    assert out_strong["matching_score"] > out_weak["matching_score"]
    assert predict(strong, jd) == out_strong


def test_challenge_dataset_benchmark():
    cdf = load_challenge_set()
    for _, row in cdf.iterrows():
        out = predict(row["resume_text"], row["job_description_text"])
        if row["expected_suitability"] == "No Fit":
            assert out["suitability"] != "Suitable", f"{row['id']} falsely predicted Suitable"
        if row["expected_suitability"] == "Unknown":
            assert out["suitability"] == "Unknown", f"{row['id']} should be Unknown"
        if row["expected_manual_review"]:
            assert out["manual_review_required"] is True, f"{row['id']} failed to flag manual_review_required"
