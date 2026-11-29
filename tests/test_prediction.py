"""
Resume Engine — Phase 9 Prediction API Tests
===========================================
Validates the standalone `predict(resume, job_description)` contract:
  - JSON serializability & required schema keys
  - Deterministic repeatability
  - PDF bytes/file input support
  - Malformed / empty input graceful handling
  - Independence from Streamlit
"""

import ast
import io
import json
import zipfile
from pathlib import Path

import pymupdf
import pytest

from src.models.predict import predict

REQUIRED_KEYS = {
    "matching_score",
    "suitability",
    "matched_skills",
    "missing_mandatory_requirements",
    "unverified_skills",
    "requirement_assessment",
    "experience_assessment",
    "qualification_assessment",
    "evidence",
    "confidence_assessment",
    "explanation",
    "improvement_recommendations",
    "manual_review_required",
}


def test_predict_contract_and_json_serializable():
    resume = (
        "Summary\nSenior ML Engineer with 5 years of production experience.\n"
        "Experience\nJan 2020 - Dec 2024: Built NLP models using Python, scikit-learn, and FastAPI on AWS.\n"
        "Education\nM.S. in Computer Science"
    )
    jd = (
        "Machine Learning Engineer\n"
        "Mandatory: Must have 3+ years experience in Python, scikit-learn, and FastAPI. Bachelor's degree required.\n"
        "Preferred: AWS is an advantage."
    )
    res = predict(resume, jd)
    assert REQUIRED_KEYS.issubset(set(res.keys()))
    assert isinstance(res["matching_score"], float)
    assert 0.0 <= res["matching_score"] <= 100.0
    assert res["suitability"] in {"Suitable", "Partially Suitable", "Unsuitable", "Unknown"}
    assert "Python" in res["matched_skills"]
    assert res["missing_mandatory_requirements"] == []
    # Strictly JSON serializable
    serialized = json.dumps(res)
    assert isinstance(serialized, str)
    # Streamlit is NOT imported by predict.py (order-independent AST check)
    predict_src = (Path(__file__).resolve().parent.parent / "src" / "models" / "predict.py").read_text(encoding="utf-8")
    tree = ast.parse(predict_src)
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert "streamlit" not in imported


def test_predict_is_deterministic():
    r = "Software Engineer with 3 years in Python, Docker, and PostgreSQL."
    j = "Backend Engineer. Mandatory: Python, PostgreSQL, Docker."
    out1 = predict(r, j)
    out2 = predict(r, j)
    assert out1 == out2


def test_predict_accepts_pdf_bytes():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Experience\nJan 2021 - Dec 2024: Backend Developer using Python and FastAPI.")
    pdf_bytes = doc.tobytes()
    doc.close()

    res = predict(pdf_bytes, "Python Backend Engineer. Mandatory: Python, FastAPI.")
    assert "Python" in res["matched_skills"]
    assert res["suitability"] != "Unknown"


def test_predict_handles_malformed_inputs_gracefully():
    for bad_res in ["", "   \n--- ###", b"corrupt-pdf-bytes"]:
        res = predict(bad_res, "Data Analyst. Mandatory: SQL.")
        assert res["suitability"] == "Unknown"
        assert res["manual_review_required"] is True
        assert res["matching_score"] == 0.0


def test_predict_accepts_docx_bytes():
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>Experience</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Jan 2021 - Dec 2024: Backend Developer using Python and FastAPI.</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml)

    res = predict(buf.getvalue(), "Python Backend Engineer. Mandatory: Python, FastAPI.", filename="resume.docx")
    assert "Python" in res["matched_skills"]
    assert res["suitability"] != "Unknown"


def test_class_probabilities_score_and_confidence_consistency():
    resume = (
        "Summary\nSenior ML Engineer with 5 years experience.\n"
        "Experience\nJan 2020 - Dec 2024: Production ML pipelines using Python, scikit-learn, and FastAPI on AWS.\n"
        "Education\nM.S. in Computer Science"
    )
    jd = (
        "Machine Learning Engineer\n"
        "Mandatory: Python, scikit-learn, FastAPI, 3+ years experience. Bachelor's degree required."
    )
    res = predict(resume, jd)
    conf = res["confidence_assessment"]
    probs = conf["class_probabilities"]

    assert set(probs.keys()) == {"No Fit", "Potential Fit", "Good Fit"}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)
    assert conf["model_confidence"] == pytest.approx(max(probs.values()), abs=1e-4)

    expected_score = probs["Potential Fit"] * 50.0 + probs["Good Fit"] * 100.0
    assert res["matching_score"] == pytest.approx(expected_score, abs=0.15)
    assert isinstance(json.dumps(res), str)


def test_related_skill_visibility_and_cert_priority_in_predict():
    resume = (
        "Deep Learning Engineer with 4 years experience.\n"
        "Experience\nJan 2021 - Dec 2024: Built models with Python, PyTorch, Docker."
    )
    jd = (
        "Deep Learning Engineer\n"
        "Mandatory: Python, TensorFlow, Docker, PMP certification."
    )
    res = predict(resume, jd)
    by_req = {it["requirement"]: it for it in res["requirement_assessment"]}
    assert by_req["TensorFlow"]["related_skill_found"] == "PyTorch"
    assert by_req["Certification: PMP"]["priority"] == "mandatory"
    assert isinstance(json.dumps(res), str)


def test_unsuitable_label_emitted_on_explicit_mismatch():
    resume = "Backend Engineer with 4 years in Java and Spring Boot. No experience with Python or TensorFlow."
    jd = "Python ML Engineer. Mandatory: Python proficiency and TensorFlow experience."
    res = predict(resume, jd)
    assert res["suitability"] == "Unsuitable"
    assert res["matching_score"] <= 44.0

    bad_jd_res = predict("Experienced Python Engineer with 5 years experience.", "   ")
    assert bad_jd_res["suitability"] == "Unknown"
    assert bad_jd_res["manual_review_required"] is True
