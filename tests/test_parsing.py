"""
Resume Engine — Phase 4 Document Parsing Tests
=============================================
Validates PDF extraction (multi-page + failure modes), section segmentation,
non-overlapping experience timeline math, and JD mandatory/preferred separation.
"""

import io
import zipfile

import pymupdf
import pytest

from src.parsing.job_parser import parse_job_description
from src.parsing.resume_parser import (
    ResumeExtractionError,
    compute_merged_experience_years,
    parse_resume,
)


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    body = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml)
    return buf.getvalue()


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_multipage_pdf_extraction(tmp_path):
    pdf_path = tmp_path / "sample_resume.pdf"
    pdf_bytes = _make_pdf_bytes([
        "Summary\nPython ML Engineer\nExperience\nJan 2020 - Dec 2022",
        "Education\nM.S. Computer Science\nSkills: Python, FastAPI",
    ])
    pdf_path.write_bytes(pdf_bytes)

    parsed = parse_resume(pdf_path, is_file=True)
    assert parsed.page_count == 2
    assert "experience" in parsed.sections
    assert "education" in parsed.sections
    assert "Master's" in parsed.degrees
    assert parsed.total_experience_years == pytest.approx(3.0, abs=0.1)


def test_invalid_pdf_raises_meaningful_error(tmp_path):
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf")
    with pytest.raises(ResumeExtractionError):
        parse_resume(bad_pdf, is_file=True)

    with pytest.raises(ResumeExtractionError):
        parse_resume(b"", is_file=True)

    with pytest.raises(ResumeExtractionError):
        parse_resume(tmp_path / "missing.pdf", is_file=True)


def test_overlapping_experience_not_double_counted():
    # Two overlapping roles: Jan 2020 - Dec 2021 (2 yrs) and Jan 2021 - Dec 2022 (2 yrs)
    # Merged span is Jan 2020 - Dec 2022 = 3.0 years, NOT 4.0 years!
    text = "Jan 2020 - Dec 2021: Role A\nJan 2021 - Dec 2022: Role B"
    years = compute_merged_experience_years(text)
    assert years == pytest.approx(3.0, abs=0.05)


def test_contradictory_experience_flagged():
    text = (
        "Summary: 10+ years of experience as Lead Cloud Architect.\n"
        "Education: B.S. Computer Science\n"
        "Experience: Cloud Intern, Jun 2024 - Aug 2024"
    )
    parsed = parse_resume(text)
    assert parsed.has_timeline_contradiction is True
    assert parsed.total_experience_years < 1.0
    assert len(parsed.extraction_warnings) >= 1


def test_job_parser_separates_mandatory_and_preferred():
    jd = (
        "Senior Machine Learning Engineer\n"
        "Mandatory: Must have 3+ years of experience with Python and scikit-learn. "
        "Bachelor's degree required.\n"
        "Preferred: Familiarity with Docker and AWS is an advantage."
    )
    parsed = parse_job_description(jd)
    assert parsed.job_title == "Senior Machine Learning Engineer"
    assert parsed.job_category == "Machine Learning / AI"
    assert parsed.min_experience_years == 3.0
    assert "Bachelor's" in parsed.required_degrees
    assert any("Python" in c for c in parsed.mandatory_clauses)
    assert any("Docker" in c for c in parsed.preferred_clauses)
    assert not any("Docker" in c for c in parsed.mandatory_clauses)


def test_empty_job_description_raises():
    with pytest.raises(ValueError):
        parse_job_description("   \n  ")


def test_docx_extraction_file_and_bytes(tmp_path):
    docx_bytes = _make_docx_bytes([
        "Summary",
        "Senior Data Scientist with 4 years of experience.",
        "Experience",
        "Jan 2021 - Dec 2024: Built NLP pipelines with Python and scikit-learn.",
        "Education",
        "M.S. in Data Science",
    ])
    docx_path = tmp_path / "candidate.docx"
    docx_path.write_bytes(docx_bytes)

    parsed_file = parse_resume(docx_path, is_file=True)
    assert "experience" in parsed_file.sections
    assert "Master's" in parsed_file.degrees
    assert parsed_file.total_experience_years == pytest.approx(4.0, abs=0.1)

    parsed_bytes = parse_resume(docx_bytes, is_file=True)
    assert parsed_bytes.clean_text == parsed_file.clean_text


def test_job_parser_inline_preferred_split():
    jd = "ML Engineer. Mandatory: Python, FastAPI, Preferred: Docker, AWS."
    parsed = parse_job_description(jd)
    assert any("Python" in c for c in parsed.mandatory_clauses)
    assert any("Docker" in c for c in parsed.preferred_clauses)
    assert not any("Docker" in c for c in parsed.mandatory_clauses)
