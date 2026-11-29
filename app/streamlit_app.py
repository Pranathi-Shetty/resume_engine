"""
Resume Engine — Streamlit Decision-Support Application
===================================================
Beyond Keywords. Towards Intelligent Matching.

Supports:
  1. Single-Candidate Assessment (PDF upload or plain text + JD)
  2. Multi-Candidate Comparison against a shared Job Description
  3. Evidence-grounded verification table, uncertainty/abstention alerts,
     explanations, counterfactual recommendations, and downloadable reports.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

# Ensure project root is importable when running `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict import _load_prediction_artifacts, predict

# ------------------------------------------------------------------
# Page Config & Session State Initialization
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Resume Engine — Candidate Intelligence & Evidence Engine",
    page_icon=":material/psychology:",
    layout="wide",
)

if "single_result" not in st.session_state:
    st.session_state.single_result = None
if "comparison_results" not in st.session_state:
    st.session_state.comparison_results = []
if "sample_resume" not in st.session_state:
    st.session_state.sample_resume = ""
if "sample_jd" not in st.session_state:
    st.session_state.sample_jd = ""


@st.cache_resource
def warmup_engine() -> bool:
    """Cache ML model bundle, ESCO/pipeline, and MiniLM embeddings across reruns."""
    _load_prediction_artifacts()
    return True


def format_markdown_report(candidate_name: str, result: Dict[str, Any]) -> str:
    """Format a human-readable Markdown assessment report for download."""
    conf = result.get("confidence_assessment", {})
    exp = result.get("experience_assessment", {})
    qual = result.get("qualification_assessment", {})

    lines = [
        f"# Resume Engine — Candidate Assessment Report: {candidate_name}",
        "",
        "## Summary",
        f"- **Suitability:** {result['suitability']}",
        f"- **Alignment Score:** {result['matching_score']:.1f} / 100 *(alignment score, not hiring probability)*",
        f"- **Model Confidence:** {conf.get('model_confidence', 0):.2%} ({conf.get('reliability', 'N/A')} reliability)",
        f"- **Manual Review Required:** {'Yes' if result['manual_review_required'] else 'No'}",
        "",
        "## Skills & Mandatory Verification",
        f"- **Matched / Partial Skills:** {', '.join(result['matched_skills']) or 'None'}",
        f"- **Missing / Unmet Mandatory Requirements:** {', '.join(result['missing_mandatory_requirements']) or 'None'}",
        f"- **Unverified Skills (UNKNOWN):** {', '.join(result['unverified_skills']) or 'None'}",
        "",
        "## Experience & Qualification Assessment",
        f"- **Candidate Experience:** {exp.get('candidate_years')} yrs (Required: {exp.get('required_years')} yrs | Status: {exp.get('status')})",
        f"- **Candidate Degrees:** {', '.join(qual.get('candidate_degrees', [])) or 'None documented'} (Status: {qual.get('status')})",
        "",
        "## Evidence Table",
        "| Requirement | Category | Priority | Status | Evidence | Section |",
        "|---|---|---|---|---|---|",
    ]
    for item in result.get("requirement_assessment", []):
        ev = str(item.get("extracted_evidence", "")).replace("|", "/")
        lines.append(
            f"| {item['requirement']} | {item['category']} | {item['priority']} | "
            f"{item['status']} | {ev} | {item['section']} |"
        )

    lines.extend(["", "## Explanations"])
    for ex in result.get("explanation", []):
        lines.append(f"- {ex}")

    lines.extend(["", "## Improvement Recommendations"])
    for rec in result.get("improvement_recommendations", []):
        lines.append(f"- {rec}")

    return "\n".join(lines)


def render_assessment(candidate_name: str, result: Dict[str, Any]) -> None:
    """Render full evidence-grounded assessment dashboard for one candidate."""
    conf = result.get("confidence_assessment", {})
    exp = result.get("experience_assessment", {})
    qual = result.get("qualification_assessment", {})

    # Top KPI Strip
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Alignment Score", f"{result['matching_score']:.1f} / 100")
    col2.metric("Suitability", result["suitability"])
    col3.metric("Model Confidence", f"{conf.get('model_confidence', 0):.0%}", help=conf.get("calibration_note", ""))
    col4.metric("Manual Review", "Required" if result["manual_review_required"] else "Not Flagged")

    class_probs = conf.get("class_probabilities", {})
    if class_probs:
        st.caption(
            f"Calibrated class probabilities — "
            f"No Fit: {class_probs.get('No Fit', 0.0):.1%} · "
            f"Potential Fit: {class_probs.get('Potential Fit', 0.0):.1%} · "
            f"Good Fit: {class_probs.get('Good Fit', 0.0):.1%} "
            f"| Decision margin: {conf.get('decision_margin', 0.0):.2f} "
            f"| Evidence coverage: {conf.get('evidence_coverage', 0.0):.0%}"
        )

    if result["manual_review_required"]:
        reasons = "; ".join(conf.get("abstention_reasons", [])) or "Uncertain or conflicting evidence."
        st.warning(reasons, title="Human review recommended", icon=":material/warning:")
    elif result["suitability"] == "Suitable":
        st.success(
            "Mandatory requirements verified with consistent supporting evidence.",
            title="Strong evidence alignment",
            icon=":material/check_circle:",
        )
    else:
        st.info(
            "Review verified evidence and unmet requirements below before deciding.",
            title="Decision-support assessment complete",
            icon=":material/info:",
        )

    # Skills Overview
    with st.container(border=True):
        st.subheader("Skill & requirement snapshot")
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.markdown("**Matched / partial skills**")
            st.write(", ".join(result["matched_skills"]) if result["matched_skills"] else "None detected")
        with sc2:
            st.markdown("**Missing / unmet mandatory**")
            if result["missing_mandatory_requirements"]:
                st.error(", ".join(result["missing_mandatory_requirements"]))
            else:
                st.write("None")
        with sc3:
            st.markdown("**Unverified skills (UNKNOWN)**")
            st.write(", ".join(result["unverified_skills"]) if result["unverified_skills"] else "None")

    # Requirement Verification & Evidence Table
    with st.container(border=True):
        st.subheader("Requirement verification & verbatim evidence")
        req_rows = result.get("requirement_assessment", [])
        if req_rows:
            req_df = pd.DataFrame(req_rows)
            if "related_skill_found" not in req_df.columns:
                req_df["related_skill_found"] = None
            req_df["related_skill_found"] = req_df["related_skill_found"].fillna("—")
            req_df = req_df[
                [
                    "requirement",
                    "category",
                    "priority",
                    "status",
                    "related_skill_found",
                    "extracted_evidence",
                    "section",
                    "confidence",
                ]
            ]
            st.dataframe(req_df, width="stretch", hide_index=True)
        else:
            st.write("No structured skill, experience, or degree requirements were extracted from the job description.")

    # Experience & Qualification
    ec1, ec2 = st.columns(2)
    with ec1:
        with st.container(border=True):
            st.subheader("Experience assessment")
            st.write(f"**Documented years:** {exp.get('candidate_years') if exp.get('candidate_years') is not None else 'UNKNOWN'}")
            st.write(f"**Required years:** {exp.get('required_years') if exp.get('required_years') is not None else 'Not specified'}")
            st.write(f"**Verification status:** `{exp.get('status', 'UNKNOWN')}`")
            if exp.get("has_contradiction"):
                st.warning("Timeline contradiction detected between claimed years and work dates.")
    with ec2:
        with st.container(border=True):
            st.subheader("Qualification assessment")
            st.write(f"**Candidate degrees:** {', '.join(qual.get('candidate_degrees', [])) or 'Not documented'}")
            st.write(f"**Required degrees:** {', '.join(qual.get('required_degrees', [])) or 'Not specified'}")
            st.write(f"**Certifications:** {', '.join(qual.get('certifications_found', [])) or 'None detected'}")
            st.write(f"**Verification status:** `{qual.get('status', 'UNKNOWN')}`")

    # Explanations & Counterfactual Recommendations
    xc1, xc2 = st.columns(2)
    with xc1:
        with st.container(border=True):
            st.subheader("Evidence-backed explanations")
            for line in result.get("explanation", []):
                st.markdown(f"- {line}")
    with xc2:
        with st.container(border=True):
            st.subheader("Improvement recommendations")
            for rec in result.get("improvement_recommendations", []):
                st.markdown(f"- {rec}")

    # Downloadable Reports
    dl1, dl2 = st.columns(2)
    safe_name = candidate_name.lower().replace(" ", "_") or "candidate"
    with dl1:
        st.download_button(
            label="Download Markdown report",
            data=format_markdown_report(candidate_name, result),
            file_name=f"resume_engine_report_{safe_name}.md",
            mime="text/markdown",
            width="stretch",
            icon=":material/description:",
        )
    with dl2:
        st.download_button(
            label="Download JSON report",
            data=json.dumps(result, indent=2),
            file_name=f"resume_engine_report_{safe_name}.json",
            mime="application/json",
            width="stretch",
            icon=":material/data_object:",
        )


# ------------------------------------------------------------------
# Header & Sidebar
# ------------------------------------------------------------------
st.title("Resume Engine")
st.caption("Intelligent Candidate–Job Suitability & Evidence Engine · Beyond Keywords. Towards Intelligent Matching.")

with st.sidebar:
    st.subheader("Workspace mode")
    mode = st.segmented_control(
        "Select analysis mode",
        options=["Single candidate", "Compare candidates"],
        default="Single candidate",
        label_visibility="collapsed",
    )
    st.divider()
    if st.button("Load sample ML profile & JD", width="stretch", icon=":material/auto_awesome:"):
        st.session_state.sample_resume = (
            "Summary\nSenior Machine Learning Engineer with 5 years of production experience.\n"
            "Experience\nJan 2020 - Dec 2024: Built and deployed NLP and tabular ML pipelines "
            "using Python, scikit-learn, PyTorch, and FastAPI on AWS.\n"
            "Education\nM.S. in Computer Science"
        )
        st.session_state.sample_jd = (
            "Machine Learning Engineer\n"
            "Mandatory: Must have 3+ years of ML experience, Python, scikit-learn, and model deployment (FastAPI or Docker). "
            "Bachelor's degree required.\n"
            "Preferred: Familiarity with AWS and TensorFlow is an advantage."
        )
    st.info(
        "Resume Engine is a decision-support tool for recruiters, not an autonomous hiring authority. "
        "Alignment scores reflect proxy suitability patterns, not employment probability.",
        title="Responsible AI notice",
    )

# ------------------------------------------------------------------
# Mode 1: Single Candidate Assessment
# ------------------------------------------------------------------
if mode == "Single candidate":
    in_col1, in_col2 = st.columns(2)
    with in_col1:
        st.subheader("1. Candidate resume")
        input_type = st.segmented_control(
            "Resume input format",
            options=["Paste text", "Upload PDF / DOCX / TXT"],
            default="Paste text",
        )
        uploaded_file = None
        resume_text = ""
        if input_type == "Upload PDF / DOCX / TXT":
            uploaded_file = st.file_uploader("Upload resume (.pdf, .docx, or .txt)", type=["pdf", "docx", "txt"])
            candidate_label = uploaded_file.name if uploaded_file else "Uploaded Candidate"
        else:
            resume_text = st.text_area(
                "Paste resume text",
                value=st.session_state.sample_resume,
                height=240,
                placeholder="Paste the candidate's resume text here...",
            )
            candidate_label = "Candidate"

    with in_col2:
        st.subheader("2. Job description")
        jd_text = st.text_area(
            "Paste job description",
            value=st.session_state.sample_jd,
            height=295,
            placeholder="Paste the target job description (include mandatory and preferred requirements)...",
        )

    if st.button("Analyze candidate suitability", type="primary", width="stretch", icon=":material/analytics:"):
        resume_payload: Any = uploaded_file.read() if uploaded_file is not None else resume_text
        resume_fname: Optional[str] = uploaded_file.name if uploaded_file is not None else None
        with st.spinner("Loading models, verifying requirements, and scoring..."):
            warmup_engine()
            st.session_state.single_result = (candidate_label, predict(resume_payload, jd_text, filename=resume_fname))

    if st.session_state.single_result is not None:
        st.divider()
        c_name, res = st.session_state.single_result
        render_assessment(c_name, res)


# ------------------------------------------------------------------
# Mode 2: Multi-Candidate Comparison
# ------------------------------------------------------------------
else:
    st.subheader("Compare multiple candidates against one job description")
    comp_jd = st.text_area(
        "Target job description",
        value=st.session_state.sample_jd,
        height=180,
        placeholder="Paste the job description to benchmark all candidates consistently...",
        key="comp_jd_input",
    )

    uploaded_files = st.file_uploader(
        "Upload candidate resumes (.pdf, .docx, or .txt)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    with st.expander("Or paste up to 3 text resumes for quick comparison", expanded=not bool(uploaded_files)):
        tc1, tc2, tc3 = st.columns(3)
        pasted_1 = tc1.text_area("Candidate A", height=140, key="cand_a")
        pasted_2 = tc2.text_area("Candidate B", height=140, key="cand_b")
        pasted_3 = tc3.text_area("Candidate C", height=140, key="cand_c")

    if st.button("Compare all candidates", type="primary", width="stretch", icon=":material/compare:"):
        candidates: List[tuple[str, Any, Optional[str]]] = []
        for uf in uploaded_files or []:
            candidates.append((uf.name, uf.read(), uf.name))
        for label, txt in [("Candidate A", pasted_1), ("Candidate B", pasted_2), ("Candidate C", pasted_3)]:
            if txt and txt.strip():
                candidates.append((label, txt, None))

        if not candidates:
            st.warning("Upload at least one file or paste resume text for comparison.")
        else:
            results = []
            with st.spinner(f"Evaluating {len(candidates)} candidate(s) consistently..."):
                warmup_engine()
                for c_name, payload, fname in candidates:
                    results.append((c_name, predict(payload, comp_jd, filename=fname)))
            st.session_state.comparison_results = results

    if st.session_state.comparison_results:
        st.divider()
        summary_rows = []
        for c_name, r in st.session_state.comparison_results:
            conf = r.get("confidence_assessment", {})
            exp = r.get("experience_assessment", {})
            qual = r.get("qualification_assessment", {})
            summary_rows.append({
                "Candidate": c_name,
                "Suitability": r["suitability"],
                "Alignment Score": r["matching_score"],
                "Matched Skills": len(r["matched_skills"]),
                "Missing Mandatory": ", ".join(r["missing_mandatory_requirements"]) or "None",
                "Unverified Skills": len(r["unverified_skills"]),
                "Exp (yrs)": exp.get("candidate_years") if exp.get("candidate_years") is not None else "UNKNOWN",
                "Degree Compatible": "Yes" if qual.get("compatible") else "No/Unknown",
                "Evidence Coverage": f"{conf.get('evidence_coverage', 0):.0%}",
                "Manual Review": "Yes" if r["manual_review_required"] else "No",
            })
        st.subheader("Consistent criteria comparison")
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

        selected_idx = st.selectbox(
            "Inspect detailed evidence for candidate",
            options=list(range(len(st.session_state.comparison_results))),
            format_func=lambda idx: st.session_state.comparison_results[idx][0],
        )
        sel_name, sel_res = st.session_state.comparison_results[selected_idx]
        render_assessment(sel_name, sel_res)
