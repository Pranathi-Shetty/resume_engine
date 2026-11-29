"""
Resume Engine — Controlled Perturbation & Cross-Domain Robustness Study
======================================================================
Measures prediction stability under controlled adversarial modifications
and evaluates cross-domain behavior across 8 technical job categories.

Outputs:
  - reports/robustness_report.md
  - reports/experiments/robustness_results.json
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import load_challenge_set
from src.models.predict import predict
from src.utils.helpers import REPORTS_DIR, save_json

BASE_RESUME = (
    "Summary\nSenior Machine Learning Engineer with 5 years of production experience.\n"
    "Experience\nJan 2020 - Dec 2024: Built and deployed NLP and tabular ML pipelines "
    "using Python, scikit-learn, PyTorch, and FastAPI on AWS.\n"
    "Education\nM.S. in Computer Science"
)

BASE_JD = (
    "Machine Learning Engineer\n"
    "Mandatory: Must have 3+ years of experience with Python, scikit-learn, and FastAPI. "
    "Bachelor's degree required.\n"
    "Preferred: AWS is an advantage."
)


def run_perturbation_experiments() -> List[Dict[str, Any]]:
    base_out = predict(BASE_RESUME, BASE_JD)

    perturbations = [
        (
            "1_irrelevant_hobbies_appended",
            BASE_RESUME + "\nHobbies: Chess, mountain hiking, watercolor painting, amateur photography, marathon running.",
            BASE_JD,
        ),
        (
            "2_alias_substitution",
            BASE_RESUME.replace("scikit-learn", "sklearn").replace("AWS", "Amazon Web Services"),
            BASE_JD,
        ),
        (
            "3_skill_negation_flip",
            BASE_RESUME.replace("using Python, scikit-learn", "using Java. No experience with Python or scikit-learn"),
            BASE_JD,
        ),
        (
            "4_keyword_stuffing_spam",
            "Skills: Python Python Python TensorFlow TensorFlow AWS AWS Docker Kubernetes Spark SQL.\n"
            "Summary: Recent graduate seeking entry-level role.",
            BASE_JD,
        ),
        (
            "5_experience_dates_removed",
            "Summary\nMachine Learning Engineer.\nSkills: Python, scikit-learn, FastAPI, AWS.\nEducation\nM.S. in Computer Science",
            BASE_JD,
        ),
    ]

    results: List[Dict[str, Any]] = [
        {
            "experiment": "0_baseline_clean",
            "suitability": base_out["suitability"],
            "score": base_out["matching_score"],
            "delta_score": 0.0,
            "manual_review": base_out["manual_review_required"],
            "missing_mandatory": base_out["missing_mandatory_requirements"],
        }
    ]

    for name, mod_res, mod_jd in perturbations:
        out = predict(mod_res, mod_jd)
        results.append({
            "experiment": name,
            "suitability": out["suitability"],
            "score": out["matching_score"],
            "delta_score": round(out["matching_score"] - base_out["matching_score"], 1),
            "manual_review": out["manual_review_required"],
            "missing_mandatory": out["missing_mandatory_requirements"],
        })
    return results


def run_cross_domain_probe() -> List[Dict[str, Any]]:
    """Test generalization across all 8 required engineering domains."""
    domains = [
        (
            "Software Engineering",
            "Software Engineer with 4 years experience.\nExperience\nJan 2021 - Dec 2024: Java, Spring Boot, PostgreSQL, REST APIs, Docker.",
            "Backend Software Engineer. Mandatory: Java, Spring Boot, PostgreSQL, Docker, 3+ years experience.",
        ),
        (
            "Data Science",
            "Data Scientist with 4 years experience.\nExperience\nJan 2021 - Dec 2024: Python, pandas, SQL, scikit-learn, A/B testing, Tableau.",
            "Data Scientist. Mandatory: Python, SQL, scikit-learn, Tableau, 3+ years experience.",
        ),
        (
            "Machine Learning",
            BASE_RESUME,
            BASE_JD,
        ),
        (
            "Cybersecurity",
            "Security Engineer with 4 years experience.\nExperience\nJan 2021 - Dec 2024: SIEM monitoring, vulnerability scanning, Linux hardening, Python. CISSP.",
            "Cybersecurity Analyst. Mandatory: SIEM, Linux, Python, CISSP, 3+ years experience.",
        ),
        (
            "Cloud Engineering",
            "Cloud Engineer with 4 years experience.\nExperience\nJan 2021 - Dec 2024: AWS, Terraform, Kubernetes, Docker, CI/CD pipelines.",
            "Cloud Infrastructure Engineer. Mandatory: AWS, Terraform, Kubernetes, Docker, 3+ years experience.",
        ),
        (
            "Data Engineering",
            "Data Engineer with 4 years experience.\nExperience\nJan 2021 - Dec 2024: Python, Apache Spark, Apache Airflow, SQL, Snowflake ETL.",
            "Data Engineer. Mandatory: Python, Apache Spark, Apache Airflow, SQL, 3+ years experience.",
        ),
        (
            "Computer Vision",
            "Computer Vision Engineer with 4 years experience.\nExperience\nJan 2021 - Dec 2024: Python, PyTorch, ONNX, Docker, Computer Vision object detection.",
            "Computer Vision Engineer. Mandatory: Python, PyTorch, Computer Vision, Docker, 3+ years experience.",
        ),
        (
            "Embedded Systems",
            "Firmware Engineer with 5 years experience.\nExperience\nJan 2020 - Dec 2024: C++, FreeRTOS, STM32 microcontrollers, SPI, I2C, CAN Bus.",
            "Embedded Systems Engineer. Mandatory: C++, FreeRTOS, STM32, SPI, I2C, 3+ years experience.",
        ),
    ]
    rows: List[Dict[str, Any]] = []
    for dom, r, j in domains:
        out = predict(r, j)
        rows.append({
            "domain": dom,
            "suitability": out["suitability"],
            "score": out["matching_score"],
            "matched_skills": len(out["matched_skills"]),
            "missing_mandatory": out["missing_mandatory_requirements"],
            "manual_review": out["manual_review_required"],
        })
    return rows


def run_challenge_eval() -> List[Dict[str, Any]]:
    cdf = load_challenge_set()
    rows: List[Dict[str, Any]] = []
    for _, r in cdf.iterrows():
        out = predict(r["resume_text"], r["job_description_text"])
        rows.append({
            "id": r["id"],
            "category": r["category"],
            "expected": r["expected_suitability"],
            "predicted": out["suitability"],
            "score": out["matching_score"],
            "expected_review": bool(r["expected_manual_review"]),
            "actual_review": out["manual_review_required"],
            "missing_mandatory": out["missing_mandatory_requirements"],
        })
    return rows


def main() -> None:
    pert = run_perturbation_experiments()
    cross = run_cross_domain_probe()
    chal = run_challenge_eval()

    save_json({"perturbations": pert, "cross_domain": cross, "challenge_set": chal}, REPORTS_DIR / "experiments" / "robustness_results.json")

    lines = [
        "# Resume Engine — Robustness, Adversarial & Cross-Domain Evaluation\n",
        "Generated via `python scripts/run_perturbation_study.py`.\n",
        "## 1. Controlled Perturbation Experiments\n",
        "| Perturbation | Suitability | Score | Δ Score | Manual Review | Missing Mandatory |",
        "|---|---|---:|---:|---|---|",
    ]
    for p in pert:
        lines.append(
            f"| `{p['experiment']}` | {p['suitability']} | {p['score']:.1f} | {p['delta_score']:+.1f} | "
            f"{'Yes' if p['manual_review'] else 'No'} | {', '.join(p['missing_mandatory']) or 'None'} |"
        )

    lines.extend([
        "\n## 2. Cross-Domain Generalization Probe (8 Engineering Domains)\n",
        "| Domain | Suitability | Score | Matched Skills | Missing Mandatory | Manual Review |",
        "|---|---|---:|---:|---|---|",
    ])
    for c in cross:
        lines.append(
            f"| {c['domain']} | {c['suitability']} | {c['score']:.1f} | {c['matched_skills']} | "
            f"{', '.join(c['missing_mandatory']) or 'None'} | {'Yes' if c['manual_review'] else 'No'} |"
        )

    lines.extend([
        "\n## 3. Challenge Set Results (12 Adversarial Cases)\n",
        "| ID | Category | Expected | Predicted | Score | Exp Review | Actual Review |",
        "|---|---|---|---|---:|---|---|",
    ])
    for ch in chal:
        lines.append(
            f"| `{ch['id']}` | {ch['category']} | {ch['expected']} | {ch['predicted']} | "
            f"{ch['score']:.1f} | {ch['expected_review']} | {ch['actual_review']} |"
        )

    report_path = REPORTS_DIR / "robustness_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved robustness report to {report_path}")


if __name__ == "__main__":
    main()
