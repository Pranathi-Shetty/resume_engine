"""
Resume Engine — Job Description Parser
=====================================
Extracts structured requirements from unstructured job descriptions:
  - Job title & inferred domain category
  - Mandatory vs. preferred requirement clauses (contextual cues)
  - Minimum years of experience
  - Required degree level & certifications
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from src.data.preprocessing import normalize_text
from src.parsing.resume_parser import CERT_RE, DEGREE_LEVELS
from src.utils.helpers import get_logger

logger = get_logger(__name__)

# ---- Contextual Cues for Mandatory vs Preferred ----

MANDATORY_CUES = re.compile(
    r"\b(?:must\s+have|required|mandatory|minimum|at\s+least|essential|"
    r"need(?:ed)?\s+to\s+have|proficiency\s+in|strong\s+experience\s+(?:in|with))\b",
    re.IGNORECASE,
)

PREFERRED_CUES = re.compile(
    r"\b(?:preferred|nice\s+to\s+have|bonus|plus|advantage|desirable|"
    r"familiarity\s+with|good\s+to\s+have|ideally|optional)\b",
    re.IGNORECASE,
)

MIN_YEARS_RE = re.compile(
    r"(?:minimum|at\s+least|min\.?)?\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)

DOMAIN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "Machine Learning / AI": ("machine learning", "deep learning", "pytorch", "tensorflow", "scikit-learn", "nlp", "computer vision", "ml engineer"),
    "Data Science / Analytics": ("data scientist", "data analyst", "tableau", "power bi", "statistics", "a/b testing"),
    "Data Engineering": ("data engineer", "spark", "airflow", "etl", "kafka", "snowflake", "data pipeline"),
    "Cloud / DevOps": ("devops", "kubernetes", "docker", "terraform", "aws", "azure", "gcp", "ci/cd"),
    "Cybersecurity": ("cybersecurity", "penetration", "siem", "soc", "cissp", "vulnerability", "infosec"),
    "Embedded Systems": ("embedded", "firmware", "rtos", "freertos", "stm32", "microcontroller", "spi", "i2c"),
    "Software Engineering": ("software engineer", "backend", "frontend", "full-stack", "fullstack", "react", "spring boot", "api"),
}


@dataclass
class ParsedJobDescription:
    """Structured representation of a job description."""

    raw_text: str
    clean_text: str
    job_title: str = "Unspecified Role"
    job_category: str = "General"
    mandatory_clauses: List[str] = field(default_factory=list)
    preferred_clauses: List[str] = field(default_factory=list)
    general_clauses: List[str] = field(default_factory=list)
    min_experience_years: Optional[float] = None
    required_degrees: List[str] = field(default_factory=list)
    required_degree_rank: int = 0
    required_certifications: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def _infer_title(clean_text: str) -> str:
    """Extract a concise job title from the first line or 'Title:' prefix."""
    first_line = clean_text.split("\n", 1)[0].strip()
    m = re.match(r"^(?:job\s*title|role|position)\s*:\s*(.+)$", first_line, re.IGNORECASE)
    if m:
        return m.group(1).strip()[:100]
    # If first sentence is short (<= 10 words), treat it as title
    first_sentence = re.split(r"[.\n]", clean_text, maxsplit=1)[0].strip()
    if 1 <= len(first_sentence.split()) <= 10:
        return first_sentence
    return "Unspecified Role"


def _infer_category(clean_text: str, job_title: str = "") -> str:
    lower = clean_text.lower()
    title_lower = job_title.lower()
    best_cat = "General"
    best_score = 0
    for cat, keywords in DOMAIN_KEYWORDS.items():
        body_hits = sum(1 for kw in keywords if kw in lower)
        title_hits = sum(3 for kw in keywords if kw in title_lower)
        score = body_hits + title_hits
        if score > best_score:
            best_score = score
            best_cat = cat
    return best_cat


def parse_job_description(text: str) -> ParsedJobDescription:
    """
    Parse an unstructured job description into mandatory/preferred clauses,
    minimum experience, degree requirements, and domain category.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected string job description, got {type(text).__name__}")

    clean_text = normalize_text(text)
    if not clean_text:
        raise ValueError("Job description cannot be empty.")

    job_title = _infer_title(clean_text)
    job_category = _infer_category(clean_text, job_title=job_title)

    mandatory_clauses: List[str] = []
    preferred_clauses: List[str] = []
    general_clauses: List[str] = []

    # Split into sentences/bullets and before inline Mandatory:/Preferred: section labels
    raw_clauses = re.split(
        r"(?:\n+|[.;](?=\s|$)|(?=[,;]\s*(?:mandatory|required|preferred|nice\s+to\s+have|bonus|optional)\s*:))",
        clean_text,
        flags=re.IGNORECASE,
    )
    active_mode = "general"

    for clause in raw_clauses:
        c = clause.strip(" ,;-•*\t")
        if len(c) < 3:
            continue

        has_pref = bool(PREFERRED_CUES.search(c))
        has_mand = bool(MANDATORY_CUES.search(c))

        if has_pref and not has_mand:
            active_mode = "preferred"
            preferred_clauses.append(c)
        elif has_mand:
            active_mode = "mandatory"
            mandatory_clauses.append(c)
        elif active_mode == "preferred":
            preferred_clauses.append(c)
        elif active_mode == "mandatory":
            mandatory_clauses.append(c)
        else:
            general_clauses.append(c)

    # Minimum years of experience (take the highest explicit requirement <= 25)
    year_matches = [int(m) for m in MIN_YEARS_RE.findall(clean_text) if 0 <= int(m) <= 25]
    min_years = float(max(year_matches)) if year_matches else None

    # Required degrees
    req_degrees: List[str] = []
    req_rank = 0
    for deg_name, rank, pattern in DEGREE_LEVELS:
        if pattern.search(clean_text):
            req_degrees.append(deg_name)
            # If JD says "Bachelor's or Master's", minimum required rank is the lowest acceptable
            req_rank = rank if req_rank == 0 else min(req_rank, rank)

    req_certs = sorted({m.strip() for m in CERT_RE.findall(clean_text)})

    return ParsedJobDescription(
        raw_text=text,
        clean_text=clean_text,
        job_title=job_title,
        job_category=job_category,
        mandatory_clauses=mandatory_clauses,
        preferred_clauses=preferred_clauses,
        general_clauses=general_clauses,
        min_experience_years=min_years,
        required_degrees=req_degrees,
        required_degree_rank=req_rank,
        required_certifications=req_certs,
    )
