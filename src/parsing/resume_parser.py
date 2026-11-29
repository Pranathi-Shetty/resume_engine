"""
Resume Engine — Resume Parser
============================
Extracts structured signals from PDF files (via PyMuPDF) or plain text:
  - Multi-page PDF text extraction with failure detection
  - Extensible file dispatcher (ready for future DOCX / OCR plugins)
  - Section segmentation (Summary, Experience, Education, Projects, Skills, Certifications)
  - Interval-merged experience duration (avoids double-counting overlapping roles)
  - Degree & certification extraction
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pymupdf

from src.data.preprocessing import normalize_text
from src.utils.helpers import get_logger

logger = get_logger(__name__)

# ---- Exceptions ----


class ResumeExtractionError(Exception):
    """Raised when a resume file cannot be read or contains no extractable text."""


# ---- Section Header Patterns ----

SECTION_PATTERNS: Dict[str, re.Pattern] = {
    "summary": re.compile(
        r"^(?:professional\s+summary|executive\s+profile|summary|profile|objective|about\s+me)\b",
        re.IGNORECASE,
    ),
    "experience": re.compile(
        r"^(?:work\s+experience|professional\s+experience|employment\s+history|experience|career\s+history|work\s+history)\b",
        re.IGNORECASE,
    ),
    "education": re.compile(
        r"^(?:education(?:\s+and\s+training)?|academic\s+background|qualifications)\b",
        re.IGNORECASE,
    ),
    "projects": re.compile(
        r"^(?:projects|academic\s+projects|personal\s+projects|key\s+projects)\b",
        re.IGNORECASE,
    ),
    "skills": re.compile(
        r"^(?:technical\s+skills|core\s+competencies|skills|highlights|technologies|tools)\b",
        re.IGNORECASE,
    ),
    "certifications": re.compile(
        r"^(?:certifications?|licenses?(?:\s+and\s+certifications?)?|credentials)\b",
        re.IGNORECASE,
    ),
}

# ---- Date & Experience Regexes ----

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

# Matches: "Jan 2020 - Mar 2023", "06/2024 - 08/2024", "2019 - Present"
DATE_RANGE_RE = re.compile(
    r"(?P<start>(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+|(?:0?[1-9]|1[0-2])/)?(?:19|20)\d{2})"
    r"\s*(?:-|–|—|to)\s*"
    r"(?P<end>present|current|now|till\s+date|(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+|(?:0?[1-9]|1[0-2])/)?(?:19|20)\d{2})",
    re.IGNORECASE,
)

EXPLICIT_YEARS_RE = re.compile(
    r"\b(\d{1,2}(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp)?",
    re.IGNORECASE,
)

DEGREE_LEVELS: List[Tuple[str, int, re.Pattern]] = [
    ("Doctorate", 4, re.compile(r"\b(?:ph\.?d\.?|doctorate|doctoral)\b", re.IGNORECASE)),
    ("Master's", 3, re.compile(r"\b(?:master'?s|m\.?s\.?|m\.?sc\.?|m\.?tech|m\.?e\.?|mba)\b", re.IGNORECASE)),
    ("Bachelor's", 2, re.compile(r"\b(?:bachelor'?s|b\.?s\.?|b\.?sc\.?|b\.?tech|b\.?e\.?|b\.?a\.?)\b", re.IGNORECASE)),
    ("Associate/Diploma", 1, re.compile(r"\b(?:associate'?s|diploma)\b", re.IGNORECASE)),
]

CERT_RE = re.compile(
    r"\b(aws\s+certified[^\n,;]*|azure\s+(?:fundamentals|administrator|developer|solutions\s+architect)[^\n,;]*|"
    r"gcp\s+certified[^\n,;]*|pmp|cissp|cka|ckad|istqb|astqb|eit\s+certified|scrum\s+master)\b",
    re.IGNORECASE,
)


@dataclass
class ParsedResume:
    """Structured representation of a parsed candidate resume."""

    raw_text: str
    clean_text: str
    sections: Dict[str, str] = field(default_factory=dict)
    total_experience_years: Optional[float] = None
    explicit_claimed_years: Optional[float] = None
    timeline_experience_years: Optional[float] = None
    has_internship_only: bool = False
    has_timeline_contradiction: bool = False
    degrees: List[str] = field(default_factory=list)
    highest_degree_rank: int = 0
    certifications: List[str] = field(default_factory=list)
    page_count: int = 1
    extraction_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def extract_text_from_pdf(source: Union[str, Path, bytes]) -> Tuple[str, int]:
    """
    Extract text from a PDF file path or raw bytes using PyMuPDF.

    Raises:
        ResumeExtractionError: If file is missing, encrypted, unreadable,
                               or contains no extractable text (e.g. scanned image).
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise ResumeExtractionError(f"PDF file not found: {path}")
            if path.suffix.lower() != ".pdf":
                raise ResumeExtractionError(f"Expected a .pdf file, got '{path.suffix}'")
            doc = pymupdf.open(str(path))
        elif isinstance(source, (bytes, bytearray)):
            if len(source) == 0:
                raise ResumeExtractionError("Uploaded PDF is empty (0 bytes).")
            doc = pymupdf.open(stream=source, filetype="pdf")
        else:
            raise TypeError(f"Unsupported PDF source type: {type(source).__name__}")

        if doc.is_encrypted:
            doc.close()
            raise ResumeExtractionError("PDF is password-protected / encrypted and cannot be read.")

        page_count = len(doc)
        if page_count == 0:
            doc.close()
            raise ResumeExtractionError("PDF contains 0 pages.")

        pages_text = [page.get_text("text") for page in doc]
        doc.close()

        full_text = "\n".join(pages_text).strip()
        if not full_text:
            raise ResumeExtractionError(
                "No extractable text found in PDF (it may be a scanned/image-only document requiring OCR)."
            )
        return full_text, page_count

    except ResumeExtractionError:
        raise
    except Exception as exc:
        raise ResumeExtractionError(f"Failed to parse PDF: {exc}") from exc


def extract_text_from_docx(source: Union[str, Path, bytes]) -> Tuple[str, int]:
    """
    Extract text from a `.docx` file path or raw bytes using OpenXML (`word/document.xml`).

    Raises:
        ResumeExtractionError: If file is missing, invalid, or contains no extractable text.
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise ResumeExtractionError(f"DOCX file not found: {path}")
            if path.suffix.lower() != ".docx":
                raise ResumeExtractionError(f"Expected a .docx file, got '{path.suffix}'")
            zf_ctx = zipfile.ZipFile(str(path), "r")
        elif isinstance(source, (bytes, bytearray)):
            if len(source) == 0:
                raise ResumeExtractionError("Uploaded DOCX is empty (0 bytes).")
            zf_ctx = zipfile.ZipFile(io.BytesIO(source), "r")
        else:
            raise TypeError(f"Unsupported DOCX source type: {type(source).__name__}")

        with zf_ctx as zf:
            if "word/document.xml" not in zf.namelist():
                raise ResumeExtractionError("Invalid DOCX archive: missing word/document.xml.")
            xml_bytes = zf.read("word/document.xml")

        root = ET.fromstring(xml_bytes)
        w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paragraphs: List[str] = []
        for para in root.iter(f"{w_ns}p"):
            runs = [t.text for t in para.iter(f"{w_ns}t") if t.text]
            line = "".join(runs).strip()
            if line:
                paragraphs.append(line)

        full_text = "\n".join(paragraphs).strip()
        if not full_text:
            raise ResumeExtractionError("DOCX file contains no extractable text.")
        return full_text, 1

    except ResumeExtractionError:
        raise
    except zipfile.BadZipFile as exc:
        raise ResumeExtractionError(f"Corrupted DOCX file: {exc}") from exc
    except Exception as exc:
        raise ResumeExtractionError(f"Failed to parse DOCX: {exc}") from exc


def extract_text_from_file(source: Union[str, Path, bytes], filename: Optional[str] = None) -> Tuple[str, int]:
    """
    Unified file-extraction dispatcher supporting `.pdf`, `.docx`, and `.txt`
    (from paths or raw bytes).
    """
    ext = ""
    if isinstance(source, (str, Path)):
        ext = Path(source).suffix.lower()
    elif filename:
        ext = Path(filename).suffix.lower()

    # Auto-detect DOCX ZIP bytes when filename isn't provided
    if not ext and isinstance(source, (bytes, bytearray)) and bytes(source[:4]) == b"PK\x03\x04":
        ext = ".docx"

    if ext == ".docx":
        return extract_text_from_docx(source)
    if ext == ".txt":
        if isinstance(source, (bytes, bytearray)):
            return bytes(source).decode("utf-8", errors="replace"), 1
        return Path(source).read_text(encoding="utf-8", errors="replace"), 1
    if ext == ".pdf" or isinstance(source, (bytes, bytearray)):
        return extract_text_from_pdf(source)
    if ext == ".doc":
        raise ResumeExtractionError("Legacy binary .doc format is not supported; please save as .docx or .pdf.")
    raise ResumeExtractionError(f"Unsupported file format '{ext or 'unknown'}'. Supported: .pdf, .docx, .txt")


def segment_sections(clean_text: str) -> Dict[str, str]:
    """
    Split resume text into canonical sections (`summary`, `experience`, `education`,
    `projects`, `skills`, `certifications`, `other`).
    """
    sections: Dict[str, List[str]] = {"other": []}
    current_section = "other"

    for line in clean_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue

        matched_section = None
        # Only treat short lines (<= 6 words) or colon-terminated prefixes as headers
        words = stripped.split()
        if len(words) <= 6 or ":" in stripped[:40]:
            for sec_name, pattern in SECTION_PATTERNS.items():
                if pattern.match(stripped):
                    matched_section = sec_name
                    break

        if matched_section:
            current_section = matched_section
            sections.setdefault(current_section, [])
            # Preserve any text on the same line after a colon (e.g. "Skills: Python, SQL")
            if ":" in stripped:
                after_colon = stripped.split(":", 1)[1].strip()
                if after_colon:
                    sections[current_section].append(after_colon)
        else:
            sections.setdefault(current_section, []).append(stripped)

    return {k: "\n".join(v) for k, v in sections.items() if v}


def _parse_single_date(token: str, is_end: bool = False) -> Optional[int]:
    """Convert a date token into total months since year 0 for interval math."""
    t = token.strip().lower().replace(".", "")
    if t in {"present", "current", "now", "till date"}:
        today = date.today()
        return today.year * 12 + today.month

    # MM/YYYY
    m_slash = re.match(r"^(0?[1-9]|1[0-2])/((?:19|20)\d{2})$", t)
    if m_slash:
        return int(m_slash.group(2)) * 12 + int(m_slash.group(1))

    # Month YYYY
    m_word = re.match(r"^([a-z]+)\s+((?:19|20)\d{2})$", t)
    if m_word and m_word.group(1) in MONTH_MAP:
        return int(m_word.group(2)) * 12 + MONTH_MAP[m_word.group(1)]

    # YYYY only
    m_year = re.match(r"^((?:19|20)\d{2})$", t)
    if m_year:
        month = 12 if is_end else 1
        return int(m_year.group(1)) * 12 + month

    return None


def compute_merged_experience_years(text: str) -> Optional[float]:
    """
    Extract date ranges and merge overlapping intervals so concurrent
    roles are never double-counted.
    """
    intervals: List[Tuple[int, int]] = []
    for match in DATE_RANGE_RE.finditer(text):
        start_m = _parse_single_date(match.group("start"), is_end=False)
        end_m = _parse_single_date(match.group("end"), is_end=True)
        if start_m and end_m and end_m >= start_m:
            # Cap single role at 40 years to guard against OCR/typo artifacts
            if (end_m - start_m) <= 40 * 12:
                intervals.append((start_m, end_m))

    if not intervals:
        return None

    intervals.sort()
    merged: List[Tuple[int, int]] = [intervals[0]]
    for s, e in intervals[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))

    total_months = sum((e - s + 1) for s, e in merged)
    return round(total_months / 12.0, 2)


def parse_resume(
    source: Union[str, Path, bytes],
    is_file: bool = False,
    filename: Optional[str] = None,
) -> ParsedResume:
    """
    Parse a resume from plain text or a file (PDF/TXT) into a `ParsedResume`.
    """
    warnings: List[str] = []
    page_count = 1

    if is_file:
        raw_text, page_count = extract_text_from_file(source, filename=filename)
    else:
        if not isinstance(source, str):
            raise TypeError(f"Expected string resume text, got {type(source).__name__}")
        raw_text = source

    clean_text = normalize_text(raw_text)
    if not clean_text:
        raise ResumeExtractionError("Resume text is empty after normalization.")

    sections = segment_sections(clean_text)

    # Experience extraction: prefer experience section for timeline math if present
    exp_text = sections.get("experience", clean_text)
    timeline_years = compute_merged_experience_years(exp_text)

    explicit_matches = [
        float(m) for m in EXPLICIT_YEARS_RE.findall(clean_text) if 0.0 <= float(m) <= 45.0
    ]
    explicit_years = max(explicit_matches) if explicit_matches else None

    # Conservative experience resolution + contradiction check
    has_contradiction = False
    if explicit_years is not None and timeline_years is not None:
        if explicit_years - timeline_years >= 3.0 and timeline_years <= 2.0:
            has_contradiction = True
            warnings.append(
                f"Contradictory experience: claims {explicit_years} yrs, "
                f"but timeline shows {timeline_years} yrs."
            )
        total_years = timeline_years if has_contradiction else max(explicit_years, timeline_years)
    else:
        total_years = timeline_years if timeline_years is not None else explicit_years

    # Check if experience is internship/academic-only
    lower_clean = clean_text.lower()
    has_internship_only = bool(
        ("intern" in lower_clean or "capstone" in lower_clean or "academic project" in lower_clean)
        and (total_years is None or total_years <= 1.0)
        and "full-time" not in lower_clean
    )

    # Degrees
    degrees: List[str] = []
    highest_rank = 0
    for deg_name, rank, pattern in DEGREE_LEVELS:
        if pattern.search(clean_text):
            degrees.append(deg_name)
            highest_rank = max(highest_rank, rank)

    # Certifications
    certs = sorted({m.strip() for m in CERT_RE.findall(clean_text)})

    return ParsedResume(
        raw_text=raw_text,
        clean_text=clean_text,
        sections=sections,
        total_experience_years=total_years,
        explicit_claimed_years=explicit_years,
        timeline_experience_years=timeline_years,
        has_internship_only=has_internship_only,
        has_timeline_contradiction=has_contradiction,
        degrees=degrees,
        highest_degree_rank=highest_rank,
        certifications=certs,
        page_count=page_count,
        extraction_warnings=warnings,
    )
