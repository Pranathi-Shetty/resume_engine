"""
Resume Engine — Evidence-Grounded Skill Extractor
================================================
Extracts skills from resumes and job descriptions with:
  - Exact + alias normalization (via SkillTaxonomy)
  - Optional RapidFuzz fuzzy matching for multi-char typos
  - Negation detection ("no experience with Python")
  - Context tagging (production / skills_list / academic_only / unrelated)
  - Keyword-stuffing detection (repeated skills without contextual sentences)
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from src.nlp.skill_taxonomy import CUSTOM_SKILL_ALIASES, SkillTaxonomy, get_taxonomy
from src.nlp.text_processor import split_sentences
from src.utils.helpers import get_logger

logger = get_logger(__name__)

# Negation cues within a short window before a skill mention
NEGATION_RE = re.compile(
    r"\b(?:no|not|never|without|lack(?:s|ing)?|zero|none)\s+"
    r"(?:prior\s+|practical\s+|hands-on\s+)?(?:experience\s+(?:in|with)|knowledge\s+of|familiarity\s+with|proficiency\s+in|used)?\s*$",
    re.IGNORECASE,
)

ACADEMIC_RE = re.compile(
    r"\b(?:academic|coursework|university|capstone|college|school|thesis|homework|class\s+project)\b",
    re.IGNORECASE,
)

UNRELATED_CONTEXT_RE = re.compile(
    r"\b(?:reptile|snake|zoo|exhibit|pet|biology|science\s+fair)\b",
    re.IGNORECASE,
)


@dataclass
class ExtractedSkill:
    """Single extracted skill mention with evidence provenance."""

    skill: str
    matched_term: str
    evidence_sentence: str
    section: str = "other"
    negated: bool = False
    context_type: str = "production"  # production | skills_list | academic_only | unrelated
    confidence: float = 1.0
    mention_count: int = 1

    def to_dict(self) -> Dict:
        return asdict(self)


def _build_tech_pattern(aliases: Dict[str, str]) -> re.Pattern:
    """
    Build a single compiled regex matching all known tech aliases,
    sorted longest-first so 'scikit-learn' matches before 'learn' or 'c'.
    """
    escaped = sorted((re.escape(k) for k in aliases.keys()), key=len, reverse=True)
    # Use word-boundary-like guards that still allow C++, C#, .js, etc.
    return re.compile(r"(?<![a-zA-Z0-9])(" + "|".join(escaped) + r")(?![a-zA-Z0-9])", re.IGNORECASE)


_TECH_PATTERN = _build_tech_pattern(CUSTOM_SKILL_ALIASES)
_ESCO_TOK_RE = re.compile(r"[a-zA-Z0-9\+\#\.\-]+")


def _record_skill_match(
    extracted: Dict[str, ExtractedSkill],
    canonical: str,
    raw_term: str,
    sentence: str,
    sec_name: str,
    negated: bool,
    ctx_type: str,
    conf: float,
) -> None:
    """Insert or upgrade an ExtractedSkill entry with strongest available evidence."""
    if canonical not in extracted:
        extracted[canonical] = ExtractedSkill(
            skill=canonical,
            matched_term=raw_term,
            evidence_sentence=sentence,
            section=sec_name,
            negated=negated,
            context_type=ctx_type,
            confidence=0.0 if negated else conf,
            mention_count=1,
        )
        return

    prev = extracted[canonical]
    prev.mention_count += 1
    if not negated and (prev.negated or conf > prev.confidence):
        prev.evidence_sentence = sentence
        prev.section = sec_name
        prev.negated = False
        prev.context_type = ctx_type
        prev.confidence = conf


def _classify_context(
    sentence: str, section: str, skill_name: str, line_academic: bool = False
) -> Tuple[str, float]:
    """Determine whether a skill mention is production, academic, skills-list, or unrelated."""
    lower = sentence.lower()
    if skill_name == "Python" and UNRELATED_CONTEXT_RE.search(lower):
        return "unrelated", 0.15
    if line_academic or ACADEMIC_RE.search(lower) or section in {"education", "projects"}:
        return "academic_only", 0.65
    if section == "skills" or lower.startswith("skills:") or len(sentence.split()) <= 4:
        return "skills_list", 0.75
    return "production", 0.95


def _is_negated(sentence: str, match_start: int) -> bool:
    """Check if a negation phrase immediately precedes the matched skill."""
    prefix = sentence[max(0, match_start - 55) : match_start]
    # Also handle "No experience with Python or TensorFlow" (negation before 'or')
    if NEGATION_RE.search(prefix):
        return True
    prefix_before_or = re.sub(r"[a-zA-Z0-9\+\#\.\-]+\s+(?:or|and|,)\s*$", "", prefix)
    return bool(NEGATION_RE.search(prefix_before_or))


def extract_skills_from_text(
    text: str,
    sections: Optional[Dict[str, str]] = None,
    taxonomy: Optional[SkillTaxonomy] = None,
    enable_fuzzy: bool = True,
) -> Dict[str, ExtractedSkill]:
    """
    Extract normalized skills with evidence sentences, negation flags,
    and context types.

    Args:
        text: Cleaned resume or job description text.
        sections: Optional section dictionary from `resume_parser.segment_sections`.
        taxonomy: Optional `SkillTaxonomy` instance.
        enable_fuzzy: If True, run RapidFuzz fallback on multi-char tokens for typos.

    Returns:
        Dict mapping canonical skill name -> `ExtractedSkill`.
    """
    if not text or not text.strip():
        return {}

    tax = taxonomy or get_taxonomy()
    extracted: Dict[str, ExtractedSkill] = {}

    # Build (section_name, block_text) pairs
    section_blocks = list(sections.items()) if sections else [("other", text)]

    for sec_name, block_text in section_blocks:
        for line in block_text.split("\n"):
            line_academic = bool(ACADEMIC_RE.search(line))
            for sentence in split_sentences(line):
                covered_spans: List[Tuple[int, int]] = []

                # 1. Fast regex pass over known tech & domain aliases
                for match in _TECH_PATTERN.finditer(sentence):
                    raw_term = match.group(1)
                    canonical, _ = tax.normalize(raw_term)
                    negated = _is_negated(sentence, match.start())
                    ctx_type, conf = _classify_context(
                        sentence, sec_name, canonical, line_academic=line_academic
                    )
                    covered_spans.append((match.start(), match.end()))
                    _record_skill_match(
                        extracted, canonical, raw_term, sentence, sec_name, negated, ctx_type, conf
                    )

                # 2. Multi-domain ESCO knowledge n-gram pass (1..4 words, O(tokens) hash lookup)
                esco_map = getattr(tax, "esco_extract_map", None)
                if esco_map:
                    toks = [(m.group(0).lower(), m.start(), m.end()) for m in _ESCO_TOK_RE.finditer(sentence)]
                    for n in (4, 3, 2, 1):
                        for i in range(len(toks) - n + 1):
                            span_start = toks[i][1]
                            span_end = toks[i + n - 1][2]
                            if any(not (span_end <= cs or span_start >= ce) for cs, ce in covered_spans):
                                continue
                            phrase = " ".join(toks[k][0] for k in range(i, i + n))
                            canonical = esco_map.get(phrase)
                            if not canonical:
                                continue
                            covered_spans.append((span_start, span_end))
                            raw_term = sentence[span_start:span_end]
                            negated = _is_negated(sentence, span_start)
                            ctx_type, conf = _classify_context(
                                sentence, sec_name, canonical, line_academic=line_academic
                            )
                            _record_skill_match(
                                extracted, canonical, raw_term, sentence, sec_name, negated, ctx_type, conf
                            )

                # 3. Optional RapidFuzz pass for minor typos on long tech tokens (>= 6 chars)
                if enable_fuzzy:
                    words = re.findall(r"[a-zA-Z][a-zA-Z0-9\-\.]{5,}", sentence)
                    for w in words:
                        w_low = w.lower()
                        if w_low in CUSTOM_SKILL_ALIASES:
                            continue
                        for alias_key, canonical in CUSTOM_SKILL_ALIASES.items():
                            if len(alias_key) < 6 or canonical in extracted:
                                continue
                            if fuzz.ratio(w_low, alias_key) >= 90:
                                ctx_type, conf = _classify_context(
                                    sentence, sec_name, canonical, line_academic=line_academic
                                )
                                _record_skill_match(
                                    extracted,
                                    canonical,
                                    w,
                                    sentence,
                                    sec_name,
                                    False,
                                    ctx_type,
                                    round(conf * 0.85, 2),
                                )
                                break

    return extracted


def detect_keyword_stuffing(extracted: Dict[str, ExtractedSkill]) -> Tuple[bool, List[str]]:
    """
    Flag potential keyword stuffing when skills are repeated excessively
    without supporting production/project sentences.
    """
    if not extracted:
        return False, []

    stuffed_terms: List[str] = []
    high_repeat = 0
    for skill_name, info in extracted.items():
        if info.mention_count >= 3 and info.context_type == "skills_list":
            stuffed_terms.append(skill_name)
        if info.mention_count >= 2:
            high_repeat += 1

    # Also flag if >= 5 skills appear ONLY in a skills_list with zero production context
    skills_only_count = sum(
        1 for info in extracted.values() if info.context_type == "skills_list" and not info.negated
    )
    prod_count = sum(
        1 for info in extracted.values() if info.context_type == "production" and not info.negated
    )

    is_stuffed = bool(stuffed_terms) or (skills_only_count >= 6 and prod_count == 0)
    return is_stuffed, stuffed_terms
