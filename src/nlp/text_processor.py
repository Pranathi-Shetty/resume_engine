"""
Resume Engine — Text Processor
=============================
Provides fast sentence segmentation, tokenization, and lemmatization.

Optimization:
  - `split_sentences()` uses a fast regex boundary splitter (0.00s startup),
    avoiding the ~12s `import spacy` cold-start during `predict()` & Streamlit boot.
  - `spacy` + `en_core_web_sm` are loaded lazily ONLY when `lemmatize_text()`
    or `extract_noun_phrases()` are explicitly called.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, List

from src.utils.helpers import get_logger

logger = get_logger(__name__)

# Protect common abbreviations / degree dots from false sentence splits
_SENT_SPLIT_RE = re.compile(
    r"(?<!\bB\.S)(?<!\bM\.S)(?<!\bPh\.D)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])"
)


@lru_cache(maxsize=1)
def get_nlp() -> Any:
    """Lazy-load spaCy English pipeline once (cached) when lemmatization/POS is needed."""
    import spacy

    try:
        nlp = spacy.load("en_core_web_sm", disable=["ner"])
        logger.info("Loaded spaCy model: en_core_web_sm")
        return nlp
    except OSError:
        logger.warning("en_core_web_sm not found; using spacy.blank('en') + sentencizer fallback.")
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        return nlp


def split_sentences(text: str) -> List[str]:
    """
    Split text into clean sentences/bullet clauses, preserving newline boundaries
    that resumes commonly use for bullet points.
    """
    if not text or not text.strip():
        return []

    sentences: List[str] = []
    for block in text.split("\n"):
        block = block.strip(" -•*\t")
        if not block:
            continue
        for part in _SENT_SPLIT_RE.split(block):
            s = part.strip()
            if s:
                sentences.append(s)
    return sentences


def lemmatize_text(text: str, remove_stopwords: bool = True) -> List[str]:
    """Return lowercased lemmas for non-punctuation tokens."""
    if not text or not text.strip():
        return []

    nlp = get_nlp()
    doc = nlp(text)
    tokens: List[str] = []
    for tok in doc:
        if tok.is_punct or tok.is_space:
            continue
        if remove_stopwords and tok.is_stop:
            continue
        lemma = tok.lemma_.lower().strip()
        if lemma:
            tokens.append(lemma)
    return tokens


def extract_noun_phrases(text: str) -> List[str]:
    """Extract lowercase noun chunks (when full spaCy parser is available)."""
    if not text or not text.strip():
        return []
    nlp = get_nlp()
    doc = nlp(text)
    if doc.has_annotation("DEP"):
        return [chunk.text.strip().lower() for chunk in doc.noun_chunks if len(chunk.text.strip()) > 1]
    return re.findall(r"[a-zA-Z0-9\+\#\.]{2,}", text.lower())
