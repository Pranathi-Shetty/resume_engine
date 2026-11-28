"""
MATCHMIND AI — Text Processor (spaCy)
=====================================
Provides sentence segmentation, tokenization, and lemmatization.
Loads `en_core_web_sm` lazily with a clean offline fallback to `spacy.blank("en")`.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import List

import spacy
from spacy.language import Language

from src.utils.helpers import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_nlp() -> Language:
    """Load spaCy English pipeline once (cached) with blank+sentencizer fallback."""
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

    nlp = get_nlp()
    sentences: List[str] = []
    for block in text.split("\n"):
        block = block.strip(" -•*\t")
        if not block:
            continue
        doc = nlp(block)
        for sent in doc.sents:
            s = sent.text.strip()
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
