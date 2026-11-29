"""
MATCHMIND AI — Semantic Matcher (Sentence Transformers)
=======================================================
Computes dense semantic similarity and traces requirements to
supporting resume sentences using `all-MiniLM-L6-v2` (local, no paid APIs).
Includes a TF-IDF cosine fallback if the transformer model cannot be loaded.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.helpers import get_logger

logger = get_logger(__name__)

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_embedding_model():
    """Lazy-load SentenceTransformer `all-MiniLM-L6-v2` once."""
    try:
        from sentence_transformers import SentenceTransformer

        try:
            model = SentenceTransformer(MODEL_NAME, local_files_only=True)
        except Exception:
            model = SentenceTransformer(MODEL_NAME)
        logger.info(f"Loaded SentenceTransformer: {MODEL_NAME}")
        return model
    except Exception as exc:
        logger.warning(f"Could not load {MODEL_NAME} ({exc}); using TF-IDF fallback.")
        return None


class SemanticMatcher:
    """
    Computes semantic similarity between texts and ranks resume sentences
    by relevance to a target job requirement.
    """

    def __init__(self, use_embeddings: bool = True) -> None:
        self.model = _load_embedding_model() if use_embeddings else None

    @property
    def backend_name(self) -> str:
        return MODEL_NAME if self.model is not None else "tfidf_fallback"

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode a list of strings into L2-normalized vectors."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        if self.model is not None:
            embs = self.model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
            return np.asarray(embs, dtype=np.float32)

        vec = TfidfVectorizer(stop_words="english")
        return vec.fit_transform(texts).toarray().astype(np.float32)

    def similarity(self, text_a: str, text_b: str) -> float:
        """Compute cosine similarity in [0, 1] between two texts."""
        if not text_a or not text_b or not text_a.strip() or not text_b.strip():
            return 0.0

        embs = self.encode([text_a, text_b])
        score = float(cosine_similarity(embs[0:1], embs[1:2])[0, 0])
        return round(max(0.0, min(1.0, score)), 4)

    def rank_evidence_sentences(
        self,
        requirement: str,
        candidate_sentences: List[str],
        top_k: int = 2,
        min_score: float = 0.25,
    ) -> List[Tuple[str, float]]:
        """
        Return the top-k candidate resume sentences most semantically aligned
        with a given job requirement.
        """
        if not requirement.strip() or not candidate_sentences:
            return []

        if self.model is not None:
            all_vecs = self.encode([requirement] + candidate_sentences)
            req_vec = all_vecs[0:1]
            sent_vecs = all_vecs[1:]
            sims = cosine_similarity(req_vec, sent_vecs)[0]
        else:
            vec = TfidfVectorizer(stop_words="english")
            mat = vec.fit_transform([requirement] + candidate_sentences)
            sims = cosine_similarity(mat[0:1], mat[1:])[0]

        ranked = sorted(
            [(sent, round(float(score), 4)) for sent, score in zip(candidate_sentences, sims) if score >= min_score],
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]
