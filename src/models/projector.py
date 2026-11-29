"""
Resume Engine — Semantic Interaction Projector
=============================================
Projects 384-dim all-MiniLM-L6-v2 embeddings into compact, leak-free
interaction features fitted strictly on training embeddings:
  - resume_pca (24 dims)
  - jd_pca (24 dims)
  - abs_diff_pca (16 dims on |r_emb - j_emb|)
  - elem_prod_pca (16 dims on r_emb * j_emb)

Kept in its own module so joblib/pickle always resolves the canonical
module path `src.models.projector.SemanticInteractionProjector`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.nlp.semantic_matcher import SemanticMatcher
from src.utils.helpers import get_logger

logger = get_logger(__name__)


@dataclass
class SemanticInteractionProjector:
    """PCA-compressed MiniLM document and interaction embeddings."""

    n_doc_components: int = 24
    n_inter_components: int = 16
    random_state: int = 42

    def __post_init__(self) -> None:
        self.doc_pca = PCA(n_components=self.n_doc_components, random_state=self.random_state)
        self.diff_pca = PCA(n_components=self.n_inter_components, random_state=self.random_state)
        self.prod_pca = PCA(n_components=self.n_inter_components, random_state=self.random_state)
        self.is_fitted: bool = False

    def _encode_unique(self, texts: List[str], matcher: SemanticMatcher) -> np.ndarray:
        unique_texts = list(dict.fromkeys(texts))
        emb_mat = matcher.encode(unique_texts)
        lookup = {txt: emb_mat[i] for i, txt in enumerate(unique_texts)}
        return np.vstack([lookup[t] for t in texts])

    def fit(
        self, train_df: pd.DataFrame, matcher: Optional[SemanticMatcher] = None
    ) -> "SemanticInteractionProjector":
        m = matcher or SemanticMatcher(use_embeddings=True)
        r_embs = self._encode_unique(train_df["resume_text"].fillna("").tolist(), m)
        j_embs = self._encode_unique(train_df["job_description_text"].fillna("").tolist(), m)

        unique_docs = np.vstack([r_embs, j_embs])
        self.doc_pca.fit(unique_docs)
        self.diff_pca.fit(np.abs(r_embs - j_embs))
        self.prod_pca.fit(r_embs * j_embs)
        self.is_fitted = True
        logger.info(
            f"Fitted SemanticInteractionProjector: "
            f"{2 * self.n_doc_components + 2 * self.n_inter_components} semantic dims"
        )
        return self

    def transform(
        self, df: pd.DataFrame, matcher: Optional[SemanticMatcher] = None
    ) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("SemanticInteractionProjector must be fitted before transform().")
        m = matcher or SemanticMatcher(use_embeddings=True)
        r_embs = self._encode_unique(df["resume_text"].fillna("").tolist(), m)
        j_embs = self._encode_unique(df["job_description_text"].fillna("").tolist(), m)

        r_p = self.doc_pca.transform(r_embs)
        j_p = self.doc_pca.transform(j_embs)
        d_p = self.diff_pca.transform(np.abs(r_embs - j_embs))
        p_p = self.prod_pca.transform(r_embs * j_embs)

        cols = (
            [f"res_pca_{i}" for i in range(self.n_doc_components)]
            + [f"jd_pca_{i}" for i in range(self.n_doc_components)]
            + [f"diff_pca_{i}" for i in range(self.n_inter_components)]
            + [f"prod_pca_{i}" for i in range(self.n_inter_components)]
        )
        return pd.DataFrame(np.hstack([r_p, j_p, d_p, p_p]), columns=cols, index=df.index)
