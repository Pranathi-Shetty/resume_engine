"""
Resume Engine — Semantic Matcher (ONNX MiniLM Fast-Path)
=======================================================
Computes dense semantic similarity and traces requirements to
supporting resume sentences using `all-MiniLM-L6-v2`.

Optimization:
  - Uses local ONNX Runtime (`models/minilm_onnx/onnx/model.onnx`) +
    `tokenizers` when available (~0.4s cold start, bit-equivalent to
    PyTorch within ~1e-7, zero torch/transformers import overhead).
  - Falls back automatically to `SentenceTransformer` -> TF-IDF.
  - Caches per-text embeddings in memory so repeated strings inside
    `predict()` / `FeatureEngineeringPipeline` / `SemanticInteractionProjector`
    are encoded once.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.helpers import MODELS_DIR, get_logger

logger = get_logger(__name__)

MODEL_NAME = "all-MiniLM-L6-v2"
ONNX_DIR = MODELS_DIR / "minilm_onnx"


class _OnnxMiniLMBackend:
    """Lightweight ONNX Runtime wrapper for all-MiniLM-L6-v2 (mean-pooled + L2-normed)."""

    def __init__(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        onnx_file = ONNX_DIR / "onnx" / "model.onnx"
        tok_file = ONNX_DIR / "tokenizer.json"
        if not onnx_file.exists() or not tok_file.exists():
            try:
                from huggingface_hub import hf_hub_download

                try:
                    ONNX_DIR.mkdir(parents=True, exist_ok=True)
                    (ONNX_DIR / "onnx").mkdir(parents=True, exist_ok=True)
                    hf_hub_download(
                        repo_id="sentence-transformers/all-MiniLM-L6-v2",
                        filename="onnx/model.onnx",
                        local_dir=str(ONNX_DIR),
                    )
                    hf_hub_download(
                        repo_id="sentence-transformers/all-MiniLM-L6-v2",
                        filename="tokenizer.json",
                        local_dir=str(ONNX_DIR),
                    )
                except OSError:
                    # Read-only container mount fallback: download into default Hugging Face cache
                    onnx_file = Path(
                        hf_hub_download(
                            repo_id="sentence-transformers/all-MiniLM-L6-v2",
                            filename="onnx/model.onnx",
                        )
                    )
                    tok_file = Path(
                        hf_hub_download(
                            repo_id="sentence-transformers/all-MiniLM-L6-v2",
                            filename="tokenizer.json",
                        )
                    )
            except Exception as exc:
                raise FileNotFoundError(f"ONNX MiniLM artifacts not found and auto-download failed: {exc}") from exc

        self.tokenizer = Tokenizer.from_file(str(tok_file))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def encode(self, texts: List[str], batch_size: int = 32, **_: object) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        chunks: List[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encs = self.tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encs], dtype=np.int64)
            attn_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feeds = {"input_ids": input_ids, "attention_mask": attn_mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)

            token_emb = self.session.run(None, feeds)[0]
            mask_exp = attn_mask[:, :, None].astype(np.float32)
            pooled = np.sum(token_emb * mask_exp, axis=1) / np.clip(mask_exp.sum(axis=1), 1e-9, None)
            normed = pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
            chunks.append(normed.astype(np.float32))

        return np.vstack(chunks)


@lru_cache(maxsize=1)
def _load_embedding_model():
    """Load ONNX MiniLM fast-path first (~0.4s), else PyTorch SentenceTransformer."""
    try:
        onnx_backend = _OnnxMiniLMBackend()
        logger.info("Loaded ONNX MiniLM backend: all-MiniLM-L6-v2")
        return onnx_backend
    except Exception:
        pass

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


# Shared in-process embedding cache (bounded) so repeated encodes across modules are instant
_EMBEDDING_CACHE: Dict[str, np.ndarray] = {}
_MAX_CACHE_SIZE = 2048


class SemanticMatcher:
    """
    Computes semantic similarity between texts and ranks resume sentences
    by relevance to a target job requirement.
    """

    def __init__(self, use_embeddings: bool = True) -> None:
        self.model = _load_embedding_model() if use_embeddings else None

    @property
    def backend_name(self) -> str:
        if isinstance(self.model, _OnnxMiniLMBackend):
            return f"{MODEL_NAME}_onnx"
        return MODEL_NAME if self.model is not None else "tfidf_fallback"

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode a list of strings into L2-normalized vectors with caching."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        if self.model is not None:
            missing = [t for t in dict.fromkeys(texts) if t not in _EMBEDDING_CACHE]
            if missing:
                new_embs = self.model.encode(
                    missing, normalize_embeddings=True, show_progress_bar=False
                )
                if len(_EMBEDDING_CACHE) + len(missing) > _MAX_CACHE_SIZE:
                    _EMBEDDING_CACHE.clear()
                for txt, vec in zip(missing, new_embs):
                    _EMBEDDING_CACHE[txt] = np.asarray(vec, dtype=np.float32)
            return np.vstack([_EMBEDDING_CACHE[t] for t in texts])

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
