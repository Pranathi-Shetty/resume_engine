"""
Resume Engine — Baseline Model (TF-IDF + Cosine Similarity)
===========================================================
Simple lexical baseline predicting (`No Fit`, `Potential Fit`, `Good Fit`)
from TF-IDF cosine similarity using thresholds tuned on validation data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.utils.helpers import MODELS_DIR, ensure_directory, get_logger

logger = get_logger(__name__)


@dataclass
class TfidfCosineBaseline:
    """Two-threshold classifier over `tfidf_cosine` similarity."""

    low_threshold: float = 0.04
    high_threshold: float = 0.09

    def fit(self, X_val: pd.DataFrame, y_val: np.ndarray) -> "TfidfCosineBaseline":
        """Grid-search thresholds maximizing Macro F1 on the validation set."""
        scores = X_val["tfidf_cosine"].to_numpy()
        quantiles = np.linspace(0.02, 0.20, 19)

        best_f1 = -1.0
        best_pair: Tuple[float, float] = (0.04, 0.09)
        for t_low in quantiles:
            for t_high in quantiles:
                if t_high <= t_low + 0.01:
                    continue
                preds = np.where(scores < t_low, 0, np.where(scores < t_high, 1, 2))
                macro_f1 = f1_score(y_val, preds, average="macro", zero_division=0)
                if macro_f1 > best_f1:
                    best_f1 = macro_f1
                    best_pair = (float(t_low), float(t_high))

        self.low_threshold, self.high_threshold = best_pair
        logger.info(
            f"Fitted TF-IDF Baseline: thresholds=({self.low_threshold:.3f}, "
            f"{self.high_threshold:.3f}), val Macro F1={best_f1:.4f}"
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        scores = X["tfidf_cosine"].to_numpy()
        return np.where(
            scores < self.low_threshold,
            0,
            np.where(scores < self.high_threshold, 1, 2),
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Convert cosine similarity into soft pseudo-probabilities (not calibrated)
        solely for uniform AUC/Brier comparison.
        """
        s = np.clip(X["tfidf_cosine"].to_numpy(), 0.0, 1.0)
        p_no = np.clip(1.0 - s / max(self.high_threshold, 1e-4), 0.05, 0.90)
        p_good = np.clip((s - self.low_threshold) / max(1.0 - self.low_threshold, 1e-4), 0.05, 0.90)
        p_pot = np.maximum(0.05, 1.0 - np.abs(s - 0.5 * (self.low_threshold + self.high_threshold)) * 6.0)
        raw = np.vstack([p_no, p_pot, p_good]).T
        return raw / raw.sum(axis=1, keepdims=True)

    def save(self, path: Optional[Path] = None) -> Path:
        out = Path(path) if path else MODELS_DIR / "baseline_tfidf.joblib"
        ensure_directory(out.parent)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "TfidfCosineBaseline":
        return joblib.load(Path(path) if path else MODELS_DIR / "baseline_tfidf.joblib")
