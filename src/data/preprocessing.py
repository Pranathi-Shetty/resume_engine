"""
Resume Engine — Data Preprocessing & Leakage-Free Splitting
==========================================================
Handles text normalization, exact pair deduplication, and
group-stratified splitting (grouped by resume_hash) so no
candidate resume leaks between train, validation, and test sets.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.loader import load_resume_job_fit
from src.utils.helpers import PROCESSED_DATA_DIR, ensure_directory, get_logger, save_json

logger = get_logger(__name__)


def normalize_text(text: str) -> str:
    """
    Clean raw resume or job description text without destroying structure
    needed by downstream section/skill parsers.

    - Normalizes Unicode (NFKC)
    - Strips control characters (except newlines/tabs)
    - Collapses repeated spaces/tabs while preserving single line breaks
    - Collapses 3+ consecutive newlines into 2 newlines
    """
    if not isinstance(text, str) or not text:
        return ""

    text = unicodedata.normalize("NFKC", text)
    # Remove null bytes and non-printable control characters (keep \n and \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)
    # Trim spaces around newlines and collapse excessive blank lines
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_and_deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize text columns, filter empty texts, and deduplicate exact
    (resume_hash, jd_hash) pairs.

    Args:
        df: Raw DataFrame from `load_resume_job_fit`.

    Returns:
        Cleaned and deduplicated DataFrame.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    cleaned["resume_text"] = cleaned["resume_text"].map(normalize_text)
    cleaned["job_description_text"] = cleaned["job_description_text"].map(normalize_text)

    # Drop rows where either text is empty after normalization
    valid_mask = (cleaned["resume_text"].str.len() > 0) & (
        cleaned["job_description_text"].str.len() > 0
    )
    cleaned = cleaned.loc[valid_mask].copy()

    # Deduplicate exact (resume_hash, jd_hash) pairs
    cleaned = cleaned.drop_duplicates(subset=["resume_hash", "jd_hash"], keep="first")
    cleaned = cleaned.reset_index(drop=True)

    removed = initial_rows - len(cleaned)
    logger.info(
        f"Cleaned dataset: {initial_rows} -> {len(cleaned)} rows "
        f"({removed} empty/duplicate pairs removed)"
    )
    return cleaned


def create_leakage_free_splits(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train / val / test using StratifiedGroupKFold
    grouped by `resume_hash` and stratified by `label_id`.

    Why StratifiedGroupKFold?
    Our dataset audit showed 643 unique resumes repeated across 8,000 rows.
    Grouping by `resume_hash` guarantees 0 resume overlap across splits,
    while stratification preserves the 50% / 25% / 25% class distribution.

    Args:
        df: Cleaned DataFrame with `resume_hash` and `label_id`.
        val_size: Approximate validation fraction (default 0.15).
        test_size: Approximate test fraction (default 0.15).
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    if not (0.0 < val_size < 0.5 and 0.0 < test_size < 0.5):
        raise ValueError("val_size and test_size must be between 0 and 0.5")

    # Step 1: Carve out test set (~15% -> ~7 folds, pick fold 0)
    n_test_folds = max(2, round(1.0 / test_size))
    sgkf_test = StratifiedGroupKFold(
        n_splits=n_test_folds, shuffle=True, random_state=random_state
    )
    train_val_idx, test_idx = next(
        sgkf_test.split(df, df["label_id"], groups=df["resume_hash"])
    )

    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Step 2: Carve out validation set from remaining (~15% of total = val_size / (1 - test_size))
    relative_val = val_size / (1.0 - test_size)
    n_val_folds = max(2, round(1.0 / relative_val))
    sgkf_val = StratifiedGroupKFold(
        n_splits=n_val_folds, shuffle=True, random_state=random_state + 1
    )
    train_idx, val_idx = next(
        sgkf_val.split(
            train_val_df, train_val_df["label_id"], groups=train_val_df["resume_hash"]
        )
    )

    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    # Strict leakage assertion
    train_resumes = set(train_df["resume_hash"])
    val_resumes = set(val_df["resume_hash"])
    test_resumes = set(test_df["resume_hash"])

    assert len(train_resumes & val_resumes) == 0, "Data leakage: train/val resume overlap!"
    assert len(train_resumes & test_resumes) == 0, "Data leakage: train/test resume overlap!"
    assert len(val_resumes & test_resumes) == 0, "Data leakage: val/test resume overlap!"

    logger.info(
        f"Leakage-free splits created -> "
        f"train: {len(train_df)} ({len(train_resumes)} resumes), "
        f"val: {len(val_df)} ({len(val_resumes)} resumes), "
        f"test: {len(test_df)} ({len(test_resumes)} resumes)"
    )
    return train_df, val_df, test_df


def run_preprocessing_pipeline(
    output_dir: Optional[Path] = None,
    random_state: int = 42,
) -> Dict[str, Path]:
    """
    Execute the full Phase 2 preprocessing pipeline and persist splits
    plus `split_metadata.json` to `data/processed/`.
    """
    out_dir = ensure_directory(Path(output_dir) if output_dir else PROCESSED_DATA_DIR)

    raw_df = load_resume_job_fit(combine_splits=True)
    cleaned_df = clean_and_deduplicate(raw_df)
    train_df, val_df, test_df = create_leakage_free_splits(
        cleaned_df, random_state=random_state
    )

    paths = {
        "train": out_dir / "train.csv",
        "val": out_dir / "val.csv",
        "test": out_dir / "test.csv",
        "metadata": out_dir / "split_metadata.json",
    }

    train_df.to_csv(paths["train"], index=False)
    val_df.to_csv(paths["val"], index=False)
    test_df.to_csv(paths["test"], index=False)

    metadata = {
        "total_clean_rows": len(cleaned_df),
        "total_unique_resumes": int(cleaned_df["resume_hash"].nunique()),
        "total_unique_jds": int(cleaned_df["jd_hash"].nunique()),
        "split_method": "StratifiedGroupKFold (grouped by resume_hash, stratified by label_id)",
        "random_state": random_state,
        "splits": {
            name: {
                "rows": len(split_df),
                "unique_resumes": int(split_df["resume_hash"].nunique()),
                "class_distribution": {
                    str(k): int(v) for k, v in split_df["label"].value_counts().items()
                },
            }
            for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
        "cross_split_resume_overlap": {
            "train_val": 0,
            "train_test": 0,
            "val_test": 0,
        },
    }
    save_json(metadata, paths["metadata"])
    logger.info(f"Saved processed splits and metadata to {out_dir}")
    return paths


if __name__ == "__main__":
    run_preprocessing_pipeline()
