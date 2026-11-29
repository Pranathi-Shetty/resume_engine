"""
Resume Engine — Data Loader Module
=================================
Unified, failure-safe loaders for all three data sources:
  1. Resume–Job Description Fit (primary supervised dataset)
  2. Role Radar (secondary cross-domain & gold evaluation dataset)
  3. ESCO v1.2.0 (skill & occupation ontology)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.utils.helpers import (
    CHALLENGE_DATA_DIR,
    EXTERNAL_DATA_DIR,
    RAW_DATA_DIR,
    get_logger,
)

logger = get_logger(__name__)

# Canonical label mapping for Resume–Job Description Fit
LABEL_TO_ID: Dict[str, int] = {
    "No Fit": 0,
    "Potential Fit": 1,
    "Good Fit": 2,
}
ID_TO_LABEL: Dict[int, str] = {v: k for k, v in LABEL_TO_ID.items()}


def _text_hash(text: str) -> str:
    """Return a short deterministic SHA-256 hex digest for deduplication & grouping."""
    normalized = " ".join(str(text).split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def load_resume_job_fit(
    raw_dir: Optional[Path] = None,
    combine_splits: bool = True,
) -> pd.DataFrame:
    """
    Load the Resume–Job Description Fit dataset from local CSVs.

    Because the upstream HuggingFace train/test split leaks 476/643 unique
    resumes across splits, `combine_splits=True` (default) merges them so
    downstream preprocessing can build a leakage-free group-stratified split.

    Args:
        raw_dir: Directory containing `train.csv` and `test.csv`.
        combine_splits: If True, concatenate train and test into one DataFrame.

    Returns:
        DataFrame with columns:
        `resume_text`, `job_description_text`, `label`, `label_id`,
        `source_split`, `resume_hash`, `jd_hash`.
    """
    base_dir = Path(raw_dir) if raw_dir else RAW_DATA_DIR / "resume_job_fit"
    train_path = base_dir / "train.csv"
    test_path = base_dir / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Resume–Job Fit CSVs not found in {base_dir}. "
            "Expected train.csv and test.csv."
        )

    train_df = pd.read_csv(train_path)
    train_df["source_split"] = "hf_train"

    test_df = pd.read_csv(test_path)
    test_df["source_split"] = "hf_test"

    df = (
        pd.concat([train_df, test_df], ignore_index=True)
        if combine_splits
        else train_df
    )

    required_cols = {"resume_text", "job_description_text", "label"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    df["resume_text"] = df["resume_text"].fillna("").astype(str)
    df["job_description_text"] = df["job_description_text"].fillna("").astype(str)
    df["label"] = df["label"].astype(str).str.strip()
    df["label_id"] = df["label"].map(LABEL_TO_ID)

    if df["label_id"].isna().any():
        unknown = df.loc[df["label_id"].isna(), "label"].unique().tolist()
        raise ValueError(f"Unexpected label values found: {unknown}")

    df["label_id"] = df["label_id"].astype(int)
    df["resume_hash"] = df["resume_text"].map(_text_hash)
    df["jd_hash"] = df["job_description_text"].map(_text_hash)

    logger.info(
        f"Loaded Resume–Job Fit: {len(df)} rows | "
        f"{df['resume_hash'].nunique()} unique resumes | "
        f"{df['jd_hash'].nunique()} unique JDs"
    )
    return df


def load_role_radar(raw_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """
    Load and clean the Role Radar dataset (`oksomu/role-radar-dataset`).

    Performs audit-driven cleanup:
      - Deduplicates `scraped_jobs.json` (29 duplicate rows identified in audit).
      - Drops 100%-null hint columns (`posted_at`, `domain_hint`, `experience_years_hint`).

    Returns:
        Dictionary of DataFrames: `jobs`, `profiles`, `phase3_labels`, `gold_labels`.
    """
    base_dir = Path(raw_dir) if raw_dir else RAW_DATA_DIR / "role_radar"
    expected_files = {
        "jobs": "scraped_jobs.json",
        "profiles": "synthetic_profiles.json",
        "phase3_labels": "phase3_labels.json",
        "gold_labels": "gold_labels.json",
    }

    loaded: Dict[str, pd.DataFrame] = {}
    for key, filename in expected_files.items():
        fp = base_dir / filename
        if not fp.exists():
            raise FileNotFoundError(f"Role Radar file not found: {fp}")
        with open(fp, "r", encoding="utf-8") as f:
            records = json.load(f)
        loaded[key] = pd.DataFrame(records)

    # Audit-driven cleanup on jobs
    jobs_df = loaded["jobs"]
    null_hint_cols = ["posted_at", "domain_hint", "experience_years_hint"]
    jobs_df = jobs_df.drop(columns=[c for c in null_hint_cols if c in jobs_df.columns])
    if "id" in jobs_df.columns:
        jobs_df = jobs_df.drop_duplicates(subset=["id"]).reset_index(drop=True)
    else:
        jobs_df = jobs_df.drop_duplicates().reset_index(drop=True)
    loaded["jobs"] = jobs_df

    logger.info(
        f"Loaded Role Radar: {len(loaded['jobs'])} jobs, "
        f"{len(loaded['profiles'])} profiles, "
        f"{len(loaded['phase3_labels'])} phase3 labels, "
        f"{len(loaded['gold_labels'])} gold labels"
    )
    return loaded


def load_esco_tables(esco_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """
    Load core ESCO v1.2.0 taxonomy CSVs from `data/external/esco/`.

    Returns:
        Dictionary with `skills`, `digital_skills`, `skill_relations`,
        `occupations`, and `occupation_skill_relations`.
    """
    base_dir = Path(esco_dir) if esco_dir else EXTERNAL_DATA_DIR / "esco"
    table_files = {
        "skills": "skills_en.csv",
        "digital_skills": "digitalSkillsCollection_en.csv",
        "skill_relations": "skillSkillRelations_en.csv",
        "occupations": "occupations_en.csv",
        "occupation_skill_relations": "occupationSkillRelations_en.csv",
    }

    tables: Dict[str, pd.DataFrame] = {}
    for key, filename in table_files.items():
        fp = base_dir / filename
        if not fp.exists():
            raise FileNotFoundError(f"ESCO file not found: {fp}")
        tables[key] = pd.read_csv(fp, low_memory=False)

    logger.info(
        f"Loaded ESCO v1.2.0: {len(tables['skills'])} skills, "
        f"{len(tables['digital_skills'])} digital skills, "
        f"{len(tables['occupations'])} occupations"
    )
    return tables


def load_challenge_set(challenge_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the hand-crafted adversarial & robustness challenge dataset.

    Returns:
        DataFrame of challenge test cases.
    """
    fp = Path(challenge_path) if challenge_path else CHALLENGE_DATA_DIR / "challenge_set.json"
    if not fp.exists():
        raise FileNotFoundError(f"Challenge dataset not found: {fp}")

    with open(fp, "r", encoding="utf-8") as f:
        records: list[Dict[str, Any]] = json.load(f)

    df = pd.DataFrame(records)
    logger.info(f"Loaded challenge dataset: {len(df)} test cases across {df['category'].nunique()} categories")
    return df
