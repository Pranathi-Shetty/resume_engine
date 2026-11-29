"""
Resume Engine — Phase 2 Data Layer Tests
=======================================
Validates data loading, normalization, deduplication,
leakage-free group-stratified splitting, and challenge set integrity.
"""

import pandas as pd
import pytest

from src.data.loader import (
    LABEL_TO_ID,
    load_challenge_set,
    load_esco_tables,
    load_resume_job_fit,
    load_role_radar,
)
from src.data.preprocessing import (
    clean_and_deduplicate,
    create_leakage_free_splits,
    normalize_text,
)


def test_normalize_text_preserves_structure_and_strips_junk():
    raw = "  Summary\x00\x07  Python   Developer \r\n\r\n\r\n\r\n  3 years  "
    cleaned = normalize_text(raw)
    assert "\x00" not in cleaned
    assert "\r" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "Summary Python Developer" in cleaned
    assert normalize_text("") == ""


def test_load_resume_job_fit_schema():
    df = load_resume_job_fit()
    assert len(df) == 8000
    expected_cols = {
        "resume_text",
        "job_description_text",
        "label",
        "label_id",
        "resume_hash",
        "jd_hash",
    }
    assert expected_cols.issubset(set(df.columns))
    assert set(df["label"].unique()) == set(LABEL_TO_ID.keys())


def test_clean_and_deduplicate_removes_exact_pairs():
    df = load_resume_job_fit()
    cleaned = clean_and_deduplicate(df)
    assert len(cleaned) <= len(df)
    assert cleaned.duplicated(subset=["resume_hash", "jd_hash"]).sum() == 0


def test_leakage_free_splits_have_zero_resume_overlap():
    df = clean_and_deduplicate(load_resume_job_fit())
    train_df, val_df, test_df = create_leakage_free_splits(df, random_state=42)

    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0
    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    train_resumes = set(train_df["resume_hash"])
    val_resumes = set(val_df["resume_hash"])
    test_resumes = set(test_df["resume_hash"])

    assert len(train_resumes & val_resumes) == 0
    assert len(train_resumes & test_resumes) == 0
    assert len(val_resumes & test_resumes) == 0

    # Verify all 3 classes exist in every split
    for split_df in (train_df, val_df, test_df):
        assert split_df["label_id"].nunique() == 3


def test_load_role_radar_deduplicated():
    rr = load_role_radar()
    assert set(rr.keys()) == {"jobs", "profiles", "phase3_labels", "gold_labels"}
    assert len(rr["jobs"]) < 2500  # 29 dupes removed
    assert rr["jobs"]["id"].duplicated().sum() == 0
    assert "posted_at" not in rr["jobs"].columns


def test_load_esco_tables():
    esco = load_esco_tables()
    assert len(esco["skills"]) == 13939
    assert len(esco["occupations"]) == 3039
    assert "preferredLabel" in esco["skills"].columns


def test_load_challenge_set():
    cdf = load_challenge_set()
    assert len(cdf) >= 12
    for col in ("id", "category", "resume_text", "job_description_text", "expected_suitability"):
        assert col in cdf.columns


def test_loader_missing_path_raises():
    with pytest.raises(FileNotFoundError):
        load_resume_job_fit(raw_dir="non_existent_dir_12345")
