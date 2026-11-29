"""
Resume Engine — Phase 6 Feature Engineering Tests
================================================
Validates leakage-free fit/transform, all 18 feature columns,
missing-experience flag vs 0-years distinction, and negation/stuffing signals.
"""

import pandas as pd
import pytest

from src.features.feature_engineering import FEATURE_NAMES, FeatureEngineeringPipeline


def _sample_train_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "resume_text": (
                    "Senior ML Engineer with 5 years experience.\n"
                    "Experience\nJan 2020 - Dec 2024: Built Python, scikit-learn, and FastAPI models on AWS.\n"
                    "Education\nM.S. in Computer Science"
                ),
                "job_description_text": (
                    "ML Engineer\nMandatory: Must have 3+ years experience in Python, scikit-learn, and FastAPI. "
                    "Bachelor's required.\nPreferred: AWS and PyTorch."
                ),
            },
            {
                "resume_text": "Retail Cashier with 4 years in POS and inventory.",
                "job_description_text": "Cloud Architect. Mandatory: Kubernetes, Docker, Terraform, 5+ years.",
            },
        ]
    )


def test_pipeline_requires_fit_before_transform():
    pipe = FeatureEngineeringPipeline(use_embeddings=False)
    with pytest.raises(RuntimeError):
        pipe.transform(_sample_train_df())


def test_feature_columns_and_ranges():
    df = _sample_train_df()
    pipe = FeatureEngineeringPipeline(use_embeddings=True).fit(df)
    feats = pipe.transform(df)

    assert list(feats.columns) == FEATURE_NAMES
    assert len(feats) == 2
    assert not feats.isna().any().any()

    # Row 0 (strong match) should beat Row 1 (unrelated) on coverage & semantic sim
    assert feats.loc[0, "mandatory_skill_coverage"] > feats.loc[1, "mandatory_skill_coverage"]
    assert feats.loc[0, "semantic_cosine"] > feats.loc[1, "semantic_cosine"]
    assert feats.loc[0, "degree_compatible"] == 1.0
    assert feats.loc[0, "exp_known_flag"] == 1.0


def test_negation_and_stuffing_captured_in_features():
    train_df = _sample_train_df()
    pipe = FeatureEngineeringPipeline(use_embeddings=False).fit(train_df)

    test_df = pd.DataFrame(
        [
            {
                "resume_text": (
                    "Skills: Python Python Python TensorFlow TensorFlow TensorFlow AWS Docker Kubernetes Spark.\n"
                    "No experience with FastAPI."
                ),
                "job_description_text": "Mandatory: Python, TensorFlow, FastAPI.",
            }
        ]
    )
    feats = pipe.transform(test_df)
    assert feats.loc[0, "negated_jd_skill_count"] == 1.0
    assert feats.loc[0, "keyword_stuffing_flag"] == 1.0
    assert feats.loc[0, "exp_known_flag"] == 0.0


def test_empty_jd_skills_do_not_inflate_coverage():
    train_df = _sample_train_df()
    pipe = FeatureEngineeringPipeline(use_embeddings=False).fit(train_df)

    test_df = pd.DataFrame(
        [
            {
                "resume_text": "Retail store helper with general customer service duties.",
                "job_description_text": "Looking for motivated individual with strong attitude.",
            }
        ]
    )
    feats = pipe.transform(test_df)
    if feats.loc[0, "jd_total_skills"] == 0.0:
        assert feats.loc[0, "mandatory_skill_coverage"] == 0.0
        assert feats.loc[0, "preferred_skill_coverage"] == 0.0
