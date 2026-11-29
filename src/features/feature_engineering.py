"""
Resume Engine — Hybrid Feature Engineering Pipeline
===================================================
Combines lexical (TF-IDF, Jaccard), semantic (all-MiniLM-L6-v2),
skill taxonomy (mandatory/preferred/related coverage, negation, context),
experience/qualification alignment, and integrity signals.

Leakage Prevention:
  - TF-IDF vectorizer is fitted strictly on training texts (`fit()`).
  - Deduplicated batch encoding caches unique resume/JD embeddings during
    `transform()` so repeated documents are encoded once.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.nlp.semantic_matcher import SemanticMatcher
from src.nlp.skill_extractor import detect_keyword_stuffing, extract_skills_from_text
from src.nlp.skill_taxonomy import SkillTaxonomy, get_taxonomy
from src.parsing.job_parser import ParsedJobDescription, parse_job_description
from src.parsing.resume_parser import ParsedResume, parse_resume
from src.utils.helpers import MODELS_DIR, PROCESSED_DATA_DIR, ensure_directory, get_logger

logger = get_logger(__name__)

TOKEN_RE = re.compile(r"[a-zA-Z0-9\+\#\.]{2,}")

FEATURE_NAMES: List[str] = [
    "tfidf_cosine",
    "token_jaccard",
    "semantic_cosine",
    "experience_semantic_sim",
    "jd_total_skills",
    "mandatory_skill_coverage",
    "preferred_skill_coverage",
    "overall_skill_coverage",
    "related_skill_coverage",
    "negated_jd_skill_count",
    "production_skill_ratio",
    "resume_exp_years",
    "exp_known_flag",
    "jd_min_exp_years",
    "exp_gap_years",
    "degree_compatible",
    "keyword_stuffing_flag",
    "timeline_contradiction_flag",
]


def _jaccard(text_a: str, text_b: str) -> float:
    sa = set(TOKEN_RE.findall(str(text_a).lower()))
    sb = set(TOKEN_RE.findall(str(text_b).lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _extract_clause_skills(
    clauses: List[str], taxonomy: SkillTaxonomy
) -> Set[str]:
    """Extract canonical skill names from a list of JD clauses."""
    if not clauses:
        return set()
    joined = "\n".join(clauses)
    extracted = extract_skills_from_text(joined, taxonomy=taxonomy, enable_fuzzy=False)
    return {name for name, info in extracted.items() if not info.negated}


class FeatureEngineeringPipeline:
    """
    Scikit-learn-style fit/transform pipeline producing a DataFrame of
    18 interpretable hybrid features for resume–job pairs.
    """

    def __init__(
        self,
        max_tfidf_features: int = 12000,
        use_embeddings: bool = True,
    ) -> None:
        self.max_tfidf_features = max_tfidf_features
        self.use_embeddings = use_embeddings
        self.tfidf = TfidfVectorizer(
            max_features=max_tfidf_features,
            stop_words="english",
            sublinear_tf=True,
            ngram_range=(1, 2),
        )
        self.is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "FeatureEngineeringPipeline":
        """Fit TF-IDF vocabulary strictly on training resume + JD texts."""
        if "resume_text" not in train_df.columns or "job_description_text" not in train_df.columns:
            raise ValueError("train_df must contain 'resume_text' and 'job_description_text'.")

        corpus = pd.concat(
            [train_df["resume_text"].fillna(""), train_df["job_description_text"].fillna("")],
            ignore_index=True,
        )
        self.tfidf.fit(corpus)
        self.is_fitted = True
        logger.info(
            f"Fitted FeatureEngineeringPipeline TF-IDF on {len(train_df)} pairs "
            f"(vocab size={len(self.tfidf.vocabulary_)})"
        )
        return self

    def _compute_structured_features(
        self,
        parsed_res: ParsedResume,
        res_skills: Dict,
        parsed_jd: ParsedJobDescription,
        jd_all_skills: Set[str],
        jd_mand_skills: Set[str],
        jd_pref_skills: Set[str],
        taxonomy: SkillTaxonomy,
    ) -> Dict[str, float]:
        """Compute skill, experience, qualification, and integrity features for one pair."""
        # Positive (non-negated, non-unrelated) candidate skills
        valid_res_skills = {
            name: info
            for name, info in res_skills.items()
            if not info.negated and info.context_type != "unrelated"
        }
        negated_res_skills = {name for name, info in res_skills.items() if info.negated}

        valid_names = set(valid_res_skills.keys())

        # Mandatory / Preferred / Overall coverage (never inflate to 1.0 when JD skills are absent)
        if jd_all_skills:
            matched_all = jd_all_skills & valid_names
            overall_cov = len(matched_all) / len(jd_all_skills)

            mand_cov = (
                len(jd_mand_skills & valid_names) / len(jd_mand_skills)
                if jd_mand_skills
                else overall_cov
            )
            pref_cov = (
                len(jd_pref_skills & valid_names) / len(jd_pref_skills)
                if jd_pref_skills
                else 0.0
            )

            missing_all = jd_all_skills - valid_names
            related_hits = sum(
                1
                for req_skill in missing_all
                if any(taxonomy.are_related(req_skill, cand_skill) for cand_skill in valid_names)
            )
            related_cov = related_hits / len(jd_all_skills)

            prod_hits = sum(
                1
                for sk in matched_all
                if valid_res_skills[sk].context_type == "production"
            )
            prod_ratio = prod_hits / len(matched_all) if matched_all else 0.0
            neg_count = float(len(jd_all_skills & negated_res_skills))
        else:
            mand_cov = 0.0
            pref_cov = 0.0
            overall_cov = 0.0
            related_cov = 0.0
            prod_ratio = 0.0
            neg_count = 0.0

        # Experience alignment
        exp_known = 1.0 if parsed_res.total_experience_years is not None else 0.0
        res_years = float(parsed_res.total_experience_years or 0.0)
        jd_min_years = float(parsed_jd.min_experience_years or 0.0)
        if exp_known and jd_min_years > 0:
            exp_gap = res_years - jd_min_years
        else:
            exp_gap = 0.0

        # Degree compatibility (1.0 if JD specifies no degree or candidate meets/exceeds rank)
        if parsed_jd.required_degree_rank == 0:
            deg_compat = 1.0
        elif parsed_res.highest_degree_rank >= parsed_jd.required_degree_rank:
            deg_compat = 1.0
        else:
            deg_compat = 0.0

        is_stuffed, _ = detect_keyword_stuffing(res_skills)

        return {
            "jd_total_skills": float(len(jd_all_skills)),
            "mandatory_skill_coverage": round(mand_cov, 4),
            "preferred_skill_coverage": round(pref_cov, 4),
            "overall_skill_coverage": round(overall_cov, 4),
            "related_skill_coverage": round(related_cov, 4),
            "negated_jd_skill_count": neg_count,
            "production_skill_ratio": round(prod_ratio, 4),
            "resume_exp_years": round(res_years, 2),
            "exp_known_flag": exp_known,
            "jd_min_exp_years": round(jd_min_years, 2),
            "exp_gap_years": round(exp_gap, 2),
            "degree_compatible": deg_compat,
            "keyword_stuffing_flag": 1.0 if is_stuffed else 0.0,
            "timeline_contradiction_flag": 1.0 if parsed_res.has_timeline_contradiction else 0.0,
        }

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform a DataFrame of (`resume_text`, `job_description_text`) into
        the 18-column hybrid feature DataFrame.

        Caches parsed documents & MiniLM embeddings per unique text for speed.
        """
        if not self.is_fitted:
            raise RuntimeError("FeatureEngineeringPipeline must be fitted before transform().")

        taxonomy = get_taxonomy()
        matcher = SemanticMatcher(use_embeddings=self.use_embeddings)

        resumes = df["resume_text"].fillna("").astype(str).tolist()
        jds = df["job_description_text"].fillna("").astype(str).tolist()

        # 1. Batch TF-IDF cosine similarity (row-wise dot product)
        r_tfidf = self.tfidf.transform(resumes)
        j_tfidf = self.tfidf.transform(jds)
        tfidf_sims = np.asarray(r_tfidf.multiply(j_tfidf).sum(axis=1)).ravel()

        # 2. Parse & embed unique resumes once
        unique_resumes = list(dict.fromkeys(resumes))
        parsed_res_cache: Dict[str, ParsedResume] = {}
        res_skill_cache: Dict[str, Dict] = {}
        exp_text_by_resume: Dict[str, str] = {}

        for r_txt in unique_resumes:
            if not r_txt.strip():
                parsed_res_cache[r_txt] = ParsedResume(raw_text=r_txt, clean_text="")
                res_skill_cache[r_txt] = {}
                exp_text_by_resume[r_txt] = ""
                continue
            pr = parse_resume(r_txt)
            parsed_res_cache[r_txt] = pr
            res_skill_cache[r_txt] = extract_skills_from_text(
                pr.clean_text, sections=pr.sections, taxonomy=taxonomy, enable_fuzzy=False
            )
            exp_text_by_resume[r_txt] = (
                pr.sections.get("experience")
                or pr.sections.get("summary")
                or pr.clean_text
            )

        # 3. Parse unique JDs once
        unique_jds = list(dict.fromkeys(jds))
        parsed_jd_cache: Dict[str, ParsedJobDescription] = {}
        jd_skills_cache: Dict[str, Tuple[Set[str], Set[str], Set[str]]] = {}

        for j_txt in unique_jds:
            if not j_txt.strip():
                parsed_jd_cache[j_txt] = ParsedJobDescription(raw_text=j_txt, clean_text="")
                jd_skills_cache[j_txt] = (set(), set(), set())
                continue
            pj = parse_job_description(j_txt)
            parsed_jd_cache[j_txt] = pj
            all_sk = set(
                k
                for k, v in extract_skills_from_text(
                    pj.clean_text, taxonomy=taxonomy, enable_fuzzy=False
                ).items()
                if not v.negated
            )
            mand_sk = _extract_clause_skills(pj.mandatory_clauses, taxonomy)
            pref_sk = _extract_clause_skills(pj.preferred_clauses, taxonomy)
            # If JD didn't tag explicit mandatory clauses, treat non-preferred skills as mandatory fallback
            if not mand_sk and all_sk:
                mand_sk = all_sk - pref_sk
            jd_skills_cache[j_txt] = (all_sk, mand_sk, pref_sk)

        # 4. Batch encode unique texts for semantic similarity
        if self.use_embeddings and matcher.model is not None:
            r_embs = matcher.encode(unique_resumes)
            exp_texts = [exp_text_by_resume[r] for r in unique_resumes]
            exp_embs = matcher.encode(exp_texts)
            j_embs = matcher.encode(unique_jds)

            res_emb_map = {t: r_embs[i] for i, t in enumerate(unique_resumes)}
            exp_emb_map = {t: exp_embs[i] for i, t in enumerate(unique_resumes)}
            jd_emb_map = {t: j_embs[i] for i, t in enumerate(unique_jds)}
        else:
            res_emb_map = exp_emb_map = jd_emb_map = None

        # 5. Assemble feature rows
        rows: List[Dict[str, float]] = []
        for idx, (r_txt, j_txt) in enumerate(zip(resumes, jds)):
            if res_emb_map is not None:
                sem_sim = float(np.dot(res_emb_map[r_txt], jd_emb_map[j_txt]))
                exp_sim = float(np.dot(exp_emb_map[r_txt], jd_emb_map[j_txt]))
                sem_sim = max(0.0, min(1.0, sem_sim))
                exp_sim = max(0.0, min(1.0, exp_sim))
            else:
                sem_sim = float(tfidf_sims[idx])
                exp_sim = float(tfidf_sims[idx])

            all_sk, mand_sk, pref_sk = jd_skills_cache[j_txt]
            struct = self._compute_structured_features(
                parsed_res=parsed_res_cache[r_txt],
                res_skills=res_skill_cache[r_txt],
                parsed_jd=parsed_jd_cache[j_txt],
                jd_all_skills=all_sk,
                jd_mand_skills=mand_sk,
                jd_pref_skills=pref_sk,
                taxonomy=taxonomy,
            )

            row = {
                "tfidf_cosine": round(float(tfidf_sims[idx]), 4),
                "token_jaccard": round(_jaccard(r_txt, j_txt), 4),
                "semantic_cosine": round(sem_sim, 4),
                "experience_semantic_sim": round(exp_sim, 4),
                **struct,
            }
            rows.append(row)

        return pd.DataFrame(rows, columns=FEATURE_NAMES)

    def extract_pair_features(self, resume_text: str, job_description_text: str) -> pd.DataFrame:
        """Convenience wrapper for single-pair inference."""
        df = pd.DataFrame(
            [{"resume_text": resume_text, "job_description_text": job_description_text}]
        )
        return self.transform(df)

    def save(self, path: Optional[Path] = None) -> Path:
        out = Path(path) if path else MODELS_DIR / "feature_pipeline.joblib"
        ensure_directory(out.parent)
        joblib.dump(self, out)
        logger.info(f"Saved FeatureEngineeringPipeline to {out}")
        return out

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "FeatureEngineeringPipeline":
        fp = Path(path) if path else MODELS_DIR / "feature_pipeline.joblib"
        return joblib.load(fp)


def build_and_save_feature_sets(
    processed_dir: Optional[Path] = None,
    use_embeddings: bool = True,
) -> Dict[str, Path]:
    """
    Fit pipeline strictly on `train.csv`, transform `train`, `val`, `test`,
    and save feature CSVs + fitted `feature_pipeline.joblib`.
    """
    p_dir = Path(processed_dir) if processed_dir else PROCESSED_DATA_DIR
    train_df = pd.read_csv(p_dir / "train.csv")
    val_df = pd.read_csv(p_dir / "val.csv")
    test_df = pd.read_csv(p_dir / "test.csv")

    pipeline = FeatureEngineeringPipeline(use_embeddings=use_embeddings).fit(train_df)
    pipeline_path = pipeline.save()

    outputs: Dict[str, Path] = {"pipeline": pipeline_path}
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        feats = pipeline.transform(split_df)
        feats["label"] = split_df["label"].values
        feats["label_id"] = split_df["label_id"].values
        feats["resume_hash"] = split_df["resume_hash"].values
        feats["jd_hash"] = split_df["jd_hash"].values
        out_path = p_dir / f"features_{name}.csv"
        feats.to_csv(out_path, index=False)
        outputs[name] = out_path
        logger.info(f"Saved {name} features ({feats.shape}) to {out_path}")

    return outputs


if __name__ == "__main__":
    # Import via canonical module path so joblib pickles `src.features.feature_engineering.FeatureEngineeringPipeline`
    # instead of `__main__.FeatureEngineeringPipeline`.
    from src.features.feature_engineering import build_and_save_feature_sets as _build_from_module

    _build_from_module()
