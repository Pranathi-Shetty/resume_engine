"""
Resume Engine — Phase 3 Exploratory Data Analysis (EDA)
=======================================================
Runs statistical analysis on the leakage-free training split
(data/processed/train.csv) and generates visualizations in reports/figures/.

Why analyze train.csv instead of test.csv?
To avoid peeking at the held-out test set and prevent any post-hoc
feature or threshold bias.
"""

import json
import os
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer

sns.set_theme(style="whitegrid", palette="muted")

FIG_DIR = "reports/figures"
os.makedirs(FIG_DIR, exist_ok=True)

# ------------------------------------------------------------------
# 1. Load leakage-free training split
# ------------------------------------------------------------------
train_df = pd.read_csv("data/processed/train.csv")
print(f"Loaded train.csv: {train_df.shape}")

LABEL_ORDER = ["No Fit", "Potential Fit", "Good Fit"]

# ------------------------------------------------------------------
# 2. Engineer lightweight exploratory signals
# ------------------------------------------------------------------
train_df["resume_words"] = train_df["resume_text"].str.split().str.len()
train_df["jd_words"] = train_df["job_description_text"].str.split().str.len()
train_df["length_ratio"] = train_df["resume_words"] / train_df["jd_words"].clip(lower=1)

# Extract explicit "X years" mentions
YEARS_RE = re.compile(r"\b(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)


def max_years_mentioned(text: str) -> float:
    matches = [int(m) for m in YEARS_RE.findall(str(text)) if 0 <= int(m) <= 45]
    return float(max(matches)) if matches else np.nan


train_df["resume_max_years"] = train_df["resume_text"].map(max_years_mentioned)
train_df["jd_req_years"] = train_df["job_description_text"].map(max_years_mentioned)

# Degree detection
DEGREE_RE = re.compile(
    r"\b(ph\.?d|doctorate|master'?s|m\.?s\.?|m\.?tech|mba|bachelor'?s|b\.?s\.?|b\.?tech|b\.?e\.?|associate'?s)\b",
    re.IGNORECASE,
)
train_df["resume_has_degree"] = train_df["resume_text"].str.contains(DEGREE_RE, regex=True)
train_df["jd_mentions_degree"] = train_df["job_description_text"].str.contains(DEGREE_RE, regex=True)

# Exact word-level Jaccard overlap (stopword-free simple tokens)
TOKEN_RE = re.compile(r"[a-zA-Z0-9\+\#\.]{2,}")


def jaccard_overlap(a: str, b: str) -> float:
    sa = set(TOKEN_RE.findall(str(a).lower()))
    sb = set(TOKEN_RE.findall(str(b).lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


train_df["token_jaccard"] = [
    jaccard_overlap(r, j)
    for r, j in zip(train_df["resume_text"], train_df["job_description_text"])
]

# TF-IDF cosine similarity (fitted ONLY on train_df)
vec = TfidfVectorizer(max_features=10000, stop_words="english")
vec.fit(pd.concat([train_df["resume_text"], train_df["job_description_text"]]))
r_mat = vec.transform(train_df["resume_text"])
j_mat = vec.transform(train_df["job_description_text"])
# Row-wise dot product (TF-IDF vectors are L2-normalized by default)
train_df["tfidf_cosine"] = np.asarray(r_mat.multiply(j_mat).sum(axis=1)).ravel()

# ------------------------------------------------------------------
# 3. Statistical Tests & Summary Metrics
# ------------------------------------------------------------------
stats_summary = {}

# Finding 1: Class distribution & resume/JD repetition
class_counts = train_df["label"].value_counts().reindex(LABEL_ORDER).to_dict()
pairs_per_resume = train_df.groupby("resume_hash").size()
pairs_per_jd = train_df.groupby("jd_hash").size()
stats_summary["class_counts"] = {k: int(v) for k, v in class_counts.items()}
stats_summary["pairs_per_resume"] = {
    "min": int(pairs_per_resume.min()),
    "median": float(pairs_per_resume.median()),
    "mean": round(float(pairs_per_resume.mean()), 2),
    "max": int(pairs_per_resume.max()),
}
stats_summary["pairs_per_jd"] = {
    "min": int(pairs_per_jd.min()),
    "median": float(pairs_per_jd.median()),
    "mean": round(float(pairs_per_jd.mean()), 2),
    "max": int(pairs_per_jd.max()),
}

# Finding 2: Text length vs suitability (Kruskal-Wallis)
kw_rlen = stats.kruskal(*[train_df.loc[train_df["label"] == l, "resume_words"] for l in LABEL_ORDER])
kw_jlen = stats.kruskal(*[train_df.loc[train_df["label"] == l, "jd_words"] for l in LABEL_ORDER])
stats_summary["length_vs_label"] = {
    "resume_words_by_label": {
        l: round(float(train_df.loc[train_df["label"] == l, "resume_words"].median()), 1)
        for l in LABEL_ORDER
    },
    "resume_kw_H": round(float(kw_rlen.statistic), 3),
    "resume_kw_p": float(kw_rlen.pvalue),
    "jd_words_by_label": {
        l: round(float(train_df.loc[train_df["label"] == l, "jd_words"].median()), 1)
        for l in LABEL_ORDER
    },
    "jd_kw_H": round(float(kw_jlen.statistic), 3),
    "jd_kw_p": float(kw_jlen.pvalue),
}

# Finding 3: TF-IDF cosine & Jaccard vs label (and overlap between classes)
kw_tfidf = stats.kruskal(*[train_df.loc[train_df["label"] == l, "tfidf_cosine"] for l in LABEL_ORDER])
kw_jacc = stats.kruskal(*[train_df.loc[train_df["label"] == l, "token_jaccard"] for l in LABEL_ORDER])
stats_summary["lexical_similarity_by_label"] = {
    "tfidf_mean": {
        l: round(float(train_df.loc[train_df["label"] == l, "tfidf_cosine"].mean()), 4)
        for l in LABEL_ORDER
    },
    "tfidf_std": {
        l: round(float(train_df.loc[train_df["label"] == l, "tfidf_cosine"].std()), 4)
        for l in LABEL_ORDER
    },
    "tfidf_kw_H": round(float(kw_tfidf.statistic), 3),
    "tfidf_kw_p": float(kw_tfidf.pvalue),
    "jaccard_mean": {
        l: round(float(train_df.loc[train_df["label"] == l, "token_jaccard"].mean()), 4)
        for l in LABEL_ORDER
    },
    "jaccard_kw_H": round(float(kw_jacc.statistic), 3),
    "jaccard_kw_p": float(kw_jacc.pvalue),
}

# Finding 4: Missing experience & degree signals
exp_missing_rate = float(train_df["resume_max_years"].isna().mean() * 100)
jd_exp_missing_rate = float(train_df["jd_req_years"].isna().mean() * 100)
deg_ct = pd.crosstab(train_df["resume_has_degree"], train_df["label"])
chi2_deg, p_deg, _, _ = stats.chi2_contingency(deg_ct)
stats_summary["experience_and_degree"] = {
    "resume_no_explicit_years_pct": round(exp_missing_rate, 1),
    "jd_no_explicit_years_pct": round(jd_exp_missing_rate, 1),
    "resume_has_degree_pct": round(float(train_df["resume_has_degree"].mean() * 100), 1),
    "jd_mentions_degree_pct": round(float(train_df["jd_mentions_degree"].mean() * 100), 1),
    "degree_chi2": round(float(chi2_deg), 3),
    "degree_p": float(p_deg),
}

# Finding 5: Resume-level label skew (do some resumes always get "No Fit" or "Good Fit"?)
resume_fit_rate = train_df.groupby("resume_hash").agg(
    n_pairs=("label", "size"),
    no_fit_rate=("label", lambda s: (s == "No Fit").mean()),
    good_fit_rate=("label", lambda s: (s == "Good Fit").mean()),
)
always_no_fit = int((resume_fit_rate["no_fit_rate"] == 1.0).sum())
stats_summary["resume_level_skew"] = {
    "total_unique_resumes_in_train": int(len(resume_fit_rate)),
    "resumes_with_100pct_no_fit": always_no_fit,
    "pct_resumes_100pct_no_fit": round(always_no_fit / len(resume_fit_rate) * 100, 1),
    "median_good_fit_rate_per_resume": round(float(resume_fit_rate["good_fit_rate"].median()), 3),
}

# Top tech/domain keywords frequency
TECH_TERMS = [
    "python", "sql", "java", "javascript", "aws", "azure", "docker", "kubernetes",
    "react", "excel", "tableau", "spark", "tensorflow", "pytorch", "scikit-learn",
    "machine learning", "data analysis", "project management", "agile", "linux",
]
term_counts = {}
r_lower = train_df["resume_text"].str.lower()
j_lower = train_df["job_description_text"].str.lower()
for term in TECH_TERMS:
    pat = r"\b" + re.escape(term) + r"\b"
    term_counts[term] = {
        "resumes_pct": round(float(r_lower.str.contains(pat, regex=True).mean() * 100), 1),
        "jds_pct": round(float(j_lower.str.contains(pat, regex=True).mean() * 100), 1),
    }
stats_summary["top_skill_coverage_pct"] = term_counts

# ------------------------------------------------------------------
# 4. Generate 5 Publication-Quality Figures
# ------------------------------------------------------------------

# Fig 1: Class Distribution & Pairs-per-Resume Skew
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.countplot(data=train_df, x="label", order=LABEL_ORDER, hue="label", legend=False, ax=axes[0], palette=["#d9534f", "#f0ad4e", "#5cb85c"])
axes[0].set_title("Class Distribution (Train Split, n=5,721)")
axes[0].set_xlabel("Suitability Label")
axes[0].set_ylabel("Pair Count")
for p in axes[0].patches:
    axes[0].annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=10)

sns.histplot(pairs_per_resume, bins=20, kde=True, ax=axes[1], color="#4c72b0")
axes[1].set_title("Pairs per Unique Resume (n=459)")
axes[1].set_xlabel("Number of JDs paired with each Resume")
axes[1].set_ylabel("Resume Count")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "01_class_and_repetition.png"), dpi=150)
plt.close()

# Fig 2: Word Count Distributions by Suitability Class
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.boxplot(data=train_df, x="label", y="resume_words", order=LABEL_ORDER, hue="label", legend=False, ax=axes[0], showfliers=False)
axes[0].set_title("Resume Word Count by Label (outliers hidden)")
axes[0].set_xlabel("Suitability Label")
axes[0].set_ylabel("Words")

sns.boxplot(data=train_df, x="label", y="jd_words", order=LABEL_ORDER, hue="label", legend=False, ax=axes[1], showfliers=False)
axes[1].set_title("Job Description Word Count by Label (outliers hidden)")
axes[1].set_xlabel("Suitability Label")
axes[1].set_ylabel("Words")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "02_text_lengths_by_label.png"), dpi=150)
plt.close()

# Fig 3: TF-IDF Cosine Similarity & Jaccard Overlap by Label
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.violinplot(data=train_df, x="label", y="tfidf_cosine", order=LABEL_ORDER, hue="label", legend=False, ax=axes[0], inner="quartile")
axes[0].set_title("TF-IDF Cosine Similarity by Label")
axes[0].set_xlabel("Suitability Label")
axes[0].set_ylabel("Cosine Similarity")

sns.violinplot(data=train_df, x="label", y="token_jaccard", order=LABEL_ORDER, hue="label", legend=False, ax=axes[1], inner="quartile")
axes[1].set_title("Token Jaccard Overlap by Label")
axes[1].set_xlabel("Suitability Label")
axes[1].set_ylabel("Jaccard Similarity")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "03_lexical_similarity_overlap.png"), dpi=150)
plt.close()

# Fig 4: Skill Supply vs Demand Gap (Resumes vs JDs)
skill_df = pd.DataFrame(term_counts).T.reset_index().rename(columns={"index": "skill"})
skill_df = skill_df.sort_values("jds_pct", ascending=True).tail(12)
y = np.arange(len(skill_df))
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.barh(y - 0.2, skill_df["resumes_pct"], height=0.38, label="Resumes (%)", color="#4c72b0")
ax.barh(y + 0.2, skill_df["jds_pct"], height=0.38, label="Job Descriptions (%)", color="#dd8452")
ax.set_yticks(y)
ax.set_yticklabels(skill_df["skill"])
ax.set_xlabel("Document Frequency (%)")
ax.set_title("Top Skill Mentions: Candidate Supply vs. Job Demand (Train)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "04_skill_supply_vs_demand.png"), dpi=150)
plt.close()

# Fig 5: Correlation & Resume-Level Fit Skew
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
num_cols = ["label_id", "resume_words", "jd_words", "tfidf_cosine", "token_jaccard", "resume_max_years", "jd_req_years"]
corr = train_df[num_cols].corr(method="spearman")
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0], cbar_kws={"shrink": 0.8})
axes[0].set_title("Spearman Correlation Matrix (Train)")

sns.histplot(resume_fit_rate["no_fit_rate"], bins=15, ax=axes[1], color="#c44e52")
axes[1].set_title("Per-Resume 'No Fit' Rate Distribution (n=459)")
axes[1].set_xlabel("Fraction of JDs labeled 'No Fit'")
axes[1].set_ylabel("Number of Resumes")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "05_correlations_and_resume_skew.png"), dpi=150)
plt.close()

with open("reports/eda_summary.json", "w", encoding="utf-8") as f:
    json.dump(stats_summary, f, indent=2)

print("\nEDA Summary:")
print(json.dumps(stats_summary, indent=2))
print("\nSaved 5 figures to reports/figures/ and summary to reports/eda_summary.json")
