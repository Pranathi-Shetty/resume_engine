# Resume Engine — Intelligent Candidate–Job Suitability & Evidence Engine

> *Beyond Keywords. Towards Intelligent Matching.*

An evidence-driven, uncertainty-aware machine learning system built in Python for evaluating candidate–job suitability across skills, employment timelines, academic qualifications, contextual relevance, and mandatory requirements — without relying on paid APIs or external LLM prediction calls.

---

## Quick Deliverable Navigator (Submission Checklist)

| Requirement | Location in Repository |
|---|---|
| **Source Code & Prediction API** | [`src/`](src/) (`predict()` in [`src/models/predict.py`](src/models/predict.py)) |
| **Streamlit Decision-Support UI** | [`app/streamlit_app.py`](app/streamlit_app.py) |
| **Container & HF Spaces Deploy** | [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore), [`.streamlit/config.toml`](.streamlit/config.toml), [`scripts/deploy_hf_space.py`](scripts/deploy_hf_space.py) |
| **Dataset Prep & 3-Source Audit** | [`reports/dataset_audit.md`](reports/dataset_audit.md), [`reports/all_sources_audit.json`](reports/all_sources_audit.json), [`data/processed/split_metadata.json`](data/processed/split_metadata.json) |
| **Statistical Findings & EDA Plots** | [`reports/findings.md`](reports/findings.md), [`reports/eda_summary.json`](reports/eda_summary.json), [`reports/figures/`](reports/figures/) |
| **Models, CV Logs & Generalization Audit** | [`reports/experiments/model_comparison.csv`](reports/experiments/model_comparison.csv), [`cv_tuning_log.csv`](reports/experiments/cv_tuning_log.csv), [`frozen_model_manifest.json`](reports/experiments/frozen_model_manifest.json), [`unseen_jd_generalization.md`](reports/experiments/unseen_jd_generalization.md), [`untouched_final_eval.json`](reports/experiments/untouched_final_eval.json) |
| **Error Analysis & Robustness Suite** | [`reports/error_analysis.md`](reports/error_analysis.md), [`reports/robustness_report.md`](reports/robustness_report.md), [`data/challenge/challenge_set.json`](data/challenge/challenge_set.json) |
| **Critical Thinking Responses (Q1–Q6)** | [`reports/critical_thinking.md`](reports/critical_thinking.md) |
| **Pretrained Models & Reproducible Notebooks** | [`models/`](models/), [`notebooks/`](notebooks/), [`scripts/download_datasets.py`](scripts/download_datasets.py) |

---

## Table of Contents
1. [Architecture & Core Differentiators](#1-architecture--core-differentiators)
2. [Prediction API, Output Schema & Score Meaning](#2-prediction-api-output-schema--score-meaning)
3. [Setup, Dependencies & UI / Cloud Execution](#3-setup-dependencies--ui--cloud-execution)
4. [Dataset Preparation Methodology & Audit](#4-dataset-preparation-methodology--audit)
5. [Statistical EDA Findings & Visualizations](#5-statistical-eda-findings--visualizations)
6. [Preprocessing, Feature Engineering & Selection](#6-preprocessing-feature-engineering--selection)
7. [Model Implementation, Tuning & Comparison](#7-model-implementation-tuning--comparison)
8. [Evaluation, Generalization Audit, Error Analysis & Robustness](#8-evaluation-generalization-audit-error-analysis--robustness)
9. [Critical Thinking Defense](#9-critical-thinking-defense)
10. [Reproducible Training, Tests & Repository Index](#10-reproducible-training-tests--repository-index)
11. [Assumptions, Known Limitations & Future Improvements](#11-assumptions-known-limitations--future-improvements)
12. [AI Usage Disclosure & License](#12-ai-usage-disclosure--license)

---

## 1. Architecture & Core Differentiators

```
                         DATA SOURCES
                              |
          +-------------------+-------------------+
          |                   |                   |
   Resume–Job Fit        Role Radar         ESCO v1.2.0
   (8,000 rows →       (2,471 JDs / 108     (13,939 raw skills
    7,993 clean)       gold + 13k phase3)   → 13,981 canonical)
          |                   |                   |
          v                   v                   v
  StratifiedGroupKFold   External &          Skill Normalization,
  (0% Resume Overlap)   Untouched Eval      OR-Groups & Related Graph
          |                   |                   |
          +-------------------+-------------------+
                              |
                              v
                        Resume Engine
   [PyMuPDF / Native DOCX Parsing → ESCO + Negation NLP
    → 18 Structured + 80 PCA MiniLM Features
    → Calibrated HistGradientBoosting (Frozen E1_full_98)
    → 5-State Deterministic Gate → Uncertainty → Explanations]
```

### Core Engineering Principles & Implemented Safeguards
1. **Evidence-Grounded Verification ([`src/intelligence/evidence_engine.py`](src/intelligence/evidence_engine.py)):** Links matched, partial, or unmet requirements to verbatim resume sentences and parsed document sections. Unextracted prose requirements in mandatory/preferred JD clauses are explicitly surfaced as `category="requirement"`, `status="UNKNOWN"` instead of being silently dropped.
2. **Uncertainty & Abstention Safeguards ([`src/intelligence/uncertainty_engine.py`](src/intelligence/uncertainty_engine.py)):** Implements 5-state verification (`SATISFIED`, `PARTIALLY_SATISFIED`, `NOT_SATISFIED`, `UNKNOWN`, `CONFLICTING_EVIDENCE`), separating unmentioned criteria (`UNKNOWN`) from confirmed shortfalls or negations (`NOT_SATISFIED`). Flags `manual_review_required=True` on low probability margins (`decision_margin < 0.15` or `model_confidence < 0.50`), keyword stuffing, sparse evidence, or contradictory experience timelines, and exposes calibrated `class_probabilities`.
3. **Deterministic Mandatory & Clause-Level Gate ([`src/intelligence/requirement_verifier.py`](src/intelligence/requirement_verifier.py)):** High ML or semantic similarity scores can never override missing or negated mandatory requirements. Handles inline `Mandatory:`/`Preferred:` splits, mandatory `OR`-alternative groups (e.g., `FastAPI or Docker`, `FreeRTOS or Zephyr`), and mandatory-vs-preferred certification priorities.
4. **Multi-Domain Taxonomy & Zero-CSV Fresh-Clone Loading ([`src/nlp/skill_taxonomy.py`](src/nlp/skill_taxonomy.py), [`src/nlp/semantic_matcher.py`](src/nlp/semantic_matcher.py)):** Combines ESCO v1.2.0 (`13,981` canonical skills, `99,355` aliases, `2,859` ESCO extraction terms across technical and non-technical `knowledge` concepts) with domain aliases (Software/ML/Cloud, Finance/FP&A/GAAP, Marketing/Sales, HR, Supply Chain/Operations, Embedded/Clinical), transferable skill clusters (`PyTorch ↔ TensorFlow`), and ONNX `all-MiniLM-L6-v2` embeddings with automatic Hugging Face Hub fallback download on fresh clones.
5. **Counterfactual Improvement Engine ([`src/intelligence/recommendation_engine.py`](src/intelligence/recommendation_engine.py)):** Produces grounded, non-manipulative improvement recommendations targeted to unmet or partial requirements — never encouraging keyword stuffing or skill fabrication.

---

## 2. Prediction API, Output Schema & Score Meaning

A standalone, Streamlit-independent function `predict(resume, job_description, filename=None)` is implemented in [`src/models/predict.py`](src/models/predict.py) and re-exported at package level from [`src/__init__.py`](src/__init__.py) and [`src/models/__init__.py`](src/models/__init__.py).

- **Accepted Inputs:** Plain-text strings, file paths (`.pdf`, `.docx`, `.txt`), or raw file `bytes` (with optional `filename` hint). Legacy binary `.doc` and corrupted/empty files fail gracefully or return a safe `"Unknown"` abstention payload without crashing.
- **Usage Example:**

```python
from src.models.predict import predict  # or: from src import predict

result = predict(
    resume=(
        "Summary\nSenior ML Engineer with 5 years of production experience.\n"
        "Experience\nJan 2020 - Dec 2024: Built NLP pipelines with Python, scikit-learn, and FastAPI on AWS.\n"
        "Education\nM.S. in Computer Science"
    ),
    job_description=(
        "Machine Learning Engineer\n"
        "Mandatory: Must have 3+ years experience, Python, scikit-learn, FastAPI or Docker, Bachelor's degree required.\n"
        "Preferred: AWS is an advantage."
    ),
)
```

### Output Contract, Score Meaning & Uncertainty Semantics
- **`matching_score` (`0.0–100.0`):** Computed from calibrated class probabilities as `100 × (0.5 · P(Potential Fit) + 1.0 · P(Good Fit))`, bounded downward when the deterministic mandatory gate triggers (`≤ 68.0` for single partial/unverified mandatory item, `≤ 64.0` for confirmed failure, `≤ 44.0` when ≥ 2 mandatory items fail, `≤ 55.0` if keyword stuffing is detected). **Score meaning:** an expected alignment score over proxy suitability classes — **never** a real-world probability of receiving a job offer.
- **`suitability`:** Exactly one of **`Suitable`**, **`Partially Suitable`**, **`Unsuitable`**, or **`Unknown`** (malformed/non-alphabetic/empty input).
- **Missing Info (`UNKNOWN`) vs. Confirmed Mismatch (`NOT_SATISFIED`):**
  - `UNKNOWN`: Requirement, skill, or experience duration not mentioned in the resume (listed in `unverified_skills` or `requirement_assessment` with `status="UNKNOWN"`).
  - `NOT_SATISFIED`: Explicit negation (`"no experience with Kubernetes"`), explicit tenure shortfall (`1.5 yrs` vs `3+ yrs` required), or incompatible education level.
  - `PARTIALLY_SATISFIED`: Transferable/related skill present (surfaced via `related_skill_found`) or purely academic/coursework usage when multi-year production experience is required.
  - `CONFLICTING_EVIDENCE`: Timeline contradiction (e.g., claiming `10+ years` alongside a `3-month` internship timeline).
- **Returned JSON-Serializable Keys:** `matching_score`, `suitability`, `matched_skills`, `missing_mandatory_requirements`, `unverified_skills`, `requirement_assessment` (includes `requirement`, `category`, `priority`, `status`, `related_skill_found`, `extracted_evidence`, `section`, `confidence`), `experience_assessment`, `qualification_assessment`, `evidence`, `confidence_assessment` (`model_confidence`, `decision_margin`, `normalized_entropy`, `evidence_coverage`, `reliability`, `manual_review_required`, `abstention_reasons`, `class_probabilities`, `calibration_note`), `explanation`, `improvement_recommendations`, `manual_review_required`.

---

## 3. Setup, Dependencies & UI / Cloud Execution

Pre-trained inference artifacts (`models/best_model.joblib`, `models/feature_pipeline.joblib`, `models/semantic_projector.joblib`, and `models/esco_taxonomy_cache.joblib`) are tracked directly in Git, and `semantic_matcher.py` automatically downloads the quantized ONNX `all-MiniLM-L6-v2` files (`onnx/model.onnx` + `tokenizer.json`) on first run if `models/minilm_onnx/` is absent. **No manual dataset download, LLM API key, or retraining is required after cloning.**

### Dependencies ([`requirements.txt`](requirements.txt) & [`requirements-train.txt`](requirements-train.txt))

| File | Category | Packages | Role |
|---|---|---|---|
| `requirements.txt` | **Core ML, Parsing & ONNX Runtime** *(Streamlit Cloud & Inference)* | `scikit-learn>=1.9.1`, `joblib>=1.3.0`, `numpy>=1.26.0`, `pandas>=2.2.0`, `scipy>=1.12.0`, `spacy>=3.7.0`, `PyMuPDF>=1.24.0`, `rapidfuzz>=3.6.0`, `regex>=2024.1.1`, `onnxruntime>=1.18.0`, `tokenizers>=0.19.0`, `huggingface_hub>=0.23.0`, `streamlit>=1.67.0`, `pydantic>=2.6.0`, `pytest>=8.0.0`, `tqdm>=4.66.0`, `python-dateutil>=2.8.0` | Inference (`predict()`), Streamlit UI, fast ONNX MiniLM embeddings (~0.4s cold start), and full 57-test verification within free cloud memory limits |
| `requirements-train.txt` | **Full Training, EDA & SHAP** | `-r requirements.txt`, `sentence-transformers>=2.5.0`, `torch>=2.2.0`, `shap>=0.45.0`, `matplotlib>=3.8.0`, `seaborn>=0.13.0`, `datasets>=2.18.0`, `pytest-cov>=4.1.0` | Model retraining, PyTorch embedding fallback, SHAP plots, EDA visualization, and HuggingFace dataset downloads |

*Tested runtime environment: Python `3.12.9`, Streamlit `1.67.0`, scikit-learn `1.9.1`, joblib `1.6.0`, ONNX Runtime `1.32.0`, spaCy `3.8.18`. Paid external APIs: **None**.*

### Local Environment Setup & Launch
```bash
git clone https://github.com/Pranathi-Shetty/resume_engine.git
cd resume_engine

python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell / CMD
# source .venv/bin/activate       # Linux / macOS

python -m pip install --upgrade pip
pip install -r requirements.txt
# Optional for model retraining / SHAP / EDA plots:
# pip install -r requirements-train.txt
python -m spacy download en_core_web_sm   # optional; falls back cleanly to spacy.blank("en") if omitted
```

Launch the Streamlit decision-support dashboard:
```bash
streamlit run app/streamlit_app.py
```

The UI ([`app/streamlit_app.py`](app/streamlit_app.py)) supports **Single candidate** evaluation (paste text or upload `.pdf`, `.docx`, `.txt`) and **Compare candidates** (multi-file upload + side-by-side comparison table), displaying `matching_score`, `suitability`, calibrated `class_probabilities`, matched/unmet/unverified skills, verbatim evidence table with `related_skill_found`, experience/qualification verification, explanations, improvement suggestions, and downloadable Markdown/JSON reports (`resume_engine_report_<name>.md`/`.json`).

### Free Cloud Deployment (Streamlit Community Cloud)
[`requirements.txt`](requirements.txt) uses the ONNX Runtime MiniLM fast-path (excluding multi-GB `torch`/CUDA dependencies) so **Streamlit Community Cloud** deploys cleanly within free-tier RAM:
1. Open [Deploy on Streamlit Community Cloud](https://share.streamlit.io/deploy?repository=Pranathi-Shetty%2Fresume_engine&branch=main&mainModule=app%2Fstreamlit_app.py) (`repository`: `Pranathi-Shetty/resume_engine`, `branch`: `main`, `mainModule`: `app/streamlit_app.py`).
2. Under **Advanced settings**, ensure **Python `3.12`** is selected (matching the frozen `scikit-learn 1.9.1` `.joblib` artifacts), then click **Deploy**.

### Docker & Hugging Face Spaces Deployment *(Optional Container / PRO Space)*
```bash
# Run locally in Docker on port 7860 (uses CPU-only PyTorch + pre-cached MiniLM ONNX + en_core_web_sm)
docker build -t resume-engine .
docker run -p 7860:7860 resume-engine

# Verify staged bundle cleanly without uploading, or deploy to a Hugging Face PRO / Org Docker Space
python scripts/deploy_hf_space.py --dry-run
python scripts/deploy_hf_space.py --repo-id <hf-username>/resume-engine
```
[`scripts/deploy_hf_space.py`](scripts/deploy_hf_space.py) automatically stages only the runtime files (`Dockerfile`, `.dockerignore`, `.streamlit/config.toml`, `requirements.txt`, `requirements-train.txt`, `app/`, `src/`, runtime `models/*.joblib`, `LICENSE`) and prepends Hugging Face's `sdk: docker` YAML frontmatter solely to the Space's staged `README.md`.

---

## 4. Dataset Preparation Methodology & Audit

Full 3-source audit: [`reports/dataset_audit.md`](reports/dataset_audit.md) | [`reports/all_sources_audit.json`](reports/all_sources_audit.json) | [`data/processed/split_metadata.json`](data/processed/split_metadata.json)

| Source | Provenance & License | Volume | Role in Resume Engine | Data Quality Issues Found & Fixed |
|---|---|---|---|---|
| **Resume–Job Description Fit** | HuggingFace `cnamuangtoun/resume-job-description-fit` *(research/educational)* | 8,000 raw → **7,993 clean rows** (`643` resumes, `351` JDs) | Primary supervised training & evaluation (`No Fit` 50%, `Potential Fit` 25%, `Good Fit` 25%) | **476 / 643 resumes leaked** across HuggingFace's default `train`/`test` split + duplicate rows. Discarded default split, deduplicated, and built `StratifiedGroupKFold` grouped by `resume_hash` (`0` resume overlap across `train` `5,721` / `val` `1,136` / `test` `1,136`). |
| **Role Radar** | HuggingFace `oksomu/role-radar-dataset` *(**Apache-2.0**)* | `2,471` deduped JDs, `640` profiles, `22,465` `phase3_labels`, `108` `gold_labels` | External cross-domain & single-shot untouched evaluation | Dropped `29` duplicate rows from `scraped_jobs.json` and `3` 100%-null hint columns ([`src/data/loader.py`](src/data/loader.py)). Evaluated `gold_labels` (`106` matched pairs) and disjoint `phase3_labels` (`13,151` pairs) strictly out-of-sample. |
| **ESCO v1.2.0** | European Commission via `victoriano/future-of-work-data` *(**Commission Decision 2011/833/EU**)* | `13,939` raw skills (`1,284` digital), `3,039` occupations, `129k` relations | Multi-domain ontology & alias normalization (`13,981` canonical, `99,355` aliases) | `0` duplicates across all 10 CSVs; filtered noisy `altLabels` during extraction, indexed `2,859` ESCO `knowledge` terms, and cached taxonomy in `models/esco_taxonomy_cache.joblib` so inference works without raw CSVs. |
| **Challenge Set** | Author-constructed ([`data/challenge/challenge_set.json`](data/challenge/challenge_set.json)) | `12` adversarial cases | Targeted robustness verification | Covers keyword stuffing, explicit negation, academic-only experience, unrelated context (`Python` reptile exhibit), aliases, related-vs-identical frameworks, timeline contradictions, embedded domain, sparse & malformed inputs. |

---

## 5. Statistical EDA Findings & Visualizations

Computed strictly on the leakage-free training split (`train.csv`, $n = 5,721$, `459` unique resumes, `350` unique JDs) via [`scripts/run_eda.py`](scripts/run_eda.py) ([`reports/findings.md`](reports/findings.md), [`reports/eda_summary.json`](reports/eda_summary.json)):

1. **Lexical similarity separates class means but overlaps too heavily for keyword thresholds alone:** Mean TF-IDF cosine rises (`0.0640 → 0.0821 → 0.0901`, Kruskal-Wallis $H = 289.112, p = 1.66 \times 10^{-63}$), yet high within-class variance (`std = 0.0485–0.0613`) leaves `Potential Fit` and `Good Fit` separated by only `0.008` on average. Token Jaccard shows the same pattern (`0.0667 → 0.0707 → 0.0788`, $H = 220.238, p = 1.50 \times 10^{-48}$).
2. **Resume word count carries zero predictive signal, while JD length differs by class:** Median resume lengths are nearly identical across labels (`608 / 614 / 619` words, Kruskal-Wallis $H = 0.207, p = 0.9018$ NS), preventing simple verbosity gaming, whereas `Good Fit` JDs are longer (`351` vs `308 / 306` median words, $H = 47.481, p = 4.89 \times 10^{-11}$).
3. **60.8% of resumes omit explicit `"X years"` phrases; regex degree presence alone is uninformative:** Over three-fifths (`60.8%`, `3,478 / 5,721`) of resumes and `32.1%` of JDs lack explicit `"N years"` text, and naive degree keyword presence shows no statistical signal ($\chi^2 = 1.388, p = 0.4995$). Interval-merged date-range parsing raised `exp_known_flag` coverage in processed features to **`98.1%`** on `hybrid_train.csv` (`100.0%` on `hybrid_val.csv` / `hybrid_test.csv`).
4. **Severe candidate repetition and `No Fit` skew prove group-aware splitting was mandatory:** Pairs per resume range from `1` to `82` (median `7.0`, mean `12.46`), and **`20.0%` (`92 / 459`) of training resumes are labeled `No Fit` in 100% of their pairings**. Random or default splitting memorizes resume identities rather than job fit.
5. **Cloud/DevOps skills face supply scarcity while modern DL frameworks are sparse in training resumes:** `AWS` (`20.2%` JDs vs `13.6%` resumes), `Docker` (`8.8%` vs `5.1%`), and `Kubernetes` (`5.9%` vs `2.6%`) are demand-constrained, while `PyTorch` appeared in `0.0%` of training resumes — directly motivating ESCO normalization + `all-MiniLM-L6-v2` semantic similarity instead of closed-vocabulary bag-of-words alone.

| Class Distribution & Repetition | Text Lengths by Label | Lexical Similarity Overlap |
|---|---|---|
| ![Class and Repetition](reports/figures/01_class_and_repetition.png) | ![Text Lengths by Label](reports/figures/02_text_lengths_by_label.png) | ![Lexical Overlap](reports/figures/03_lexical_similarity_overlap.png) |

| Skill Supply vs. Demand | Correlations & Resume Skew |
|---|---|
| ![Skill Supply vs Demand](reports/figures/04_skill_supply_vs_demand.png) | ![Correlations and Resume Skew](reports/figures/05_correlations_and_resume_skew.png) |

---

## 6. Preprocessing, Feature Engineering & Selection

- **Document Parsing ([`src/parsing/resume_parser.py`](src/parsing/resume_parser.py), [`src/parsing/job_parser.py`](src/parsing/job_parser.py)):** Extracts text from multi-page `.pdf` (PyMuPDF), native OpenXML `.docx` (`PK\x03\x04` container), `.txt`, and plain text; segments resume sections (`summary`, `experience`, `education`, `projects`, `skills`, `certifications`); merges overlapping work intervals so concurrent jobs are not double-counted; flags timeline contradictions; and splits mandatory, preferred, inline, certification, and `OR`-group requirements.
- **18 Structured Features ([`src/features/feature_engineering.py`](src/features/feature_engineering.py)):**
  - *Lexical & Semantic:* `tfidf_cosine` (`TfidfVectorizer` fitted **strictly on train**), `token_jaccard`, `semantic_cosine` (`all-MiniLM-L6-v2`), `experience_semantic_sim`.
  - *Skill & Requirement Coverage:* `jd_total_skills`, `mandatory_skill_coverage`, `preferred_skill_coverage`, `overall_skill_coverage`, `related_skill_coverage`, `negated_jd_skill_count`, `production_skill_ratio`. Crucially, sparse non-tech JDs with `0` extracted skills emit **`NaN` coverage** (handled natively by tree splits) rather than a misleading `1.0` fallback.
  - *Tenure, Qualification & Integrity:* `resume_exp_years`, `exp_known_flag`, `jd_min_exp_years`, `exp_gap_years`, `degree_compatible`, `keyword_stuffing_flag`, `timeline_contradiction_flag`.
- **80 Semantic Interaction PCA Features ([`src/models/projector.py`](src/models/projector.py)):** Computes `doc_pca` (`24` resume + `24` JD components), `diff_pca` (`16` components on $|r - j|$), and `prod_pca` (`16` components on $r \odot j$) on MiniLM embeddings, fitted **strictly on `train.csv`**. Ablations in Section 7 and Section 8 verify `+0.1436` Macro F1 gain over the 18 engineered features alone and justify retaining all `98` features.

---

## 7. Model Implementation, Tuning & Comparison

Implemented in [`src/models/`](src/models/) (`baseline.py`, `projector.py`, `train.py`, `evaluate.py`) with logs in [`cv_tuning_log.csv`](reports/experiments/cv_tuning_log.csv), [`training_summary.json`](reports/experiments/training_summary.json), [`model_comparison.csv`](reports/experiments/model_comparison.csv), [`stage2_calibration_ablation.json`](reports/experiments/stage2_calibration_ablation.json), and [`frozen_model_manifest.json`](reports/experiments/frozen_model_manifest.json):

1. **`Baseline_TFIDF_Cosine`** — Thresholded TF-IDF cosine baseline tuned on `val.csv` (`val` Macro F1 not applicable; experimental test Macro F1 `0.3649`).
2. **`LogisticRegression`** — Standardized `98`-feature multinomial L2 classifier tuned via 5-fold `StratifiedGroupKFold` (`class_weight="balanced"`, `val` Macro F1 `0.4845`).
3. **`LinearSVM_Calibrated`** — Tuned `LinearSVC` (`C` via 5-fold group CV) wrapped in 3-fold Platt sigmoid calibration (`val` Macro F1 `0.4381`).
4. **`HistGB_EngineeredOnly` *(18-feature ablation)*** — `HistGradientBoostingClassifier` trained only on the `18` structured features (`val` Macro F1 `0.6173`, test Macro F1 `0.6064`).
5. **`HistGradientBoosting` *(Selected & Frozen `E1_full_98`)*** — Non-linear histogram GBDT (`max_depth=5`, `learning_rate=0.05`, `max_iter=180`, `min_samples_leaf=40`, `l2_regularization=5.0`, `max_features=0.7`, `random_state=42`, balanced sample weights; `val` Macro F1 `0.7185`) calibrated via `CalibratedClassifierCV(FrozenEstimator(...), method="sigmoid")` on `val.csv`. Stage 2 calibration comparison ([`stage2_calibration_ablation.json`](reports/experiments/stage2_calibration_ablation.json)) confirmed validation sigmoid calibration lifted Macro F1 (`0.7468 → 0.7500`) and accuracy (`0.7562 → 0.7711`) over raw balanced HGB, unweighted HGB (`0.7320`), isotonic calibration (`0.7484`), and temperature scaling (`0.7468`, though temperature scaling achieved lower ECE `0.0294` vs `0.0550`).

| Model Comparison | Confusion Matrix & Calibration | Global SHAP Importance (18 Structured Features) |
|---|---|---|
| ![Model Comparison](reports/figures/06_model_comparison.png) | ![Confusion and Calibration](reports/figures/07_confusion_and_calibration.png) | ![SHAP Importance](reports/figures/08_shap_feature_importance.png) |

---

## 8. Evaluation, Generalization Audit, Error Analysis & Robustness

### 8.1 Experimental Benchmark (`data/processed/test.csv`, $n = 1,136$)

> [!IMPORTANT]
> **Methodological Disclosure:** `75.00%` Macro F1 on `data/processed/test.csv` is documented strictly as an **experimental benchmark**, **not** an unbiased final-test estimate: (1) `StratifiedGroupKFold` grouped solely by `resume_hash` (`0 / 87` resume overlap), leaving **`100%` (`285 / 285`) of `test.csv` JDs overlapping with `train + val`**; and (2) `test.csv` was inspected across development iterations, error analysis, and Stage 2 calibration checks.

| Model | Accuracy | Macro Prec | Macro Rec | **Macro F1** | Weighted F1 | ROC-AUC | PR-AUC | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting (Hybrid, Frozen)** | **0.7711** | **0.7616** | **0.7462** | **0.7500** | **0.7672** | **0.8969** | **0.8198** | **0.3441** |
| HistGB_EngineeredOnly *(18-feature ablation)* | 0.6259 | 0.6064 | 0.6200 | 0.6064 | 0.6349 | 0.8226 | 0.6749 | 0.4688 |
| LogisticRegression *(Hybrid)* | 0.5106 | 0.5183 | 0.5309 | 0.5039 | 0.5178 | 0.7086 | 0.5327 | 0.6010 |
| LinearSVM_Calibrated *(Hybrid)* | 0.5396 | 0.5012 | 0.4263 | 0.4098 | 0.4770 | 0.7066 | 0.5363 | 0.5590 |
| Baseline_TFIDF_Cosine | 0.4903 | 0.4125 | 0.3866 | 0.3649 | 0.4399 | 0.5831 | 0.4022 | 0.8149 |

### 8.2 Fold-Safe Unseen-JD Generalization Audit (`train + val`, $n = 6,857$)
Full report: [`reports/experiments/unseen_jd_generalization.md`](reports/experiments/unseen_jd_generalization.md) | [`reports/experiments/unseen_jd_ablation.json`](reports/experiments/unseen_jd_ablation.json)

With `TfidfVectorizer` and `PCA` fitted **strictly inside each training fold** across identical 5-fold `StratifiedGroupKFold` splits:

| Experiment | Features | JD-Grouped 5-Fold F1 | JD ROC-AUC | Resume-Grouped 5-Fold F1 | Resume ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **E1 (`full_98`, Retained)** | 98 | `0.5305 ± 0.0220` | 0.7556 | **`0.7074 ± 0.0182`** | **`0.8794`** |
| **E2 (`no_jd_pca_74`)** | 74 | **`0.5418 ± 0.0383`** | **0.7642** | `0.6325 ± 0.0203` *(−0.0749)* | 0.8314 |
| **E3 (`red_jd_pca_80`)** | 80 | `0.5385 ± 0.0363` | 0.7581 | `0.6941 ± 0.0226` *(−0.0133)* | 0.8713 |
| **E4 (`inter_only_50`)** | 50 | `0.5250 ± 0.0343` | 0.7530 | `0.6427 ± 0.0270` *(−0.0647)* | 0.8359 |

**Model Selection Decision:** Retained the frozen `E1_full_98` model ([`frozen_model_manifest.json`](reports/experiments/frozen_model_manifest.json)). Stripping `jd_pca` (`E2`) yields only `+0.0113` Macro F1 within `±0.0383` fold noise on unseen JDs while severely degrading unseen-candidate Macro F1 by `-0.0749`.

### 8.3 External Cross-Domain & Single-Shot Untouched Validation
- **Role Radar `gold_labels.json` (`106` human-reviewed pairs across 15 role families):** Spearman $\rho = 0.5822$ ($p = 5.93 \times 10^{-11}$), Pearson $r = 0.6073$, skill coverage Spearman $\rho = 0.5769$ ([`test_metrics.json`](reports/experiments/test_metrics.json)).
- **Single-Shot Untouched `Role Radar phase3_labels` ([`untouched_final_eval.json`](reports/experiments/untouched_final_eval.json)):** Evaluated **exactly once** on `13,151` pairs (`542` profiles, `1,970` jobs, **0 overlap** with Dataset 1 or `gold_labels.json`): Spearman $\rho = 0.3668$ ($p < 10^{-300}$), Pearson $r = 0.3803$, skill coverage Spearman $\rho = 0.4994$, top vs. bottom quartile mean predicted score `34.71` vs. `20.61`.

### 8.4 Error Analysis & Adversarial Robustness
- **Error Analysis ([`reports/error_analysis.md`](reports/error_analysis.md)):** Audited `260 / 1,136` test misclassifications (`77.11%` accuracy) across `6` high-confidence cases — uncovering false positives (`Cost Accountant`, `Staff Accountant`, `Senior Construction Accountant`) caused by high whole-document `semantic_cosine` (`0.56–0.73`) masking missing role depth or sparse non-tech JDs previously defaulting `mandatory_skill_coverage` to `1.00` (fixed to `NaN`), and false negatives (`Jr. Java Developer`, `Audiologist`, `FP&A`) caused by low explicit tech-skill overlap (`0.00–0.14`, remediated via ESCO `knowledge` terms + multi-domain Finance/Operations aliases).
- **Robustness, Perturbation & Scenario Suite ([`reports/robustness_report.md`](reports/robustness_report.md)):** Verified across `6` controlled perturbations (`3_skill_negation_flip` → `Unsuitable` `44.0`, `Δ -16.1`; `4_keyword_stuffing_spam` → `Unsuitable` `41.8`, `Δ -18.3`), `8` engineering domains, `12` adversarial challenge cases ([`challenge_set.json`](data/challenge/challenge_set.json)), and `6` canonical end-to-end candidate scenarios (`test_six_candidate_scenarios` in [`tests/test_robustness.py`](tests/test_robustness.py)).

---

## 9. Critical Thinking Defense

Complete evidence-grounded answers to all 6 assignment critical-thinking questions are documented in [`reports/critical_thinking.md`](reports/critical_thinking.md):

1. **Auditing a 98% accuracy headline:** Test for entity/group leakage (catching `476 / 643` leaked resumes), inspect minority-class F1 & multiclass Brier/calibration (`0.8183 / 0.6548 / 0.7768` per-class F1), inspect train-vs-test gap (`0.9364` vs `0.7500`), run adversarial negation/stuffing tests, and benchmark on disjoint external data (Role Radar gold + `13,151` untouched `phase3_labels`).
2. **Root-cause error diagnosis:** Slice errors by domain/false-positive risk, inspect individual high-confidence failures (`error_analysis.md`), quantify feature-group value via SHAP + `EngOnly` (`+0.1436` F1) and `E1–E4` ablations, and separate irreducible proxy-label noise from deterministic feature bugs.
3. **Improving without extra data:** Fix structural feature bugs (`NaN` instead of `1.0` coverage on sparse JDs), tune GBDT regularization (`min_samples_leaf=40`, `l2_regularization=5.0`), calibrate probabilities on `val.csv`, and index `2,859` existing ESCO `knowledge` concepts without fetching new labeled data.
4. **Unseen skills, roles, and profiles:** Preserve OOV skills cleanly in `normalize()`, bridge transferable clusters (`PyTorch ↔ TensorFlow`) as `PARTIALLY_SATISFIED`, lean on subword `all-MiniLM-L6-v2` similarity across 15 external Role Radar families / 8 engineering domains, and abstain via `UNKNOWN` + `manual_review_required`.
5. **Post-deployment monitoring & drift:** Track PSI/KS drift against training baselines (`exp_known_flag`, `jd_total_skills == 0` domain spikes, embedding centroid shift), monitor abstention & mandatory-gate disagreement rates, capture human-in-the-loop override outcomes, and run automated robustness regression suites.
6. **Three key limitations & mitigations:** Grounded in proxy-label noise / `351`-JD ceiling (`E1–E4`), unseen-JD & short-profile calibration shift, and scanned-PDF/legacy-`.doc`/unstructured-prose constraints (detailed in Section 11).

---

## 10. Reproducible Training, Tests & Repository Index

### End-to-End Pipeline Reproduction
```bash
# 0. Install training/EDA dependencies and download public datasets
pip install -r requirements-train.txt
python scripts/download_datasets.py

# 1. Audit 3 sources & build leakage-free StratifiedGroupKFold splits
python scripts/audit_all_sources.py
python -m src.data.preprocessing

# 2. Generate EDA stats & figures 01-05
python scripts/run_eda.py

# 3. Extract 18 structured features (TF-IDF fit strictly on train)
python -m src.features.feature_engineering

# 4. Train, tune, calibrate, evaluate, compute SHAP & Role Radar benchmarks
python -m src.models.train
python -m src.models.evaluate

# 5. Run perturbation, 8-domain & challenge-set robustness benchmarks
python scripts/run_perturbation_study.py
```

### Automated Test Suite
```bash
pytest tests/ -v
```
All **57 automated tests** span 8 test suites covering data leakage, document parsing (PDF/DOCX/timelines/clauses), skill extraction & cache-only ESCO loading, feature leakage guards, `predict()` contract & `"Unsuitable"` labeling, 5-state uncertainty/OR-group/certification gating, Streamlit UI execution, and adversarial/scenario robustness:
[`test_app.py`](tests/test_app.py) | [`test_data.py`](tests/test_data.py) | [`test_features.py`](tests/test_features.py) | [`test_parsing.py`](tests/test_parsing.py) | [`test_prediction.py`](tests/test_prediction.py) | [`test_robustness.py`](tests/test_robustness.py) | [`test_skills.py`](tests/test_skills.py) | [`test_uncertainty.py`](tests/test_uncertainty.py).

<details>
<summary><strong>Complete Repository File & Artifact Index</strong></summary>

- **Application & Deployment:** [`app/streamlit_app.py`](app/streamlit_app.py), [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore), [`.streamlit/config.toml`](.streamlit/config.toml), [`requirements.txt`](requirements.txt), [`requirements-train.txt`](requirements-train.txt)
- **Data & Parsing:** [`src/data/loader.py`](src/data/loader.py), [`src/data/preprocessing.py`](src/data/preprocessing.py), [`src/parsing/resume_parser.py`](src/parsing/resume_parser.py), [`src/parsing/job_parser.py`](src/parsing/job_parser.py)
- **NLP & Feature Engineering:** [`src/nlp/skill_taxonomy.py`](src/nlp/skill_taxonomy.py), [`src/nlp/skill_extractor.py`](src/nlp/skill_extractor.py), [`src/nlp/semantic_matcher.py`](src/nlp/semantic_matcher.py), [`src/nlp/text_processor.py`](src/nlp/text_processor.py), [`src/features/feature_engineering.py`](src/features/feature_engineering.py)
- **Models & Inference:** [`src/models/baseline.py`](src/models/baseline.py), [`src/models/projector.py`](src/models/projector.py), [`src/models/train.py`](src/models/train.py), [`src/models/evaluate.py`](src/models/evaluate.py), [`src/models/predict.py`](src/models/predict.py)
- **Intelligence Layer:** [`src/intelligence/evidence_engine.py`](src/intelligence/evidence_engine.py), [`src/intelligence/requirement_verifier.py`](src/intelligence/requirement_verifier.py), [`src/intelligence/uncertainty_engine.py`](src/intelligence/uncertainty_engine.py), [`src/intelligence/explanation_engine.py`](src/intelligence/explanation_engine.py), [`src/intelligence/recommendation_engine.py`](src/intelligence/recommendation_engine.py), [`src/utils/helpers.py`](src/utils/helpers.py)
- **Scripts:** [`scripts/download_datasets.py`](scripts/download_datasets.py), [`scripts/audit_dataset.py`](scripts/audit_dataset.py), [`scripts/audit_local_files.py`](scripts/audit_local_files.py), [`scripts/audit_all_sources.py`](scripts/audit_all_sources.py), [`scripts/run_eda.py`](scripts/run_eda.py), [`scripts/run_perturbation_study.py`](scripts/run_perturbation_study.py), [`scripts/deploy_hf_space.py`](scripts/deploy_hf_space.py)
- **Notebooks:** [`01_data_understanding.ipynb`](notebooks/01_data_understanding.ipynb) through [`05_model_experiments.ipynb`](notebooks/05_model_experiments.ipynb)
- **Tracked Model Bundle (`models/`):** `best_model.joblib`, `feature_pipeline.joblib`, `semantic_projector.joblib`, `esco_taxonomy_cache.joblib`
- **Reports & Experiment Logs (`reports/`):** `dataset_audit.md`, `findings.md`, `error_analysis.md`, `robustness_report.md`, `critical_thinking.md`, `figures/01..08.png`, and `experiments/` (`cv_tuning_log.csv`, `model_comparison.csv`, `training_summary.json`, `test_metrics.json`, `stage2_calibration_ablation.json`, `frozen_model_manifest.json`, `unseen_jd_ablation.json`, `unseen_jd_generalization.md`, `untouched_final_eval.json`, `robustness_results.json`)

</details>

---

## 11. Assumptions, Known Limitations & Future Improvements

### Key Assumptions
- Candidate resumes and job descriptions are written in English.
- Missing or unstated skills, experience durations, and unextracted JD clauses represent **`UNKNOWN`** verification states rather than confirmed mismatches (`NOT_SATISFIED`).
- Resume Engine operates as **recruiter decision-support** (`manual_review_required` + deterministic mandatory gating), never an autonomous hiring decision-maker.

### Known Limitations & Future Improvements
1. **Proxy Supervised Labels & Small Unique JD Pool (`351` JDs):** Dataset 1 (`8,000` raw / `7,993` clean rows) spans `643` resumes and only `351` unique JDs with noisy external proxy labels (`Potential Fit` vs `Good Fit` overlap) rather than verified hiring outcomes. Resume-grouped 5-fold CV reaches `0.7074 ± 0.0182` Macro F1 (`0.7500` experimental test with `100%` JD overlap), whereas JD-grouped 5-fold CV drops to `0.5305 ± 0.0220`. Expanding diverse JDs and calibrating against real recruiter shortlist outcomes is the primary next step.
2. **Short-Resume Conservative Score Calibration:** Because training resumes have a median of `618` words, concise structured resumes (`20–80` words) receive conservative probability/score outputs even when mandatory requirements pass — seen across Role Radar (`mean_pred = 33.52` on `gold_labels` vs `76.10` gold composite; `26.42` vs `69.36` on `phase3_labels`, despite $\rho = 0.5822$ and $\rho = 0.3668$) and short synthetic profiles (`chal_01_exact_fit` `58.8`, `chal_10_unseen_domain_embedded` `54.1` in `robustness_report.md`). Section-pooled embeddings and length-invariant score calibration would narrow this gap.
3. **Tree Generalization Gap & Untouched Multi-Page Evaluation Scope:** Frozen calibrated `HistGradientBoosting` retains a `0.1864` train–test Macro F1 gap (`0.9364` train vs `0.7500` experimental test; `0.2195` resume-CV gap; `0.3973` JD-CV gap). Additionally, the `13,151`-pair untouched external `phase3_labels` benchmark relies on `gemini-2.5-flash-lite+static` continuous teacher scores (`56–98`, lacking low-fit negatives) rather than multi-page human ground truth.
4. **Document Formats, OCR & Unstructured Prose Coverage:** Text-based `.pdf`, `.docx`, `.txt`, and plain text are parsed natively, while image-only/scanned PDFs require OCR (`Tesseract`/`PaddleOCR`), legacy binary `.doc` is rejected explicitly, and implicit soft requirements in long prose without requirement cues are surfaced as `UNKNOWN` for manual review.
5. **Conservative Review-Escalation Gating Trade-off:** When adversarial/borderline profiles trigger stuffing, academic-only context, or single-clause ambiguity without two explicit mandatory failures, [`apply_mandatory_gate`](src/intelligence/requirement_verifier.py) caps suitability at `Partially Suitable` with `manual_review_required=True` (`chal_03`, `chal_05`, `chal_06` in `robustness_report.md`) so human reviewers inspect ambiguous cases rather than relying on hard auto-rejection.

---

## 12. AI Usage Disclosure & License

AI coding assistance (Google Antigravity) was used during development for scaffolding modules, refactoring, debugging, and drafting documentation. All dataset audits, preprocessing splits, ML model trainings, `E1–E4` and calibration ablations, robustness benchmarks, and `pytest` validations were executed and verified locally by the developer. **Zero external LLM APIs are called inside Resume Engine predictions or the UI.**

Licensed under the **MIT License** — see [`LICENSE`](LICENSE).
