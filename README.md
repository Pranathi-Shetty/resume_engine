# Resume Engine — Intelligent Candidate–Job Suitability & Evidence Engine

> *Beyond Keywords. Towards Intelligent Matching.*

An evidence-driven, uncertainty-aware candidate intelligence system built in Python for evaluating candidate–job suitability across skills, experience timelines, qualifications, contextual relevance, and mandatory requirements — without relying on paid APIs or external LLM prediction calls.

---

## Table of Contents
1. [Architecture & Core Differentiators](#1-architecture--core-differentiators)
2. [Prediction API, Output Schema & Score Meaning](#2-prediction-api-output-schema--score-meaning)
3. [Setup & UI Execution Instructions](#3-setup--ui-execution-instructions)
4. [Dataset Preparation Methodology & Audit](#4-dataset-preparation-methodology--audit)
5. [Statistical EDA Findings & Visualizations](#5-statistical-eda-findings--visualizations)
6. [Preprocessing, Feature Engineering & Selection](#6-preprocessing-feature-engineering--selection)
7. [Model Implementation, Tuning & Comparison](#7-model-implementation-tuning--comparison)
8. [Evaluation, Generalization Audit, Error Analysis & Robustness](#8-evaluation-generalization-audit-error-analysis--robustness)
9. [Critical Thinking Defense](#9-critical-thinking-defense)
10. [Reproducible Training Instructions & Automated Testing](#10-reproducible-training-instructions--automated-testing)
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
   (8,000 pairs)      (2,471 JDs / 108     (13,939 skills,
                       gold + 13k phase3)   99k+ aliases)
          |                   |                   |
          v                   v                   v
  StratifiedGroupKFold   External &          Skill Normalization,
  (0% Resume Overlap)   Untouched Eval      OR-Groups & Related Graph
          |                   |                   |
          +-------------------+-------------------+
                              |
                              v
                        Resume Engine
   [PyMuPDF/DOCX Parsing → ESCO + Negation NLP → 18 Structured
    + 80 PCA MiniLM Features → Calibrated HistGradientBoosting
    → 5-State Deterministic Gate → Uncertainty → Explanations]
```

### Five Core Design Principles
1. **Evidence-Grounded Intelligence** ([`src/intelligence/evidence_engine.py`](src/intelligence/evidence_engine.py)) — Every matched, partial, or unmet requirement links to verbatim resume sentences and document sections; unextracted JD clauses are emitted explicitly as `UNKNOWN` rather than silently omitted.
2. **Uncertainty & Abstention Safeguards** ([`src/intelligence/uncertainty_engine.py`](src/intelligence/uncertainty_engine.py)) — 5-state verification (`SATISFIED`, `PARTIALLY_SATISFIED`, `NOT_SATISFIED`, `UNKNOWN`, `CONFLICTING_EVIDENCE`) distinguishes unmentioned skills from confirmed negations, flags `manual_review_required=True` on low margins (`margin < 0.15` or `top_prob < 0.50`), keyword stuffing, sparse inputs, or timeline contradictions, and surfaces per-class probabilities.
3. **Deterministic Mandatory Gate** ([`src/intelligence/requirement_verifier.py`](src/intelligence/requirement_verifier.py)) — High embedding/cosine similarity can never override explicitly negated, missing, or contradicted mandatory requirements (including mandatory certifications and `OR`-alternative groups like `FastAPI or Docker`).
4. **Cross-Domain Generalization** ([`src/nlp/skill_taxonomy.py`](src/nlp/skill_taxonomy.py)) — Combines ESCO v1.2.0 (`13,981` canonical skills, `99,355` aliases, `2,859` knowledge extraction terms), curated aliases across software/ML/cloud, Finance/FP&A, Marketing/Sales, HR, Supply Chain, and Electrical/Clinical roles, transferable skill clusters (`PyTorch ↔ TensorFlow`), and `all-MiniLM-L6-v2` embeddings.
5. **Counterfactual Improvement Engine** ([`src/intelligence/recommendation_engine.py`](src/intelligence/recommendation_engine.py)) — Recommends genuine, gap-grounded project/experience evidence improvements (never keyword stuffing or skill fabrication).

---

## 2. Prediction API, Output Schema & Score Meaning

A standalone, Streamlit-independent callable function `predict(resume, job_description)` is exposed in [`src/models/predict.py`](src/models/predict.py) (and re-exported from [`src`](src/__init__.py) and [`src/models`](src/models/__init__.py)). It accepts plain text, file paths (`.pdf`, `.docx`, `.txt`), or raw PDF/DOCX bytes and returns a strictly JSON-serializable `dict`.

```python
from src.models.predict import predict

result = predict(
    resume=(
        "Summary\nSenior ML Engineer with 5 years of production experience.\n"
        "Experience\nJan 2020 - Dec 2024: Built NLP pipelines with Python, scikit-learn, and FastAPI on AWS.\n"
        "Education\nM.S. in Computer Science"
    ),
    job_description=(
        "Machine Learning Engineer\n"
        "Mandatory: 3+ years experience, Python, scikit-learn, FastAPI or Docker, Bachelor's degree required.\n"
        "Preferred: AWS is an advantage."
    ),
)
```

### Output Contract & Methodology
- **`matching_score` (`0.0–100.0`):** Computed as `100 × (0.5 · P(Potential Fit) + 1.0 · P(Good Fit))` (and capped by mandatory gating if required). **Score meaning:** an expected alignment score over proxy suitability labels — **never** a real-world probability of being hired.
- **`suitability`:** One of **`Suitable`**, **`Partially Suitable`**, **`Unsuitable`**, or **`Unknown`** (malformed/empty inputs), derived from calibrated class predictions and deterministic mandatory-requirement gating.
- **Missing Info vs. Confirmed Mismatch:** Unmentioned skills/experience/clauses are labeled `UNKNOWN`, explicitly negated requirements or clear shortfalls are `NOT_SATISFIED`, conflicting date claims are `CONFLICTING_EVIDENCE`, and transferable/academic-only evidence is `PARTIALLY_SATISFIED`.
- **Full Output Keys:** `matching_score`, `suitability`, `matched_skills`, `missing_mandatory_requirements`, `unverified_skills`, `requirement_assessment`, `experience_assessment`, `qualification_assessment`, `evidence`, `confidence_assessment` (includes `model_confidence`, `decision_margin`, `normalized_entropy`, `evidence_coverage`, `class_probabilities`, `abstention_reasons`, `calibration_note`), `explanation`, `improvement_recommendations`, `manual_review_required`.

---

## 3. Setup & UI Execution Instructions

Pre-trained inference artifacts (`models/best_model.joblib`, `models/feature_pipeline.joblib`, `models/semantic_projector.joblib`, `models/esco_taxonomy_cache.joblib`) are included in the repository so `predict()` and the Streamlit UI work **immediately after cloning** without retraining or manually downloading data.

### Environment Setup (Python 3.10+ / tested on 3.12.9)
```bash
git clone https://github.com/Pranathi-Shetty/resume_engine.git
cd resume_engine

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Launch the Streamlit Decision-Support UI
```bash
streamlit run app/streamlit_app.py
```
The UI supports **Single-Candidate Assessment** (PDF, DOCX, TXT upload or pasted text + JD) and **Multi-Candidate Comparison** against a shared JD, displaying all suitability outputs, verbatim evidence with `related_skill_found`, class probabilities, uncertainty alerts, recommendations, and downloadable JSON/Markdown reports.

### Docker & Hugging Face Spaces Deployment (Full ML Stack)
```bash
# Local Docker run (serves Streamlit on port 7860)
docker build -t resume-engine .
docker run -p 7860:7860 resume-engine

# Deploy to Hugging Face Spaces (Docker SDK; uses HF_TOKEN or `huggingface_hub.login()`)
python scripts/deploy_hf_space.py
```

---

## 4. Dataset Preparation Methodology & Audit

Full 3-source audit: [`reports/dataset_audit.md`](reports/dataset_audit.md) | [`reports/all_sources_audit.json`](reports/all_sources_audit.json) | [`data/processed/split_metadata.json`](data/processed/split_metadata.json)

| Source | Provenance & License | Volume | Role in Resume Engine | Quality Issues Found & Addressed |
|---|---|---|---|---|
| **Resume–Job Description Fit** | HuggingFace `cnamuangtoun/resume-job-description-fit` (research/educational) | 8,000 pairs (`643` unique resumes, `351` unique JDs) | Primary supervised dataset (`No Fit` 50%, `Potential Fit` 25%, `Good Fit` 25%) | **476 / 643 resumes leaked** across HuggingFace's default `train`/`test` split + 1 duplicate row. Deduplicated and replaced with `StratifiedGroupKFold` grouped by `resume_hash` (0% resume overlap across `train`/`val`/`test`). |
| **Role Radar** | HuggingFace `oksomu/role-radar-dataset` (**Apache-2.0**) | 2,471 deduped JDs, 640 profiles, 22,465 `phase3_labels`, 108 `gold_labels` | External cross-domain validation | Dropped 29 duplicate jobs and 3 100%-null hint columns (`loader.py`). Kept `gold_labels` (`106` matched pairs) and disjoint `phase3_labels` (`13,151` pairs) completely outside training. |
| **ESCO v1.2.0** | European Commission via `victoriano/future-of-work-data` (**Commission Decision 2011/833/EU**) | 13,939 skills (`1,284` digital), 3,039 occupations, 129k relations | Skill ontology & alias normalization | 0 duplicates across all 10 CSVs; filtered noisy `altLabels` during extraction and indexed `2,859` high-precision `knowledge` terms alongside curated domain aliases. |
| **Challenge Set** | Author-constructed ([`data/challenge/challenge_set.json`](data/challenge/challenge_set.json)) | 12 adversarial cases | Targeted robustness verification | Covers keyword stuffing, negation, academic-only, unrelated context (`Python reptile exhibit`), aliases, related-vs-identical, timeline contradictions, unseen domains, sparse & malformed inputs. |

---

## 5. Statistical EDA Findings & Visualizations

Computed strictly on the leakage-free training split (`train.csv`, $n = 5,721$, `459` unique resumes) via [`scripts/run_eda.py`](scripts/run_eda.py) ([`reports/findings.md`](reports/findings.md), [`reports/eda_summary.json`](reports/eda_summary.json)):

1. **Lexical similarity correlates with fit but overlaps heavily across classes:** Mean TF-IDF cosine rises (`0.0640 → 0.0821 → 0.0901`, Kruskal-Wallis $H = 289.11, p = 1.66 \times 10^{-63}$), yet high spread (`std = 0.05–0.06`) prevents separating `Potential Fit` from `Good Fit` by keywords alone.
2. **Resume word count carries zero predictive signal:** Median resume lengths are `608 / 614 / 619` words ($H = 0.21, p = 0.902$ NS), whereas JD lengths vary ($308 / 306 / 351$, $p = 4.89 \times 10^{-11}$).
3. **60.8% of resumes omit explicit `"X years"` statements:** Relying on regex `"N years"` alone fails majority coverage; date-range timeline parsing lifted coverage from `39.2%` to **`97.3%–98.6%`**, while raw regex degree presence alone showed no statistical correlation ($\chi^2 = 1.39, p = 0.499$).
4. **Severe candidate repetition & `No Fit` skew:** Pairs per resume range from `1` to `82` (median `7`), and **`20.0%` (`92/459`) of training resumes are `No Fit` in 100% of pairings** — proving group-stratified splitting was mandatory.
5. **Cloud/DevOps demand outstrips supply; modern DL frameworks are sparse:** AWS appears in `20.2%` of JDs vs `13.6%` of resumes and PyTorch in `0.0%` of training resumes, motivating ESCO normalization + dense `all-MiniLM-L6-v2` features.

| Class Distribution & Repetition | Lexical Similarity Overlap | Skill Supply vs. Demand |
|---|---|---|
| ![Class and Repetition](reports/figures/01_class_and_repetition.png) | ![Lexical Overlap](reports/figures/03_lexical_similarity_overlap.png) | ![Skill Supply vs Demand](reports/figures/04_skill_supply_vs_demand.png) |

---

## 6. Preprocessing, Feature Engineering & Selection

- **Document Parsing ([`src/parsing/resume_parser.py`](src/parsing/resume_parser.py), [`src/parsing/job_parser.py`](src/parsing/job_parser.py)):** Multi-page `.pdf` (PyMuPDF), native OpenXML `.docx`, `.txt`, and plain text; section segmentation (`summary`, `experience`, `education`, `projects`, `skills`, `certifications`); interval-merged employment timelines (preventing double-counting concurrent roles); contradiction flagging (`claimed >= timeline + 3 yrs` when `timeline <= 2 yrs`); mandatory/preferred/inline clause separation and mandatory `OR`-group parsing.
- **18 Structured Features ([`src/features/feature_engineering.py`](src/features/feature_engineering.py)):**
  - Lexical/Semantic: `tfidf_cosine` (TF-IDF fitted **strictly on train**), `token_jaccard`, `semantic_cosine` (`all-MiniLM-L6-v2`), `experience_semantic_sim`.
  - Requirement & Skill Signals: `jd_total_skills`, `mandatory_skill_coverage`, `preferred_skill_coverage`, `overall_skill_coverage`, `related_skill_coverage`, `negated_jd_skill_count`, `production_skill_ratio`.
  - Experience, Qualification & Integrity: `resume_exp_years`, `exp_known_flag` (distinguishes missing experience from 0 years), `jd_min_exp_years`, `exp_gap_years`, `degree_compatible`, `keyword_stuffing_flag`, `timeline_contradiction_flag`.
- **80 PCA Semantic Interaction Features ([`src/models/projector.py`](src/models/projector.py)):** `doc_pca` (`24` resume + `24` JD components), `diff_pca` (`16` components on $|r - j|$), and `prod_pca` (`16` components on $r \odot j$), fitted **strictly on `train.csv`**. Ablation in Section 8 justifies retaining all `98` features.

---

## 7. Model Implementation, Tuning & Comparison

Trained and compared via [`src/models/train.py`](src/models/train.py) and [`src/models/evaluate.py`](src/models/evaluate.py) (logged in [`reports/experiments/cv_tuning_log.csv`](reports/experiments/cv_tuning_log.csv), [`reports/experiments/training_summary.json`](reports/experiments/training_summary.json), [`reports/experiments/model_comparison.csv`](reports/experiments/model_comparison.csv), and [`reports/experiments/stage2_calibration_ablation.json`](reports/experiments/stage2_calibration_ablation.json)):

1. **`Baseline_TFIDF_Cosine`** ([`src/models/baseline.py`](src/models/baseline.py)) — Thresholded TF-IDF cosine baseline tuned on `val.csv`.
2. **`LogisticRegression`** — Standardized `98` hybrid features with L2 regularization (`C` tuned via 5-fold `StratifiedGroupKFold`, `class_weight="balanced"`).
3. **`LinearSVM_Calibrated`** — `LinearSVC` (`C` tuned via 5-fold CV) + 3-fold Platt sigmoid probability calibration.
4. **`HistGradientBoosting` *(Selected)*** — Tuned via 3-fold `StratifiedGroupKFold` (`max_depth=5, learning_rate=0.05, max_iter=180, min_samples_leaf=40, l2_regularization=5.0, max_features=0.7`) with `sample_weight="balanced"`, followed by validation-split sigmoid calibration (`FrozenEstimator`). Plus `HistGB_EngineeredOnly` (18 structured features ablation) demonstrating `+0.1436` Macro F1 gain from semantic PCA interactions.

| Model Comparison | Confusion Matrix & Calibration | Global SHAP Importance (18 Structured Features) |
|---|---|---|
| ![Model Comparison](reports/figures/06_model_comparison.png) | ![Confusion and Calibration](reports/figures/07_confusion_and_calibration.png) | ![SHAP Importance](reports/figures/08_shap_feature_importance.png) |

---

## 8. Evaluation, Generalization Audit, Error Analysis & Robustness

### 8.1 Experimental Split (`data/processed/test.csv`, $n = 1,136$, $87$ Unseen Resumes, $285$ Seen JDs)

> **Important Methodological Note:** `75.00%` Macro F1 on `data/processed/test.csv` is an **experimental benchmark**, not a completely unbiased final-test estimate: (1) `StratifiedGroupKFold` grouped strictly by `resume_hash`, leaving `100%` (`285 / 285`) of `test.csv` JDs overlapping with `train + val`; and (2) `test.csv` was inspected across development iterations, error analysis, and calibration checks.

| Model | Accuracy | Macro Prec | Macro Rec | **Macro F1** | Weighted F1 | ROC-AUC | PR-AUC | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting (Hybrid)** | **0.7711** | **0.7616** | **0.7462** | **0.7500** | **0.7672** | **0.8969** | **0.8198** | **0.3441** |
| HistGB_EngineeredOnly *(ablation)* | 0.6259 | 0.6064 | 0.6200 | 0.6064 | 0.6349 | 0.8226 | 0.6749 | 0.4688 |
| LogisticRegression *(Hybrid)* | 0.5106 | 0.5183 | 0.5309 | 0.5039 | 0.5178 | 0.7086 | 0.5327 | 0.6010 |
| LinearSVM_Calibrated *(Hybrid)* | 0.5396 | 0.5012 | 0.4263 | 0.4098 | 0.4770 | 0.7066 | 0.5363 | 0.5590 |
| Baseline_TFIDF_Cosine | 0.4903 | 0.4125 | 0.3866 | 0.3649 | 0.4399 | 0.5831 | 0.4022 | 0.8149 |

### 8.2 Group-Aware Cross-Validation & Unseen-JD Generalization Audit (`train + val`, $n = 6,857$)
Full audit: [`reports/experiments/unseen_jd_generalization.md`](reports/experiments/unseen_jd_generalization.md) | [`reports/experiments/unseen_jd_ablation.json`](reports/experiments/unseen_jd_ablation.json)

With `TfidfVectorizer` and `PCA` fitted **strictly inside each fold**:

| Experiment | Features | JD-Grouped 5-Fold F1 | JD ROC-AUC | Resume-Grouped 5-Fold F1 | Resume ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **E1 (`full_98`, Retained)** | 98 | `0.5305 ± 0.0220` | 0.7556 | **`0.7074 ± 0.0182`** | **`0.8794`** |
| **E2 (`no_jd_pca_74`)** | 74 | **`0.5418 ± 0.0383`** | **0.7642** | `0.6325 ± 0.0203` *(−0.0749)* | 0.8314 |
| **E3 (`red_jd_pca_80`)** | 80 | `0.5385 ± 0.0363` | 0.7581 | `0.6941 ± 0.0226` *(−0.0133)* | 0.8713 |
| **E4 (`inter_only_50`)** | 50 | `0.5250 ± 0.0343` | 0.7530 | `0.6427 ± 0.0270` *(−0.0647)* | 0.8359 |

Frozen `E1_full_98` was retained ([`reports/experiments/frozen_model_manifest.json`](reports/experiments/frozen_model_manifest.json)) because stripping `jd_pca` yields only `+0.0113` within fold noise on unseen JDs while severely collapsing unseen-resume generalization (`-0.0749` F1).

### 8.3 External Cross-Domain & Single-Shot Untouched Validation
- **Role Radar `gold_labels.json` (`106` human-reviewed pairs):** Spearman $\rho = 0.5822$ ($p = 5.93 \times 10^{-11}$), Pearson $r = 0.6073$, skill coverage $\rho = 0.5769$.
- **Single-Shot Untouched `Role Radar phase3_labels` (`13,151` pairs, `542` unseen profiles, `1,970` unseen JDs, 0% overlap with Dataset 1 or `gold_labels`):** Evaluated **exactly once** on the frozen model ([`reports/experiments/untouched_final_eval.json`](reports/experiments/untouched_final_eval.json)): Spearman $\rho = 0.3668$ ($p < 10^{-300}$), Pearson $r = 0.3803$, skill coverage $\rho = 0.4994$, top vs. bottom quartile mean predicted alignment `34.71` vs. `20.61`.

### 8.4 Error Analysis & Robustness Testing
- **6 High-Confidence Error Cases:** Analyzed in [`reports/error_analysis.md`](reports/error_analysis.md) (`260 / 1,136` misclassifications), identifying sparse-JD fallback inflation (`1.0` coverage fixed to `0.0`), non-tech skill gaps (addressed via ESCO `knowledge` + multi-domain aliases), and proxy-label overlap.
- **Adversarial, Perturbation & Cross-Domain Suite:** Automated via [`scripts/run_perturbation_study.py`](scripts/run_perturbation_study.py) and [`tests/test_robustness.py`](tests/test_robustness.py) across `6` controlled perturbations, `8` engineering domains, `12` adversarial challenge cases, and `6` canonical candidate scenarios ([`reports/robustness_report.md`](reports/robustness_report.md)).

---

## 9. Critical Thinking Defense

Full evidence-grounded answers to all 6 assignment critical-thinking questions are in [`reports/critical_thinking.md`](reports/critical_thinking.md):
1. Auditing a suspicious 98% accuracy claim (entity leakage, class-wise/calibration metrics, train–test gap, adversarial checks, external validation).
2. Systematic root-cause error analysis (cohort slicing, individual error audits, feature ablations/SHAP, label noise isolation).
3. Improving performance without new data (coverage fallback fixes, regularization, calibration, ESCO `knowledge` extraction).
4. Handling unseen skills, job roles, and candidate profiles (OOV `normalize()`, transferable skill clusters, MiniLM subwords, `UNKNOWN` abstention).
5. Post-deployment monitoring & drift detection (PSI/KS feature drift, abstention & gate-override rates, human feedback, canary suites).
6. Three most significant limitations and concrete mitigations supported by repository experiments.

---

## 10. Reproducible Training Instructions & Automated Testing

### Full End-to-End Pipeline Reproduction
```bash
# 0. Download public datasets into data/raw/ and data/external/esco/
python scripts/download_datasets.py

# 1. Audit 3 data sources & build leakage-free StratifiedGroupKFold splits
python scripts/audit_all_sources.py
python -m src.data.preprocessing

# 2. Run statistical EDA & generate figures 01-05
python scripts/run_eda.py

# 3. Extract 18 hybrid engineered features (TF-IDF fit on train only + MiniLM)
python -m src.features.feature_engineering

# 4. Train models, run CV tuning + calibration, evaluate, SHAP, Role Radar & error analysis
python -m src.models.train
python -m src.models.evaluate

# 5. Run perturbation, 8-domain, and challenge robustness suite
python scripts/run_perturbation_study.py
```

### Automated Test Suite
```bash
pytest tests/ -v
```
All tests span 8 modules: [`test_app.py`](tests/test_app.py), [`test_data.py`](tests/test_data.py), [`test_features.py`](tests/test_features.py), [`test_parsing.py`](tests/test_parsing.py), [`test_prediction.py`](tests/test_prediction.py), [`test_robustness.py`](tests/test_robustness.py), [`test_skills.py`](tests/test_skills.py), and [`test_uncertainty.py`](tests/test_uncertainty.py).

<details>
<summary><strong>Repository File & Artifact Index</strong></summary>

- `app/streamlit_app.py` — Streamlit decision-support dashboard
- `src/data/` — `loader.py`, `preprocessing.py`
- `src/parsing/` — `resume_parser.py`, `job_parser.py`
- `src/nlp/` — `skill_taxonomy.py`, `skill_extractor.py`, `semantic_matcher.py`, `text_processor.py`
- `src/features/` — `feature_engineering.py`
- `src/models/` — `baseline.py`, `projector.py`, `train.py`, `evaluate.py`, `predict.py`
- `src/intelligence/` — `evidence_engine.py`, `requirement_verifier.py`, `uncertainty_engine.py`, `explanation_engine.py`, `recommendation_engine.py`
- `scripts/` — `download_datasets.py`, `audit_all_sources.py`, `run_eda.py`, `run_perturbation_study.py`
- `notebooks/` — `01_data_understanding.ipynb` through `05_model_experiments.ipynb`
- `models/` — Pretrained inference bundle (`best_model.joblib`, `feature_pipeline.joblib`, `semantic_projector.joblib`, `esco_taxonomy_cache.joblib`)
- `reports/` — `dataset_audit.md`, `findings.md`, `error_analysis.md`, `robustness_report.md`, `critical_thinking.md`, `figures/01..08.png`, and `experiments/` logs (`cv_tuning_log.csv`, `model_comparison.csv`, `test_metrics.json`, `frozen_model_manifest.json`, `stage2_calibration_ablation.json`, `unseen_jd_ablation.json`, `unseen_jd_generalization.md`, `untouched_final_eval.json`)

</details>

---

## 11. Assumptions, Known Limitations & Future Improvements

### Key Assumptions
- Evaluation suitability is modeled on English-language resumes and job descriptions.
- Missing skills or unstated work timelines represent `UNKNOWN` verification states, never confirmed absence.
- Automated predictions serve as **decision-support** alongside mandatory-requirement gating and human review rather than autonomous hiring decisions.

### Known Limitations & Future Work
1. **Proxy Labels & Adjacent-Class Overlap:** Dataset 1 (`8,000` rows from `643` resumes / `351` JDs) uses proxy fit labels rather than verified hiring outcomes, with overlapping `Potential Fit` and `Good Fit` distributions; future work should calibrate against real recruiter shortlist/interview outcomes.
2. **Unseen-JD Generalization & Length Calibration Shift:** Resume-grouped 5-fold CV achieves `0.7074` Macro F1 (`0.7500` experimental test), whereas JD-grouped CV drops to `0.5305 ± 0.0220` due to the small `351`-JD pool, and concise `20–40` word Role Radar profiles score lower on raw probabilities (`mean_pred = 33.52` on gold, `26.42` on `phase3_labels`) despite significant rank correlations ($\rho = 0.5822$ and $\rho = 0.3668$). Expanding unique training JDs and pooling section-level MiniLM embeddings would improve cross-JD calibration.
3. **Untouched Multi-Page Evaluation Set Scope:** Our single-shot untouched external evaluation (`13,151` pairs) uses `gemini-2.5-flash-lite+static` continuous teacher labels on concise profiles rather than multi-page human ground truth.
4. **Scanned PDFs, Legacy `.doc` & Free-Form Prose:** Text-based `.pdf`, `.docx`, `.txt`, and plain text are supported natively, while image-only/scanned PDFs require OCR (Tesseract/PaddleOCR), legacy binary `.doc` files are rejected with an explicit error, and implicit soft requirements in long unstructured prose (`> 14` words without requirement cues) still rely on manual review.

---

## 12. AI Usage Disclosure & License

AI coding assistance (Google Antigravity) was used during development for scaffolding modules, debugging, refactoring, and drafting documentation. All datasets, preprocessing pipelines, ML training runs, ablations, robustness studies, and `pytest` validations were executed and verified locally by the developer. **External LLM APIs are never used for predictions inside Resume Engine.**

Licensed under the **MIT License** — see [`LICENSE`](LICENSE).
