# MATCHMIND AI — Intelligent Candidate–Job Suitability & Evidence Engine

> *Beyond Keywords. Towards Intelligent Matching.*

An evidence-driven, uncertainty-aware candidate intelligence platform that combines NLP, supervised Machine Learning, semantic embeddings (`all-MiniLM-L6-v2`), the **ESCO v1.2.0** skill taxonomy, and deterministic requirement verification to produce defensible, explainable candidate–job suitability assessments.

---

## Architecture Overview

```
                 DATA SOURCES
                      |
          +-----------+-----------+
          |           |           |
   Dataset 1      Dataset 2     ESCO v1.2.0
 (Resume-Job Fit) (Role Radar) (Skill Taxonomy)
          |           |           |
          v           v           v
   Leakage-Free    External     Skill & Alias
  Training Split  Gold Eval     Normalization
          |           |           |
          +-----------+-----------+
                      |
                      v
                 MATCHMIND AI
   [Parsing → NLP → Hybrid ML → Mandatory Gate
    → Evidence → Uncertainty → Recommendations]
                      |
                      v
        Candidate–Job Score & Assessment
```

### Five Signature Differentiators
1. **Evidence-Grounded Intelligence** ([src/intelligence/evidence_engine.py](src/intelligence/evidence_engine.py)) — Every matched or unmet requirement traces back to verbatim resume sentences and sections (never fabricated).
2. **Uncertainty-Aware Decisions** ([src/intelligence/uncertainty_engine.py](src/intelligence/uncertainty_engine.py)) — 5-state verification (`SATISFIED`, `PARTIALLY_SATISFIED`, `NOT_SATISFIED`, `UNKNOWN`, `CONFLICTING_EVIDENCE`) with `manual_review_required` abstention flags; unmentioned skills are never conflated with confirmed absence.
3. **Mandatory Requirement Safeguard** ([src/intelligence/requirement_verifier.py](src/intelligence/requirement_verifier.py)) — Deterministic gating ensures high semantic similarity can never override explicitly unmet mandatory requirements.
4. **Cross-Domain Generalization** ([src/nlp/skill_taxonomy.py](src/nlp/skill_taxonomy.py)) — Combines ESCO v1.2.0 (`13,981` canonical skills, `99,355` total aliases, `2,859` indexed knowledge terms), curated tech & non-tech domain aliases (Finance/FP&A, Marketing/Sales, HR, Supply Chain, Operations), transferable clusters (`PyTorch ↔ TensorFlow`), and `all-MiniLM-L6-v2`.
5. **Counterfactual Improvement Engine** ([src/intelligence/recommendation_engine.py](src/intelligence/recommendation_engine.py)) — Suggests genuine, gap-grounded evidence improvements (never keyword stuffing or fabricating skills).

---

## Datasets & Provenance

Full 3-source audit: [`reports/dataset_audit.md`](reports/dataset_audit.md) | [`reports/all_sources_audit.json`](reports/all_sources_audit.json)

| Source | Provenance & License | Volume | Role in MATCHMIND AI | Key Audit Finding |
|---|---|---|---|---|
| **Resume–Job Description Fit** | HuggingFace `cnamuangtoun/resume-job-description-fit` (research/educational) | 8,000 pairs (`643` unique resumes, `351` unique JDs) | Supervised training / val / test | **476/643 resumes leaked** across HF's default train/test split; replaced with `StratifiedGroupKFold` by `resume_hash` (0 overlap). Proxy labels, not real hiring outcomes. |
| **Role Radar** | HuggingFace `oksomu/role-radar-dataset` (**Apache-2.0**) | 2,471 deduped JDs, 640 profiles, 108 gold eval pairs | External cross-domain validation | `phase3_labels` are Gemini-teacher/deterministic labels; `gold_labels.json` provides human-reviewed benchmark across 15 role families. |
| **ESCO v1.2.0** | European Commission via `victoriano/future-of-work-data` (**Commission Decision 2011/833/EU / CC BY 4.0 equiv.**) | 13,939 skills (`1,284` digital), 3,039 occupations, 129k relations | Skill normalization & taxonomy | 0 duplicates across all 10 CSV tables; paired with custom tech aliases for newer frameworks. |
| **Challenge Set** | Hand-crafted in-repo ([`data/challenge/challenge_set.json`](data/challenge/challenge_set.json)) | 12 adversarial cases | Robustness verification | Covers negation, keyword stuffing, academic-only, unrelated context, aliases, contradictions, unseen domains, and malformed inputs. |

---

## Exploratory Data Analysis Highlights

Full report & charts: [`reports/findings.md`](reports/findings.md) | [`notebooks/02_exploratory_analysis.ipynb`](notebooks/02_exploratory_analysis.ipynb)

1. **Lexical similarity overlaps heavily across classes:** TF-IDF cosine rises monotonically (`0.0640 → 0.0821 → 0.0901`, Kruskal-Wallis $H = 289.11, p = 1.66 \times 10^{-63}$), yet high variance (`±0.05–0.06`) prevents separating `Potential Fit` from `Good Fit` by keywords alone.
2. **Resume length has zero signal:** Median resume words are `608 / 614 / 619` ($H = 0.21, p = 0.902$ NS), whereas JD lengths differ ($308 / 306 / 351$, $p = 4.89 \times 10^{-11}$).
3. **60.8% of resumes omit explicit `"X years"` text:** Date-range timeline parsing lifted experience extraction coverage from `39.2%` to **`97.3%–98.6%`**.
4. **Severe resume repetition skew:** `20.0%` (`92/459`) of training resumes are `No Fit` in 100% of pairings — proving group-stratified splitting was mandatory.
5. **Cloud/DevOps demand outstrips supply & modern ML is sparse:** AWS (`20.2%` JDs vs `13.6%` resumes) and PyTorch (`0.0%` train resumes), motivating ESCO + MiniLM semantic features.

---

## Model Comparison & Evaluation

Run via `python -m src.models.train` and `python -m src.models.evaluate` ([`reports/experiments/model_comparison.csv`](reports/experiments/model_comparison.csv)).

### Experimental Evaluation Split ($n = 1,136$ pairs, $87$ unseen resumes, $285$ seen JDs)

> **Methodology Note:** `75.00%` Macro F1 on `data/processed/test.csv` is an **experimental benchmark**, not a completely unbiased final-test estimate: (1) `StratifiedGroupKFold` grouped strictly by `resume_hash`, leaving `100%` (`285/285`) of `test.csv` job descriptions overlapping with `train + val`; and (2) `test.csv` was inspected across development iterations, error analysis, and calibration/ablation checks. See [`reports/experiments/frozen_model_manifest.json`](reports/experiments/frozen_model_manifest.json) and [`reports/experiments/untouched_final_eval.json`](reports/experiments/untouched_final_eval.json).

| Model | Accuracy | Macro Prec | Macro Rec | **Macro F1** | Weighted F1 | ROC-AUC | PR-AUC | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting (Hybrid)** | **0.7711** | **0.7616** | **0.7462** | **0.7500** | **0.7672** | **0.8969** | **0.8198** | **0.3441** |
| HistGB_EngineeredOnly *(ablation)* | 0.6259 | 0.6064 | 0.6200 | 0.6064 | 0.6349 | 0.8226 | 0.6749 | 0.4688 |
| LogisticRegression *(Hybrid)* | 0.5106 | 0.5183 | 0.5309 | 0.5039 | 0.5178 | 0.7086 | 0.5327 | 0.6010 |
| LinearSVM_Calibrated *(Hybrid)* | 0.5396 | 0.5012 | 0.4263 | 0.4098 | 0.4770 | 0.7066 | 0.5363 | 0.5590 |
| Baseline_TFIDF_Cosine | 0.4903 | 0.4125 | 0.3866 | 0.3649 | 0.4399 | 0.5831 | 0.4022 | 0.8149 |

### Within-Development Group-Aware CV (`train + val`, $n = 6,857$ pairs)
- **Grouped by `resume_hash` (5-fold, 556 unique resumes):** Macro F1 = `0.7025 ± 0.0224`, Accuracy = `0.7150`, ROC-AUC = `0.8776`
- **Grouped by `jd_hash` (5-fold, 351 unique JDs):** Macro F1 = `0.5174 ± 0.0353`, Accuracy = `0.5892`, ROC-AUC = `0.7572` *(quantifies unseen-JD domain shift)*

### External Cross-Domain Validation (Role Radar `gold_labels.json`, 106 pairs)
- **Spearman rank correlation vs. gold composite score:** $\rho = 0.5822$ ($p = 5.93 \times 10^{-11}$)
- **Pearson correlation vs. gold composite score:** $r = 0.6073$
- **Skill coverage vs. gold skills score:** $\rho = 0.5769$

### Single-Shot Untouched Independent Evaluation (`Role Radar phase3_labels`, 13,151 pairs)
Evaluated **exactly once** on the frozen model ([`frozen_model_manifest.json`](reports/experiments/frozen_model_manifest.json)) using `542` unique profiles and `1,970` unique JDs with **0% overlap** against Dataset 1 and `gold_labels.json` ([`untouched_final_eval.json`](reports/experiments/untouched_final_eval.json)):
- **Spearman rank correlation vs. `phase3_composite`:** $\rho = 0.3668$ ($p < 10^{-300}$) | **Pearson:** $r = 0.3803$
- **Skill coverage vs. `phase3_skills`:** $\rho = 0.4994$
- **Top vs. bottom quartile predicted alignment:** `34.71` vs. `20.61` (`+14.10` separation)
- *Disclosed limitations:* `phase3_labels` uses `gemini-2.5-flash-lite+static` synthetic annotations (`composite` in `56–98`), short structured profile summaries (`~25–40` words vs. ~600-word Dataset 1 prose), and lacks 3-class human hiring ground truth (`mean_pred = 26.42` vs. `mean_phase3_composite = 69.36` due to length/prior calibration shift).

### Error Analysis & Robustness
- **6-Case Error Analysis:** [`reports/error_analysis.md`](reports/error_analysis.md)
- **Perturbation & 8-Domain Robustness Report:** [`reports/robustness_report.md`](reports/robustness_report.md)
- **Critical Thinking & Interview Defense (6 Q&As):** [`reports/critical_thinking.md`](reports/critical_thinking.md)

---

## Prediction Interface & Scoring Methodology

`predict(resume, job_description)` in [`src/models/predict.py`](src/models/predict.py) works independently of Streamlit and accepts plain text, file paths (`.pdf`/`.docx`/`.txt`), or raw PDF/DOCX bytes:

```python
from src.models.predict import predict

result = predict(
    resume="Senior ML Engineer...\nExperience\nJan 2020 - Dec 2024: Python, scikit-learn, FastAPI on AWS.",
    job_description="ML Engineer. Mandatory: Python, scikit-learn, FastAPI, 3+ years experience."
)
```

- **Alignment Score (`0–100`):** Computed as `100 × (0.5 · P(Potential Fit) + 1.0 · P(Good Fit))`, representing profile alignment over proxy suitability labels — **never** presented as probability of getting hired.
- **Mandatory Gating:** Explicitly negated (`NOT_SATISFIED`), missing (`UNKNOWN`), `PARTIALLY_SATISFIED` mandatory skills, or timeline contradictions cap suitability (`Partially Suitable` ≤ 68.0 or `Not Suitable` ≤ 44.0) regardless of high text similarity.
- **Suitability Labels:** `Suitable`, `Partially Suitable`, `Not Suitable`, `Unknown` (malformed/empty inputs).

---

## Installation & Usage

### 1. Environment Setup
```bash
git clone https://github.com/Pranathi-Shetty/resume_engine.git
cd resume_engine

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac

python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Reproducible Pipeline Execution
```bash
# Phase 2: Leakage-free train/val/test splits
python -m src.data.preprocessing

# Phase 3: Exploratory Data Analysis & figures
python scripts/run_eda.py

# Phase 6: Hybrid feature extraction (TF-IDF fitted on train only + MiniLM)
python -m src.features.feature_engineering

# Phase 7: Train models & run evaluation + SHAP + Role Radar + Error Analysis
python -m src.models.train
python -m src.models.evaluate

# Phase 11: Perturbation & cross-domain robustness study
python scripts/run_perturbation_study.py
```

### 3. Automated Testing
```bash
pytest tests/ -v
```
All **55/55 tests** pass across `test_app.py`, `test_data.py`, `test_features.py`, `test_parsing.py`, `test_prediction.py`, `test_robustness.py` (including all 12 challenge cases and the 6 canonical candidate scenarios), `test_skills.py`, and `test_uncertainty.py`.

### 4. Launch the Streamlit Application
```bash
streamlit run app/streamlit_app.py
```

---

## Known Limitations & Future Improvements

1. **Proxy Labels:** Training labels from Dataset 1 are proxy suitability labels (`643` unique resumes) rather than real hiring outcomes; calibrate against verified recruiter shortlist feedback in production.
2. **Length Calibration Shift & Residual Overfitting:** Concise 20–40 word Role Radar profiles score lower on raw score (`mean_pred = 33.52` vs `76.10` gold) despite strong rank correlation ($\rho = 0.5822, p = 5.93 \times 10^{-11}$). Regularization + sigmoid calibration reduced the `HistGradientBoosting` train–test F1 gap from `0.2223` to **`0.1864`** (`0.9364` vs `0.7500`); larger unique-resume training pools and section-level MiniLM pooling would narrow it further.
3. **Clause & Input Boundaries:** Mandatory `OR`-alternative groups (e.g. `FastAPI or Docker`), mixed-clause `UNKNOWN` sub-phrases, mandatory vs. preferred certification priority, and native `.docx` parsing are now supported. Image-only/scanned PDFs still require OCR (Tesseract/PaddleOCR), legacy binary `.doc` files are rejected cleanly, and soft requirements inside mixed prose may still be flagged `UNKNOWN` for manual verification.

---

## AI Usage Disclosure

AI assistance (Antigravity / Claude & Gemini) was used during development for code scaffolding, debugging, documentation drafting, and architecture review. All code, datasets, experiments, metrics, and test validations were executed and verified locally by the developer. **External LLM APIs are never used as the prediction mechanism inside MATCHMIND AI.**

---

## License

MIT License — see [LICENSE](LICENSE).
