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
4. **Cross-Domain Generalization** ([src/nlp/skill_taxonomy.py](src/nlp/skill_taxonomy.py)) — Combines ESCO v1.2.0 (`13,886` canonical skills, `99,271` aliases), transferable skill clusters (`PyTorch ↔ TensorFlow` marked related, not exact), and `all-MiniLM-L6-v2`.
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

### Held-Out Leakage-Free Test Split ($n = 1,136$ pairs, $87$ unseen resumes)

| Model | Accuracy | Macro Prec | Macro Rec | **Macro F1** | Weighted F1 | ROC-AUC | PR-AUC | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting (Hybrid)** | **0.7403** | **0.7226** | **0.7512** | **0.7302** | **0.7421** | **0.8978** | **0.8137** | **0.3537** |
| HistGB_EngineeredOnly *(ablation)* | 0.5933 | 0.5797 | 0.5924 | 0.5769 | 0.6032 | 0.7940 | 0.6418 | 0.4989 |
| LogisticRegression *(Hybrid)* | 0.5088 | 0.5157 | 0.5327 | 0.5039 | 0.5139 | 0.7086 | 0.5344 | 0.6014 |
| LinearSVM_Calibrated *(Hybrid)* | 0.5343 | 0.4959 | 0.4263 | 0.4151 | 0.4790 | 0.7063 | 0.5395 | 0.5587 |
| Baseline_TFIDF_Cosine | 0.4903 | 0.4125 | 0.3866 | 0.3649 | 0.4399 | 0.5831 | 0.4022 | 0.8149 |

### External Cross-Domain Validation (Role Radar `gold_labels.json`, 106 pairs)
- **Spearman rank correlation vs. gold composite score:** $\rho = 0.4946$ ($p = 7.08 \times 10^{-8}$)
- **Pearson correlation vs. gold composite score:** $r = 0.4977$
- **Skill coverage vs. gold skills score:** $\rho = 0.5624$

### Error Analysis & Robustness
- **6-Case Error Analysis:** [`reports/error_analysis.md`](reports/error_analysis.md)
- **Perturbation & 8-Domain Robustness Report:** [`reports/robustness_report.md`](reports/robustness_report.md)
- **Critical Thinking & Interview Defense (6 Q&As):** [`reports/critical_thinking.md`](reports/critical_thinking.md)

---

## Prediction Interface & Scoring Methodology

`predict(resume, job_description)` in [`src/models/predict.py`](src/models/predict.py) works independently of Streamlit and accepts plain text, file paths (`.pdf`/`.txt`), or raw PDF bytes:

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
All **43/43 tests** pass across `test_app.py`, `test_data.py`, `test_features.py`, `test_parsing.py`, `test_prediction.py`, `test_robustness.py`, and `test_skills.py` + `test_uncertainty.py`.

### 4. Launch the Streamlit Application
```bash
streamlit run app/streamlit_app.py
```

---

## Known Limitations & Future Improvements

1. **Proxy Labels:** Training labels from Dataset 1 are proxy suitability labels rather than real hiring outcomes; calibrate against verified recruiter shortlist feedback in production.
2. **Length Calibration Shift & Tree Overfitting:** Concise 20–40 word profiles score lower on raw probability (`mean_pred = 39.66` vs `76.10` on Role Radar) despite strong rank correlation ($\rho = 0.4946$), and `HistGradientBoosting` exhibits a `0.2223` train–test F1 gap (`0.9525` vs `0.7302`). Future work: pool section-level MiniLM embeddings, increase tree regularization, and apply isotonic calibration.
3. **Non-Tech Skill Extraction Breadth:** Regex extraction uses ~100 curated tech aliases while ESCO's `13,886` skills handle normalization. Future work: index ESCO's full `skills_en.csv` via `PhraseMatcher` / Aho-Corasick for broad non-tech coverage, plus add DOCX & OCR support via the existing `extract_text_from_file()` dispatcher.

---

## AI Usage Disclosure

AI assistance (Antigravity / Claude & Gemini) was used during development for code scaffolding, debugging, documentation drafting, and architecture review. All code, datasets, experiments, metrics, and test validations were executed and verified locally by the developer. **External LLM APIs are never used as the prediction mechanism inside MATCHMIND AI.**

---

## License

MIT License — see [LICENSE](LICENSE).
