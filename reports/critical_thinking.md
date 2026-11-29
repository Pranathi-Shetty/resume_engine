# Resume Engine — Critical Thinking & Technical Defense

> Evidence-grounded responses to the six core ML engineering questions, citing actual experimental findings from the Resume Engine repository.

---

## 1. How would you verify whether a model reporting 98% accuracy is reliable?

A 98% accuracy headline on resume–job matching is an immediate red flag for **data leakage, class imbalance, or shortcut learning**, not proof of real-world generalization. To verify reliability, I would run five systematic checks (all implemented in Resume Engine):

1. **Check for Entity / Group Leakage Across Splits:**  
   In our audit of `cnamuangtoun/resume-job-description-fit` (`8,000` rows), we discovered only **643 unique resumes** and **351 unique job descriptions**, and **476 of those 643 resumes appeared in BOTH HuggingFace's default `train` and `test` splits**. Furthermore, EDA showed **20.0% (92/459)** of training resumes are labeled `No Fit` in 100% of their pairings. Replacing the leaky split with `StratifiedGroupKFold` grouped by `resume_hash` (0 resume overlap) yielded an **experimental** held-out `test.csv` score of **77.11% accuracy / 0.7500 Macro F1** (`0.7025 ± 0.0224` 5-fold CV inside `train+val`). Crucially, because `100%` (`285/285`) of `test.csv` JDs still overlap with `train+val` (and `jd_hash`-grouped CV drops to `0.5174 ± 0.0353`), `0.7500` is documented strictly as an experimental benchmark rather than an untouched final-test estimate.
2. **Inspect Class-Specific & Calibration Metrics:**  
   With a `50% / 25% / 25%` class split (`No Fit` / `Potential Fit` / `Good Fit`), raw accuracy hides minority-class failures. We evaluate **Macro F1 (`0.7500` experimental)**, **per-class F1 (`0.8183 / 0.6548 / 0.7768`)**, **One-vs-Rest ROC-AUC (`0.8969`)**, **PR-AUC (`0.8198`)**, and **Multiclass Brier Score (`0.3441`)** + reliability diagrams (`07_confusion_and_calibration.png`).
3. **Check Train-vs-Test Generalization Gap:**  
   Our frozen calibrated `HistGradientBoosting` model scored **0.9364 Macro F1 on train vs 0.7500 on experimental test** (`gap = 0.1864`), proving tree depth still memorizes some training profiles and JDs. A 98% test score without checking group leakage would demand immediate audit.
4. **Adversarial & Invariance Testing:**  
   Verify via `tests/test_robustness.py` and `scripts/run_perturbation_study.py` that keyword stuffing, skill negation (`"No experience with Python"`), and irrelevant hobbies do not fool the model.
5. **External & Untouched Out-of-Distribution Validation:**  
   Evaluate on independent sources never seen in training — Role Radar `gold_labels.json` (`106` human-reviewed pairs: Spearman $\rho = 0.5822, p = 5.93 \times 10^{-11}$), plus a single-shot untouched evaluation on `13,151` disjoint Role Radar `phase3_labels` pairs (`542` unseen profiles, `1,970` unseen jobs, 0% overlap with Dataset 1 or `gold_labels.json`: $\rho = 0.3668, p < 10^{-300}$, skill coverage $\rho = 0.4994$).

---

## 2. How would you identify the root cause of incorrect predictions?

I follow a structured, top-down diagnostic workflow:

1. **Slice Error Rates by Cohort & Error Type:**  
   Separate **False Positives** (over-estimating fit — risky in screening if mandatory criteria are violated) from **False Negatives** (under-estimating qualified candidates), and slice errors by domain (tech vs non-tech), resume length, and missingness (`exp_known_flag`).
2. **Conduct Individual High-Confidence Error Audits (`reports/error_analysis.md`):**  
   Inspect the highest-confidence misclassifications (`n = 6` documented cases in `reports/error_analysis.md`). For example:
   - *Case 2 (`No Fit → Predicted Potential Fit`, conf `0.917`):* A non-tech JD had 0 extracted tech skills, which caused our fallback to set `mandatory_skill_coverage = 1.00`, misleading the classifier alongside `semantic_cosine = 0.508`.
   - *Case 6 (`Good Fit → Predicted Potential Fit`, conf `0.687`):* An Electrical Engineering role had `overall_skill_coverage = 0.00` because our custom tech alias dictionary prioritized software/ML skills over power-systems terminology.
3. **Run Feature Ablations & Global/Local SHAP (`08_shap_feature_importance.png`):**  
   Comparing `HistGB_EngineeredOnly` (`0.5769` Macro F1) against full hybrid `HistGradientBoosting` (`0.7302` Macro F1) isolated how much signal comes from explicit domain features vs dense MiniLM interactions (`+0.1533` Macro F1).
4. **Audit Label Noise vs Model Failure:**  
   In Case 1 & Case 4 of `error_analysis.md`, the *same* QA automation resume paired with the *same* JD text (`Alphabet's moonshot factory`) carried different proxy labels (`Potential Fit` vs `No Fit`), confirming an irreducible proxy-label noise ceiling in Dataset 1.

---

## 3. How would you improve performance without collecting additional data?

1. **Fix Feature Edge Cases Discovered in Error Analysis:**  
   When a JD has `0` extracted tech skills (`jd_total_skills == 0`), emit `NaN` (handled natively by `HistGradientBoostingClassifier`) instead of `1.0` for `mandatory_skill_coverage`, eliminating false-positive coverage spikes on non-tech roles.
2. **Reduce the `0.2223` Train–Test Overfitting Gap:**  
   Tune stronger regularization in `HistGradientBoosting` (`max_depth=3–4`, higher `min_samples_leaf=40–60`, `l2_regularization=5.0`, feature subsampling) and reduce PCA semantic dimensions (`24 → 12`) so the tree cannot memorize the `459` unique training resumes.
3. **Post-Hoc Probability Calibration & Length Normalization:**  
   Apply temperature scaling or isotonic regression on `val.csv` probabilities, and normalize document embeddings by section (averaging sentence embeddings of `experience` + `skills` rather than whole-resume truncation) to reduce the score drop we observed on concise 20–40 word resumes (`mean_pred_score = 39.66` on Role Radar vs `76.10` gold).
4. **Expand Skill Extraction Coverage from Already-Downloaded ESCO Tables:**  
   Currently `skill_extractor.py` compiles a fast regex over our ~100-entry `CUSTOM_SKILL_ALIASES` while `SkillTaxonomy` loads all `13,886` ESCO skills for normalization. Using Aho-Corasick / spaCy `PhraseMatcher` over ESCO's `1,284` digital skills (`digitalSkillsCollection_en.csv`) and domain-specific ESCO subsets will raise recall on Electrical/Mechanical/Finance/Healthcare roles with zero new data collection.

---

## 4. How would your solution handle unseen skills, job roles, and candidate profiles?

1. **Taxonomy Normalization + Graceful OOV Handling (`src/nlp/skill_taxonomy.py`):**  
   Backed by **ESCO v1.2.0 (`13,886` canonical skills, `99,271` aliases)** plus custom tech aliases (`sklearn → scikit-learn`, `k8s → Kubernetes`). Unseen skills (`QuantumFooBar99`) do not crash or get dropped silently; `normalize()` preserves them cleanly with `is_known_in_taxonomy=False`.
2. **Transferable Skill Graph (Related ≠ Identical):**  
   Related clusters (`PyTorch ↔ TensorFlow`, `AWS ↔ Azure ↔ GCP`, `FreeRTOS ↔ Zephyr RTOS`) allow `PARTIALLY_SATISFIED` credit and counterfactual bridging recommendations without falsely certifying exact equivalence.
3. **Dense Semantic Embeddings (`all-MiniLM-L6-v2`):**  
   Because `all-MiniLM-L6-v2` operates on subword semantic space rather than a closed training vocabulary, the system maintains meaningful rank ordering on completely unseen role families — verified externally on Role Radar's 15 role families ($\rho = 0.4946, p = 7.08 \times 10^{-8}$) and across all 8 engineering domains in `scripts/run_perturbation_study.py`.
4. **Epistemic Humility (`UNKNOWN` + Abstention):**  
   Unmentioned requirements are marked `UNKNOWN` (never `NOT_SATISFIED`), and low-margin / low-evidence / out-of-distribution profiles automatically set `manual_review_required = True`.

---

## 5. How would you monitor model performance and detect degradation after deployment?

1. **Data & Feature Drift Monitoring (No Labels Needed):**  
   Track rolling distributions (Population Stability Index / KS test) against `train.csv` baselines for: resume word count, `exp_known_flag` rate (`97–98%` baseline), ESCO skill-extraction hit rate (`jd_total_skills == 0` spike indicates a new domain), and MiniLM embedding cosine distance to training centroids.
2. **Prediction, Uncertainty & Gate Telemetry:**  
   Monitor `manual_review_required` rate, Shannon entropy (`normalized_entropy`), `keyword_stuffing_flag` rate, and **ML-vs-Mandatory-Gate disagreement rate**. A sudden jump in abstentions or gate overrides signals domain shift or adversarial resume trends.
3. **Human-in-the-Loop Feedback & Delayed Ground Truth:**  
   Log recruiter overrides on `manual_review_required` predictions and shortlist outcomes to compute periodic precision/recall and calibration drift (Brier score / ECE).
4. **Scheduled Regression & Adversarial Canary Checks:**  
   Re-run `pytest tests/test_robustness.py` and `Role Radar` gold evaluation after every taxonomy update or model retrain to guarantee zero regression on invariance, negation, and cross-domain ranking.

---

## 6. What are the three most significant limitations of your implementation, and how would you address them?

| # | Limitation | Observed Evidence | Concrete Engineering Fix |
|---|---|---|---|
| 1 | **Proxy Training Labels & Small Unique Entity Pool** | Dataset 1 labels come from external annotation/heuristics (`8,000` rows from only `643` resumes and `351` JDs) with overlapping `Potential Fit` / `Good Fit` distributions (`error_analysis.md`). | Fine-tune / calibrate on real recruiter shortlist/interview outcomes with disjoint resumes AND disjoint JDs; keep Resume Engine strictly as decision-support. |
| 2 | **Unseen-JD Generalization Drop & Length Calibration Shift** | Resume-grouped 5-fold CV reaches `0.7074` Macro F1 (`0.7500` experimental test with 100% seen JDs), whereas JD-grouped CV drops to `0.5305` ([`unseen_jd_generalization.md`](experiments/unseen_jd_generalization.md)), and short Role Radar profiles score conservatively (`mean_pred = 33.52` vs `76.10` gold, $\rho = 0.5822$). | Expand training corpus beyond `351` JDs, pool section-level MiniLM embeddings rather than raw full-text PCA, and rely on deterministic mandatory gating + `manual_review_required` abstention on unseen domains. |
| 3 | **Input Format & Unstructured Prose Coverage** | While ESCO knowledge indexing (`2,859` terms) + Finance/Marketing/HR/Operations aliases + native `.docx` parsing were added, scanned/image-only PDFs (OCR) and legacy `.doc` files remain unsupported and soft requirements in long prose require manual review (`category="requirement"`, `UNKNOWN`). | Integrate lightweight OCR (Tesseract/PaddleOCR) for scanned PDFs and expand occupation-linked ESCO skill relations for non-technical prose. |
