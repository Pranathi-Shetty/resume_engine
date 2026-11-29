# MATCHMIND AI — Robustness, Adversarial & Cross-Domain Evaluation

Generated via `python scripts/run_perturbation_study.py`.

## 1. Controlled Perturbation Experiments

| Perturbation | Suitability | Score | Δ Score | Manual Review | Missing Mandatory |
|---|---|---:|---:|---|---|
| `0_baseline_clean` | Partially Suitable | 59.1 | +0.0 | No | None |
| `1_irrelevant_hobbies_appended` | Partially Suitable | 60.1 | +1.0 | No | None |
| `2_alias_substitution` | Partially Suitable | 59.7 | +0.6 | No | None |
| `3_skill_negation_flip` | Not Suitable | 44.0 | -15.1 | Yes | Python, scikit-learn |
| `4_keyword_stuffing_spam` | Partially Suitable | 50.0 | -9.1 | Yes | FastAPI |
| `5_experience_dates_removed` | Partially Suitable | 58.7 | -0.4 | Yes | None |

## 2. Cross-Domain Generalization Probe (8 Engineering Domains)

| Domain | Suitability | Score | Matched Skills | Missing Mandatory | Manual Review |
|---|---|---:|---:|---|---|
| Software Engineering | Partially Suitable | 68.2 | 4 | None | Yes |
| Data Science | Partially Suitable | 56.0 | 4 | None | Yes |
| Machine Learning | Partially Suitable | 59.1 | 5 | None | No |
| Cybersecurity | Partially Suitable | 57.6 | 4 | None | Yes |
| Cloud Engineering | Partially Suitable | 64.7 | 4 | None | Yes |
| Data Engineering | Partially Suitable | 62.3 | 4 | None | Yes |
| Computer Vision | Partially Suitable | 70.9 | 4 | None | Yes |
| Embedded Systems | Partially Suitable | 59.6 | 5 | None | Yes |

## 3. Challenge Set Results (12 Adversarial Cases)

| ID | Category | Expected | Predicted | Score | Exp Review | Actual Review |
|---|---|---|---|---:|---|---|
| `chal_01_exact_fit` | clean_match | Good Fit | Partially Suitable | 60.2 | False | False |
| `chal_02_partial_fit_missing_mandatory` | missing_mandatory | No Fit | Partially Suitable | 60.9 | False | True |
| `chal_03_keyword_stuffing` | keyword_stuffing | No Fit | Partially Suitable | 55.0 | True | True |
| `chal_04_skill_negation` | skill_negation | No Fit | Not Suitable | 44.0 | False | True |
| `chal_05_academic_only` | academic_only | No Fit | Partially Suitable | 53.4 | False | True |
| `chal_06_unrelated_context` | unrelated_context | No Fit | Partially Suitable | 46.3 | False | True |
| `chal_07_alias_terminology` | alias_terminology | Good Fit | Suitable | 80.7 | False | False |
| `chal_08_related_not_identical` | related_skill_distinction | Potential Fit | Partially Suitable | 68.0 | True | True |
| `chal_09_contradictory_timeline` | contradictory_info | No Fit | Partially Suitable | 54.8 | True | True |
| `chal_10_unseen_domain_embedded` | unseen_domain | Good Fit | Partially Suitable | 61.2 | False | True |
| `chal_11_very_short_sparse` | insufficient_evidence | No Fit | Not Suitable | 43.0 | True | True |
| `chal_12_empty_malformed` | malformed_input | Unknown | Unknown | 0.0 | True | True |