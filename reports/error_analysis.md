# MATCHMIND AI — Error Analysis (Held-Out Test Split)

> Analyzed on leakage-free `test.csv` ($n = 1136$, total misclassifications = 295, accuracy = 74.03%).

---

## Case 1 — Potential Fit → Predicted Good Fit (False Positive (Over-estimated fit))

- **Prediction Confidence:** `0.933`
- **Observed Signals:** `tfidf_cosine=0.057`, `semantic_cosine=0.373`, `overall_skill_coverage=0.00`, `mandatory_skill_coverage=0.00`, `resume_exp_years=5.2`
- **Resume Snippet:** `Professional SummarySeeking Challenging and Rewarding Assignments with a growth Oriented Organization My Role Worked on Hybrid driven framework in WebDriver and Page Object Model. Good knowledge of creating xpath to find dynamic objects. Go...`
- **JD Snippet:** `X is Alphabets moonshot factory. We are a diverse group of inventors and entrepreneurs who build and launch technologies that aim to improve the lives of millions, even billions, of people. Our goal: 10x impact on the worlds most intractabl...`
- **Error Category:** False Positive (Over-estimated fit)
- **Root Cause:** Low explicit tech-skill overlap (`overall_skill_coverage` = 0.00) because role relies on non-tech/domain competencies.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.

## Case 2 — No Fit → Predicted Potential Fit (False Positive (Over-estimated fit))

- **Prediction Confidence:** `0.917`
- **Observed Signals:** `tfidf_cosine=0.094`, `semantic_cosine=0.508`, `overall_skill_coverage=0.00`, `mandatory_skill_coverage=1.00`, `resume_exp_years=15.0`
- **Resume Snippet:** `SummaryReceived academic training and my professional performance have allowed me to build a life characterized by ethics, responsibility, respect for difference that leads to decent treatment of others, society and the institution, possess...`
- **JD Snippet:** `The Opportunity QuidelOrtho unites the strengths of Quidel Corporation and Ortho Clinical Diagnostics, creating a world-leading in vitro diagnostics company with award-winning expertise in immunoassay and molecular testing, clinical chemist...`
- **Error Category:** False Positive (Over-estimated fit)
- **Root Cause:** High overall semantic similarity (`semantic_cosine` = 0.51) masked missing role-specific depth. JD had sparse explicit tech keywords, causing `mandatory_skill_coverage` fallback to 1.0.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.

## Case 3 — Potential Fit → Predicted No Fit (False Negative (Under-estimated fit))

- **Prediction Confidence:** `0.903`
- **Observed Signals:** `tfidf_cosine=0.130`, `semantic_cosine=0.353`, `overall_skill_coverage=1.00`, `mandatory_skill_coverage=1.00`, `resume_exp_years=10.8`
- **Resume Snippet:** `Professional ProfileExperienced specialized tax professional seeking a contract position in corporate tax accounting that will afford me an opportunity to contribute strong proven tax compliance, technical and analytical skills that will in...`
- **JD Snippet:** `Position Title: Senior Accountant Organization: Jewish Family Service of San Diego Department: Family and Community Services Division Organization: Jewish Family Service of San Diego Position Type: Full-Time (37.5+ hoursweek), Exempt Salary...`
- **Error Category:** False Negative (Under-estimated fit)
- **Root Cause:** Boundary ambiguity between adjacent classes (`Potential Fit` vs `Good Fit` or `No Fit`) in proxy labels.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.

## Case 4 — No Fit → Predicted Good Fit (False Positive (Over-estimated fit))

- **Prediction Confidence:** `0.876`
- **Observed Signals:** `tfidf_cosine=0.053`, `semantic_cosine=0.374`, `overall_skill_coverage=0.14`, `mandatory_skill_coverage=0.14`, `resume_exp_years=5.2`
- **Resume Snippet:** `Professional SummarySeeking Challenging and Rewarding Assignments with a growth Oriented Organization My Role Worked on Hybrid driven framework in WebDriver and Page Object Model. Good knowledge of creating xpath to find dynamic objects. Go...`
- **JD Snippet:** `X is Alphabets moonshot factory. We are a diverse group of inventors and entrepreneurs who build and launch technologies that aim to improve the lives of millions, even billions, of people. Our goal: 10x impact on the worlds most intractabl...`
- **Error Category:** False Positive (Over-estimated fit)
- **Root Cause:** Boundary ambiguity between adjacent classes (`Potential Fit` vs `Good Fit` or `No Fit`) in proxy labels.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.

## Case 5 — Good Fit → Predicted No Fit (False Negative (Under-estimated fit))

- **Prediction Confidence:** `0.756`
- **Observed Signals:** `tfidf_cosine=0.104`, `semantic_cosine=0.630`, `overall_skill_coverage=0.25`, `mandatory_skill_coverage=0.00`, `resume_exp_years=14.8`
- **Resume Snippet:** `SummaryInvolving in various projects related to Data Modeling, Data Analysis, Design and Development for Data warehousing environments. Practical understanding of the Data modeling (Dimensional & Relational) concepts like Star-Schema Modeli...`
- **JD Snippet:** `Role: Lead Data EngineerLocation: RemoteDuration: Long Term 8 to 10 years of experience working in data engineering, business intelligence or related field delivering large scale data platforms and services. Ideal candidate will have the fo...`
- **Error Category:** False Negative (Under-estimated fit)
- **Root Cause:** Boundary ambiguity between adjacent classes (`Potential Fit` vs `Good Fit` or `No Fit`) in proxy labels.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.

## Case 6 — Good Fit → Predicted Potential Fit (False Negative (Under-estimated fit))

- **Prediction Confidence:** `0.687`
- **Observed Signals:** `tfidf_cosine=0.061`, `semantic_cosine=0.443`, `overall_skill_coverage=0.00`, `mandatory_skill_coverage=1.00`, `resume_exp_years=4.5`
- **Resume Snippet:** `SummaryElectrical Engineer offering more than 4 years of experience in Electrical and Electronics Manufacturing sector,Well-versed in developing technical studies and investigations.Committed job seeker with a history of meeting company nee...`
- **JD Snippet:** `Job Number: R0177044 Energy Systems Electrical Engineer The Opportunity: What if you could use your engineering skills to help build the roadmap to higher energy and climate resilience for the Department of Defense? As an electrical enginee...`
- **Error Category:** False Negative (Under-estimated fit)
- **Root Cause:** Low explicit tech-skill overlap (`overall_skill_coverage` = 0.00) because role relies on non-tech/domain competencies.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.
