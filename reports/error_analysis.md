# Resume Engine — Error Analysis (Held-Out Test Split)

> Analyzed on leakage-free `test.csv` ($n = 1136$, total misclassifications = 260, accuracy = 77.11%).

---

## Case 1 — Potential Fit → Predicted Good Fit (False Positive (Over-estimated fit))

- **Prediction Confidence:** `0.908`
- **Observed Signals:** `tfidf_cosine=0.095`, `semantic_cosine=0.602`, `overall_skill_coverage=0.43`, `mandatory_skill_coverage=0.43`, `resume_exp_years=10.9`
- **Resume Snippet:** `SummaryI am a detail-oriented professional seeking a position with Emergence Health Network to support their mission in El Paso region to provide quality services to persons with mental illness and developmental disabilities. HighlightsMicr...`
- **JD Snippet:** `Position: Cost Accountant Reports to: President The CompanyWith double-digit annual growth rate since our founding in 1998, we are continuing to expand our dynamic team. As a contract manufacturer for in-vitro diagnostics, we make sure grea...`
- **Error Category:** False Positive (Over-estimated fit)
- **Root Cause:** High overall semantic similarity (`semantic_cosine` = 0.60) masked missing role-specific depth.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.

## Case 2 — Potential Fit → Predicted No Fit (False Negative (Under-estimated fit))

- **Prediction Confidence:** `0.858`
- **Observed Signals:** `tfidf_cosine=0.041`, `semantic_cosine=0.545`, `overall_skill_coverage=0.14`, `mandatory_skill_coverage=0.14`, `resume_exp_years=1.1`
- **Resume Snippet:** `Professional SummaryTo achieve a responsible position that gives me a chance to apply my innovative skills and knowledge. I aim to be a valuable member of the team that works dynamically towards success and growth of organization. Strong Kn...`
- **JD Snippet:** `Job Description Jr. Java Developer Developer I - Software Engineering Who We Are Born digital, UST transforms lives through the power of technology. We walk alongside our clients and partners, embedding innovation and agility into everythin...`
- **Error Category:** False Negative (Under-estimated fit)
- **Root Cause:** Low explicit tech-skill overlap (`overall_skill_coverage` = 0.14) because role relies on non-tech/domain competencies.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.

## Case 3 — No Fit → Predicted Potential Fit (False Positive (Over-estimated fit))

- **Prediction Confidence:** `0.840`
- **Observed Signals:** `tfidf_cosine=0.100`, `semantic_cosine=0.565`, `overall_skill_coverage=0.50`, `mandatory_skill_coverage=1.00`, `resume_exp_years=6.8`
- **Resume Snippet:** `SummaryTo obtain a position where my business education and administrative and marketing skills can make a significant contribution to my employer and where I can make a difference in the lives of the customers I assist. HighlightsMS Office...`
- **JD Snippet:** `Job Description: Staff AccountantJob Status: Full-Time, M-F 8am-4:30pmLocation: Dyersville, IA - This is an in office job - not remote Who We Are:BAC is a local, fast growing, energetic CPA firm committed to doing things differently. We und...`
- **Error Category:** False Positive (Over-estimated fit)
- **Root Cause:** High overall semantic similarity (`semantic_cosine` = 0.56) masked missing role-specific depth. JD had sparse explicit tech keywords, causing `mandatory_skill_coverage` fallback to 1.0.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.

## Case 4 — Good Fit → Predicted No Fit (False Negative (Under-estimated fit))

- **Prediction Confidence:** `0.806`
- **Observed Signals:** `tfidf_cosine=0.061`, `semantic_cosine=0.325`, `overall_skill_coverage=0.00`, `mandatory_skill_coverage=0.00`, `resume_exp_years=43.9`
- **Resume Snippet:** `Professional SummaryAudiologist with experience in hearing instrument selection, fitting, adjustments, technical support, product management and participation in research activity seeking a role that combines the science of hearing instrume...`
- **JD Snippet:** `Calling all innovators find your future at Fiserv. Were Fiserv, a global leader in Fintech and payments, and we move money and information in a way that moves the world. We connect financial institutions, corporations, merchants, and consum...`
- **Error Category:** False Negative (Under-estimated fit)
- **Root Cause:** Low explicit tech-skill overlap (`overall_skill_coverage` = 0.00) because role relies on non-tech/domain competencies.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.

## Case 5 — No Fit → Predicted Good Fit (False Positive (Over-estimated fit))

- **Prediction Confidence:** `0.769`
- **Observed Signals:** `tfidf_cosine=0.157`, `semantic_cosine=0.732`, `overall_skill_coverage=0.33`, `mandatory_skill_coverage=0.29`, `resume_exp_years=11.7`
- **Resume Snippet:** `SummaryExperienced Senior Accountant with over 5 years of experience providing financial and project support to my accounting department. Enterprising, cost-driven and well-organized with good project management skills. Sophisticated unders...`
- **JD Snippet:** `Position Title: Senior Construction Accountant (Req #: 116) Location: Fresno, CA Date Posted: 08082023 Pay Range: $82,000 - $118,000 Position Description: Job Summary Responsible for maintaining financial records and ensures that financial ...`
- **Error Category:** False Positive (Over-estimated fit)
- **Root Cause:** High overall semantic similarity (`semantic_cosine` = 0.73) masked missing role-specific depth.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.

## Case 6 — Good Fit → Predicted Potential Fit (False Negative (Under-estimated fit))

- **Prediction Confidence:** `0.592`
- **Observed Signals:** `tfidf_cosine=0.033`, `semantic_cosine=0.456`, `overall_skill_coverage=0.00`, `mandatory_skill_coverage=0.00`, `resume_exp_years=6.8`
- **Resume Snippet:** `SummaryTo obtain a position where my business education and administrative and marketing skills can make a significant contribution to my employer and where I can make a difference in the lives of the customers I assist. HighlightsMS Office...`
- **JD Snippet:** `Calling all data nerds who love finance! If you're a data wiz but tired of sitting behind systems 100 percent of the time, this role offers the best of both worlds: 50% technical Tableau ownership and 50% FP&A support. The FP&A component me...`
- **Error Category:** False Negative (Under-estimated fit)
- **Root Cause:** Low explicit tech-skill overlap (`overall_skill_coverage` = 0.00) because role relies on non-tech/domain competencies.
- **Potential Correction:** Separate non-tech vs tech JDs explicitly when computing `mandatory_skill_coverage` (emit `NaN`/`unknown` rather than `1.0` when JD has 0 extracted tech skills), and incorporate deterministic mandatory-requirement gating + abstention on low-margin predictions.
