# Resume Engine — Exploratory Data Analysis & Statistical Findings

> **Scope:** All statistics below were computed strictly on the **leakage-free training split** (`data/processed/train.csv`, $n = 5,721$ pairs, $459$ unique resumes) to prevent peeking at the held-out test set.  
> **Reproducibility:** Run `python scripts/run_eda.py` to regenerate all metrics (`reports/eda_summary.json`) and figures (`reports/figures/`).

---

## Summary Table

| # | Finding | Key Statistic | Visualization |
|---|---------|--------------|---------------|
| 1 | Lexical similarity is statistically significant yet heavily overlapping | TF-IDF $H = 289.11$, $p = 1.66 \times 10^{-63}$; `Potential Fit` (`0.0821`) vs `Good Fit` (`0.0901`) | `03_lexical_similarity_overlap.png` |
| 2 | Resume length has no predictive signal; JD length differs | Resume $H = 0.21$, $p = 0.902$ (NS); JD $H = 47.48$, $p = 4.89 \times 10^{-11}$ | `02_text_lengths_by_label.png` |
| 3 | 60.8% of resumes lack explicit `"X years"` statements | `60.8%` resumes & `32.1%` JDs omit explicit years; regex degree $\chi^2 = 1.39$, $p = 0.499$ | `05_correlations_and_resume_skew.png` |
| 4 | Severe resume-level repetition and `No Fit` skew | Median `7` pairs/resume (max `82`); `20.0%` of resumes are 100% `No Fit` | `01_class_and_repetition.png` |
| 5 | Cloud/DevOps demand outstrips supply; modern DL is sparse | AWS `20.2%` JD vs `13.6%` resume; Docker `8.8%` vs `5.1%`; PyTorch `0.0%` in train resumes | `04_skill_supply_vs_demand.png` |

---

## Finding 1 — Lexical Similarity Separates Means, But Overlaps Heavily Across Classes

1. **Observation:**  
   Mean TF-IDF cosine similarity and token Jaccard overlap increase monotonically from `No Fit` → `Potential Fit` → `Good Fit`, yet the distributions overlap substantially, especially between `Potential Fit` and `Good Fit`.

2. **Supporting Statistical Evidence:**
   - **TF-IDF Cosine Similarity (mean ± std):**
     - `No Fit`: `0.0640 ± 0.0485`
     - `Potential Fit`: `0.0821 ± 0.0569`
     - `Good Fit`: `0.0901 ± 0.0613`
     - Kruskal-Wallis test: $H = 289.112$, $p = 1.66 \times 10^{-63}$
   - **Token Jaccard Overlap (mean):**
     - `No Fit`: `0.0667`, `Potential Fit`: `0.0707`, `Good Fit`: `0.0788`
     - Kruskal-Wallis test: $H = 220.238$, $p = 1.50 \times 10^{-48}$

3. **Visualization:**  
   ![Lexical Similarity Overlap](figures/03_lexical_similarity_overlap.png)

4. **Interpretation:**  
   While keyword overlap carries real signal, the standard deviation (`0.049`–`0.061`) is nearly as large as the mean itself, and `Potential Fit` (`0.0821`) vs `Good Fit` (`0.0901`) differ by only `0.008` on average. Exact word matching cannot distinguish between "knows a related tool" and "meets every mandatory requirement."

5. **Potential Implications:**  
   A TF-IDF + Cosine baseline will struggle on the `Potential Fit` vs `Good Fit` boundary. Our architecture must combine **semantic embeddings** (`all-MiniLM-L6-v2`) with **structured mandatory/preferred requirement verification**.

---

## Finding 2 — Resume Word Count Has Zero Predictive Signal, While JD Length Differs Across Classes

1. **Observation:**  
   Longer resumes do not receive higher suitability labels, whereas `Good Fit` pairs tend to have slightly longer job descriptions than `No Fit` or `Potential Fit` pairs.

2. **Supporting Statistical Evidence:**
   - **Resume Word Count (median):** `No Fit` = `608.0`, `Potential Fit` = `614.0`, `Good Fit` = `619.0` words  
     Kruskal-Wallis test: $H = 0.207$, $p = 0.9018$ (**not statistically significant**)
   - **Job Description Word Count (median):** `No Fit` = `308.0`, `Potential Fit` = `306.0`, `Good Fit` = `351.0` words  
     Kruskal-Wallis test: $H = 47.481$, $p = 4.89 \times 10^{-11}$ (statistically significant)

3. **Visualization:**  
   ![Text Lengths by Label](figures/02_text_lengths_by_label.png)

4. **Interpretation:**  
   Candidates cannot "write more words" to improve suitability, which is healthy. However, the JD-length difference (`351` vs `308` median words) likely reflects dataset construction artifacts (e.g., certain technical job categories having more detailed descriptions and higher match rates).

5. **Potential Implications:**  
   We should avoid relying on raw document length as a primary predictive feature, as it could act as a spurious proxy for job category rather than true candidate suitability.

---

## Finding 3 — 60.8% of Resumes Omit Explicit `"X Years"` Statements, and Regex Degree Presence Alone Is Uninformative

1. **Observation:**  
   A majority of resumes do not state total years of experience as an explicit `"N years"` phrase, and simple keyword detection of a degree (`Bachelor's`, `Master's`, etc.) shows no direct correlation with suitability.

2. **Supporting Statistical Evidence:**
   - **Resumes without explicit `"N years"` mention:** **60.8%** (`3,478 / 5,721` rows)
   - **JDs without explicit `"N years"` mention:** **32.1%**
   - **Degree keyword presence:** `56.7%` of resumes vs `77.5%` of JDs
   - **Chi-square test (`resume_has_degree` vs `label`):** $\chi^2 = 1.388$, $p = 0.4995$ (**not significant**)

3. **Visualization:**  
   ![Correlations and Resume Skew](figures/05_correlations_and_resume_skew.png)

4. **Interpretation:**  
   Candidates typically express experience through **employment date ranges** (e.g., `2019 – 2022`) rather than a summary sentence like `"4 years of experience"`. Likewise, having *any* degree is common across all three classes; what matters is whether the degree *field and level* match the JD's requirement.

5. **Potential Implications:**  
   1. Experience extraction must parse **date ranges** (while avoiding double-counting overlapping roles), not just `"X years"` regexes.  
   2. When neither explicit years nor parseable dates are found, the uncertainty engine must classify experience as **`UNKNOWN`** rather than assuming zero experience (`NOT_SATISFIED`).

---

## Finding 4 — Severe Resume-Level Repetition and `No Fit` Skew

1. **Observation:**  
   Resumes are heavily repeated across pairs, and a substantial subset of resumes never achieves a positive match in any pairing.

2. **Supporting Statistical Evidence:**
   - **Pairs per unique resume ($n = 459$ in train):** min `1`, median `7.0`, mean `12.46`, max `82`
   - **Pairs per unique JD ($n = 350$ in train):** min `1`, median `10.5`, mean `16.35`, max `82`
   - **Resumes with 100% `No Fit` across all pairings:** **92 / 459 (`20.0%`)**
   - **Median `Good Fit` rate per resume:** `0.182`

3. **Visualization:**  
   ![Class Distribution and Repetition](figures/01_class_and_repetition.png)

4. **Interpretation:**  
   Because 20% of resumes are labeled `No Fit` in every single pairing, any train/test split that allows the same resume in both sets lets a classifier memorize resume identity instead of learning resume–job alignment.

5. **Potential Implications:**  
   Our Phase 2 decision to use `StratifiedGroupKFold` grouped by `resume_hash` was essential. In addition, we should monitor per-resume error rates during model evaluation to ensure models generalize to unseen candidate profiles.

---

## Finding 5 — Cloud & DevOps Demand Outstrips Supply, While Modern AI Frameworks Are Sparse

1. **Observation:**  
   Job descriptions request Cloud and DevOps skills at 1.5×–2.3× the rate candidates list them, whereas general office/data skills (SQL, Excel) appear ~2× more often in resumes, and modern DL frameworks are rare.

2. **Supporting Statistical Evidence (Train Document Frequency %):**
   - **Demand > Supply:** `AWS` (`20.2%` JDs vs `13.6%` resumes), `Azure` (`10.0%` vs `7.4%`), `Docker` (`8.8%` vs `5.1%`), `Kubernetes` (`5.9%` vs `2.6%`), `React` (`6.4%` vs `3.0%`)
   - **Supply > Demand:** `SQL` (`47.4%` resumes vs `25.1%` JDs), `Excel` (`45.3%` vs `20.7%`), `Java` (`28.8%` vs `14.9%`), `Python` (`25.8%` vs `17.5%`)
   - **Sparse Modern ML:** `PyTorch` (`0.0%` resumes vs `0.6%` JDs), `TensorFlow` (`1.8%` vs `1.2%`), `scikit-learn` (`2.4%` vs `0.2%`)

3. **Visualization:**  
   ![Skill Supply vs Demand](figures/04_skill_supply_vs_demand.png)

4. **Interpretation:**  
   The primary dataset under-represents modern ML/cloud terminology (e.g., `PyTorch`, `Kubernetes`). Relying solely on supervised weights learned from this vocabulary would fail on modern AI/Cloud roles.

5. **Potential Implications:**  
   Combining **ESCO v1.2.0 + custom tech aliases** with **pretrained semantic embeddings (`all-MiniLM-L6-v2`)** and evaluating on **Role Radar** + our **challenge set** is critical for cross-domain generalization.
