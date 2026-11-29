# Resume Engine — Unseen Job Description Generalization Audit

> **Frozen Release Audited:** `1676129` (`HistGradientBoosting` Hybrid, `98` features)  
> **Experiment Output Log:** [`reports/experiments/unseen_jd_ablation.json`](unseen_jd_ablation.json)  
> **Frozen Manifest:** [`reports/experiments/frozen_model_manifest.json`](frozen_model_manifest.json)

---

## 1. Problem Statement & Motivation

In `data/processed/test.csv` ($n = 1,136$ pairs), `StratifiedGroupKFold` grouped strictly by candidate (`resume_hash`) to eliminate candidate profile leakage (`0 / 87` resume overlap). However, an entity-overlap audit revealed that **`285 / 285` unique job descriptions (`100%` of `test.csv` rows)** also appeared in `train + val`, and `test.csv` had been evaluated iteratively during development.

When we checked 5-fold group CV strictly within development data (`train + val`, $n = 6,857$ pairs, `556` unique resumes, `351` unique JDs):
- **Resume-grouped 5-fold CV:** `0.7025 ± 0.0224` Macro F1 (`0.8776` ROC-AUC)
- **JD-grouped 5-fold CV:** `0.5174 ± 0.0353` Macro F1 (`0.7572` ROC-AUC)

Because the 98-feature model includes `24` `jd_pca_0..23` dimensions fitted on training JDs, we conducted controlled ablations (`E1`–`E4`) to test whether removing or reducing raw JD/document PCA features improves unseen-JD generalization without regressing unseen-resume generalization.

---

## 2. Leakage Risks Controlled in This Audit

Evaluating `E1`–`E4` on precomputed `hybrid_train.csv + hybrid_val.csv` would leak validation-fold information:
1. **`TfidfVectorizer` Leakage:** Precomputed `tfidf_cosine` used a TF-IDF vocabulary/IDF fitted on `train.csv` (which contains `306 / 351` dev JDs, overlapping across JD folds). **Control:** Fit `TfidfVectorizer` strictly inside each fold's training split (`train_fold`) and transform `val_fold`.
2. **Global PCA Leakage:** Precomputed `res_pca`, `jd_pca`, `diff_pca`, and `prod_pca` were projected using PCAs fitted globally on `train.csv`. **Control:** Fit `doc_pca`, `diff_pca`, and `prod_pca` strictly inside each fold's `train_fold` MiniLM embeddings (`val_fold` transformed only).
3. **Bipartite Cross-Entity Bias:** Because Dataset 1 pairs `556` resumes across `351` JDs, JD-grouped folds still share `resume_hash` entities across folds (where `20%` of resumes are 100% `No Fit`). **Control:** Run all four experiments (`E1`–`E4`) identically under **both** `jd_hash`-grouped 5-fold CV and `resume_hash`-grouped 5-fold CV (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`), while keeping `data/processed/test.csv` completely excluded.

---

## 3. Controlled Feature Ablations (`E1`–`E4`)

All experiments used identical folds, identical fold-fitted TF-IDF + PCA transforms, and fixed frozen hyperparameters (`HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=180, min_samples_leaf=40, l2_regularization=5.0, max_features=0.7, random_state=42)` with balanced sample weights):

- **E1 (`E1_full_98`, 98 features):** `18` structured + `24` `res_pca` + `24` `jd_pca` + `16` `diff_pca` + `16` `prod_pca`
- **E2 (`E2_no_jd_pca_74`, 74 features):** `18` structured + `24` `res_pca` + `0` `jd_pca` + `16` `diff_pca` + `16` `prod_pca`
- **E3 (`E3_red_jd_pca_80`, 80 features):** `18` structured + `24` `res_pca` + `6` `jd_pca` + `16` `diff_pca` + `16` `prod_pca`
- **E4 (`E4_inter_only_50`, 50 features):** `18` structured + `0` `res_pca` + `0` `jd_pca` + `16` `diff_pca` + `16` `prod_pca`

---

## 4. Results

### 4.1 Primary Audit — JD-Grouped 5-Fold CV (Unseen Job Descriptions)

| Experiment | Features | Macro F1 (Mean ± Std) | Accuracy (Mean ± Std) | ROC-AUC | Train Macro F1 | Train–Val Gap | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| **E1 (`E1_full_98`)** | 98 | `0.5305 ± 0.0220` | **`0.5893 ± 0.0228`** | 0.7556 | 0.9278 | 0.3973 | 82.9s |
| **E2 (`E2_no_jd_pca_74`)** | 74 | **`0.5418 ± 0.0383`** | `0.5876 ± 0.0288` | **0.7642** | 0.9240 | 0.3821 | 381.5s |
| **E3 (`E3_red_jd_pca_80`)** | 80 | `0.5385 ± 0.0363` | `0.5864 ± 0.0291` | 0.7581 | 0.9234 | 0.3848 | 76.7s |
| **E4 (`E4_inter_only_50`)** | 50 | `0.5250 ± 0.0343` | `0.5704 ± 0.0249` | 0.7530 | **0.8953** | **0.3703** | **37.3s** |

#### Out-of-Fold Per-Class Metrics (JD-Grouped CV)

| Experiment | `No Fit` (P / R / F1) | `Potential Fit` (P / R / F1) | `Good Fit` (P / R / F1) |
|---|---|---|---|
| **E1 (`full_98`)** | 0.7776 / 0.7442 / **0.7605** | 0.3948 / 0.5572 / 0.4621 | **0.4619** / 0.3116 / 0.3721 |
| **E2 (`no_jd_pca_74`)** | 0.7907 / 0.7052 / 0.7455 | 0.4026 / 0.5403 / 0.4614 | 0.4570 / **0.3996** / **0.4264** |
| **E3 (`red_jd_pca_80`)** | **0.7985** / 0.7072 / 0.7501 | **0.4039** / **0.5852** / **0.4780** | 0.4435 / 0.3460 / 0.3887 |
| **E4 (`inter_only_50`)** | 0.7799 / 0.6871 / 0.7305 | 0.3839 / 0.5216 / 0.4422 | 0.4386 / 0.3856 / 0.4104 |

### 4.2 Regression Guard — Resume-Grouped 5-Fold CV (Unseen Candidates)

| Experiment | Features | Macro F1 (Mean ± Std) | Accuracy (Mean ± Std) | ROC-AUC | Train Macro F1 | Train–Val Gap | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| **E1 (`E1_full_98`)** | 98 | **`0.7074 ± 0.0182`** | **`0.7180 ± 0.0210`** | **`0.8794`** | 0.9269 | **0.2195** | 192.4s |
| **E2 (`E2_no_jd_pca_74`)** | 74 | `0.6325 ± 0.0203` *(−0.0749)* | `0.6556 ± 0.0220` | 0.8314 | 0.9187 | 0.2862 | 97.6s |
| **E3 (`E3_red_jd_pca_80`)** | 80 | `0.6941 ± 0.0226` *(−0.0133)* | `0.7061 ± 0.0236` | 0.8713 | 0.9212 | 0.2272 | 110.0s |
| **E4 (`E4_inter_only_50`)** | 50 | `0.6427 ± 0.0270` *(−0.0647)* | `0.6606 ± 0.0263` | 0.8359 | 0.8949 | 0.2521 | **49.1s** |

#### Out-of-Fold Per-Class Metrics (Resume-Grouped CV)

| Experiment | `No Fit` (P / R / F1) | `Potential Fit` (P / R / F1) | `Good Fit` (P / R / F1) |
|---|---|---|---|
| **E1 (`full_98`)** | **0.8238** / 0.7008 / **0.7573** | **0.6187** / **0.6540** / **0.6358** | **0.6574** / **0.8162** / **0.7283** |
| **E2 (`no_jd_pca_74`)** | 0.7921 / 0.7011 / 0.7438 | 0.5183 / 0.5793 / 0.5471 | 0.5761 / 0.6406 / 0.6066 |
| **E3 (`red_jd_pca_80`)** | 0.8105 / **0.7022** / 0.7525 | 0.5921 / 0.6453 / 0.6175 | 0.6576 / 0.7742 / 0.7111 |
| **E4 (`inter_only_50`)** | 0.8083 / 0.6775 / 0.7371 | 0.5247 / 0.6138 / 0.5657 | 0.5834 / 0.6733 / 0.6251 |

---

## 5. Analysis & Final Model-Selection Decision

1. **Why JD-grouped CV drops vs. resume-grouped CV:** With only `351` unique JDs in Dataset 1 and overlapping `Potential Fit` vs. `Good Fit` proxy labels, JD-grouped CV reaches `0.53–0.54` Macro F1 (`0.756–0.764` ROC-AUC) regardless of whether raw JD PCA features are kept (`E1`), reduced (`E3`), removed (`E2`), or stripped alongside resume PCA (`E4`).
2. **Why `E2` and `E3` are rejected:**
   - Removing `jd_pca` (`E2`) yields only `+0.0113` Macro F1 on unseen-JD CV (well inside the `±0.038` fold std) and actually slightly lowers accuracy (`0.5893 → 0.5876`), **while causing a `-0.0749` Macro F1 and `-0.0480` ROC-AUC collapse on unseen-resume CV**.
   - Reducing `jd_pca` (`E3`) yields `+0.0080` on unseen-JD CV (`±0.036`) while regressing unseen-resume CV by `-0.0133` Macro F1 (`-0.0081` AUC).
   - Removing all raw document PCA (`E4`) worsens **both** JD-grouped (`0.5250`) and resume-grouped (`0.6427`) Macro F1.
3. **Final Decision:** **Retain the frozen `E1_full_98` model (`best_model.joblib` in `frozen_model_manifest.json`)**. Neither removing nor reducing raw JD PCA provides a statistically defensible unseen-JD improvement sufficient to justify sacrificing unseen-candidate performance.

---

## 6. Limitations

- Dataset 1 has only `351` unique job descriptions (`643` resumes), creating a structural ceiling on cross-JD generalization for dense tree models without a larger multi-thousand-JD training corpus.
- In production, the deterministic mandatory-requirement verifier and uncertainty/abstention engine mitigate unseen-JD model error by gating unmet mandatory criteria and flagging low-margin predictions (`top_prob < 0.50` or `margin < 0.15`) for human review.
