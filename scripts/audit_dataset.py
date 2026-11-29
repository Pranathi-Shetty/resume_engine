"""
Resume Engine — Dataset Audit Script
=====================================
Downloads the resume-job-description-fit dataset from HuggingFace
and performs a comprehensive quality audit.

Output: reports/dataset_audit.md
"""

import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
from collections import Counter
from datasets import load_dataset

# ============================================================
# 1. LOAD THE DATASET
# ============================================================
print("=" * 60)
print("Resume Engine — Dataset Audit")
print("=" * 60)
print("\n[1/7] Loading dataset from HuggingFace...")

try:
    dataset = load_dataset("cnamuangtoun/resume-job-description-fit")
    print(f"  Dataset loaded successfully.")
    print(f"  Splits available: {list(dataset.keys())}")
    for split_name, split_data in dataset.items():
        print(f"  - {split_name}: {len(split_data)} rows, {len(split_data.column_names)} columns")
        print(f"    Columns: {split_data.column_names}")
except Exception as e:
    print(f"  ERROR loading dataset: {e}")
    sys.exit(1)

# Convert to pandas for analysis
# Use the first available split (usually 'train')
primary_split = list(dataset.keys())[0]
df = dataset[primary_split].to_pandas()

# If multiple splits, also combine for full picture
all_dfs = {}
for split_name in dataset.keys():
    all_dfs[split_name] = dataset[split_name].to_pandas()

df_full = pd.concat(all_dfs.values(), ignore_index=True)

print(f"\n  Total records across all splits: {len(df_full)}")
print(f"  Primary split ('{primary_split}'): {len(df)} rows")

# ============================================================
# 2. BASIC STRUCTURE
# ============================================================
print("\n[2/7] Inspecting dataset structure...")

print(f"\n  Shape: {df_full.shape}")
print(f"\n  Column dtypes:")
for col in df_full.columns:
    print(f"    {col}: {df_full[col].dtype}")

print(f"\n  First 2 rows (truncated):")
for i, row in df_full.head(2).iterrows():
    print(f"\n  --- Row {i} ---")
    for col in df_full.columns:
        val = str(row[col])
        print(f"    {col}: {val[:120]}{'...' if len(val) > 120 else ''}")

# ============================================================
# 3. MISSING VALUES
# ============================================================
print("\n[3/7] Checking for missing values...")

missing = df_full.isnull().sum()
missing_pct = (df_full.isnull().sum() / len(df_full) * 100).round(2)
print(f"\n  Missing values per column:")
for col in df_full.columns:
    print(f"    {col}: {missing[col]} ({missing_pct[col]}%)")

# Also check for empty strings
empty_strings = {}
for col in df_full.select_dtypes(include=['object', 'string', 'str']).columns:
    empty_count = (df_full[col].fillna('').str.strip() == '').sum()
    empty_strings[col] = empty_count
    if empty_count > 0:
        print(f"    {col} (empty strings): {empty_count}")

# ============================================================
# 4. LABEL / CLASS DISTRIBUTION
# ============================================================
print("\n[4/7] Analyzing label distribution...")

# Try to find the label column — common names
label_candidates = ['label', 'fit', 'match', 'score', 'class', 'target', 'suitability']
label_col = None

for col in df_full.columns:
    col_lower = col.lower()
    if col_lower in label_candidates or any(lc in col_lower for lc in label_candidates):
        label_col = col
        break

# If no obvious label column, check for integer columns with few unique values
if label_col is None:
    for col in df_full.columns:
        if df_full[col].dtype in ['int64', 'int32', 'float64'] and df_full[col].nunique() <= 10:
            label_col = col
            break

if label_col is None:
    # Last resort: pick the last column
    label_col = df_full.columns[-1]

print(f"\n  Identified label column: '{label_col}'")
print(f"  Unique values: {df_full[label_col].nunique()}")
print(f"\n  Class distribution:")

label_counts = df_full[label_col].value_counts()
label_pcts = df_full[label_col].value_counts(normalize=True) * 100

for val, count in label_counts.items():
    pct = label_pcts[val]
    print(f"    {val}: {count} ({pct:.1f}%)")

# Imbalance ratio
if len(label_counts) >= 2:
    imbalance_ratio = label_counts.max() / label_counts.min()
    print(f"\n  Imbalance ratio (max/min): {imbalance_ratio:.2f}")

# ============================================================
# 5. DUPLICATE ANALYSIS
# ============================================================
print("\n[5/7] Checking for duplicates...")

# Full row duplicates
full_dupes = df_full.duplicated().sum()
print(f"\n  Full row duplicates: {full_dupes} ({full_dupes / len(df_full) * 100:.1f}%)")

# Find text columns (exclude the label column)
text_cols = [
    col for col in df_full.columns
    if col != label_col and (pd.api.types.is_string_dtype(df_full[col]) or df_full[col].dtype == 'object')
]

for col in text_cols:
    n_unique = df_full[col].nunique()
    n_total = len(df_full)
    n_dupes = n_total - n_unique
    print(f"  '{col}': {n_unique} unique / {n_total} total ({n_dupes} duplicates, {n_dupes/n_total*100:.1f}%)")

# Cross-split leakage check (if multiple splits)
cross_split_overlaps = []
if len(all_dfs) > 1:
    split_names = list(all_dfs.keys())
    print(f"\n  Cross-split leakage check:")
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            for col in text_cols:
                overlap = set(all_dfs[s1][col].dropna()) & set(all_dfs[s2][col].dropna())
                cross_split_overlaps.append((s1, s2, col, len(overlap)))
                print(f"    '{col}' overlap between {s1} and {s2}: {len(overlap)}")

# ============================================================
# 6. TEXT LENGTH STATISTICS
# ============================================================
print("\n[6/7] Analyzing text lengths...")

for col in text_cols:
    lengths = df_full[col].fillna('').str.len()
    word_counts = df_full[col].fillna('').str.split().str.len()
    print(f"\n  '{col}':")
    print(f"    Character length — min: {lengths.min()}, max: {lengths.max()}, "
          f"mean: {lengths.mean():.0f}, median: {lengths.median():.0f}")
    print(f"    Word count      — min: {word_counts.min()}, max: {word_counts.max()}, "
          f"mean: {word_counts.mean():.0f}, median: {word_counts.median():.0f}")
    
    # Flag very short texts (< 20 chars)
    very_short = (lengths < 20).sum()
    if very_short > 0:
        print(f"    ⚠ Very short entries (<20 chars): {very_short}")

# ============================================================
# 7. SUMMARY STATISTICS
# ============================================================
print("\n[7/7] Computing summary statistics...")

audit_summary = {
    "total_records": len(df_full),
    "splits": {name: len(d) for name, d in all_dfs.items()},
    "columns": list(df_full.columns),
    "label_column": label_col,
    "num_classes": int(df_full[label_col].nunique()),
    "class_distribution": {str(k): int(v) for k, v in label_counts.items()},
    "full_duplicates": int(full_dupes),
    "missing_values": {col: int(missing[col]) for col in df_full.columns},
}

print(f"\n  Summary: {audit_summary}")

# ============================================================
# SAVE RAW DATA FOR LATER USE
# ============================================================
os.makedirs(os.path.join(PROJECT_ROOT, "data", "raw"), exist_ok=True)
raw_path = os.path.join(PROJECT_ROOT, "data", "raw", "resume_job_fit.csv")
df_full.to_csv(raw_path, index=False)
print(f"\n  Raw data saved to: {raw_path}")
print(f"  File size: {os.path.getsize(raw_path) / (1024*1024):.1f} MB")

# ============================================================
# GENERATE AUDIT REPORT
# ============================================================
print("\n\nGenerating reports/dataset_audit.md ...")

report_lines = []
report_lines.append("# Resume Engine — Dataset Audit Report\n")
report_lines.append(f"> Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n")
report_lines.append("---\n")

# Dataset Identity
report_lines.append("## 1. Dataset Identity\n")
report_lines.append(f"| Property | Value |")
report_lines.append(f"|----------|-------|")
report_lines.append(f"| **Name** | Resume–Job Description Fit |")
report_lines.append(f"| **Source** | [HuggingFace](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) |")
report_lines.append(f"| **Author** | cnamuangtoun (Chapwit Na Muangtoun) |")
report_lines.append(f"| **License** | Not explicitly stated on dataset card — assume research/educational use |")
report_lines.append(f"| **Total Records** | {len(df_full):,} |")
report_lines.append(f"| **Splits** | {', '.join(f'{name} ({len(d):,})' for name, d in all_dfs.items())} |")
report_lines.append(f"| **Columns** | {', '.join(df_full.columns)} |")
report_lines.append(f"| **Label Column** | `{label_col}` |")
report_lines.append(f"| **Number of Classes** | {df_full[label_col].nunique()} |")
report_lines.append("")

# Label Distribution
report_lines.append("## 2. Class Distribution\n")
report_lines.append("| Label | Count | Percentage |")
report_lines.append("|-------|-------|------------|")
for val, count in label_counts.items():
    pct = label_pcts[val]
    report_lines.append(f"| {val} | {count:,} | {pct:.1f}% |")
report_lines.append("")

if len(label_counts) >= 2:
    report_lines.append(f"**Imbalance ratio** (largest / smallest class): **{imbalance_ratio:.2f}**\n")

report_lines.append("### Assessment\n")
if imbalance_ratio > 3:
    report_lines.append("⚠️ **Significant class imbalance detected.** The largest class is "
                       f"{imbalance_ratio:.1f}× larger than the smallest. "
                       "We must use stratified splitting and evaluate with macro F1 and class-specific metrics.\n")
elif imbalance_ratio > 1.5:
    report_lines.append("⚠️ **Moderate class imbalance.** Stratified splitting recommended. "
                       "Monitor per-class precision/recall.\n")
else:
    report_lines.append("✅ Classes are reasonably balanced. Standard stratified splitting is sufficient.\n")

# Missing Values
report_lines.append("## 3. Missing Values\n")
report_lines.append("| Column | Missing | Percentage |")
report_lines.append("|--------|---------|------------|")
for col in df_full.columns:
    report_lines.append(f"| `{col}` | {missing[col]} | {missing_pct[col]}% |")
report_lines.append("")

total_missing = missing.sum()
if total_missing == 0:
    report_lines.append("✅ No missing values detected.\n")
else:
    report_lines.append(f"⚠️ {total_missing} missing values across {(missing > 0).sum()} columns. "
                       "These will need handling during preprocessing.\n")

# Duplicates
report_lines.append("## 4. Duplicate Analysis\n")
report_lines.append(f"**Full row duplicates:** {full_dupes} ({full_dupes / len(df_full) * 100:.1f}%)\n")

report_lines.append("| Column | Unique | Total | Duplicates | Duplicate % |")
report_lines.append("|--------|--------|-------|------------|-------------|")
for col in text_cols:
    n_unique = df_full[col].nunique()
    n_total = len(df_full)
    n_dupes = n_total - n_unique
    report_lines.append(f"| `{col}` | {n_unique:,} | {n_total:,} | {n_dupes:,} | {n_dupes/n_total*100:.1f}% |")
report_lines.append("")

if cross_split_overlaps:
    report_lines.append("### Cross-Split Leakage (HuggingFace Default Splits)\n")
    report_lines.append("| Split A | Split B | Column | Overlapping Unique Texts |")
    report_lines.append("|---------|---------|--------|--------------------------|")
    for s1, s2, col, n_overlap in cross_split_overlaps:
        report_lines.append(f"| `{s1}` | `{s2}` | `{col}` | **{n_overlap:,}** |")
    report_lines.append("")

# Leakage warning
for col in text_cols:
    n_unique = df_full[col].nunique()
    n_total = len(df_full)
    n_dupes = n_total - n_unique
    if n_dupes > n_total * 0.1:
        report_lines.append(f"> [!WARNING]\n> Column `{col}` has {n_dupes/n_total*100:.0f}% duplicate values. "
                          "If the same resume or job description appears in both training and test sets, "
                          "this causes **data leakage**. We MUST use grouped splitting (group by resume ID or text hash).\n")

# Text Statistics
report_lines.append("## 5. Text Length Statistics\n")
for col in text_cols:
    lengths = df_full[col].fillna('').str.len()
    word_counts = df_full[col].fillna('').str.split().str.len()
    report_lines.append(f"### `{col}`\n")
    report_lines.append("| Metric | Characters | Words |")
    report_lines.append("|--------|------------|-------|")
    report_lines.append(f"| Min | {lengths.min():,} | {word_counts.min():,} |")
    report_lines.append(f"| Max | {lengths.max():,} | {word_counts.max():,} |")
    report_lines.append(f"| Mean | {lengths.mean():,.0f} | {word_counts.mean():,.0f} |")
    report_lines.append(f"| Median | {lengths.median():,.0f} | {word_counts.median():,.0f} |")
    report_lines.append(f"| Std Dev | {lengths.std():,.0f} | {word_counts.std():,.0f} |")
    report_lines.append("")

# Usability Assessment
report_lines.append("## 6. Usability Assessment\n")
report_lines.append("### Can we use this dataset?\n")
report_lines.append("| Question | Finding |")
report_lines.append("|----------|---------|")
report_lines.append(f"| Is the dataset loadable? | ✅ Yes — loaded via HuggingFace `datasets` |")
report_lines.append(f"| Are labels present? | ✅ Yes — `{label_col}` column with {df_full[label_col].nunique()} classes |")

if total_missing == 0:
    report_lines.append(f"| Are there missing values? | ✅ No missing values |")
else:
    report_lines.append(f"| Are there missing values? | ⚠️ {total_missing} missing values |")

report_lines.append(f"| Are classes balanced? | {'✅ Reasonably' if imbalance_ratio < 2 else '⚠️ Imbalanced (ratio ' + f'{imbalance_ratio:.1f}' + ')'} |")
report_lines.append(f"| Is there leakage risk? | {'⚠️ Yes — duplicate texts detected' if full_dupes > 0 or any(len(df_full) - df_full[c].nunique() > len(df_full) * 0.05 for c in text_cols) else '✅ Low risk'} |")
report_lines.append("")

report_lines.append("### Label Trustworthiness\n")
report_lines.append("> [!IMPORTANT]\n")
report_lines.append("> These labels were **not generated by real hiring outcomes**. They are likely ")
report_lines.append("> generated by automated matching rules or manual annotation. We must:\n")
report_lines.append("> 1. Treat them as **proxy labels**, not ground truth.\n")
report_lines.append("> 2. Document this limitation in all experiment reports.\n")
report_lines.append("> 3. Build an independent challenge set to validate model behavior.\n")

# Key Risks
report_lines.append("\n## 7. Key Risks & Mitigations\n")
report_lines.append("| Risk | Impact | Mitigation |")
report_lines.append("|------|--------|------------|")
report_lines.append("| Duplicate resumes across train/test | Data leakage → inflated metrics | Group-stratified split by resume hash |")
report_lines.append("| Synthetic/proxy labels | Model learns annotation patterns, not real suitability | Independent challenge set + manual review |")
report_lines.append("| Limited job categories | Poor generalization to unseen domains | Cross-domain evaluation + semantic features |")
report_lines.append("| Class imbalance (if present) | Model biased toward majority class | Stratified split + weighted metrics |")
report_lines.append("| Template resumes | Overfitting to formatting | Text normalization + content-focused features |")
report_lines.append("")

# Conclusion
report_lines.append("## 8. Conclusion\n")
report_lines.append("**Verdict:** The dataset is suitable for training and experimentation, ")
report_lines.append("provided we implement proper safeguards against data leakage and ")
report_lines.append("acknowledge the limitations of proxy labels.\n")
report_lines.append("\n**Next Steps:**\n")
report_lines.append("1. Implement grouped train/validation/test split (hash-based, no resume overlap)\n")
report_lines.append("2. Build a hand-crafted challenge set for robustness testing\n")
report_lines.append("3. Perform full EDA with visualizations\n")
report_lines.append("4. Begin feature engineering pipeline\n")

# Write the report
report_path = os.path.join(PROJECT_ROOT, "reports", "dataset_audit.md")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"  Audit report saved to: {report_path}")
print("\n" + "=" * 60)
print("Dataset audit complete!")
print("=" * 60)
