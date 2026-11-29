"""
Resume Engine — Comprehensive 3-Source Dataset Audit
===================================================
Audits all three data sources:
  1. Resume-Job Description Fit (data/raw/resume_job_fit/)
  2. Role Radar (data/raw/role_radar/)
  3. ESCO v1.1.1 Taxonomy (data/external/esco/)

Outputs:
  - Console summary
  - reports/all_sources_audit.json
"""

import json
import os
import pandas as pd

REPORT_DIR = "reports"
os.makedirs(REPORT_DIR, exist_ok=True)


def audit_resume_job_fit(base_dir="data/raw/resume_job_fit"):
    print("\n" + "=" * 60)
    print("1. RESUME-JOB DESCRIPTION FIT")
    print("=" * 60)
    train_df = pd.read_csv(os.path.join(base_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(base_dir, "test.csv"))
    full_df = pd.concat([train_df, test_df], ignore_index=True)

    resume_overlap = len(
        set(train_df["resume_text"].dropna()) & set(test_df["resume_text"].dropna())
    )
    jd_overlap = len(
        set(train_df["job_description_text"].dropna())
        & set(test_df["job_description_text"].dropna())
    )

    result = {
        "downloaded": True,
        "provenance": "HuggingFace: cnamuangtoun/resume-job-description-fit",
        "license": "Not explicitly specified on dataset card (research/educational use)",
        "splits": {"train": len(train_df), "test": len(test_df), "total": len(full_df)},
        "columns": list(full_df.columns),
        "missing_values": {k: int(v) for k, v in full_df.isnull().sum().items()},
        "full_row_duplicates": int(full_df.duplicated().sum()),
        "unique_resumes": int(full_df["resume_text"].nunique()),
        "unique_job_descriptions": int(full_df["job_description_text"].nunique()),
        "cross_split_resume_overlap": resume_overlap,
        "cross_split_jd_overlap": jd_overlap,
        "label_distribution": {
            str(k): int(v) for k, v in full_df["label"].value_counts().items()
        },
        "suitability": (
            "Primary supervised training/evaluation dataset. "
            "Requires group-stratified split by resume_text hash due to 476 overlapping resumes."
        ),
    }
    print(f"  Rows: {result['splits']} | Unique resumes: {result['unique_resumes']} | Unique JDs: {result['unique_job_descriptions']}")
    print(f"  Missing: {result['missing_values']} | Full dupes: {result['full_row_duplicates']}")
    print(f"  Cross-split overlap -> resumes: {resume_overlap}, JDs: {jd_overlap}")
    print(f"  Labels: {result['label_distribution']}")
    return result


def load_json_records(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return pd.DataFrame(data)
    if isinstance(data, dict):
        first_val = next(iter(data.values()), None)
        if isinstance(first_val, dict) and all(isinstance(v, dict) for v in data.values()):
            return pd.DataFrame.from_dict(data, orient="index").reset_index()
        if isinstance(first_val, list):
            for k, v in data.items():
                if isinstance(v, list):
                    return pd.DataFrame(v)
        return pd.DataFrame([data])
    return pd.DataFrame()


def audit_role_radar(base_dir="data/raw/role_radar"):
    print("\n" + "=" * 60)
    print("2. ROLE RADAR (oksomu/role-radar-dataset)")
    print("=" * 60)
    json_files = [
        "scraped_jobs.json",
        "synthetic_profiles.json",
        "phase2_pairs.json",
        "phase2_labels.json",
        "phase3_pairs.json",
        "phase3_labels.json",
        "gold_labels.json",
        "benchmarks.json",
    ]
    files_info = {}
    for fn in json_files:
        fp = os.path.join(base_dir, fn)
        if not os.path.exists(fp):
            files_info[fn] = {"exists": False}
            print(f"  MISSING: {fn}")
            continue
        df = load_json_records(fp)
        # Convert unhashable columns (lists/dicts) to str before duplicated()/nunique()
        df_hashable = df.copy()
        for col in df_hashable.columns:
            if df_hashable[col].apply(lambda x: isinstance(x, (list, dict))).any():
                df_hashable[col] = df_hashable[col].astype(str)

        info = {
            "exists": True,
            "size_kb": round(os.path.getsize(fp) / 1024, 1),
            "rows": int(len(df)),
            "columns": list(df.columns),
            "missing_values": {k: int(v) for k, v in df.isnull().sum().items() if v > 0},
            "duplicate_rows": int(df_hashable.duplicated().sum()),
        }
        files_info[fn] = info
        print(f"  {fn:25s} | rows={info['rows']:6d} | cols={len(info['columns']):2d} | dupes={info['duplicate_rows']} | missing_cols={len(info['missing_values'])}")

    # Inspect label quality on phase3_labels.json and gold_labels.json if present
    label_stats = {}
    for lbl_file in ["phase3_labels.json", "gold_labels.json"]:
        fp = os.path.join(base_dir, lbl_file)
        if os.path.exists(fp):
            df_l = load_json_records(fp)
            num_cols = df_l.select_dtypes(include="number").columns
            if len(num_cols) > 0:
                label_stats[lbl_file] = {
                    col: {
                        "min": float(df_l[col].min()),
                        "max": float(df_l[col].max()),
                        "mean": round(float(df_l[col].mean()), 2),
                    }
                    for col in num_cols
                }

    result = {
        "downloaded": True,
        "provenance": "HuggingFace: oksomu/role-radar-dataset (India-focused jobs + synthetic/extracted profiles)",
        "license": "Apache-2.0",
        "files": files_info,
        "label_score_distributions": label_stats,
        "suitability": (
            "Secondary / cross-domain & gold evaluation resource. "
            "Contains 2,500 real JDs across 15 role families, 640 structured profiles, "
            "LLM-teacher-labeled pairs (not real hiring outcomes), and 108 human-reviewed gold pairs."
        ),
    }
    return result


def audit_esco(base_dir="data/external/esco"):
    print("\n" + "=" * 60)
    print("3. ESCO v1.2.0 TAXONOMY")
    print("=" * 60)
    csv_files = sorted(f for f in os.listdir(base_dir) if f.endswith(".csv"))
    files_info = {}
    for fn in csv_files:
        fp = os.path.join(base_dir, fn)
        df = pd.read_csv(fp, low_memory=False)
        missing = {k: int(v) for k, v in df.isnull().sum().items() if v > 0}
        dupes = int(df.duplicated().sum())
        files_info[fn] = {
            "size_kb": round(os.path.getsize(fp) / 1024, 1),
            "rows": int(len(df)),
            "columns": list(df.columns),
            "missing_values": missing,
            "duplicate_rows": dupes,
        }
        print(f"  {fn:32s} | rows={len(df):6d} | cols={len(df.columns):2d} | dupes={dupes}")

    # Specific check on skills_en.csv (v1.2.0) or skills.csv (v1.1.1)
    skills_fp = os.path.join(base_dir, "skills_en.csv")
    if not os.path.exists(skills_fp):
        skills_fp = os.path.join(base_dir, "skills.csv")
    skills_summary = {}
    if os.path.exists(skills_fp):
        sdf = pd.read_csv(skills_fp, low_memory=False)
        for type_col in ["SKILLTYPE", "skillType"]:
            if type_col in sdf.columns:
                skills_summary["skill_types"] = {
                    str(k): int(v) for k, v in sdf[type_col].value_counts(dropna=False).items()
                }
                break
        for alt_col in ["ALTLABELS", "altLabels"]:
            if alt_col in sdf.columns:
                skills_summary["rows_with_alt_labels"] = int(sdf[alt_col].notna().sum())
                break

    result = {
        "downloaded": True,
        "provenance": "European Commission ESCO v1.2.0 (official English CSVs via victoriano/future-of-work-data)",
        "license": "Commission Decision 2011/833/EU (free reuse with attribution; CC BY 4.0 equivalent)",
        "files": files_info,
        "skills_summary": skills_summary,
        "suitability": (
            "Authoritative skill & occupation ontology (skills_en.csv with altLabels, "
            "hierarchy, digitalSkillsCollection, and skill-skill / occupation-skill relations). "
            "Powers Phase 4 skill normalization, alias resolution, and transferable skill mapping."
        ),
    }
    return result


if __name__ == "__main__":
    full_audit = {
        "resume_job_description_fit": audit_resume_job_fit(),
        "role_radar": audit_role_radar(),
        "esco": audit_esco(),
    }
    out_path = os.path.join(REPORT_DIR, "all_sources_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_audit, f, indent=2)
    print(f"\nSaved full 3-source audit to: {out_path}")
