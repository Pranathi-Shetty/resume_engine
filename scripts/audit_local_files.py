"""
Resume Engine — Local Dataset File Audit
=======================================
Discovers CSV/JSON/Parquet files in data/raw/resume_job_fit,
inspects shape, missing values, duplicates, and unique counts,
and saves a structured summary to reports/dataset_audit.json.
"""

import json
import os
import pandas as pd

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATASET_PATH = "data/raw/resume_job_fit"
REPORT_PATH = "reports"
os.makedirs(REPORT_PATH, exist_ok=True)

# --------------------------------------------------
# 2. FIND DATA FILES
# --------------------------------------------------

print("\n========== DATASET FILE DISCOVERY ==========\n")

data_files = []

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.endswith((".csv", ".json", ".parquet")):
            full_path = os.path.join(root, file)
            data_files.append(full_path)
            print(full_path)

if not data_files:
    raise FileNotFoundError(f"No supported dataset files found in {DATASET_PATH}.")

# --------------------------------------------------
# 3. LOAD DATASET
# --------------------------------------------------

dataframes = {}

for file_path in data_files:
    print(f"\nLoading: {file_path}")
    try:
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path)
        elif file_path.endswith(".json"):
            df = pd.read_json(file_path)
        elif file_path.endswith(".parquet"):
            df = pd.read_parquet(file_path)

        dataframes[file_path] = df
        print("Shape:", df.shape)
        print("Columns:", list(df.columns))
    except Exception as error:
        print("Could not load:", error)

if not dataframes:
    raise ValueError("No dataset file could be loaded.")

# --------------------------------------------------
# 4. INSPECT EACH DATAFRAME
# --------------------------------------------------

audit_results = {}

for file_path, df in dataframes.items():
    print("\n========================================")
    print("FILE:", file_path)
    print("========================================")

    print("\nDataset Shape:", df.shape)
    print("\nColumn Information:")
    df.info()

    print("\nFirst Five Records:")
    print(df.head())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:", df.duplicated().sum())

    print("\nUnique Values:")
    print(df.nunique())

    audit_results[file_path.replace("\\", "/")] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "missing_values": {
            key: int(value)
            for key, value in df.isnull().sum().items()
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_values": {
            key: int(value)
            for key, value in df.nunique().items()
        },
    }

# --------------------------------------------------
# 5. SAVE AUDIT REPORT
# --------------------------------------------------

report_file = os.path.join(REPORT_PATH, "dataset_audit.json")

with open(report_file, "w", encoding="utf-8") as file:
    json.dump(audit_results, file, indent=4)

print("\n========================================")
print("DATASET AUDIT COMPLETED")
print("========================================")
print("Report saved at:", report_file)
