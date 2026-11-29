"""
Resume Engine — Reproducible Public Dataset Downloader
=====================================================
Downloads all three public data sources from their verified origins into
`data/raw/` and `data/external/esco/` so the full training pipeline can be
reproduced cleanly from a fresh GitHub clone.

Sources:
  1. Resume-Job Description Fit: HuggingFace `cnamuangtoun/resume-job-description-fit`
  2. Role Radar: HuggingFace `oksomu/role-radar-dataset` (Apache-2.0)
  3. ESCO v1.2.0: GitHub `victoriano/future-of-work-data` (Commission Decision 2011/833/EU)

Run:
  python scripts/download_datasets.py
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from huggingface_hub import hf_hub_download

from src.utils.helpers import EXTERNAL_DATA_DIR, RAW_DATA_DIR, ensure_directory, get_logger

logger = get_logger(__name__)

ESCO_BASE_URL = (
    "https://raw.githubusercontent.com/victoriano/future-of-work-data/main/data/raw/esco/1.2.0"
)
ESCO_FILES = [
    "ISCOGroups_en.csv",
    "broaderRelationsOccPillar_en.csv",
    "broaderRelationsSkillPillar_en.csv",
    "digitalSkillsCollection_en.csv",
    "occupationSkillRelations_en.csv",
    "occupations_en.csv",
    "skillGroups_en.csv",
    "skillSkillRelations_en.csv",
    "skillsHierarchy_en.csv",
    "skills_en.csv",
]

ROLE_RADAR_FILES = [
    "scraped_jobs.json",
    "synthetic_profiles.json",
    "phase2_pairs.json",
    "phase2_labels.json",
    "phase3_pairs.json",
    "phase3_labels.json",
    "gold_labels.json",
    "benchmarks.json",
]


def download_hf_dataset_files(repo_id: str, filenames: list[str], dest_dir: Path) -> None:
    ensure_directory(dest_dir)
    for fn in filenames:
        out_path = dest_dir / fn
        if out_path.exists() and out_path.stat().st_size > 0:
            logger.info(f"Already exists, skipping: {out_path}")
            continue
        cached = hf_hub_download(repo_id=repo_id, filename=fn, repo_type="dataset")
        shutil.copyfile(cached, out_path)
        logger.info(f"Downloaded {repo_id}/{fn} -> {out_path}")


def download_esco_files(dest_dir: Path) -> None:
    ensure_directory(dest_dir)
    for fn in ESCO_FILES:
        out_path = dest_dir / fn
        if out_path.exists() and out_path.stat().st_size > 0:
            logger.info(f"Already exists, skipping: {out_path}")
            continue
        url = f"{ESCO_BASE_URL}/{fn}"
        urllib.request.urlretrieve(url, out_path)
        logger.info(f"Downloaded ESCO v1.2.0 {fn} -> {out_path}")


def main() -> None:
    download_hf_dataset_files(
        "cnamuangtoun/resume-job-description-fit",
        ["train.csv", "test.csv"],
        RAW_DATA_DIR / "resume_job_fit",
    )
    download_hf_dataset_files(
        "oksomu/role-radar-dataset",
        ROLE_RADAR_FILES,
        RAW_DATA_DIR / "role_radar",
    )
    download_esco_files(EXTERNAL_DATA_DIR / "esco")
    logger.info("All public datasets are ready.")


if __name__ == "__main__":
    main()
