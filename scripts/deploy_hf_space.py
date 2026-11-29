"""
Deploy Resume Engine to Hugging Face Spaces (Docker SDK).

Creates/updates a Hugging Face Space from the repository while injecting the
required YAML metadata header ONLY into the Space's staged `README.md` copy so
the GitHub repository README remains clean.

Usage:
    python scripts/deploy_hf_space.py --dry-run
    python scripts/deploy_hf_space.py --repo-id <hf-username>/resume-engine
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent

HF_SPACE_FRONTMATTER = """---
title: Resume Engine
emoji: 🧠
colorFrom: indigo
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Evidence-driven candidate-job suitability and uncertainty engine
---

"""

RUNTIME_MODEL_FILES = {
    ".gitkeep",
    "best_model.joblib",
    "feature_pipeline.joblib",
    "semantic_projector.joblib",
    "esco_taxonomy_cache.joblib",
}


def _ignore_pycache(_dir: str, names: Iterable[str]) -> list[str]:
    return [n for n in names if n == "__pycache__" or n.endswith((".pyc", ".pyo"))]


def build_space_staging_dir(stage_dir: Path) -> None:
    """Populate `stage_dir` with only the files required for the HF Docker Space."""
    for rel in ("Dockerfile", ".dockerignore", "requirements.txt", "requirements-train.txt", "LICENSE"):
        src = PROJECT_ROOT / rel
        if src.exists():
            shutil.copy2(src, stage_dir / rel)

    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    if readme_text.lstrip().startswith("---\n"):
        (stage_dir / "README.md").write_text(readme_text, encoding="utf-8")
    else:
        (stage_dir / "README.md").write_text(HF_SPACE_FRONTMATTER + readme_text, encoding="utf-8")

    for folder in (".streamlit", "app", "src"):
        src_dir = PROJECT_ROOT / folder
        if src_dir.exists():
            shutil.copytree(src_dir, stage_dir / folder, ignore=_ignore_pycache, dirs_exist_ok=True)

    models_dst = stage_dir / "models"
    models_dst.mkdir(parents=True, exist_ok=True)
    for fname in RUNTIME_MODEL_FILES:
        src_file = PROJECT_ROOT / "models" / fname
        if src_file.exists():
            shutil.copy2(src_file, models_dst / fname)


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy Resume Engine to Hugging Face Spaces (Docker SDK)")
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Target Space ID (<username>/<space-name>). Defaults to <authenticated-user>/resume-engine.",
    )
    parser.add_argument("--private", action="store_true", help="Create the Space as private.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the staged Space bundle in a temporary directory and print its contents without uploading.",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="resume_engine_hf_space_") as tmp:
        stage_path = Path(tmp)
        build_space_staging_dir(stage_path)

        staged_files = sorted(
            str(p.relative_to(stage_path)).replace("\\", "/")
            for p in stage_path.rglob("*")
            if p.is_file()
        )
        print(f"Staged {len(staged_files)} files for Hugging Face Docker Space:")
        for f in staged_files:
            print(f"  - {f}")

        if args.dry_run:
            print("\nDry run complete; nothing was uploaded.")
            return 0

        from huggingface_hub import HfApi, get_token

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN") or get_token()
        if not token:
            print(
                "\nNo Hugging Face credentials found.\n"
                "Set HF_TOKEN=<your_write_token> or run:\n"
                "  python -c \"from huggingface_hub import login; login()\"\n"
                "and re-run this script."
            )
            return 1

        api = HfApi(token=token)
        username = api.whoami()["name"]
        repo_id = args.repo_id or f"{username}/resume-engine"

        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="docker",
            private=args.private,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(stage_path),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy Resume Engine (full ML stack + ONNX MiniLM) to Docker Space",
        )
        print(f"\nDeployed! View build & live app at: https://huggingface.co/spaces/{repo_id}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
