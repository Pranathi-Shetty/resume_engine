"""
MATCHMIND AI — Skill Taxonomy (ESCO v1.2.0 + Custom Tech Dictionary)
=====================================================================
Provides:
  - Canonical skill normalization (aliases like 'sklearn' -> 'scikit-learn')
  - ESCO v1.2.0 skill & altLabel lookup (13,939 skills)
  - Related-but-non-equivalent skill graph (e.g., PyTorch <-> TensorFlow)
  - Graceful handling of unseen skills
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

from src.utils.helpers import EXTERNAL_DATA_DIR, get_logger

logger = get_logger(__name__)

# ---- Extensible Custom Tech & Domain Alias Dictionary ----
# Maps lowercase alias -> Canonical Skill Name
CUSTOM_SKILL_ALIASES: Dict[str, str] = {
    # Python & Data Science / ML
    "python": "Python",
    "py": "Python",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "nlp": "Natural Language Processing",
    "natural language processing": "Natural Language Processing",
    "cv": "Computer Vision",
    "computer vision": "Computer Vision",
    "tensorflow": "TensorFlow",
    "tf": "TensorFlow",
    "tfx": "TensorFlow",
    "pytorch": "PyTorch",
    "torch": "PyTorch",
    "pandas": "pandas",
    "numpy": "NumPy",
    "scipy": "SciPy",
    "matplotlib": "Matplotlib",
    "seaborn": "Seaborn",
    "shap": "SHAP",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "huggingface": "Hugging Face",
    "hugging face": "Hugging Face",
    "transformers": "Hugging Face Transformers",
    "llm": "Large Language Models",
    "llms": "Large Language Models",
    "langchain": "LangChain",
    "spacy": "spaCy",
    # Web / Backend / Frontend
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "spring boot": "Spring Boot",
    "springboot": "Spring Boot",
    "java": "Java",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "golang": "Go",
    "rust": "Rust",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful": "REST APIs",
    "graphql": "GraphQL",
    "streamlit": "Streamlit",
    # Databases & Data Engineering
    "sql": "SQL",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "apache spark": "Apache Spark",
    "airflow": "Apache Airflow",
    "kafka": "Apache Kafka",
    "snowflake": "Snowflake",
    "etl": "ETL",
    # Cloud & DevOps
    "aws": "AWS",
    "amazon web services": "AWS",
    "ec2": "AWS",
    "eks": "AWS",
    "s3": "AWS",
    "azure": "Microsoft Azure",
    "microsoft azure": "Microsoft Azure",
    "gcp": "Google Cloud Platform",
    "google cloud": "Google Cloud Platform",
    "docker": "Docker",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "terraform": "Terraform",
    "ci/cd": "CI/CD",
    "git": "Git",
    "linux": "Linux",
    # Analytics & BI
    "excel": "Microsoft Excel",
    "ms excel": "Microsoft Excel",
    "tableau": "Tableau",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    # Embedded & Cybersecurity
    "freertos": "FreeRTOS",
    "rtos": "RTOS",
    "zephyr": "Zephyr RTOS",
    "stm32": "STM32",
    "spi": "SPI",
    "i2c": "I2C",
    "can bus": "CAN Bus",
    "jtag": "JTAG",
    "siem": "SIEM",
    "cissp": "CISSP",
    "onnx": "ONNX",
}

# ---- Related (Transferable, Non-Equivalent) Skill Clusters ----
# Skills in the same cluster are related, NOT identical.
RELATED_SKILL_CLUSTERS: List[Set[str]] = [
    {"PyTorch", "TensorFlow", "XGBoost", "LightGBM", "scikit-learn"},
    {"AWS", "Microsoft Azure", "Google Cloud Platform"},
    {"Docker", "Kubernetes"},
    {"PostgreSQL", "MySQL", "MongoDB", "SQL"},
    {"React", "Next.js", "JavaScript", "TypeScript"},
    {"FastAPI", "Django", "Flask", "Spring Boot", "Node.js"},
    {"Apache Spark", "Apache Airflow", "Apache Kafka", "Snowflake"},
    {"Tableau", "Power BI", "Microsoft Excel"},
    {"FreeRTOS", "Zephyr RTOS", "RTOS"},
]


class SkillTaxonomy:
    """
    Unified skill knowledge base combining ESCO v1.2.0 + custom tech aliases
    and transferable skill relationships.
    """

    def __init__(self, esco_dir: Optional[Path] = None, load_esco: bool = True) -> None:
        self.alias_to_canonical: Dict[str, str] = dict(CUSTOM_SKILL_ALIASES)
        self.canonical_skills: Set[str] = set(CUSTOM_SKILL_ALIASES.values())
        self.esco_loaded: bool = False
        self.related_map: Dict[str, Set[str]] = {}

        for cluster in RELATED_SKILL_CLUSTERS:
            for skill in cluster:
                self.related_map.setdefault(skill, set()).update(cluster - {skill})

        if load_esco:
            self._load_esco(esco_dir or (EXTERNAL_DATA_DIR / "esco"))

    def _load_esco(self, esco_dir: Path) -> None:
        skills_path = esco_dir / "skills_en.csv"
        if not skills_path.exists():
            logger.warning(f"ESCO skills_en.csv not found at {skills_path}; using custom taxonomy only.")
            return

        df = pd.read_csv(skills_path, usecols=["preferredLabel", "altLabels"], low_memory=False)
        for _, row in df.iterrows():
            pref = str(row["preferredLabel"]).strip()
            if not pref or pref == "nan":
                continue
            pref_lower = pref.lower()
            # Keep custom canonical casing if already defined
            canonical = self.alias_to_canonical.get(pref_lower, pref)
            self.canonical_skills.add(canonical)
            self.alias_to_canonical.setdefault(pref_lower, canonical)

            alts = row.get("altLabels")
            if isinstance(alts, str) and alts.strip():
                for alt in alts.split("\n"):
                    alt_clean = alt.strip().lower()
                    if len(alt_clean) >= 2:
                        self.alias_to_canonical.setdefault(alt_clean, canonical)

        self.esco_loaded = True
        logger.info(
            f"SkillTaxonomy ready: {len(self.canonical_skills)} canonical skills, "
            f"{len(self.alias_to_canonical)} total aliases (ESCO loaded={self.esco_loaded})"
        )

    def normalize(self, raw_skill: str) -> Tuple[str, bool]:
        """
        Normalize a skill string to its canonical name.

        Returns:
            (canonical_name, is_known_in_taxonomy)
        """
        cleaned = re.sub(r"\s+", " ", str(raw_skill).strip())
        if not cleaned:
            return "", False
        key = cleaned.lower()
        if key in self.alias_to_canonical:
            return self.alias_to_canonical[key], True
        return cleaned, False

    def are_related(self, skill_a: str, skill_b: str) -> bool:
        """Return True if two distinct skills belong to the same transferable cluster."""
        ca, _ = self.normalize(skill_a)
        cb, _ = self.normalize(skill_b)
        if ca == cb:
            return False
        return cb in self.related_map.get(ca, set())

    def get_related_skills(self, skill: str) -> List[str]:
        """Return sorted list of related (non-equivalent) skills."""
        canonical, _ = self.normalize(skill)
        return sorted(self.related_map.get(canonical, set()))


@lru_cache(maxsize=1)
def get_taxonomy() -> SkillTaxonomy:
    """Return cached singleton SkillTaxonomy instance."""
    return SkillTaxonomy()
