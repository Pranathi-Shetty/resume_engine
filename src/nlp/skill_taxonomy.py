"""
Resume Engine — Skill Taxonomy (ESCO v1.2.0 + Custom Tech Dictionary)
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

import joblib
import pandas as pd

from src.utils.helpers import EXTERNAL_DATA_DIR, MODELS_DIR, ensure_directory, get_logger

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
    # Modern DevOps / Data Platforms
    "ansible": "Ansible",
    "jenkins": "Jenkins",
    "github actions": "GitHub Actions",
    "gitlab ci": "GitLab CI",
    "prometheus": "Prometheus",
    "grafana": "Grafana",
    "databricks": "Databricks",
    "bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "dbt": "dbt",
    "jira": "Jira",
    "agile": "Agile",
    "scrum": "Scrum",
    "salesforce": "Salesforce",
    # Accounting & Finance
    "gaap": "GAAP",
    "ifrs": "IFRS",
    "general ledger": "General Ledger",
    "accounts payable": "Accounts Payable",
    "accounts receivable": "Accounts Receivable",
    "tax accounting": "Tax Accounting",
    "tax compliance": "Tax Compliance",
    "financial reporting": "Financial Reporting",
    "financial modeling": "Financial Modeling",
    "fp&a": "FP&A",
    "financial planning and analysis": "FP&A",
    "budgeting": "Budgeting",
    "forecasting": "Financial Forecasting",
    "financial forecasting": "Financial Forecasting",
    "cost accounting": "Cost Accounting",
    "internal audit": "Internal Audit",
    "variance analysis": "Variance Analysis",
    "balance sheet": "Balance Sheet Analysis",
    "profit and loss": "P&L Management",
    "p&l": "P&L Management",
    "treasury": "Treasury Management",
    "credit analysis": "Credit Analysis",
    "risk management": "Risk Management",
    "underwriting": "Underwriting",
    "kyc": "KYC",
    "aml": "Anti-Money Laundering",
    "auditing": "Auditing",
    "bookkeeping": "Bookkeeping",
    "quickbooks": "QuickBooks",
    "account reconciliation": "Account Reconciliation",
    # Marketing, Sales & Product
    "digital marketing": "Digital Marketing",
    "seo": "SEO",
    "sem": "SEM",
    "content marketing": "Content Marketing",
    "social media marketing": "Social Media Marketing",
    "email marketing": "Email Marketing",
    "google analytics": "Google Analytics",
    "hubspot": "HubSpot",
    "crm": "CRM",
    "lead generation": "Lead Generation",
    "account management": "Account Management",
    "business development": "Business Development",
    "b2b sales": "B2B Sales",
    "contract negotiation": "Contract Negotiation",
    "client relationship management": "Client Relationship Management",
    "market research": "Market Research",
    "product management": "Product Management",
    "go-to-market": "Go-To-Market Strategy",
    # HR, Operations, Supply Chain & Management
    "talent acquisition": "Talent Acquisition",
    "recruiting": "Recruiting",
    "onboarding": "Employee Onboarding",
    "performance management": "Performance Management",
    "employee relations": "Employee Relations",
    "hris": "HRIS",
    "workday": "Workday",
    "supply chain management": "Supply Chain Management",
    "procurement": "Procurement",
    "inventory management": "Inventory Management",
    "logistics": "Logistics",
    "vendor management": "Vendor Management",
    "lean six sigma": "Lean Six Sigma",
    "six sigma": "Six Sigma",
    "quality assurance": "Quality Assurance",
    "standard operating procedures": "Standard Operating Procedures",
    "project management": "Project Management",
    "program management": "Program Management",
    "stakeholder management": "Stakeholder Management",
    "change management": "Change Management",
    "people management": "People Management",
    "cross-functional collaboration": "Cross-Functional Collaboration",
    "strategic planning": "Strategic Planning",
    "regulatory compliance": "Regulatory Compliance",
    "data analysis": "Data Analysis",
    "data analytics": "Data Analysis",
    # Electrical / Mechanical / CAD
    "autocad": "AutoCAD",
    "solidworks": "SolidWorks",
    "matlab": "MATLAB",
    "simulink": "Simulink",
    "vhdl": "VHDL",
    "verilog": "Verilog",
    "pcb design": "PCB Design",
    "plc": "PLC",
    "scada": "SCADA",
    "labview": "LabVIEW",
    "ansys": "ANSYS",
    "catia": "CATIA",
    "power electronics": "Power Electronics",
    # Clinical / Healthcare / Regulatory
    "clinical trials": "Clinical Trials",
    "clinical research": "Clinical Research",
    "patient care": "Patient Care",
    "hipaa": "HIPAA",
    "fda compliance": "FDA Compliance",
    "immunoassay": "Immunoassay",
    "molecular testing": "Molecular Diagnostics",
}

# Broad umbrella/boilerplate ESCO labels excluded from automatic phrase extraction
_ESCO_EXTRACT_STOPWORDS: Set[str] = {
    "english", "french", "german", "spanish", "italian", "portuguese", "chinese",
    "energy", "design", "safety", "sales", "office", "health", "media", "audit",
    "budget", "taxes", "music", "writing", "reading", "drama", "sports", "history",
    "ethics", "physics", "biology", "chemistry", "childbirth", "lactation",
    "pregnancy", "philosophy", "protein", "livestock", "communication",
    "computer science", "software engineering", "information technology",
    "database", "mathematics",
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
    {"GAAP", "IFRS", "Financial Reporting", "General Ledger"},
    {"FP&A", "Budgeting", "Financial Forecasting", "Variance Analysis"},
    {"SEO", "SEM", "Digital Marketing", "Content Marketing"},
    {"HubSpot", "Salesforce", "CRM"},
    {"Supply Chain Management", "Procurement", "Logistics", "Inventory Management"},
    {"Project Management", "Program Management", "Agile", "Scrum"},
]


class SkillTaxonomy:
    """
    Unified skill knowledge base combining ESCO v1.2.0 + custom tech aliases
    and transferable skill relationships.
    """

    def __init__(self, esco_dir: Optional[Path] = None, load_esco: bool = True) -> None:
        self.alias_to_canonical: Dict[str, str] = dict(CUSTOM_SKILL_ALIASES)
        self.canonical_skills: Set[str] = set(CUSTOM_SKILL_ALIASES.values())
        self.esco_extract_map: Dict[str, str] = {}
        self.esco_loaded: bool = False
        self.related_map: Dict[str, Set[str]] = {}

        for cluster in RELATED_SKILL_CLUSTERS:
            for skill in cluster:
                self.related_map.setdefault(skill, set()).update(cluster - {skill})

        if load_esco:
            self._load_esco(esco_dir or (EXTERNAL_DATA_DIR / "esco"))

    def _load_esco(self, esco_dir: Path) -> None:
        skills_path = esco_dir / "skills_en.csv"
        cache_path = MODELS_DIR / "esco_taxonomy_cache.joblib"
        csv_mtime = skills_path.stat().st_mtime if skills_path.exists() else None

        if cache_path.exists():
            try:
                cached = joblib.load(cache_path)
                # Load prebuilt ESCO cache if source matches OR when running inference from a cloned repo without raw CSVs
                if cached.get("version") == 3 and (csv_mtime is None or cached.get("mtime") == csv_mtime):
                    self.canonical_skills = set(cached["canonical_skills"])
                    self.alias_to_canonical = dict(cached["alias_to_canonical"])
                    # Always overlay latest curated custom aliases
                    self.alias_to_canonical.update(CUSTOM_SKILL_ALIASES)
                    self.canonical_skills.update(CUSTOM_SKILL_ALIASES.values())
                    self.esco_extract_map = cached.get("esco_extract_map", {})
                    self.esco_loaded = True
                    logger.info(
                        f"SkillTaxonomy loaded from cache: {len(self.canonical_skills)} canonical skills, "
                        f"{len(self.alias_to_canonical)} total aliases, "
                        f"{len(self.esco_extract_map)} ESCO extract terms"
                    )
                    return
            except Exception:
                pass

        if not skills_path.exists():
            logger.warning(f"ESCO skills_en.csv not found at {skills_path} and no valid cache; using custom taxonomy only.")
            return

        df = pd.read_csv(
            skills_path,
            usecols=["preferredLabel", "altLabels", "skillType"],
            low_memory=False,
        )
        for pref, alts, stype in zip(df["preferredLabel"], df["altLabels"], df["skillType"]):
            pref_str = str(pref).strip()
            if not pref_str or pref_str == "nan":
                continue
            pref_lower = re.sub(r"\s+", " ", pref_str.lower())
            canonical = self.alias_to_canonical.get(pref_lower, pref_str)
            self.canonical_skills.add(canonical)
            self.alias_to_canonical.setdefault(pref_lower, canonical)

            # Index high-precision ESCO knowledge labels for multi-domain extraction
            if str(stype).strip() == "knowledge" and pref_lower not in _ESCO_EXTRACT_STOPWORDS:
                words = pref_lower.split()
                if (len(words) in (2, 3, 4) and len(pref_lower) >= 8) or (
                    len(words) == 1
                    and len(pref_lower) >= 6
                    and re.match(r"^[a-z][a-z\-\+#\.]+$", pref_lower)
                ):
                    self.esco_extract_map.setdefault(pref_lower, canonical)

            if isinstance(alts, str) and alts.strip():
                for alt in alts.split("\n"):
                    alt_clean = alt.strip().lower()
                    if len(alt_clean) >= 2:
                        self.alias_to_canonical.setdefault(alt_clean, canonical)

        self.esco_loaded = True
        try:
            ensure_directory(cache_path.parent)
            joblib.dump(
                {
                    "version": 3,
                    "mtime": csv_mtime,
                    "canonical_skills": self.canonical_skills,
                    "alias_to_canonical": self.alias_to_canonical,
                    "esco_extract_map": self.esco_extract_map,
                },
                cache_path,
                compress=0,
            )
        except Exception:
            pass
        logger.info(
            f"SkillTaxonomy ready: {len(self.canonical_skills)} canonical skills, "
            f"{len(self.alias_to_canonical)} total aliases, "
            f"{len(self.esco_extract_map)} ESCO extract terms (ESCO loaded={self.esco_loaded})"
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
