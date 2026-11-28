 ## RESUME_ENGINE - Intelligent Candidate–Job Suitability & Evidence Engine

> *Beyond Keywords. Towards Intelligent Matching.*

An evidence-driven, uncertainty-aware candidate intelligence platform that combines NLP, supervised ML, semantic skill understanding and explicit requirement verification to produce explainable and reliable candidate–job suitability assessments.

---

## Core Differentiators

| Feature | Description |
|---------|-------------|
| **Evidence-Grounded Intelligence** | Every competency claim is traced back to resume text |
| **Uncertainty-Aware Decisions** | Three-state verification (Satisfied / Not Satisfied / Unknown) with abstention |
| **Demonstrable Robustness** | Adversarial test suite: keyword stuffing, negation, unseen skills… |
| **Cross-Domain Generalization** | Semantic skill matching, not keyword lookup |
| **Actionable Improvements** | Counterfactual recommendations based on identified gaps |

---

## Quick Start

### Prerequisites

- Python 3.12+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/Pranathi-Shetty/resume_engine.git
cd resume_engine

# Create a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# Download spaCy English model
python -m spacy download en_core_web_sm
```

### Run the Application

```bash
streamlit run app/streamlit_app.py
```

### Run Tests

```bash
pytest tests/ -v --cov=src
```

### Use the Prediction API

```python
from src.models.predict import predict

result = predict(
    resume="Experienced Python developer with 3 years in ML...",
    job_description="Looking for a Senior ML Engineer with Python, TensorFlow..."
)

print(result["suitability"])           # "Partially Suitable"
print(result["matched_skills"])        # ["Python", "Machine Learning"]
print(result["missing_mandatory_requirements"])  # ["TensorFlow"]
```

---

## Project Structure

```
matchmind-ai/
├── data/                  # Datasets (raw, processed, external, challenge)
├── notebooks/             # Jupyter notebooks (EDA, experiments)
├── src/                   # Source code
│   ├── data/              # Data loading & preprocessing
│   ├── parsing/           # Resume & job description parsers
│   ├── nlp/               # Text processing, skill extraction, semantic matching
│   ├── features/          # Feature engineering pipeline
│   ├── models/            # ML models (baseline, training, evaluation, prediction)
│   ├── intelligence/      # Evidence, verification, uncertainty, explanation engines
│   └── utils/             # Shared utilities
├── app/                   # Streamlit web application
├── models/                # Serialized trained models
├── reports/               # Findings, error analysis, figures
├── tests/                 # Pytest test suite
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

---

## Technology Stack

| Category | Technologies |
|----------|-------------|
| Language | Python 3.12 |
| NLP | spaCy, PyMuPDF, RapidFuzz |
| Semantic | Sentence Transformers (all-MiniLM-L6-v2) |
| ML | Scikit-learn |
| Explainability | SHAP |
| App | Streamlit |
| Testing | Pytest |
| Tracking | MLflow |

---

## Dataset

Primary training data: [Resume–Job Description Fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (HuggingFace)

See [`reports/dataset_audit.md`](reports/dataset_audit.md) for full audit.

---

## Status

🚧 **Under active development** — Phase 1 in progress.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## AI Usage Disclosure

This project was developed with AI assistance for code generation, architecture review, and documentation. All generated code was reviewed, tested, and validated by the developer. AI was not used as the primary prediction mechanism within the system itself.
