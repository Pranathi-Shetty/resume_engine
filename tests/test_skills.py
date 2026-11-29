"""
Resume Engine — Phase 5 NLP & Skill Intelligence Tests
=====================================================
Validates ESCO v1.2.0 taxonomy loading, alias normalization,
related-vs-identical skill distinction, negation detection,
context tagging, keyword-stuffing detection, and semantic matching.
"""

from src.nlp.semantic_matcher import SemanticMatcher
from src.nlp.skill_extractor import detect_keyword_stuffing, extract_skills_from_text
from src.nlp.skill_taxonomy import SkillTaxonomy
from src.nlp.text_processor import lemmatize_text, split_sentences


def test_text_processor_sentences_and_lemmas():
    text = "Built ML pipelines.\nDeployed models using FastAPI."
    sents = split_sentences(text)
    assert len(sents) == 2
    lemmas = lemmatize_text("Developing predictive models")
    assert "develop" in lemmas or "developing" in lemmas


def test_taxonomy_esco_and_aliases():
    tax = SkillTaxonomy(load_esco=True)
    assert tax.esco_loaded is True
    assert len(tax.canonical_skills) > 13000

    assert tax.normalize("sklearn") == ("scikit-learn", True)
    assert tax.normalize("ReactJS") == ("React", True)
    assert tax.normalize("k8s") == ("Kubernetes", True)
    assert tax.normalize("Postgres") == ("PostgreSQL", True)

    # Unseen skill handled gracefully
    assert tax.normalize("QuantumFooBar99") == ("QuantumFooBar99", False)


def test_related_skills_not_marked_exact():
    tax = SkillTaxonomy(load_esco=False)
    assert tax.are_related("PyTorch", "TensorFlow") is True
    assert tax.are_related("PyTorch", "PyTorch") is False
    assert tax.are_related("Docker", "Kubernetes") is True
    assert tax.are_related("Python", "Cooking") is False


def test_negation_and_context_detection():
    resume = (
        "Backend Engineer with 4 years in Java.\n"
        "No experience with Python or TensorFlow.\n"
        "Academic Capstone Project: Trained a CNN using PyTorch.\n"
        "Organized Python reptile exhibit for community science fair."
    )
    extracted = extract_skills_from_text(resume, enable_fuzzy=False)

    assert "Java" in extracted
    assert extracted["Java"].negated is False
    assert extracted["Java"].context_type == "production"

    assert "TensorFlow" in extracted
    assert extracted["TensorFlow"].negated is True
    assert extracted["TensorFlow"].confidence == 0.0

    assert "PyTorch" in extracted
    assert extracted["PyTorch"].context_type == "academic_only"


def test_unrelated_python_context_flagged():
    resume = "Organized Python reptile exhibit for community science fair."
    extracted = extract_skills_from_text(resume, enable_fuzzy=False)
    assert "Python" in extracted
    assert extracted["Python"].context_type == "unrelated"
    assert extracted["Python"].confidence < 0.3


def test_keyword_stuffing_detected():
    stuffed = "Skills: Python Python Python TensorFlow TensorFlow TensorFlow AWS Docker Kubernetes Spark"
    extracted = extract_skills_from_text(stuffed, sections={"skills": stuffed}, enable_fuzzy=False)
    is_stuffed, terms = detect_keyword_stuffing(extracted)
    assert is_stuffed is True
    assert "Python" in terms


def test_semantic_matcher_ranks_relevant_sentence():
    matcher = SemanticMatcher(use_embeddings=True)
    sents = [
        "Managed retail store inventory and staff schedules.",
        "Built and deployed REST APIs for ML models using FastAPI and Docker.",
    ]
    ranked = matcher.rank_evidence_sentences("Model deployment experience", sents, top_k=1, min_score=0.1)
    assert len(ranked) == 1
    assert "FastAPI" in ranked[0][0]


def test_multidomain_non_tech_esco_extraction():
    acct_text = (
        "Senior Tax Accountant with accounting expertise in GAAP, IFRS, general ledger reconciliation, "
        "accounts payable, and financial reporting."
    )
    acct_skills = extract_skills_from_text(acct_text, enable_fuzzy=False)
    assert "GAAP" in acct_skills
    assert "Financial Reporting" in acct_skills
    assert "General Ledger" in acct_skills
    assert "Accounts Payable" in acct_skills
    assert "accounting" in {k.lower() for k in acct_skills}

    elec_text = (
        "Electrical Engineer specializing in power electronics, control systems, MATLAB, and SolidWorks."
    )
    elec_skills = extract_skills_from_text(elec_text, enable_fuzzy=False)
    assert "Power Electronics" in elec_skills
    assert "MATLAB" in elec_skills
    assert "control systems" in {k.lower() for k in elec_skills}

    biz_text = (
        "Operations & Marketing Manager leading FP&A budgeting, SEO, CRM via HubSpot, "
        "supply chain management, procurement, and stakeholder management."
    )
    biz_skills = extract_skills_from_text(biz_text, enable_fuzzy=False)
    for expected in ["FP&A", "Budgeting", "SEO", "CRM", "HubSpot", "Supply Chain Management", "Procurement", "Stakeholder Management"]:
        assert expected in biz_skills


def test_taxonomy_loads_from_cache_without_raw_csv(tmp_path):
    # Simulates a fresh GitHub clone where raw data/external/esco/skills_en.csv is absent
    tax = SkillTaxonomy(esco_dir=tmp_path / "missing_esco", load_esco=True)
    assert tax.esco_loaded is True
    assert len(tax.canonical_skills) > 13000
    assert tax.normalize("sklearn") == ("scikit-learn", True)
