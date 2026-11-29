# Resume Engine — Intelligent Candidate–Job Suitability & Evidence Engine
"""
Top-level package.
Beyond Keywords. Towards Intelligent Matching.
"""

__version__ = "0.1.0"
__project__ = "Resume Engine"
__description__ = "Intelligent Candidate-Job Suitability & Evidence Engine"

from src.models.predict import predict

__all__ = ["predict"]
