# ============================================================
# CIEE — Shared Utilities
# ============================================================
# Common helper functions used across all modules.
# Keep this lean — module-specific logic stays in its own file.
# ============================================================

import os
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Any, Optional


# ---- Project Paths ----

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
CHALLENGE_DATA_DIR = DATA_DIR / "challenge"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


# ---- Logging Setup ----

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Create a consistently formatted logger.

    Args:
        name: Logger name — typically __name__ of the calling module.
        level: Logging level (default INFO).

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ---- File I/O ----

def ensure_directory(path: Path) -> Path:
    """Create directory (and parents) if it doesn't exist. Returns the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Any, filepath: Path) -> None:
    """Write a JSON-serializable object to file with pretty formatting."""
    ensure_directory(filepath.parent)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def load_json(filepath: Path) -> Any:
    """Read a JSON file and return the parsed object."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


# ---- Text Utilities ----

def clean_whitespace(text: str) -> str:
    """
    Normalize whitespace: collapse multiple spaces/newlines into single space,
    strip leading/trailing whitespace.
    """
    if not text:
        return ""
    return " ".join(text.split())


def truncate_text(text: str, max_length: int = 200, suffix: str = "...") -> str:
    """Truncate text to max_length characters, appending suffix if truncated."""
    if not text or len(text) <= max_length:
        return text or ""
    return text[: max_length - len(suffix)] + suffix


# ---- Validation ----

def validate_non_empty_string(value: str, field_name: str) -> str:
    """
    Ensure a string is non-empty after stripping whitespace.

    Args:
        value: The string to validate.
        field_name: Name of the field (for error messages).

    Returns:
        The stripped string.

    Raises:
        ValueError: If the string is empty or only whitespace.
    """
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} cannot be empty")
    return stripped


# ---- Timing ----

def timestamp_now() -> str:
    """Return current UTC timestamp as ISO 8601 string."""
    return datetime.utcnow().isoformat() + "Z"
