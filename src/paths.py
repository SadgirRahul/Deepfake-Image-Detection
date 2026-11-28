"""
Project paths resolved relative to the repository, overridable by env vars.

Nothing in the codebase should hardcode machine-specific absolute paths;
import the defaults from here instead.

Environment variables:
    DATASET_DIR  Dataset root (default: <repo>/Dataset)
    MODEL_PATH   Trained weights file (default: <repo>/models/best_model.pth)
    MODELS_DIR   Where training saves checkpoints (default: <repo>/models)
    RESULTS_DIR  Where evaluation plots are written (default: <repo>/results)
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_path(name, default):
    value = os.getenv(name)
    return str(Path(value).expanduser().resolve()) if value else str(default)


DEFAULT_DATA_DIR = _env_path("DATASET_DIR", PROJECT_ROOT / "Dataset")
DEFAULT_MODELS_DIR = _env_path("MODELS_DIR", PROJECT_ROOT / "models")
DEFAULT_MODEL_PATH = _env_path("MODEL_PATH", Path(DEFAULT_MODELS_DIR) / "best_model.pth")
DEFAULT_RESULTS_DIR = _env_path("RESULTS_DIR", PROJECT_ROOT / "results")


def results_path(*parts):
    """Return a path inside the results directory."""
    return os.path.join(DEFAULT_RESULTS_DIR, *parts)
