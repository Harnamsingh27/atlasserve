from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "outputs" / "atlas.db"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "outputs" / "reranker"
DEFAULT_SAVED_MODEL_DIR = PROJECT_ROOT / "outputs" / "saved_model"

CHUNK_SIZE_WORDS = 120
CHUNK_OVERLAP_WORDS = 25
DEFAULT_TOP_K = 5
LOW_CONFIDENCE_THRESHOLD = 0.35

