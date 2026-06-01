"""
Project-wide constants.
Values that stay fixed across experiments — paths, defaults, seeds.
"""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CONFIGS_DIR = PROJECT_ROOT / "configs"

# Defaults
TOP_K = 50
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RANDOM_SEED = 42

# Field names used across modules
CANDIDATE_FIELDS = ["name", "skills", "experience", "education", "summary"]
JOB_FIELDS = ["title", "required_skills", "description", "experience_required"]
