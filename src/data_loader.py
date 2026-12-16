"""
Data loader.
Loads candidates, job descriptions, and relevance labels from data/raw/.
"""

import csv
import json
import logging
from collections import defaultdict
from pathlib import Path

from src.constants import RAW_DATA_DIR

logger = logging.getLogger(__name__)


def load_candidates(path: Path | None = None) -> list[dict]:
    """Load candidate profiles from JSON."""
    path = path or RAW_DATA_DIR / "candidates.json"
    with open(path) as f:
        candidates = json.load(f)
    logger.info("loaded %d candidates from %s", len(candidates), path.name)
    return candidates


def load_jobs(path: Path | None = None) -> list[dict]:
    """Load job descriptions from JSON."""
    path = path or RAW_DATA_DIR / "jobs.json"
    with open(path) as f:
        jobs = json.load(f)
    logger.info("loaded %d jobs from %s", len(jobs), path.name)
    return jobs


def load_relevance_labels(path: Path | None = None) -> dict[str, dict[str, int]]:
    """
    Load relevance labels from CSV.

    Returns:
        Nested dict: {job_id: {candidate_id: relevance_score}}
    """
    path = path or RAW_DATA_DIR / "relevance_labels.csv"
    labels: dict[str, dict[str, int]] = defaultdict(dict)
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels[row["job_id"]][row["candidate_id"]] = int(row["relevance"])
    logger.info("loaded relevance labels for %d jobs from %s", len(labels), path.name)
    return dict(labels)
