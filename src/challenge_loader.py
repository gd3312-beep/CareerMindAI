"""
Challenge data loader for the Redrob India Runs Data & AI Challenge.

Handles:
- candidates.jsonl (100K candidates, streamed line-by-line)
- sample_candidates.json (50 candidates for testing)
- job_description.docx (target JD)
"""

import json
import logging
from pathlib import Path

import docx

logger = logging.getLogger(__name__)

CHALLENGE_DIR = Path(__file__).parent.parent / "India_runs_data_and_ai_challenge"


def load_challenge_candidates(
    path: Path | None = None,
    limit: int | None = None,
) -> list[dict]:
    """
    Load candidates from the challenge dataset.

    For candidates.jsonl: streams line-by-line to handle 487MB file.
    For sample_candidates.json: loads all 50 at once.

    Args:
        path: Path to .jsonl or .json file. Defaults to candidates.jsonl.
        limit: If set, load only the first N candidates (for testing).

    Returns:
        List of raw candidate dicts matching the Redrob schema.
    """
    if path is None:
        path = CHALLENGE_DIR / "candidates.jsonl"

    candidates = []

    if path.suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                line = line.strip()
                if line:
                    candidates.append(json.loads(line))
    elif path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            candidates = data[:limit] if limit else data
        else:
            candidates = [data]
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    logger.info("loaded %d candidates from %s", len(candidates), path.name)
    return candidates


def load_job_description(path: Path | None = None) -> dict:
    """
    Extract job description from the challenge .docx file.

    Returns a structured dict with title, description, required_skills,
    preferred_skills, and experience_required.
    """
    if path is None:
        path = CHALLENGE_DIR / "job_description.docx"

    doc = docx.Document(str(path))
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    # Parse structure from the JD text
    jd = {
        "id": "redrob_jd",
        "title": "",
        "description": full_text,
        "required_skills": [],
        "preferred_skills": [],
        "experience_required": 0.0,
        "raw_text": full_text,
    }

    # Extract title (first substantial line)
    for p in doc.paragraphs:
        text = p.text.strip()
        if text and len(text) < 200:
            jd["title"] = text
            break

    # Extract skills from "Things you absolutely need" and "Things we'd like"
    sections = full_text.split("\n")
    in_required = False
    in_preferred = False

    for line in sections:
        line_lower = line.lower().strip()

        if "absolutely need" in line_lower or "things you absolutely need" in line_lower:
            in_required = True
            in_preferred = False
            continue
        elif "we'd like" in line_lower or "things we'd like" in line_lower:
            in_required = False
            in_preferred = True
            continue
        elif "we explicitly do not want" in line_lower or "things we explicitly" in line_lower:
            in_required = False
            in_preferred = False
            continue

        if in_required and line.strip():
            # Extract skill keywords from requirement descriptions
            skills = _extract_skills_from_line(line)
            jd["required_skills"].extend(skills)
        elif in_preferred and line.strip():
            skills = _extract_skills_from_line(line)
            jd["preferred_skills"].extend(skills)

    # Extract experience requirement
    import re
    exp_match = re.search(r"(\d+)\+?\s*(?:years?|yrs?)", full_text, re.IGNORECASE)
    if exp_match:
        jd["experience_required"] = float(exp_match.group(1))

    # Deduplicate
    jd["required_skills"] = list(dict.fromkeys(jd["required_skills"]))
    jd["preferred_skills"] = list(dict.fromkeys(jd["preferred_skills"]))

    logger.info("loaded JD: '%s' (%d required skills, %d preferred skills)",
                jd["title"][:60], len(jd["required_skills"]), len(jd["preferred_skills"]))

    return jd


def _extract_skills_from_line(line: str) -> list[str]:
    """Extract technical skill keywords from a JD line."""
    known_skills = {
        "python", "embeddings", "sentence-transformers", "openai", "bge", "e5",
        "vector database", "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
        "elasticsearch", "faiss", "ndcg", "mrr", "map", "a/b test",
        "llm", "lora", "qlora", "peft", "fine-tuning", "xgboost",
        "learning-to-rank", "neural ranking", "distributed systems",
        "nlp", "information retrieval", "semantic search", "rag",
        "transformers", "bert", "gpt", "retrieval", "ranking",
        "machine learning", "deep learning", "pytorch", "tensorflow",
    }

    found = []
    line_lower = line.lower()
    for skill in known_skills:
        if skill in line_lower:
            found.append(skill)
    return found


def load_sample_submission(path: Path | None = None) -> list[dict]:
    """Load the sample submission CSV for format reference."""
    import csv

    if path is None:
        path = CHALLENGE_DIR / "sample_submission.csv"

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)
