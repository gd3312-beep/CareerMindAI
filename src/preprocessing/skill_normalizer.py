import logging
import re

logger = logging.getLogger(__name__)

SKILL_ALIASES: dict[str, str] = {
    "react.js": "react",
    "reactjs": "react",
    "node.js": "node",
    "nodejs": "node",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "aws": "amazon web services",
}


def normalize_skill(skill: str) -> str:
    value = skill.lower().strip()
    value = re.sub(r"\s+", " ", value)
    value = value.replace("_", " ").replace("-", " ")
    return SKILL_ALIASES.get(value, value)


def normalize_skills(skills: list[str]) -> list[str]:
    seen: set[str] = set()
    normalized: list[str] = []
    for skill in skills:
        value = normalize_skill(skill)
        if value and value not in seen:
            normalized.append(value)
            seen.add(value)
    return normalized


def compute_skill_overlap(candidate_skills: list[str], job_skills: list[str]) -> float:
    candidate_set = set(normalize_skills(candidate_skills))
    job_set = set(normalize_skills(job_skills))
    if not candidate_set and not job_set:
        return 0.0
    return len(candidate_set & job_set) / len(candidate_set | job_set)
