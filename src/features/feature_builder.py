import logging
from dataclasses import dataclass

from src.preprocessing.skill_normalizer import compute_skill_overlap, normalize_skills
from src.retrieval.bm25 import tokenize

logger = logging.getLogger(__name__)


@dataclass
class CandidateJobFeatures:
    bm25_score: float = 0.0
    dense_similarity: float = 0.0
    skill_jaccard: float = 0.0
    skill_overlap_count: int = 0
    missing_required_skills: int = 0
    experience_years_gap: float = 0.0
    title_similarity: float = 0.0
    education_match: float = 0.0

    def to_list(self) -> list[float]:
        return [
            self.bm25_score,
            self.dense_similarity,
            self.skill_jaccard,
            float(self.skill_overlap_count),
            float(self.missing_required_skills),
            self.experience_years_gap,
            self.title_similarity,
            self.education_match,
        ]


def _token_overlap(left: str, right: str) -> float:
    left_tokens = set(tokenize(left))
    right_tokens = set(tokenize(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _education_match(candidate_education: str, job_text: str) -> float:
    text = f"{candidate_education} {job_text}".lower()
    if "phd" in text or "doctor" in text:
        return 1.0 if "phd" in candidate_education.lower() else 0.4
    if "master" in text or "ms " in text:
        return 1.0 if "master" in candidate_education.lower() or "ms" in candidate_education.lower() else 0.6
    if "bachelor" in text or "bs " in text:
        return 1.0 if candidate_education else 0.0
    return 0.5 if candidate_education else 0.0


def build_features(
    candidate: dict,
    job: dict,
    bm25_score: float = 0.0,
    dense_similarity: float = 0.0,
) -> CandidateJobFeatures:
    candidate_skills = normalize_skills(candidate.get("skills", []))
    job_skills = normalize_skills(job.get("required_skills", []))
    overlap = set(candidate_skills) & set(job_skills)
    missing = set(job_skills) - set(candidate_skills)

    return CandidateJobFeatures(
        bm25_score=bm25_score,
        dense_similarity=dense_similarity,
        skill_jaccard=compute_skill_overlap(candidate_skills, job_skills),
        skill_overlap_count=len(overlap),
        missing_required_skills=len(missing),
        experience_years_gap=float(candidate.get("experience_years", 0.0))
        - float(job.get("experience_required", 0.0)),
        title_similarity=_token_overlap(candidate.get("text", ""), job.get("title", "")),
        education_match=_education_match(candidate.get("education", ""), job.get("description", "")),
    )


def build_feature_matrix(candidates: list[dict], job: dict, scores: dict[int, tuple[float, float]]) -> list[list[float]]:
    rows: list[list[float]] = []
    for idx, candidate in enumerate(candidates):
        bm25_score, dense_score = scores.get(idx, (0.0, 0.0))
        rows.append(build_features(candidate, job, bm25_score, dense_score).to_list())
    return rows
