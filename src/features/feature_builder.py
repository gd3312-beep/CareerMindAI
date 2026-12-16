"""
Feature engineering for candidate-job matching.

Builds feature vectors from candidate profiles and job descriptions.
Supports both simple format (8 features) and Redrob challenge format (42 features).
"""

import logging
import re
from dataclasses import dataclass, field

from src.preprocessing.skill_normalizer import (
    compute_skill_overlap,
    compute_semantic_skill_overlap,
    normalize_skills,
)
from src.retrieval.bm25 import tokenize

logger = logging.getLogger(__name__)

# Proficiency level weights for scoring
PROFICIENCY_WEIGHTS = {
    "expert": 1.0,
    "advanced": 0.75,
    "intermediate": 0.5,
    "beginner": 0.25,
}

# ── Keyword sets for text-based feature extraction ───────────────────

LEADERSHIP_KEYWORDS = {
    "led", "managed", "mentored", "architected", "owned", "founded",
    "spearheaded", "directed", "supervised", "coordinated", "built",
    "designed", "established", "launched", "drove", "oversaw",
}

PRODUCTION_KEYWORDS = {
    "distributed", "microservices", "kubernetes", "production", "ci/cd",
    "monitoring", "observability", "deployment", "scaling", "load balancing",
    "high availability", "ha", "fault tolerance", "sla", "devops",
    "infrastructure", "containerized", "docker", "helm",
}

SCALE_KEYWORDS = {
    "million", "billion", "10m", "100m", "1m", "scale", "scaled",
    "high throughput", "low latency", "latency", "throughput",
    "requests per second", "rps", "qps", "concurrent",
}

AI_DOMAIN_KEYWORDS = {
    "rag", "retrieval augmented", "llm", "large language model",
    "transformers", "transformer", "agents", "agent", "embeddings",
    "embedding", "rlhf", "fine tuning", "fine-tuning", "finetuning",
    "prompt engineering", "prompt", "gpt", "bert", "attention",
    "diffusion", "generative ai", "gen ai", "foundation model",
    "vector search", "semantic search", "neural search",
}

STARTUP_KEYWORDS = {
    "startup", "start-up", "founding", "founder", "0 to 1", "0-1",
    "zero to one", "early stage", "seed", "series a", "greenfield",
}

OWNERSHIP_KEYWORDS = {
    "ownership", "end-to-end", "e2e", "full stack", "lead",
    "principal", "staff", "autonomous", "independently",
}

SENIORITY_MAP = {
    "intern": 0.1, "junior": 0.2, "associate": 0.3,
    "mid": 0.4, "senior": 0.6, "staff": 0.8,
    "principal": 0.9, "lead": 0.8, "head": 0.9,
    "director": 0.95, "vp": 1.0, "cto": 1.0, "ceo": 1.0,
    "manager": 0.6, "architect": 0.8, "fellow": 1.0,
}

# Quantified achievement patterns
QUANT_PATTERNS = [
    re.compile(r"\b\d+[%x]\b", re.IGNORECASE),                    # 30%, 10x
    re.compile(r"\b\d+\s*(?:million|billion|M|B|K)\b", re.IGNORECASE),  # 10M, 5 billion
    re.compile(r"\breduced\s+\w*\s*\d+", re.IGNORECASE),          # reduced latency 70%
    re.compile(r"\bincreased\s+\w*\s*\d+", re.IGNORECASE),        # increased revenue 30%
    re.compile(r"\bscaled\s+to\s+\d+", re.IGNORECASE),            # scaled to 10M
    re.compile(r"\bimproved\s+\w*\s*\d+", re.IGNORECASE),         # improved accuracy 15%
    re.compile(r"\b\d+\s*users?\b", re.IGNORECASE),               # 10M users
]

# Title domain categories
TITLE_DOMAINS = {
    "ai_ml": {"ai", "ml", "machine learning", "deep learning", "data scientist",
              "nlp", "computer vision", "research", "applied scientist"},
    "engineering": {"software engineer", "backend", "frontend", "full stack",
                    "devops", "sre", "platform", "infrastructure"},
    "data": {"data engineer", "data analyst", "analytics", "bi",
             "data architect", "etl"},
    "management": {"project manager", "product manager", "program manager",
                   "scrum master", "agile"},
    "non_tech": {"hr", "accountant", "marketing", "sales", "operations",
                 "customer support", "business analyst", "mechanical",
                 "civil engineer"},
}


@dataclass
class CandidateJobFeatures:
    """Core 8 features for simple format."""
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


@dataclass
class RedrobFeatures:
    """Extended 42 features for Redrob challenge format."""
    # Retrieval scores (2)
    bm25_score: float = 0.0
    dense_similarity: float = 0.0

    # Skill match (7)
    skill_jaccard: float = 0.0
    skill_overlap_count: int = 0
    missing_required_skills: int = 0
    skill_proficiency_score: float = 0.0
    skill_endorsement_score: float = 0.0
    semantic_skill_overlap: float = 0.0
    preferred_skill_jaccard: float = 0.0

    # Experience & career (6)
    experience_years_gap: float = 0.0
    title_similarity: float = 0.0
    education_match: float = 0.0
    education_tier: float = 0.0
    career_stability: float = 0.0
    career_progression: float = 0.0

    # Title domain match (3)
    exact_title_match: float = 0.0
    title_domain_match: float = 0.0
    seniority_level: float = 0.0

    # Resume quality (3)
    has_quantified_achievements: float = 0.0
    resume_length_score: float = 0.0
    keyword_density: float = 0.0

    # Domain relevance (4)
    leadership_score: float = 0.0
    production_score: float = 0.0
    ai_domain_score: float = 0.0
    scale_score: float = 0.0

    # JD context features (2)
    startup_match: float = 0.0
    ownership_match: float = 0.0

    # Behavioral signals (11)
    profile_completeness: float = 0.0
    days_since_active: float = 0.0
    open_to_work: float = 0.0
    recruiter_response_rate: float = 0.0
    response_time_norm: float = 0.0
    notice_period_days: float = 0.0
    github_activity: float = 0.0
    interview_completion_rate: float = 0.0
    offer_acceptance_rate: float = 0.0
    verification_score: float = 0.0
    saved_by_recruiters: float = 0.0

    # Composite (2)
    overall_match_confidence: float = 0.0
    red_flag_count: float = 0.0

    def to_list(self) -> list[float]:
        return [
            # Retrieval (2)
            self.bm25_score,
            self.dense_similarity,
            # Skills (7)
            self.skill_jaccard,
            float(self.skill_overlap_count),
            float(self.missing_required_skills),
            self.skill_proficiency_score,
            self.skill_endorsement_score,
            self.semantic_skill_overlap,
            self.preferred_skill_jaccard,
            # Career (6)
            self.experience_years_gap,
            self.title_similarity,
            self.education_match,
            self.education_tier,
            self.career_stability,
            self.career_progression,
            # Title (3)
            self.exact_title_match,
            self.title_domain_match,
            self.seniority_level,
            # Resume quality (3)
            self.has_quantified_achievements,
            self.resume_length_score,
            self.keyword_density,
            # Domain (4)
            self.leadership_score,
            self.production_score,
            self.ai_domain_score,
            self.scale_score,
            # JD context (2)
            self.startup_match,
            self.ownership_match,
            # Behavioral (11)
            self.profile_completeness,
            self.days_since_active,
            self.open_to_work,
            self.recruiter_response_rate,
            self.response_time_norm,
            self.notice_period_days,
            self.github_activity,
            self.interview_completion_rate,
            self.offer_acceptance_rate,
            self.verification_score,
            self.saved_by_recruiters,
            # Composite (2)
            self.overall_match_confidence,
            self.red_flag_count,
        ]


# ── Helpers ──────────────────────────────────────────────────────────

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


def _count_keywords(text: str, keywords: set[str]) -> int:
    """Count how many keywords from the set appear in the text."""
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def _keyword_ratio(text: str, keywords: set[str]) -> float:
    """Fraction of keywords found in text."""
    if not keywords:
        return 0.0
    return _count_keywords(text, keywords) / len(keywords)


def _detect_seniority(title: str) -> float:
    """Parse seniority level from a job title."""
    title_lower = title.lower()
    best = 0.4  # default: mid-level
    for keyword, level in SENIORITY_MAP.items():
        if keyword in title_lower:
            best = max(best, level)
    return best


def _get_title_domain(title: str) -> str | None:
    """Map a title to its domain category."""
    title_lower = title.lower()
    for domain, keywords in TITLE_DOMAINS.items():
        for kw in keywords:
            if kw in title_lower:
                return domain
    return None


def _count_quantified_achievements(text: str) -> int:
    """Count quantified achievement patterns in resume text."""
    count = 0
    for pattern in QUANT_PATTERNS:
        count += len(pattern.findall(text))
    return count


def _career_progression_score(candidate: dict) -> float:
    """Estimate career progression from job history if available."""
    titles = candidate.get("previous_titles", [])
    if not titles:
        # Infer from current title
        return _detect_seniority(candidate.get("current_title", ""))

    # Check if titles show upward movement
    levels = [_detect_seniority(t) for t in titles]
    if len(levels) >= 2:
        # Positive progression = later titles have higher seniority
        progression = levels[-1] - levels[0]
        return min(max(progression + 0.5, 0.0), 1.0)  # normalize to 0-1
    return 0.5


# ── Simple format feature builder ────────────────────────────────────

def build_features(
    candidate: dict,
    job: dict,
    bm25_score: float = 0.0,
    dense_similarity: float = 0.0,
) -> CandidateJobFeatures:
    """Build 8-feature vector for simple format candidates."""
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
    """Build feature matrix for simple format candidates."""
    rows: list[list[float]] = []
    for idx, candidate in enumerate(candidates):
        bm25_score, dense_score = scores.get(idx, (0.0, 0.0))
        rows.append(build_features(candidate, job, bm25_score, dense_score).to_list())
    return rows


# ── Redrob challenge feature builder ─────────────────────────────────

def build_redrob_features(
    candidate: dict,
    job: dict,
    bm25_score: float = 0.0,
    dense_similarity: float = 0.0,
) -> RedrobFeatures:
    """
    Build 42-feature vector for Redrob challenge candidates.

    Uses the full candidate schema including skill proficiency/endorsements,
    career metadata, education tiers, behavioral signals, text-based domain
    detection, and semantic skill clustering.
    """
    # ── Skill matching ───────────────────────────────────────────
    candidate_skills = normalize_skills(candidate.get("skills", []))
    job_skills = normalize_skills(job.get("required_skills", []))
    preferred_skills = normalize_skills(job.get("preferred_skills", []))
    all_job_skills = list(dict.fromkeys(job_skills + preferred_skills))

    overlap = set(candidate_skills) & set(job_skills)
    missing = set(job_skills) - set(candidate_skills)

    # Proficiency-weighted skill score
    proficiencies = candidate.get("skill_proficiencies", {})
    endorsements = candidate.get("skill_endorsements", {})

    proficiency_score = 0.0
    endorsement_score = 0.0
    for skill in overlap:
        for orig_skill in candidate.get("skills", []):
            if orig_skill.lower().strip() in skill or skill in orig_skill.lower().strip():
                prof = proficiencies.get(orig_skill, "intermediate")
                proficiency_score += PROFICIENCY_WEIGHTS.get(prof, 0.5)
                endorsement_score += min(endorsements.get(orig_skill, 0) / 50.0, 1.0)
                break

    if overlap:
        proficiency_score /= max(len(job_skills), 1)
        endorsement_score /= max(len(job_skills), 1)

    # Semantic skill overlap (with cluster-based partial credit)
    sem_jaccard, _, _ = compute_semantic_skill_overlap(
        candidate.get("skills", []), job.get("required_skills", [])
    )

    # Preferred skill Jaccard
    pref_jaccard = compute_skill_overlap(candidate_skills, preferred_skills) if preferred_skills else 0.0

    # ── Career & education ───────────────────────────────────────
    avg_tenure = candidate.get("avg_tenure_months", 24)
    career_stability = min(avg_tenure / 36.0, 1.0)

    career_prog = _career_progression_score(candidate)

    edu_tier = candidate.get("education_tier", 5)
    edu_tier_norm = max(0.0, 1.0 - ((edu_tier - 1) / 4.0))

    # ── Title domain match (fixes Project Manager #2 bug) ────────
    candidate_title = candidate.get("current_title", "")
    job_title = job.get("title", "")

    candidate_domain = _get_title_domain(candidate_title)
    job_domain = _get_title_domain(job_title)

    exact_title_match = 1.0 if _token_overlap(candidate_title, job_title) > 0.3 else 0.0
    title_domain_match = 1.0 if (candidate_domain and candidate_domain == job_domain) else 0.0

    # Penalize non-tech and management candidates for tech jobs
    if job_domain in ("ai_ml", "engineering", "data"):
        if candidate_domain == "non_tech":
            title_domain_match = -1.0
        elif candidate_domain == "management":
            title_domain_match = -0.7  # lighter than non_tech, but still a clear mismatch

    seniority = _detect_seniority(candidate_title)

    # ── Resume text analysis ─────────────────────────────────────
    resume_text = candidate.get("text", "")
    job_description = job.get("description", "")

    # Quantified achievements
    quant_count = _count_quantified_achievements(resume_text)
    has_quant = min(quant_count / 3.0, 1.0)

    # Resume length score (normalized, penalize very short)
    text_len = len(resume_text)
    if text_len < 100:
        resume_len_score = 0.2
    elif text_len < 300:
        resume_len_score = 0.5
    elif text_len < 1000:
        resume_len_score = 0.8
    else:
        resume_len_score = 1.0

    # Keyword density: how many JD keywords appear in resume
    jd_tokens = set(tokenize(job_description))
    resume_tokens = set(tokenize(resume_text))
    keyword_density = len(jd_tokens & resume_tokens) / max(len(jd_tokens), 1)

    # ── Domain relevance ─────────────────────────────────────────
    leadership = _keyword_ratio(resume_text, LEADERSHIP_KEYWORDS)
    production = _keyword_ratio(resume_text, PRODUCTION_KEYWORDS)
    ai_domain = _keyword_ratio(resume_text, AI_DOMAIN_KEYWORDS)
    scale = _keyword_ratio(resume_text, SCALE_KEYWORDS)

    # ── JD context features ──────────────────────────────────────
    jd_has_startup = _count_keywords(job_description, STARTUP_KEYWORDS) > 0
    jd_has_ownership = _count_keywords(job_description, OWNERSHIP_KEYWORDS) > 0

    startup_match = 0.0
    if jd_has_startup:
        startup_match = _keyword_ratio(resume_text, STARTUP_KEYWORDS)

    ownership_match = 0.0
    if jd_has_ownership:
        ownership_match = _keyword_ratio(resume_text, OWNERSHIP_KEYWORDS)

    # ── Behavioral signals ───────────────────────────────────────
    signals = candidate.get("signals", {})

    response_time = signals.get("avg_response_time_hours", 999)
    response_time_norm = max(0.0, 1.0 - (response_time / 168.0))

    github = signals.get("github_activity", -1)
    github_norm = max(0.0, github / 100.0) if github >= 0 else 0.0

    offer_rate = signals.get("offer_acceptance_rate", -1)
    offer_norm = offer_rate if offer_rate >= 0 else 0.5

    verification = (
        signals.get("verified_email", 0.0) +
        signals.get("verified_phone", 0.0) +
        signals.get("linkedin_connected", 0.0)
    ) / 3.0

    days_active = signals.get("days_since_active", 365)
    days_active_norm = max(0.0, 1.0 - (days_active / 365.0))

    # ── Composite features ───────────────────────────────────────
    # Match confidence: weighted combination of key signals
    confidence = (
        0.30 * sem_jaccard +
        0.20 * title_domain_match * (title_domain_match > 0) +
        0.15 * min(dense_similarity, 1.0) +
        0.10 * career_stability +
        0.10 * ai_domain +
        0.10 * github_norm +
        0.05 * has_quant
    )

    # Red flags
    red_flags = 0
    if title_domain_match < 0:  # non-tech for tech job
        red_flags += 2
    if len(missing) > len(job_skills) * 0.8:  # missing >80% of required skills
        red_flags += 2
    if candidate.get("experience_years", 0) < float(job.get("experience_required", 0)) * 0.5:
        red_flags += 1  # significantly underqualified
    if github_norm == 0 and ai_domain > 0:
        red_flags += 0.5  # claims AI but no GitHub
    red_flag_norm = min(red_flags / 5.0, 1.0)

    return RedrobFeatures(
        bm25_score=bm25_score,
        dense_similarity=dense_similarity,
        skill_jaccard=compute_skill_overlap(candidate_skills, all_job_skills),
        skill_overlap_count=len(overlap),
        missing_required_skills=len(missing),
        skill_proficiency_score=proficiency_score,
        skill_endorsement_score=endorsement_score,
        semantic_skill_overlap=sem_jaccard,
        preferred_skill_jaccard=pref_jaccard,
        experience_years_gap=float(candidate.get("experience_years", 0.0))
        - float(job.get("experience_required", 0.0)),
        title_similarity=_token_overlap(
            candidate_title + " " + candidate.get("headline", ""),
            job_title + " " + job_description,
        ),
        education_match=_education_match(candidate.get("education", ""), job_description),
        education_tier=edu_tier_norm,
        career_stability=career_stability,
        career_progression=career_prog,
        exact_title_match=exact_title_match,
        title_domain_match=title_domain_match,  # allow negative: -1.0 for non-tech in tech role
        seniority_level=seniority,
        has_quantified_achievements=has_quant,
        resume_length_score=resume_len_score,
        keyword_density=keyword_density,
        leadership_score=leadership,
        production_score=production,
        ai_domain_score=ai_domain,
        scale_score=scale,
        startup_match=startup_match,
        ownership_match=ownership_match,
        profile_completeness=signals.get("profile_completeness", 0) / 100.0,
        days_since_active=days_active_norm,
        open_to_work=signals.get("open_to_work", 0.0),
        recruiter_response_rate=signals.get("recruiter_response_rate", 0.0),
        response_time_norm=response_time_norm,
        notice_period_days=signals.get("notice_period_days", 90) / 180.0,
        github_activity=github_norm,
        interview_completion_rate=signals.get("interview_completion_rate", 0.0),
        offer_acceptance_rate=offer_norm,
        verification_score=verification,
        saved_by_recruiters=min(signals.get("saved_by_recruiters", 0) / 20.0, 1.0),
        overall_match_confidence=confidence,
        red_flag_count=red_flag_norm,
    )


def build_redrob_feature_matrix(
    candidates: list[dict],
    job: dict,
    scores: dict[int, tuple[float, float]],
) -> list[list[float]]:
    """Build 42-feature matrix for Redrob challenge candidates."""
    rows: list[list[float]] = []
    for idx, candidate in enumerate(candidates):
        bm25_score, dense_score = scores.get(idx, (0.0, 0.0))
        rows.append(build_redrob_features(candidate, job, bm25_score, dense_score).to_list())
    return rows
