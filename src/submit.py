"""
Submission generator for the Redrob challenge.

Produces a CSV with top 100 candidates ranked by score,
with rich recruiter-friendly reasoning for each candidate.
"""

import csv
import logging
from pathlib import Path

from src.preprocessing.skill_normalizer import normalize_skills, compute_semantic_skill_overlap

logger = logging.getLogger(__name__)


def generate_submission(
    ranked_results: list[tuple[str, float]],
    candidate_data: dict[str, dict],
    output_path: Path,
    top_k: int = 100,
    job: dict | None = None,
) -> Path:
    """
    Generate a valid submission CSV.

    Args:
        ranked_results: List of (candidate_id, score) sorted descending.
        candidate_data: Dict mapping candidate_id -> parsed candidate dict.
        output_path: Where to write the CSV.
        top_k: Number of top candidates to include (default: 100).
        job: Optional job dict for detailed reasoning.

    Returns:
        Path to the generated CSV file.
    """
    top_results = ranked_results[:top_k]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for rank, (cid, score) in enumerate(top_results, 1):
            candidate = candidate_data.get(cid, {})
            reasoning = _generate_reasoning(cid, score, candidate, job)
            writer.writerow([cid, rank, f"{score:.4f}", reasoning])

    logger.info("generated submission: %d candidates → %s", len(top_results), output_path.name)
    return output_path


def _generate_reasoning(
    candidate_id: str,
    score: float,
    candidate: dict,
    job: dict | None = None,
) -> str:
    """
    Generate a recruiter-friendly reasoning string for a candidate ranking.

    Produces structured output with:
    - Matched/missing skills
    - Strengths (experience, domain relevance, behavioral signals)
    - Weaknesses (skill gaps, domain mismatch)
    - Confidence score
    """
    strengths: list[str] = []
    weaknesses: list[str] = []

    title = candidate.get("current_title", "")
    years = candidate.get("experience_years", 0)
    skills = candidate.get("skills", [])
    signals = candidate.get("signals", {})

    # ── Skill analysis ───────────────────────────────────────────
    if job:
        required = job.get("required_skills", [])
        preferred = job.get("preferred_skills", [])

        c_skills_norm = set(s.lower() for s in normalize_skills(skills))
        r_skills_norm = set(s.lower() for s in normalize_skills(required))
        p_skills_norm = set(s.lower() for s in normalize_skills(preferred))

        matched_required = sorted(c_skills_norm & r_skills_norm)
        missing_required = sorted(r_skills_norm - c_skills_norm)
        matched_preferred = sorted(c_skills_norm & p_skills_norm)

        if matched_required:
            top_matched = matched_required[:5]
            strengths.append(
                f"Skill match: {', '.join(top_matched)} ({len(matched_required)}/{len(r_skills_norm)} required)"
            )
        if matched_preferred:
            strengths.append(f"Preferred skills: {', '.join(matched_preferred[:3])}")

        if missing_required:
            if len(missing_required) > len(r_skills_norm) * 0.7:
                weaknesses.append(
                    f"Missing {len(missing_required)}/{len(r_skills_norm)} required skills"
                )
            else:
                top_missing = missing_required[:4]
                weaknesses.append(f"Missing: {', '.join(top_missing)}")

        # Semantic cluster matches
        sem_jacc, _, cluster_matches = compute_semantic_skill_overlap(skills, required)
        if cluster_matches > 0:
            strengths.append(f"{cluster_matches} related-skill cluster matches")

        exp_required = float(job.get("experience_required", 0))
    else:
        exp_required = 0

    # ── Experience ───────────────────────────────────────────────
    if years:
        if exp_required and years >= exp_required:
            strengths.append(f"{years:.0f} years experience (required: {exp_required:.0f}+)")
        elif exp_required and years >= exp_required * 0.7:
            strengths.append(f"{years:.0f} years experience (close to {exp_required:.0f} required)")
        elif exp_required:
            weaknesses.append(f"Only {years:.0f} years (required: {exp_required:.0f}+)")
        else:
            strengths.append(f"{years:.0f} years experience")

    # ── Title relevance ──────────────────────────────────────────
    if title:
        if job:
            job_title = job.get("title", "").lower()
            title_lower = title.lower()
            # Check if obviously relevant
            ai_keywords = {"ai", "ml", "machine learning", "data", "nlp", "deep learning"}
            title_has_ai = any(kw in title_lower for kw in ai_keywords)
            job_has_ai = any(kw in job_title for kw in ai_keywords)

            if title_has_ai and job_has_ai:
                strengths.append(f"Relevant title: {title}")
            elif not title_has_ai and job_has_ai:
                non_tech = {"hr", "accountant", "marketing", "operations", "mechanical", "civil"}
                if any(kw in title_lower for kw in non_tech):
                    weaknesses.append(f"Non-technical role: {title}")
                else:
                    strengths.append(f"Title: {title}")
        else:
            strengths.append(f"Title: {title}")

    # ── Behavioral signals ───────────────────────────────────────
    github = signals.get("github_activity", -1)
    if github > 20:
        strengths.append(f"Active GitHub ({github:.0f} activity)")
    elif github == 0 or github == -1:
        weaknesses.append("No GitHub activity")

    response_rate = signals.get("recruiter_response_rate", 0)
    if response_rate > 0.7:
        strengths.append(f"High response rate ({response_rate:.0%})")

    if signals.get("open_to_work"):
        strengths.append("Open to work")

    notice = signals.get("notice_period_days", 0)
    if notice and notice <= 30:
        strengths.append(f"Short notice ({notice} days)")
    elif notice and notice > 60:
        weaknesses.append(f"Long notice period ({notice} days)")

    profile = signals.get("profile_completeness", 0)
    if profile > 80:
        strengths.append(f"Complete profile ({profile:.0f}%)")

    # ── Confidence ───────────────────────────────────────────────
    n_strengths = len(strengths)
    n_weaknesses = len(weaknesses)
    confidence = min(100, max(10, int(
        40 + (n_strengths * 12) - (n_weaknesses * 15)
    )))

    # ── Build reasoning string ───────────────────────────────────
    parts: list[str] = []

    if strengths:
        parts.append("Selected because: " + "; ".join(strengths[:5]))

    if weaknesses:
        parts.append("Gaps: " + "; ".join(weaknesses[:3]))

    parts.append(f"Confidence: {confidence}%")

    return " | ".join(parts)


def validate_submission(
    csv_path: Path,
    valid_candidate_ids: set[str],
    top_k: int = 100,
) -> tuple[bool, list[str]]:
    """
    Validate a submission CSV against the spec.

    Returns:
        (is_valid, list_of_errors)
    """
    errors = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Check row count
    if len(rows) != top_k:
        errors.append(f"Expected {top_k} rows, got {len(rows)}")

    # Check columns
    required_columns = {"candidate_id", "rank", "score"}
    actual_columns = set(rows[0].keys()) if rows else set()
    missing_cols = required_columns - actual_columns
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")
        return False, errors

    # Check ranks
    ranks = []
    for row in rows:
        try:
            ranks.append(int(row["rank"]))
        except ValueError:
            errors.append(f"Invalid rank: {row['rank']}")

    expected_ranks = set(range(1, top_k + 1))
    actual_ranks = set(ranks)
    if actual_ranks != expected_ranks:
        missing = expected_ranks - actual_ranks
        extra = actual_ranks - expected_ranks
        if missing:
            errors.append(f"Missing ranks: {sorted(missing)[:10]}...")
        if extra:
            errors.append(f"Extra ranks: {sorted(extra)[:10]}...")

    # Check candidate IDs are unique and valid
    candidate_ids = [row["candidate_id"] for row in rows]
    if len(set(candidate_ids)) != len(candidate_ids):
        duplicates = [cid for cid in candidate_ids if candidate_ids.count(cid) > 1]
        errors.append(f"Duplicate candidate_ids: {set(duplicates)}")

    invalid_ids = set(candidate_ids) - valid_candidate_ids
    if invalid_ids:
        errors.append(f"Invalid candidate_ids: {list(invalid_ids)[:5]}...")

    # Check score monotonicity
    scores = []
    for row in rows:
        try:
            scores.append(float(row["score"]))
        except ValueError:
            errors.append(f"Invalid score: {row['score']}")

    if scores:
        for i in range(len(scores) - 1):
            if scores[i] < scores[i + 1]:
                errors.append(f"Scores not monotonically non-increasing at rank {i + 1}: {scores[i]} < {scores[i + 1]}")
                break

    is_valid = len(errors) == 0
    if is_valid:
        logger.info("submission validation PASSED (%d candidates)", len(rows))
    else:
        logger.error("submission validation FAILED: %d errors", len(errors))
        for err in errors:
            logger.error("  - %s", err)

    return is_valid, errors
