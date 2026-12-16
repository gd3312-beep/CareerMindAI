"""
Preprocessing: candidate and job description parsing.

Handles both the simple format (data/raw/) and the Redrob challenge schema
(India_runs_data_and_ai_challenge/).
"""

import logging
import re
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = re.split(r"[,;/|]", value)
        return [clean_text(part) for part in parts if clean_text(part)]
    if isinstance(value, list):
        return [clean_text(item) for item in value if clean_text(item)]
    return [clean_text(value)]


def _experience_text(experience: Any) -> str:
    if isinstance(experience, list):
        chunks = []
        for item in experience:
            if isinstance(item, dict):
                chunks.append(" ".join(clean_text(v) for v in item.values()))
            else:
                chunks.append(clean_text(item))
        return clean_text(" ".join(chunks))
    return clean_text(experience)


def parse_years(value: Any) -> float:
    text = clean_text(value).lower()
    matches = re.findall(r"\d+(?:\.\d+)?", text)
    if not matches:
        return 0.0
    numbers = [float(match) for match in matches]
    return min(numbers) if "-" in text or "to" in text else numbers[0]


# ── Simple format parser ─────────────────────────────────────────────

def parse_candidate(raw: dict[str, Any]) -> dict[str, Any]:
    """Parse a candidate from the simple format (data/raw/)."""
    skills = _as_list(raw.get("skills") or raw.get("skill_set"))
    experience = _experience_text(raw.get("experience") or raw.get("work_experience"))
    summary = clean_text(raw.get("summary") or raw.get("objective"))
    text = clean_text(" ".join([summary, experience, " ".join(skills)]))
    return {
        "id": clean_text(raw.get("id") or raw.get("candidate_id") or raw.get("name")),
        "name": clean_text(raw.get("name") or "unknown"),
        "skills": skills,
        "experience_text": experience,
        "experience_years": parse_years(raw.get("experience_years") or experience),
        "education": clean_text(raw.get("education")),
        "summary": summary,
        "text": text,
    }


def parse_job_description(raw: dict[str, Any]) -> dict[str, Any]:
    """Parse a job description from the simple format (data/raw/)."""
    title = clean_text(raw.get("title") or raw.get("role"))
    required_skills = _as_list(raw.get("required_skills") or raw.get("skills"))
    preferred_skills = _as_list(raw.get("preferred_skills"))
    description = clean_text(raw.get("description") or raw.get("job_description"))
    text = clean_text(" ".join([title, description, " ".join(required_skills)]))
    return {
        "id": clean_text(raw.get("id") or raw.get("job_id") or title),
        "title": title,
        "required_skills": required_skills,
        "preferred_skills": preferred_skills,
        "description": description,
        "experience_required": parse_years(raw.get("experience_required") or description),
        "text": text,
    }


# ── Redrob challenge format parser ───────────────────────────────────

def parse_redrob_candidate(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Parse a candidate from the Redrob challenge schema.

    Extracts structured profile, career history, education, skills with metadata,
    and all 23 behavioral signals.
    """
    profile = raw.get("profile", {})
    career_history = raw.get("career_history", [])
    education = raw.get("education", [])
    skills_raw = raw.get("skills", [])
    certifications = raw.get("certifications", [])
    signals = raw.get("redrob_signals", {})

    # ── Core fields ──
    candidate_id = raw.get("candidate_id", "")
    name = profile.get("anonymized_name", "")
    headline = clean_text(profile.get("headline", ""))
    summary = clean_text(profile.get("summary", ""))
    current_title = clean_text(profile.get("current_title", ""))
    current_company = clean_text(profile.get("current_company", ""))
    current_industry = clean_text(profile.get("current_industry", ""))
    location = clean_text(profile.get("location", ""))
    country = clean_text(profile.get("country", ""))
    years_of_experience = float(profile.get("years_of_experience", 0.0))

    # ── Skills with metadata ──
    skills = []
    skill_proficiencies = {}
    skill_endorsements = {}
    skill_durations = {}
    for s in skills_raw:
        name_clean = clean_text(s.get("name", ""))
        if name_clean:
            skills.append(name_clean)
            skill_proficiencies[name_clean] = s.get("proficiency", "intermediate")
            skill_endorsements[name_clean] = s.get("endorsements", 0)
            skill_durations[name_clean] = s.get("duration_months", 0)

    # ── Career history → text ──
    experience_parts = []
    career_tenures = []
    for job in career_history:
        title = clean_text(job.get("title", ""))
        company = clean_text(job.get("company", ""))
        desc = clean_text(job.get("description", ""))
        industry = clean_text(job.get("industry", ""))
        duration = job.get("duration_months", 0)
        career_tenures.append(duration)
        experience_parts.append(f"{title} at {company} ({industry}): {desc}")

    experience_text = " | ".join(experience_parts)

    # ── Education → text + tier ──
    education_parts = []
    education_tiers = []
    for edu in education:
        degree = clean_text(edu.get("degree", ""))
        field = clean_text(edu.get("field_of_study", ""))
        institution = clean_text(edu.get("institution", ""))
        tier = edu.get("tier", "unknown")
        education_tiers.append(tier)
        education_parts.append(f"{degree} in {field} from {institution}")

    education_text = " | ".join(education_parts)

    # ── Certifications → text ──
    cert_parts = []
    for cert in certifications:
        cert_name = clean_text(cert.get("name", ""))
        cert_issuer = clean_text(cert.get("issuer", ""))
        if cert_name:
            cert_parts.append(f"{cert_name} ({cert_issuer})")
    cert_text = ", ".join(cert_parts)

    # ── Compute derived career metrics ──
    avg_tenure_months = sum(career_tenures) / len(career_tenures) if career_tenures else 0
    num_jobs = len(career_history)

    # ── Build combined text for retrieval ──
    text_parts = [
        headline, summary, current_title, current_company,
        experience_text, " ".join(skills), education_text, cert_text,
    ]
    text = clean_text(" ".join(text_parts))

    # ── Days since last active ──
    try:
        last_active = datetime.strptime(signals.get("last_active_date", "2020-01-01"), "%Y-%m-%d")
        days_since_active = (datetime.now() - last_active).days
    except (ValueError, TypeError):
        days_since_active = 365

    # ── Assessment average ──
    assessment_scores = signals.get("skill_assessment_scores", {})
    assessment_avg = (
        sum(assessment_scores.values()) / len(assessment_scores)
        if assessment_scores else 0.0
    )

    # ── Best education tier (1 = best) ──
    tier_map = {"tier_1": 1, "tier_2": 2, "tier_3": 3, "tier_4": 4, "unknown": 5}
    best_tier = min((tier_map.get(t, 5) for t in education_tiers), default=5)

    return {
        "id": candidate_id,
        "name": name,
        "headline": headline,
        "summary": summary,
        "current_title": current_title,
        "current_company": current_company,
        "current_industry": current_industry,
        "location": location,
        "country": country,
        "skills": skills,
        "skill_proficiencies": skill_proficiencies,
        "skill_endorsements": skill_endorsements,
        "skill_durations": skill_durations,
        "experience_text": experience_text,
        "experience_years": years_of_experience,
        "education": education_text,
        "education_tier": best_tier,
        "certifications": cert_text,
        "text": text,
        # Career metrics
        "avg_tenure_months": avg_tenure_months,
        "num_jobs": num_jobs,
        # Behavioral signals (raw)
        "signals": {
            "profile_completeness": signals.get("profile_completeness_score", 0),
            "days_since_active": days_since_active,
            "open_to_work": 1.0 if signals.get("open_to_work_flag", False) else 0.0,
            "recruiter_response_rate": signals.get("recruiter_response_rate", 0.0),
            "avg_response_time_hours": signals.get("avg_response_time_hours", 999),
            "notice_period_days": signals.get("notice_period_days", 90),
            "github_activity": signals.get("github_activity_score", -1),
            "interview_completion_rate": signals.get("interview_completion_rate", 0.0),
            "offer_acceptance_rate": signals.get("offer_acceptance_rate", -1),
            "verified_email": 1.0 if signals.get("verified_email", False) else 0.0,
            "verified_phone": 1.0 if signals.get("verified_phone", False) else 0.0,
            "linkedin_connected": 1.0 if signals.get("linkedin_connected", False) else 0.0,
            "saved_by_recruiters": signals.get("saved_by_recruiters_30d", 0),
            "profile_views": signals.get("profile_views_received_30d", 0),
            "search_appearances": signals.get("search_appearance_30d", 0),
            "assessment_avg_score": assessment_avg,
            "expected_salary_min": signals.get("expected_salary_range_inr_lpa", {}).get("min", 0),
            "expected_salary_max": signals.get("expected_salary_range_inr_lpa", {}).get("max", 0),
            "preferred_work_mode": signals.get("preferred_work_mode", "flexible"),
            "willing_to_relocate": 1.0 if signals.get("willing_to_relocate", False) else 0.0,
        },
    }
