import logging
import re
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


def parse_candidate(raw: dict[str, Any]) -> dict[str, Any]:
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
