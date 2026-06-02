from src.preprocessing.parser import parse_candidate, parse_job_description
from src.preprocessing.skill_normalizer import compute_skill_overlap, normalize_skills


def test_parse_candidate_flattens_profile():
    candidate = parse_candidate(
        {
            "id": "c10",
            "name": "Sam",
            "skills": "Py, SQL, ML",
            "experience": [{"title": "Data intern", "description": "built reports"}],
            "experience_years": "2 years",
        }
    )

    assert candidate["id"] == "c10"
    assert candidate["experience_years"] == 2.0
    assert "built reports" in candidate["text"]


def test_parse_job_description_extracts_years():
    job = parse_job_description(
        {
            "title": "ML engineer",
            "required_skills": ["Python", "NLP"],
            "description": "Need 3-5 years of model building experience.",
        }
    )

    assert job["experience_required"] == 3.0
    assert "ML engineer" in job["text"]


def test_skill_normalization_and_overlap():
    assert normalize_skills(["Py", "python", "NLP"]) == ["python", "natural language processing"]
    assert compute_skill_overlap(["Py", "SQL"], ["python", "NLP"]) == 1 / 3
