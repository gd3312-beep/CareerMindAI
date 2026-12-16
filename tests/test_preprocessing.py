"""
Tests for preprocessing modules: parser and skill_normalizer.
"""


from src.preprocessing.parser import (
    clean_text,
    parse_candidate,
    parse_job_description,
    parse_years,
)
from src.preprocessing.skill_normalizer import (
    compute_skill_overlap,
    normalize_skill,
    normalize_skills,
)


# ── clean_text ───────────────────────────────────────────────────────


class TestCleanText:
    def test_strips_html_tags(self):
        assert clean_text("<b>hello</b> <i>world</i>") == "hello world"

    def test_collapses_whitespace(self):
        assert clean_text("hello   \n\t  world") == "hello world"

    def test_handles_none(self):
        assert clean_text(None) == ""

    def test_handles_integer(self):
        assert clean_text(42) == "42"

    def test_strips_leading_trailing(self):
        assert clean_text("  hello  ") == "hello"


# ── parse_years ──────────────────────────────────────────────────────


class TestParseYears:
    def test_simple_years(self):
        assert parse_years("3 years") == 3.0

    def test_decimal_years(self):
        assert parse_years("2.5 years") == 2.5

    def test_range_takes_minimum(self):
        assert parse_years("3-5 years") == 3.0

    def test_range_with_to(self):
        assert parse_years("3 to 5 years") == 3.0

    def test_no_numbers(self):
        assert parse_years("some experience") == 0.0

    def test_none_input(self):
        assert parse_years(None) == 0.0

    def test_plus_notation(self):
        assert parse_years("4+ years") == 4.0


# ── parse_candidate ──────────────────────────────────────────────────


class TestParseCandidate:
    def test_basic_parsing(self):
        result = parse_candidate({
            "id": "c1",
            "name": "Alice",
            "skills": ["Python", "ML"],
            "experience_years": "3 years",
            "education": "MS Computer Science",
            "summary": "Built ML models.",
        })
        assert result["id"] == "c1"
        assert result["name"] == "Alice"
        assert result["skills"] == ["Python", "ML"]
        assert result["experience_years"] == 3.0
        assert "Built ML models" in result["text"]

    def test_comma_separated_skills(self):
        result = parse_candidate({
            "name": "Bob",
            "skills": "Python, SQL, ML",
        })
        assert "Python" in result["skills"]
        assert "SQL" in result["skills"]
        assert "ML" in result["skills"]

    def test_dict_experience(self):
        result = parse_candidate({
            "name": "Charlie",
            "experience": [
                {"title": "Engineer", "description": "built pipelines"},
            ],
        })
        assert "built pipelines" in result["experience_text"]

    def test_alternative_field_names(self):
        result = parse_candidate({
            "candidate_id": "x1",
            "name": "Diana",
            "skill_set": ["Java", "Spring"],
            "work_experience": "5 years at Oracle",
            "objective": "Senior developer role",
        })
        assert result["id"] == "x1"
        assert "Java" in result["skills"]
        assert "Oracle" in result["experience_text"]
        assert "Senior developer" in result["summary"]

    def test_missing_fields_have_defaults(self):
        result = parse_candidate({"name": "Empty"})
        assert result["skills"] == []
        assert result["experience_years"] == 0.0
        assert result["education"] == ""
        assert result["name"] == "Empty"
        assert result["id"] == "Empty"  # falls back to name

    def test_text_field_combines_all(self):
        result = parse_candidate({
            "name": "Full",
            "skills": ["Python"],
            "summary": "data scientist",
            "experience": "worked at Google",
        })
        assert "Python" in result["text"]
        assert "data scientist" in result["text"]
        assert "worked at Google" in result["text"]


# ── parse_job_description ────────────────────────────────────────────


class TestParseJobDescription:
    def test_basic_parsing(self):
        result = parse_job_description({
            "id": "j1",
            "title": "ML Engineer",
            "required_skills": ["Python", "PyTorch"],
            "description": "Build ML models. Requires 3+ years.",
        })
        assert result["id"] == "j1"
        assert result["title"] == "ML Engineer"
        assert "Python" in result["required_skills"]
        assert result["experience_required"] == 3.0

    def test_experience_from_range(self):
        result = parse_job_description({
            "title": "SDE",
            "description": "Need 3-5 years of experience.",
        })
        assert result["experience_required"] == 3.0

    def test_preferred_skills(self):
        result = parse_job_description({
            "title": "DS",
            "preferred_skills": ["Spark", "Airflow"],
        })
        assert "Spark" in result["preferred_skills"]

    def test_alternative_field_names(self):
        result = parse_job_description({
            "job_id": "jx",
            "role": "Data Analyst",
            "skills": ["SQL", "Excel"],
            "job_description": "Analyze data for product teams.",
        })
        assert result["id"] == "jx"
        assert result["title"] == "Data Analyst"
        assert "SQL" in result["required_skills"]

    def test_text_field_combines_all(self):
        result = parse_job_description({
            "title": "NLP Engineer",
            "required_skills": ["transformers"],
            "description": "semantic search",
        })
        assert "NLP Engineer" in result["text"]
        assert "transformers" in result["text"]
        assert "semantic search" in result["text"]


# ── normalize_skill ──────────────────────────────────────────────────


class TestNormalizeSkill:
    def test_lowercase(self):
        assert normalize_skill("Python") == "python"

    def test_strips_whitespace(self):
        assert normalize_skill("  python  ") == "python"

    def test_replaces_underscores(self):
        assert normalize_skill("machine_learning") == "machine learning"

    def test_alias_expansion(self):
        assert normalize_skill("ML") == "machine learning"
        assert normalize_skill("NLP") == "natural language processing"
        assert normalize_skill("JS") == "javascript"
        assert normalize_skill("k8s") == "kubernetes"

    def test_react_variants(self):
        assert normalize_skill("React.js") == "react"
        assert normalize_skill("ReactJS") == "react"


# ── normalize_skills ─────────────────────────────────────────────────


class TestNormalizeSkills:
    def test_deduplicates(self):
        result = normalize_skills(["Python", "python", "PYTHON"])
        assert result == ["python"]

    def test_expands_and_deduplicates(self):
        result = normalize_skills(["Py", "python", "NLP"])
        assert result == ["python", "natural language processing"]

    def test_preserves_order(self):
        result = normalize_skills(["SQL", "Python", "Java"])
        assert result == ["sql", "python", "java"]

    def test_empty_list(self):
        assert normalize_skills([]) == []

    def test_filters_empty_strings(self):
        result = normalize_skills(["", "Python", "  "])
        assert "python" in result


# ── compute_skill_overlap ────────────────────────────────────────────


class TestComputeSkillOverlap:
    def test_perfect_overlap(self):
        assert compute_skill_overlap(["Python", "SQL"], ["python", "sql"]) == 1.0

    def test_no_overlap(self):
        assert compute_skill_overlap(["Python"], ["Java"]) == 0.0

    def test_partial_overlap(self):
        result = compute_skill_overlap(["Py", "SQL"], ["python", "NLP"])
        assert abs(result - 1 / 3) < 1e-6  # {python} / {python, sql, nlp}

    def test_both_empty(self):
        assert compute_skill_overlap([], []) == 0.0

    def test_one_empty(self):
        assert compute_skill_overlap(["Python"], []) == 0.0
