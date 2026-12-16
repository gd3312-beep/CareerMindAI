"""
Tests for the Redrob challenge integration.
Tests parsing, feature extraction, submission generation, and pipeline E2E.
"""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from src.challenge_loader import load_challenge_candidates, load_job_description, CHALLENGE_DIR
from src.features.feature_builder import RedrobFeatures, build_redrob_features, build_redrob_feature_matrix
from src.preprocessing.parser import parse_redrob_candidate
from src.submit import generate_submission, validate_submission


SAMPLE_PATH = CHALLENGE_DIR / "sample_candidates.json"


# ── Challenge Data Loading ───────────────────────────────────────────


class TestChallengeLoading:
    def test_load_sample_candidates(self):
        candidates = load_challenge_candidates(SAMPLE_PATH)
        assert len(candidates) == 50

    def test_load_with_limit(self):
        candidates = load_challenge_candidates(SAMPLE_PATH, limit=5)
        assert len(candidates) == 5

    def test_candidate_has_required_fields(self):
        candidates = load_challenge_candidates(SAMPLE_PATH, limit=1)
        c = candidates[0]
        assert "candidate_id" in c
        assert "profile" in c
        assert "career_history" in c
        assert "skills" in c
        assert "redrob_signals" in c

    def test_load_job_description(self):
        jd = load_job_description()
        assert jd["title"]
        assert len(jd["description"]) > 100
        assert len(jd["required_skills"]) > 0


# ── Redrob Parser ────────────────────────────────────────────────────


class TestRedrobParser:
    def setup_method(self):
        candidates = load_challenge_candidates(SAMPLE_PATH, limit=3)
        self.raw = candidates[0]
        self.parsed = parse_redrob_candidate(self.raw)

    def test_extracts_id(self):
        assert self.parsed["id"].startswith("CAND_")

    def test_extracts_name(self):
        assert len(self.parsed["name"]) > 0

    def test_extracts_skills(self):
        assert len(self.parsed["skills"]) > 0
        assert all(isinstance(s, str) for s in self.parsed["skills"])

    def test_extracts_skill_proficiencies(self):
        profs = self.parsed["skill_proficiencies"]
        assert len(profs) > 0
        for skill, prof in profs.items():
            assert prof in ("beginner", "intermediate", "advanced", "expert")

    def test_extracts_skill_endorsements(self):
        endors = self.parsed["skill_endorsements"]
        assert len(endors) > 0
        assert all(isinstance(v, int) for v in endors.values())

    def test_extracts_experience_years(self):
        assert self.parsed["experience_years"] >= 0

    def test_extracts_education(self):
        assert isinstance(self.parsed["education"], str)

    def test_extracts_education_tier(self):
        assert self.parsed["education_tier"] in (1, 2, 3, 4, 5)

    def test_extracts_career_metrics(self):
        assert self.parsed["avg_tenure_months"] >= 0
        assert self.parsed["num_jobs"] >= 1

    def test_extracts_signals(self):
        signals = self.parsed["signals"]
        assert "profile_completeness" in signals
        assert "recruiter_response_rate" in signals
        assert "github_activity" in signals
        assert "notice_period_days" in signals
        assert "verified_email" in signals
        assert "saved_by_recruiters" in signals

    def test_builds_text_field(self):
        assert len(self.parsed["text"]) > 50

    def test_signal_values_in_range(self):
        signals = self.parsed["signals"]
        assert 0 <= signals["profile_completeness"] <= 100
        assert 0 <= signals["recruiter_response_rate"] <= 1
        assert 0 <= signals["interview_completion_rate"] <= 1

    def test_parses_all_50_candidates(self):
        candidates = load_challenge_candidates(SAMPLE_PATH)
        parsed = [parse_redrob_candidate(c) for c in candidates]
        assert len(parsed) == 50
        assert all(p["id"].startswith("CAND_") for p in parsed)


# ── Redrob Feature Builder ───────────────────────────────────────────


class TestRedrobFeatures:
    def setup_method(self):
        candidates = load_challenge_candidates(SAMPLE_PATH, limit=3)
        self.candidate = parse_redrob_candidate(candidates[0])
        self.jd = load_job_description()
        self.job = {
            "id": self.jd["id"],
            "title": self.jd["title"],
            "required_skills": self.jd["required_skills"],
            "preferred_skills": self.jd["preferred_skills"],
            "description": self.jd["description"],
            "experience_required": self.jd["experience_required"],
            "text": self.jd["description"],
        }

    def test_feature_count(self):
        f = build_redrob_features(self.candidate, self.job, bm25_score=1.0, dense_similarity=0.8)
        vec = f.to_list()
        assert len(vec) == 40

    def test_retrieval_scores_pass_through(self):
        f = build_redrob_features(self.candidate, self.job, bm25_score=2.5, dense_similarity=0.9)
        assert f.bm25_score == 2.5
        assert f.dense_similarity == 0.9

    def test_skill_features_computed(self):
        f = build_redrob_features(self.candidate, self.job)
        assert f.skill_jaccard >= 0
        assert isinstance(f.skill_overlap_count, int)

    def test_behavioral_features_normalized(self):
        f = build_redrob_features(self.candidate, self.job)
        assert 0 <= f.profile_completeness <= 1
        assert 0 <= f.recruiter_response_rate <= 1
        assert 0 <= f.verification_score <= 1
        assert 0 <= f.career_stability <= 1

    def test_feature_matrix_shape(self):
        candidates = load_challenge_candidates(SAMPLE_PATH, limit=5)
        parsed = [parse_redrob_candidate(c) for c in candidates]
        scores = {i: (1.0, 0.5) for i in range(5)}
        matrix = build_redrob_feature_matrix(parsed, self.job, scores)
        assert len(matrix) == 5
        assert len(matrix[0]) == 40

    def test_all_features_are_finite(self):
        f = build_redrob_features(self.candidate, self.job, bm25_score=1.0, dense_similarity=0.5)
        for val in f.to_list():
            assert np.isfinite(val), f"Non-finite feature value: {val}"


# ── Submission ───────────────────────────────────────────────────────


class TestSubmission:
    def test_generate_submission(self):
        results = [(f"CAND_{i:07d}", 1.0 - i * 0.01) for i in range(100)]
        candidate_data = {
            f"CAND_{i:07d}": {"current_title": "Engineer", "experience_years": 5, "skills": ["Python"]}
            for i in range(100)
        }

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test_submission.csv"
            generate_submission(results, candidate_data, path, top_k=100)

            assert path.exists()
            with open(path) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            assert len(rows) == 100
            assert rows[0]["rank"] == "1"
            assert rows[99]["rank"] == "100"

    def test_validate_valid_submission(self):
        results = [(f"CAND_{i:07d}", 1.0 - i * 0.01) for i in range(100)]
        valid_ids = {f"CAND_{i:07d}" for i in range(1000)}

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.csv"
            generate_submission(results, {}, path, top_k=100)

            is_valid, errors = validate_submission(path, valid_ids, top_k=100)
            assert is_valid, f"Validation failed: {errors}"

    def test_validate_detects_wrong_count(self):
        results = [(f"CAND_{i:07d}", 1.0 - i * 0.01) for i in range(50)]
        valid_ids = {f"CAND_{i:07d}" for i in range(1000)}

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.csv"
            generate_submission(results, {}, path, top_k=50)

            is_valid, errors = validate_submission(path, valid_ids, top_k=100)
            assert not is_valid

    def test_validate_detects_invalid_ids(self):
        results = [("INVALID_001", 1.0), ("INVALID_002", 0.5)]
        valid_ids = {"CAND_0000001"}

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.csv"
            generate_submission(results, {}, path, top_k=2)

            is_valid, errors = validate_submission(path, valid_ids, top_k=2)
            assert not is_valid
            assert any("Invalid" in e for e in errors)

    def test_scores_are_monotonic(self):
        results = [(f"CAND_{i:07d}", 1.0 - i * 0.001) for i in range(100)]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.csv"
            generate_submission(results, {}, path, top_k=100)
            with open(path) as f:
                reader = csv.DictReader(f)
                scores = [float(r["score"]) for r in reader]
            for i in range(len(scores) - 1):
                assert scores[i] >= scores[i + 1]
