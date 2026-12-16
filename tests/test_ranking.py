"""
Tests for feature engineering, ranking model, and evaluation modules.
"""

import tempfile
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features.feature_builder import CandidateJobFeatures, RedrobFeatures, build_features, build_feature_matrix
from src.ranking.ranker import (
    DEFAULT_WEIGHTS,
    evaluate_ranking,
    load_ranker,
    predict_scores,
    rank_candidates,
    train_ranker,
)
from src.evaluation import evaluate_pipeline, evaluate_query, ndcg_at_k, precision_at_k, mrr


# ── CandidateJobFeatures ─────────────────────────────────────────────


class TestCandidateJobFeatures:
    def test_to_list_length(self):
        f = CandidateJobFeatures()
        assert len(f.to_list()) == 8

    def test_to_list_values(self):
        f = CandidateJobFeatures(bm25_score=1.0, skill_jaccard=0.5)
        vec = f.to_list()
        assert vec[0] == 1.0
        assert vec[2] == 0.5

    def test_defaults_are_zero(self):
        f = CandidateJobFeatures()
        assert all(v == 0.0 for v in f.to_list())


class TestRedrobFeatures:
    def test_to_list_length(self):
        f = RedrobFeatures()
        assert len(f.to_list()) == 40

    def test_defaults_are_zero(self):
        f = RedrobFeatures()
        assert all(v == 0.0 for v in f.to_list())


# ── build_features ───────────────────────────────────────────────────


class TestBuildFeatures:
    def setup_method(self):
        self.candidate = {
            "skills": ["Python", "NLP", "PyTorch"],
            "experience_years": 4.0,
            "education": "MS Data Science",
            "text": "nlp engineer semantic search",
        }
        self.job = {
            "required_skills": ["Python", "NLP", "transformers"],
            "experience_required": 3.0,
            "title": "NLP Engineer",
            "description": "Build NLP pipelines. MS preferred.",
        }

    def test_returns_features(self):
        f = build_features(self.candidate, self.job, bm25_score=1.0, dense_similarity=0.8)
        assert isinstance(f, CandidateJobFeatures)

    def test_bm25_score_passed_through(self):
        f = build_features(self.candidate, self.job, bm25_score=1.5)
        assert f.bm25_score == 1.5

    def test_skill_overlap_computed(self):
        f = build_features(self.candidate, self.job)
        assert f.skill_jaccard > 0
        assert f.skill_overlap_count >= 2

    def test_experience_gap_positive_when_exceeds(self):
        f = build_features(self.candidate, self.job)
        assert f.experience_years_gap == 1.0

    def test_education_match_with_ms(self):
        f = build_features(self.candidate, self.job)
        assert f.education_match > 0

    def test_missing_skills_counted(self):
        candidate = {"skills": ["Java"], "experience_years": 0, "education": "", "text": "java dev"}
        f = build_features(candidate, self.job)
        assert f.missing_required_skills > 0


class TestBuildFeatureMatrix:
    def test_returns_matrix(self):
        candidates = [
            {"skills": ["Python"], "experience_years": 2, "education": "BS", "text": "dev", "id": "c1"},
            {"skills": ["Java"], "experience_years": 3, "education": "MS", "text": "eng", "id": "c2"},
        ]
        job = {"required_skills": ["Python"], "experience_required": 2, "title": "Dev", "description": "build"}
        scores = {0: (1.0, 0.8), 1: (0.5, 0.3)}
        matrix = build_feature_matrix(candidates, job, scores)
        assert len(matrix) == 2
        assert len(matrix[0]) == 8


# ── HistGradientBoosting Ranker ──────────────────────────────────────


class TestRankerTraining:
    def test_trains_without_error(self):
        features = np.array([
            [1.0, 0.8, 0.9, 2.0, 0.0, 1.0, 0.5, 0.8],
            [0.3, 0.2, 0.1, 0.0, 3.0, -2.0, 0.0, 0.0],
            [0.7, 0.6, 0.5, 1.0, 1.0, 0.0, 0.3, 0.5],
        ], dtype=np.float32)
        labels = np.array([3.0, 0.0, 1.0])
        model = train_ranker(features, labels, group_sizes=[3])
        assert isinstance(model, HistGradientBoostingRegressor)

    def test_trained_model_predicts(self):
        features = np.array([
            [1.0, 0.8, 0.9, 2.0, 0.0, 1.0, 0.5, 0.8],
            [0.3, 0.2, 0.1, 0.0, 3.0, -2.0, 0.0, 0.0],
        ] * 10, dtype=np.float32)  # duplicate to meet min_samples_leaf
        labels = np.array([3.0, 0.0] * 10)
        model = train_ranker(features, labels, group_sizes=[20])
        scores = predict_scores(model, features[:2])
        assert len(scores) == 2
        assert scores[0] > scores[1]

    def test_saves_and_loads_model(self):
        features = np.array([[1.0] * 8, [0.0] * 8] * 5, dtype=np.float32)
        labels = np.array([1.0, 0.0] * 5)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ranker.pkl"
            model = train_ranker(features, labels, [10], model_path=path)
            assert path.exists()

            loaded = load_ranker(path)
            orig_scores = predict_scores(model, features[:2])
            loaded_scores = predict_scores(loaded, features[:2])
            np.testing.assert_allclose(orig_scores, loaded_scores)

    def test_multi_group_training(self):
        features = np.random.rand(30, 8).astype(np.float32)
        labels = np.random.randint(0, 4, size=30).astype(np.float32)
        model = train_ranker(features, labels, group_sizes=[10, 10, 10])
        scores = predict_scores(model, features[:10])
        assert len(scores) == 10


# ── rank_candidates ──────────────────────────────────────────────────


class TestRankCandidates:
    def test_ranks_by_score_descending(self):
        features = [
            [0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 2.0, 0.0, 1.0, 0.5, 0.8],
        ]
        result = rank_candidates(features, ["low", "high"])
        assert result[0][0] == "high"

    def test_returns_all_candidates(self):
        features = [[0.0] * 8] * 5
        result = rank_candidates(features)
        assert len(result) == 5

    def test_with_trained_model(self):
        features = np.array([
            [1.0, 0.8, 0.9, 2.0, 0.0, 1.0, 0.5, 0.8],
            [0.3, 0.2, 0.1, 0.0, 3.0, -2.0, 0.0, 0.0],
        ] * 10, dtype=np.float32)
        labels = np.array([3.0, 0.0] * 10)
        model = train_ranker(features, labels, [20])
        result = rank_candidates(features[:2].tolist(), ["good", "bad"], model=model)
        assert result[0][0] == "good"


# ── Evaluation Metrics ───────────────────────────────────────────────


class TestEvaluationMetrics:
    def test_ndcg_perfect_ranking(self):
        score = ndcg_at_k([3, 2, 1, 0], [3, 2, 1, 0], k=4)
        assert abs(score - 1.0) < 1e-6

    def test_ndcg_worst_ranking(self):
        score = ndcg_at_k([0, 0, 0, 3], [3, 2, 1, 0], k=4)
        assert score < 0.5

    def test_precision_perfect(self):
        score = precision_at_k([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], k=2)
        assert score == 1.0

    def test_precision_none_relevant(self):
        score = precision_at_k([0, 0, 0], [0.9, 0.8, 0.7], k=3)
        assert score == 0.0

    def test_mrr_first_hit(self):
        score = mrr([1, 0, 0], [0.9, 0.5, 0.1])
        assert score == 1.0

    def test_mrr_second_hit(self):
        score = mrr([0, 1, 0], [0.9, 0.8, 0.1])
        assert score == 0.5

    def test_mrr_no_relevant(self):
        score = mrr([0, 0, 0], [0.9, 0.8, 0.7])
        assert score == 0.0

    def test_evaluate_query_returns_all_metrics(self):
        metrics = evaluate_query([1, 0, 1], [0.9, 0.2, 0.8], [2, 5])
        assert "ndcg@2" in metrics and "precision@2" in metrics and "mrr" in metrics


class TestEvaluateRankingFunction:
    def test_perfect_ranking(self):
        metrics = evaluate_ranking([3, 2, 1, 0], [3.0, 2.0, 1.0, 0.0], k_values=[2, 4])
        assert metrics["ndcg@4"] > 0.99
        assert metrics["mrr"] == 1.0


class TestEvaluatePipeline:
    def test_averages_across_queries(self):
        jobs = [{"id": "j1"}, {"id": "j2"}]
        candidates = [{"id": "c1"}, {"id": "c2"}]
        labels = {"j1": {"c1": 3, "c2": 0}, "j2": {"c1": 0, "c2": 3}}

        def perfect_retrieval(job, _):
            return [("c1", 1.0), ("c2", 0.0)] if job["id"] == "j1" else [("c2", 1.0), ("c1", 0.0)]

        metrics = evaluate_pipeline(jobs, candidates, labels, perfect_retrieval, k_values=[2])
        assert metrics["mrr"] == 1.0

    def test_skips_unlabeled_jobs(self):
        jobs = [{"id": "j1"}, {"id": "j_unknown"}]
        labels = {"j1": {"c1": 1}}
        metrics = evaluate_pipeline(jobs, [], labels, lambda j, _: [("c1", 1.0)], k_values=[1])
        assert "mrr" in metrics
