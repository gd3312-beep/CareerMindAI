"""
Tests for Phase 2 additions:
- Semantic skill clusters and overlap
- Cross-encoder reranker
- 40-feature RedrobFeatures domain-aware signals
- Expanded evaluation metrics (recall, MAP, hit_rate)
- Rich submission reasoning
"""

import numpy as np

from src.preprocessing.skill_normalizer import (
    SKILL_CLUSTERS,
    compute_semantic_skill_overlap,
    compute_skill_overlap,
    get_skill_cluster,
    normalize_skill,
    normalize_skills,
)
from src.features.feature_builder import (
    RedrobFeatures,
    build_redrob_features,
    _detect_seniority,
    _get_title_domain,
    _count_quantified_achievements,
    _keyword_ratio,
    LEADERSHIP_KEYWORDS,
    AI_DOMAIN_KEYWORDS,
)
from src.evaluation import (
    recall_at_k,
    average_precision,
    hit_rate,
    evaluate_query,
)
from src.submit import _generate_reasoning


# ── Semantic Skill Clusters ──────────────────────────────────────────


class TestSkillClusters:
    def test_cluster_exists_for_vector_db(self):
        assert "vector_database" in SKILL_CLUSTERS
        assert "faiss" in SKILL_CLUSTERS["vector_database"]
        assert "pinecone" in SKILL_CLUSTERS["vector_database"]
        assert "milvus" in SKILL_CLUSTERS["vector_database"]

    def test_cluster_exists_for_llm(self):
        assert "llm_framework" in SKILL_CLUSTERS
        assert "langchain" in SKILL_CLUSTERS["llm_framework"]

    def test_cluster_exists_for_deep_learning(self):
        assert "deep_learning_framework" in SKILL_CLUSTERS
        assert "pytorch" in SKILL_CLUSTERS["deep_learning_framework"]
        assert "tensorflow" in SKILL_CLUSTERS["deep_learning_framework"]

    def test_get_skill_cluster_returns_correct_cluster(self):
        assert get_skill_cluster("faiss") == "vector_database"
        assert get_skill_cluster("pytorch") == "deep_learning_framework"
        assert get_skill_cluster("langchain") == "llm_framework"

    def test_get_skill_cluster_returns_none_for_unknown(self):
        assert get_skill_cluster("cooking") is None

    def test_normalize_skill_aliases(self):
        assert normalize_skill("React.js") == "react"
        assert normalize_skill("NodeJS") == "node"
        assert normalize_skill("ML") == "machine learning"
        assert normalize_skill("K8s") == "kubernetes"

    def test_normalize_skills_deduplicates(self):
        result = normalize_skills(["Python", "python", "PYTHON"])
        assert result == ["python"]

    def test_normalize_skills_preserves_order(self):
        result = normalize_skills(["TensorFlow", "PyTorch", "Keras"])
        assert result == ["tensorflow", "pytorch", "keras"]


class TestSemanticSkillOverlap:
    def test_exact_match_gives_full_credit(self):
        jaccard, exact, cluster = compute_semantic_skill_overlap(
            ["Python", "TensorFlow"], ["Python", "TensorFlow"]
        )
        assert exact == 2
        assert cluster == 0
        assert jaccard == 1.0

    def test_cluster_match_gives_partial_credit(self):
        # Candidate has FAISS, job requires Pinecone — same cluster
        jaccard, exact, cluster = compute_semantic_skill_overlap(
            ["FAISS"], ["Pinecone"]
        )
        assert exact == 0
        assert cluster == 1
        assert jaccard == 0.5  # default cluster_weight

    def test_no_match_gives_zero(self):
        jaccard, exact, cluster = compute_semantic_skill_overlap(
            ["cooking"], ["Python"]
        )
        assert exact == 0
        assert cluster == 0
        assert jaccard == 0.0

    def test_mixed_exact_and_cluster(self):
        jaccard, exact, cluster = compute_semantic_skill_overlap(
            ["Python", "FAISS"], ["Python", "Pinecone"]
        )
        assert exact == 1  # Python
        assert cluster == 1  # FAISS ≈ Pinecone
        assert jaccard == 0.75  # (1.0 + 0.5) / 2

    def test_empty_job_skills(self):
        jaccard, exact, cluster = compute_semantic_skill_overlap(
            ["Python"], []
        )
        assert jaccard == 0.0

    def test_pytorch_tensorflow_cluster_match(self):
        jaccard, exact, cluster = compute_semantic_skill_overlap(
            ["PyTorch"], ["TensorFlow"]
        )
        assert cluster == 1  # same deep_learning_framework cluster


# ── Domain-Aware Features ────────────────────────────────────────────


class TestDomainFeatures:
    def test_detect_seniority_senior(self):
        assert _detect_seniority("Senior AI Engineer") >= 0.6

    def test_detect_seniority_junior(self):
        assert _detect_seniority("Junior Developer") <= 0.3

    def test_detect_seniority_default(self):
        assert _detect_seniority("Software Engineer") == 0.4  # default mid

    def test_get_title_domain_ai(self):
        assert _get_title_domain("Machine Learning Engineer") == "ai_ml"
        assert _get_title_domain("NLP Researcher") == "ai_ml"

    def test_get_title_domain_non_tech(self):
        assert _get_title_domain("HR Manager") == "non_tech"
        assert _get_title_domain("Accountant") == "non_tech"

    def test_get_title_domain_engineering(self):
        assert _get_title_domain("Software Engineer") == "engineering"
        assert _get_title_domain("Backend Developer") == "engineering"

    def test_get_title_domain_management(self):
        assert _get_title_domain("Project Manager") == "management"

    def test_count_quantified_achievements(self):
        text = "Reduced latency by 30%, scaled to 10M users"
        count = _count_quantified_achievements(text)
        assert count >= 2

    def test_count_quantified_achievements_none(self):
        assert _count_quantified_achievements("I like coding") == 0

    def test_keyword_ratio(self):
        text = "I led and managed a team, architected the platform"
        ratio = _keyword_ratio(text, LEADERSHIP_KEYWORDS)
        assert ratio > 0.0

    def test_ai_domain_keywords(self):
        text = "Built RAG pipeline with LLM and transformers for embeddings"
        ratio = _keyword_ratio(text, AI_DOMAIN_KEYWORDS)
        assert ratio > 0.0


class TestTitleDomainPenalty:
    """The title_domain_match feature should penalize non-tech for tech jobs."""

    def setup_method(self):
        self.ai_job = {
            "title": "Senior AI Engineer",
            "required_skills": ["Python", "PyTorch", "RAG"],
            "preferred_skills": ["FAISS"],
            "description": "Build AI systems",
            "experience_required": 5,
        }

    def test_pm_gets_negative_domain_match(self):
        pm = {
            "current_title": "Project Manager",
            "skills": ["Agile", "Jira"],
            "experience_years": 10,
            "text": "Managed projects and teams",
            "education": "MBA",
            "signals": {},
        }
        f = build_redrob_features(pm, self.ai_job)
        # PM should not get positive domain match for AI job
        assert f.title_domain_match <= 0.0

    def test_accountant_gets_negative_domain_match(self):
        acc = {
            "current_title": "Accountant",
            "skills": ["Excel"],
            "experience_years": 5,
            "text": "Managed finances",
            "education": "BCom",
            "signals": {},
        }
        f = build_redrob_features(acc, self.ai_job)
        assert f.title_domain_match < 0.0
        assert f.red_flag_count > 0.0

    def test_ai_engineer_gets_positive_domain_match(self):
        ai = {
            "current_title": "Machine Learning Engineer",
            "skills": ["Python", "PyTorch", "TensorFlow"],
            "experience_years": 6,
            "text": "Built ML models and RAG pipelines with transformers",
            "education": "MS CS",
            "signals": {},
        }
        f = build_redrob_features(ai, self.ai_job)
        assert f.title_domain_match > 0.0
        assert f.ai_domain_score > 0.0


# ── Expanded Evaluation Metrics ──────────────────────────────────────


class TestRecallAtK:
    def test_perfect_recall(self):
        y_true = [1.0, 1.0, 0.0, 0.0]
        y_pred = [3.0, 2.0, 1.0, 0.0]
        assert recall_at_k(y_true, y_pred, k=2) == 1.0

    def test_partial_recall(self):
        y_true = [1.0, 0.0, 0.0, 1.0]
        y_pred = [3.0, 2.0, 1.0, 0.0]
        assert recall_at_k(y_true, y_pred, k=2) == 0.5

    def test_zero_recall(self):
        y_true = [0.0, 0.0, 1.0, 1.0]
        y_pred = [3.0, 2.0, 1.0, 0.0]
        assert recall_at_k(y_true, y_pred, k=2) == 0.0

    def test_no_relevant_items(self):
        y_true = [0.0, 0.0, 0.0]
        y_pred = [3.0, 2.0, 1.0]
        assert recall_at_k(y_true, y_pred, k=2) == 0.0


class TestAveragePrecision:
    def test_perfect_ap(self):
        y_true = [1.0, 1.0, 0.0, 0.0]
        y_pred = [3.0, 2.0, 1.0, 0.0]
        assert average_precision(y_true, y_pred) == 1.0

    def test_imperfect_ap(self):
        y_true = [0.0, 1.0, 0.0, 1.0]
        y_pred = [3.0, 2.0, 1.0, 0.0]
        ap = average_precision(y_true, y_pred)
        assert 0.0 < ap < 1.0

    def test_no_relevant(self):
        y_true = [0.0, 0.0, 0.0]
        y_pred = [3.0, 2.0, 1.0]
        assert average_precision(y_true, y_pred) == 0.0


class TestHitRate:
    def test_hit_in_top_k(self):
        y_true = [0.0, 1.0, 0.0]
        y_pred = [1.0, 3.0, 2.0]
        assert hit_rate(y_true, y_pred, k=1) == 1.0

    def test_no_hit_in_top_k(self):
        y_true = [0.0, 0.0, 1.0]
        y_pred = [3.0, 2.0, 1.0]
        assert hit_rate(y_true, y_pred, k=2) == 0.0


class TestEvaluateQuery:
    def test_returns_all_metrics(self):
        y_true = [1.0, 0.0, 1.0, 0.0]
        y_pred = [3.0, 2.0, 1.0, 0.0]
        metrics = evaluate_query(y_true, y_pred, k_values=[2, 5])
        assert "ndcg@2" in metrics
        assert "precision@2" in metrics
        assert "recall@2" in metrics
        assert "hit_rate@2" in metrics
        assert "mrr" in metrics
        assert "map" in metrics


# ── Submission Reasoning ─────────────────────────────────────────────


class TestReasoningGeneration:
    def test_includes_strengths(self):
        candidate = {
            "current_title": "ML Engineer",
            "skills": ["Python", "PyTorch"],
            "experience_years": 6,
            "text": "Built ML models",
            "signals": {"github_activity": 50},
        }
        job = {
            "title": "Senior AI Engineer",
            "required_skills": ["Python", "PyTorch"],
            "preferred_skills": [],
            "experience_required": 5,
        }
        reasoning = _generate_reasoning("C1", 1.0, candidate, job)
        assert "Skill match" in reasoning or "Selected because" in reasoning

    def test_includes_confidence(self):
        candidate = {
            "current_title": "Accountant",
            "skills": [],
            "experience_years": 2,
            "text": "Managed finances",
            "signals": {},
        }
        reasoning = _generate_reasoning("C2", 0.1, candidate, None)
        assert "Confidence" in reasoning

    def test_flags_missing_skills(self):
        candidate = {
            "current_title": "Developer",
            "skills": [],
            "experience_years": 1,
            "text": "Junior dev",
            "signals": {},
        }
        job = {
            "title": "Senior AI Engineer",
            "required_skills": ["Python", "PyTorch", "RAG", "TensorFlow", "FAISS"],
            "preferred_skills": [],
            "experience_required": 5,
        }
        reasoning = _generate_reasoning("C3", 0.1, candidate, job)
        assert "Missing" in reasoning or "Gaps" in reasoning
