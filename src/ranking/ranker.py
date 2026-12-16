"""
Learning-to-rank model using scikit-learn HistGradientBoosting.

Uses HistGradientBoostingRegressor as a pointwise ranker: predicts relevance
scores, then sorts candidates by predicted score. This avoids the OpenMP
conflict between XGBoost's native libomp and PyTorch's bundled libomp on macOS.
"""

import json
import logging
import pickle
from math import log2
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

logger = logging.getLogger(__name__)

# Feature names aligned with the feature builder output order
FEATURE_NAMES = [
    "bm25_score",
    "dense_similarity",
    "skill_jaccard",
    "skill_overlap_count",
    "missing_required_skills",
    "experience_years_gap",
    "title_similarity",
    "education_match",
]

# Extended feature names for Redrob challenge data (42 features)
REDROB_FEATURE_NAMES = FEATURE_NAMES + [
    # Skills extended (beyond core 5)
    "skill_proficiency_score",
    "skill_endorsement_score",
    "semantic_skill_overlap",
    "preferred_skill_jaccard",
    # Career extended
    "experience_years_gap",
    "title_similarity",
    "education_match",
    "education_tier",
    "career_stability",
    "career_progression",
    # Title domain
    "exact_title_match",
    "title_domain_match",
    "seniority_level",
    # Resume quality
    "has_quantified_achievements",
    "resume_length_score",
    "keyword_density",
    # Domain relevance
    "leadership_score",
    "production_score",
    "ai_domain_score",
    "scale_score",
    # JD context
    "startup_match",
    "ownership_match",
    # Behavioral
    "profile_completeness",
    "days_since_active",
    "open_to_work",
    "recruiter_response_rate",
    "response_time_norm",
    "notice_period_days",
    "github_activity",
    "interview_completion_rate",
    "offer_acceptance_rate",
    "verification_score",
    "saved_by_recruiters",
    # Composite
    "overall_match_confidence",
    "red_flag_count",
]

# Hand-tuned baseline weights for the 8 core features
DEFAULT_WEIGHTS = np.array([0.25, 0.30, 1.20, 0.35, -0.45, 0.08, 0.25, 0.15], dtype=np.float32)

# Hand-tuned baseline weights for 42 Redrob features (matching RedrobFeatures.to_list() order)
DEFAULT_REDROB_WEIGHTS = np.array([
    # Retrieval (2)
    0.10,   # bm25_score
    0.15,   # dense_similarity
    # Skills (7)
    1.20,   # skill_jaccard — core matching signal
    0.08,   # skill_overlap_count
    -0.50,  # missing_required_skills — penalty
    0.30,   # skill_proficiency_score
    0.08,   # skill_endorsement_score
    0.80,   # semantic_skill_overlap — cluster-aware matching
    0.25,   # preferred_skill_jaccard
    # Career (6)
    0.05,   # experience_years_gap
    0.20,   # title_similarity
    0.10,   # education_match
    0.08,   # education_tier
    0.15,   # career_stability
    0.10,   # career_progression
    # Title domain (3)
    0.30,   # exact_title_match
    1.20,   # title_domain_match — -1.0 for non-tech = strong demote, +1.0 for correct domain = strong boost
    0.15,   # seniority_level
    # Resume quality (3)
    0.12,   # has_quantified_achievements
    0.05,   # resume_length_score
    0.15,   # keyword_density
    # Domain relevance (4)
    0.20,   # leadership_score
    0.25,   # production_score
    0.40,   # ai_domain_score — critical for AI engineer role
    0.15,   # scale_score
    # JD context (2)
    0.20,   # startup_match
    0.15,   # ownership_match
    # Behavioral (11)
    0.05,   # profile_completeness
    -0.05,  # days_since_active
    0.10,   # open_to_work
    0.08,   # recruiter_response_rate
    -0.03,  # response_time_norm
    -0.02,  # notice_period_days
    0.18,   # github_activity
    0.05,   # interview_completion_rate
    0.03,   # offer_acceptance_rate
    0.08,   # verification_score
    0.03,   # saved_by_recruiters
    # Composite (2)
    0.50,   # overall_match_confidence — aggregated signal
    -1.50,  # red_flag_count — hard penalty: non-tech role, missing >80% skills, etc.
], dtype=np.float32)


# ── Training ─────────────────────────────────────────────────────────

def train_ranker(
    features: np.ndarray,
    labels: np.ndarray,
    group_sizes: list[int],
    model_path: Path | None = None,
    max_iter: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    l2_regularization: float = 1.0,
    min_samples_leaf: int = 5,
    **kwargs,
) -> HistGradientBoostingRegressor:
    """
    Train a HistGradientBoosting pointwise ranking model.

    Args:
        features: Feature matrix (n_samples, n_features).
        labels: Relevance labels per sample (continuous or discrete).
        group_sizes: Number of candidates per query group (unused by pointwise,
                     kept for API compatibility).
        model_path: If provided, save the trained model here.
        max_iter: Number of boosting iterations.
        max_depth: Max tree depth.
        learning_rate: Learning rate.
        l2_regularization: L2 regularization strength.
        min_samples_leaf: Minimum samples per leaf node.

    Returns:
        Trained HistGradientBoostingRegressor model.
    """
    features = np.array(features, dtype=np.float32)
    labels = np.array(labels, dtype=np.float32)

    logger.info("training HistGradientBoosting ranker (%d samples, %d groups, %d features)",
                len(labels), len(group_sizes), features.shape[1])

    model = HistGradientBoostingRegressor(
        max_iter=max_iter,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=42,
        l2_regularization=l2_regularization,
        min_samples_leaf=min_samples_leaf,
        max_bins=255,
    )

    model.fit(features, labels)

    if model_path:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        logger.info("saved ranker to %s", model_path.name)

    # Log feature importance via permutation
    n_feat = features.shape[1]
    names = REDROB_FEATURE_NAMES if n_feat > len(FEATURE_NAMES) else FEATURE_NAMES
    try:
        baseline_pred = model.predict(features)
        importance = np.zeros(n_feat)
        for i in range(n_feat):
            perturbed = features.copy()
            np.random.seed(42)
            perturbed[:, i] = np.random.permutation(perturbed[:, i])
            perturbed_pred = model.predict(perturbed)
            importance[i] = np.mean((baseline_pred - perturbed_pred) ** 2)
        if importance.sum() > 0:
            importance = importance / importance.sum()
            for name, imp in sorted(zip(names[:n_feat], importance), key=lambda x: x[1], reverse=True):
                if imp > 0.01:
                    logger.info("  feature importance: %s = %.3f", name, imp)
    except Exception:
        pass

    return model


# ── Prediction ───────────────────────────────────────────────────────

def predict_scores(model: HistGradientBoostingRegressor, features: np.ndarray) -> np.ndarray:
    """Score candidates using the trained model."""
    features = np.array(features, dtype=np.float32)
    return model.predict(features)


def load_ranker(model_path: Path) -> HistGradientBoostingRegressor:
    """Load a trained ranker from disk."""
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    logger.info("loaded ranker from %s", model_path.name)
    return model


# ── Convenience ──────────────────────────────────────────────────────

def _normalize_features(features: np.ndarray) -> np.ndarray:
    """Z-score normalize each feature column to prevent scale dominance."""
    means = features.mean(axis=0)
    stds = features.std(axis=0)
    stds[stds < 1e-9] = 1.0  # avoid division by zero for constant columns
    return (features - means) / stds


def rank_candidates(
    features: list[list[float]] | np.ndarray,
    candidate_ids: list[str] | None = None,
    model: HistGradientBoostingRegressor | None = None,
) -> list[tuple[str, float]]:
    """
    Score and rank candidates.

    If no trained model is provided, uses a normalized weighted sum with
    hand-tuned weights (8-feature or 23-feature depending on input).
    """
    features = np.array(features, dtype=np.float32)

    if model is not None:
        scores = model.predict(features)
    else:
        # Fallback: normalized weighted sum
        n_feat = features.shape[1]
        if n_feat >= len(DEFAULT_REDROB_WEIGHTS):
            w = DEFAULT_REDROB_WEIGHTS[:n_feat]
        else:
            w = DEFAULT_WEIGHTS[:n_feat]

        # Normalize features to prevent raw scale differences from dominating
        normed = _normalize_features(features)
        scores = normed[:, :len(w)] @ w

    ids = candidate_ids or [str(i) for i in range(len(scores))]
    ranked = sorted(zip(ids, scores), key=lambda item: item[1], reverse=True)
    return [(cid, float(score)) for cid, score in ranked]


# ── Evaluation metrics ───────────────────────────────────────────────

def evaluate_ranking(
    y_true: list[float],
    y_pred: list[float],
    k_values: list[int] | None = None,
) -> dict[str, float]:
    """Compute NDCG@K, Precision@K, and MRR for a single query."""
    k_values = k_values or [5, 10]
    order = sorted(range(len(y_pred)), key=lambda idx: y_pred[idx], reverse=True)
    metrics: dict[str, float] = {}
    for k in k_values:
        top = order[:k]
        hits = [y_true[idx] > 0 for idx in top]
        metrics[f"precision@{k}"] = sum(hits) / len(top) if top else 0.0
        gains = [y_true[idx] for idx in top]
        discounts = [1.0 / log2(rank + 2) for rank in range(len(gains))]
        dcg = sum(g * d for g, d in zip(gains, discounts))
        ideal = sorted(y_true, reverse=True)[:k]
        idcg = sum(g * d for g, d in zip(ideal, discounts))
        metrics[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    relevant = [rank for rank, idx in enumerate(order) if y_true[idx] > 0]
    metrics["mrr"] = float(1.0 / (relevant[0] + 1)) if relevant else 0.0
    return metrics
