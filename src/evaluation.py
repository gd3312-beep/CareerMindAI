"""
Evaluation module.
Runs the full pipeline against labeled data and reports ranking metrics.

Supports: NDCG@K, Precision@K, Recall@K, MAP, MRR, Hit Rate.
"""

import logging
from math import log2

logger = logging.getLogger(__name__)


def ndcg_at_k(y_true: list[float], y_pred: list[float], k: int, *, all_labels=None) -> float:
    """Compute NDCG@K."""
    order = sorted(range(len(y_pred)), key=lambda i: y_pred[i], reverse=True)
    gains = [y_true[order[i]] if i < len(order) else 0.0 for i in range(k)]
    discounts = [1.0 / log2(i + 2) for i in range(k)]
    dcg = sum(g * d for g, d in zip(gains, discounts))
    ideal = sorted(y_true if all_labels is None else all_labels, reverse=True)[:k]
    idcg = sum(g * d for g, d in zip(ideal, discounts))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(y_true: list[float], y_pred: list[float], k: int) -> float:
    """Compute Precision@K (fraction of top-k that are relevant)."""
    order = sorted(range(len(y_pred)), key=lambda i: y_pred[i], reverse=True)
    hits = sum(1 for i in range(min(k, len(order))) if y_true[order[i]] > 0)
    return hits / k


def recall_at_k(y_true: list[float], y_pred: list[float], k: int, *, all_labels=None) -> float:
    """Compute Recall@K (fraction of all relevant items found in top-k)."""
    total_relevant = sum(y > 0 for y in (y_true if all_labels is None else all_labels))
    if total_relevant == 0:
        return 0.0
    order = sorted(range(len(y_pred)), key=lambda i: y_pred[i], reverse=True)
    hits = sum(1 for i in range(min(k, len(order))) if y_true[order[i]] > 0)
    return hits / total_relevant


def mrr(y_true: list[float], y_pred: list[float]) -> float:
    """Compute Mean Reciprocal Rank."""
    order = sorted(range(len(y_pred)), key=lambda i: y_pred[i], reverse=True)
    for rank, idx in enumerate(order):
        if y_true[idx] > 0:
            return 1.0 / (rank + 1)
    return 0.0


def average_precision(y_true: list[float], y_pred: list[float], *, all_labels=None) -> float:
    """Compute Average Precision for a single query."""
    order = sorted(range(len(y_pred)), key=lambda i: y_pred[i], reverse=True)
    total_relevant = sum(y > 0 for y in (y_true if all_labels is None else all_labels))
    if total_relevant == 0:
        return 0.0

    ap = 0.0
    hits = 0
    for rank, idx in enumerate(order):
        if y_true[idx] > 0:
            hits += 1
            ap += hits / (rank + 1)
    return ap / total_relevant


def hit_rate(y_true: list[float], y_pred: list[float], k: int) -> float:
    """Hit Rate@K: 1 if any relevant item in top-k, else 0."""
    order = sorted(range(len(y_pred)), key=lambda i: y_pred[i], reverse=True)
    for i in range(min(k, len(order))):
        if y_true[order[i]] > 0:
            return 1.0
    return 0.0


def evaluate_query(
    y_true: list[float],
    y_pred: list[float],
    k_values: list[int] | None = None,
    *,
    all_labels: list[float] | None = None,
) -> dict[str, float]:
    """Compute all metrics for a single query."""
    k_values = k_values or [5, 10]
    metrics: dict[str, float] = {}
    for k in k_values:
        metrics[f"ndcg@{k}"] = ndcg_at_k(y_true, y_pred, k, all_labels=all_labels)
        metrics[f"precision@{k}"] = precision_at_k(y_true, y_pred, k)
        metrics[f"recall@{k}"] = recall_at_k(y_true, y_pred, k, all_labels=all_labels)
        metrics[f"hit_rate@{k}"] = hit_rate(y_true, y_pred, k)
    metrics["mrr"] = mrr(y_true, y_pred)
    metrics["map"] = average_precision(y_true, y_pred, all_labels=all_labels)
    return metrics


def evaluate_pipeline(
    jobs: list[dict],
    candidates: list[dict],
    labels: dict[str, dict[str, int]],
    retrieve_and_rank_fn,
    k_values: list[int] | None = None,
) -> dict[str, float]:
    """
    Evaluate the full retrieval+ranking pipeline across all queries.

    Args:
        jobs: List of parsed job descriptions.
        candidates: List of parsed candidate profiles.
        labels: {job_id: {candidate_id: relevance}} ground truth.
        retrieve_and_rank_fn: Function(job, candidates) -> list of (candidate_id, score).
        k_values: K values for NDCG@K and Precision@K.

    Returns:
        Averaged metrics across all queries.
    """
    k_values = k_values or [5, 10]
    all_metrics: list[dict[str, float]] = []

    for job in jobs:
        job_id = job["id"]
        if job_id not in labels:
            continue

        results = retrieve_and_rank_fn(job, candidates)
        candidate_ids = [cid for cid, _score in results]
        pred_scores = [score for _cid, score in results]

        # Build true labels aligned with prediction order
        job_labels = labels[job_id]
        true_labels = [float(job_labels.get(cid, 0)) for cid in candidate_ids]

        # Missing candidates affect the ideal ranking and recall denominator.
        query_metrics = evaluate_query(true_labels, pred_scores, k_values,
                                       all_labels=list(job_labels.values()))
        all_metrics.append(query_metrics)
        logger.info("job=%s  %s", job_id, "  ".join(f"{k}={v:.3f}" for k, v in query_metrics.items()))

    # Average across queries
    if not all_metrics:
        return {}
    avg: dict[str, float] = {}
    for key in all_metrics[0]:
        avg[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
    return avg
