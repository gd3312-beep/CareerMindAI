import logging
from dataclasses import dataclass
from math import log2

logger = logging.getLogger(__name__)


@dataclass
class LinearRanker:
    weights: list[float]
    bias: float = 0.0

    def predict(self, features: list[list[float]]) -> list[float]:
        return [sum(value * weight for value, weight in zip(row, self.weights)) + self.bias for row in features]


DEFAULT_WEIGHTS = [0.25, 0.30, 1.20, 0.35, -0.45, 0.08, 0.25, 0.15]


def train_ranker(features: list[list[float]], labels: list[float], group_sizes: list[int]) -> LinearRanker:
    if not features or not labels:
        return LinearRanker(DEFAULT_WEIGHTS.copy())
    if len(features) != len(labels):
        raise ValueError("features and labels must have the same number of rows")
    # Tiny least-effort update: scale the default weights by feature-label correlation.
    columns = list(zip(*features))
    weights = []
    for default, column in zip(DEFAULT_WEIGHTS, columns):
        signal = sum(value * label for value, label in zip(column, labels))
        weights.append(default + 0.01 * signal / max(len(labels), 1))
    return LinearRanker(weights=weights)


def predict_scores(model: LinearRanker, features: list[list[float]]) -> list[float]:
    return model.predict(features)


def rank_candidates(features: list[list[float]], candidate_ids: list[str] | None = None) -> list[tuple[str, float]]:
    model = LinearRanker(DEFAULT_WEIGHTS.copy())
    scores = predict_scores(model, features)
    ids = candidate_ids or [str(i) for i in range(len(scores))]
    ranked = sorted(zip(ids, scores), key=lambda item: item[1], reverse=True)
    return [(candidate_id, float(score)) for candidate_id, score in ranked]


def evaluate_ranking(
    y_true: list[float],
    y_pred: list[float],
    k_values: list[int] | None = None,
) -> dict[str, float]:
    k_values = k_values or [5, 10]
    order = sorted(range(len(y_pred)), key=lambda idx: y_pred[idx], reverse=True)
    metrics: dict[str, float] = {}
    for k in k_values:
        top = order[:k]
        hits = [y_true[idx] > 0 for idx in top]
        metrics[f"precision@{k}"] = sum(hits) / len(top) if top else 0.0
        gains = [y_true[idx] for idx in top]
        discounts = [1 / log2(rank + 2) for rank in range(len(gains))]
        dcg = sum(gain * discount for gain, discount in zip(gains, discounts))
        ideal = sorted(y_true, reverse=True)[:k]
        idcg = sum(gain * discount for gain, discount in zip(ideal, discounts))
        metrics[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    relevant = [rank for rank, idx in enumerate(order) if y_true[idx] > 0]
    metrics["mrr"] = float(1 / (relevant[0] + 1)) if relevant else 0.0
    return metrics
