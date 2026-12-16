"""
Cross-encoder re-ranker for candidate shortlists.

Uses a cross-encoder model (sentence-transformers CrossEncoder) to jointly
score (query, candidate) pairs. Much more accurate than bi-encoder similarity
but too expensive for full corpus — used only on top-K shortlist.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Lightweight cross-encoder, ~90MB
DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_cross_encoder = None


def load_cross_encoder(model_name: str = DEFAULT_CROSS_ENCODER_MODEL):
    """Load cross-encoder model (singleton)."""
    global _cross_encoder
    if _cross_encoder is not None:
        return _cross_encoder

    from sentence_transformers import CrossEncoder

    logger.info("loading cross-encoder model: %s", model_name)
    _cross_encoder = CrossEncoder(model_name)
    logger.info("cross-encoder loaded")
    return _cross_encoder


def rerank(
    query: str,
    candidates: list[dict],
    candidate_indices: list[int],
    top_k: Optional[int] = None,
    model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
    batch_size: int = 64,
) -> list[tuple[int, float]]:
    """
    Re-rank candidates using a cross-encoder.

    Args:
        query: The job description text.
        candidates: List of parsed candidate dicts.
        candidate_indices: Indices into candidates list (from hybrid retrieval).
        top_k: Return only top K after re-ranking. None = return all.
        model_name: Cross-encoder model to use.
        batch_size: Batch size for inference.

    Returns:
        List of (candidate_index, cross_encoder_score) sorted descending.
    """
    model = load_cross_encoder(model_name)

    # Build (query, candidate_text) pairs
    pairs = []
    for idx in candidate_indices:
        c = candidates[idx]
        candidate_text = c.get("text", "")
        # Truncate to avoid token limit issues (512 tokens ≈ 2000 chars)
        if len(candidate_text) > 2000:
            candidate_text = candidate_text[:2000]
        pairs.append([query, candidate_text])

    # Score all pairs
    logger.info("cross-encoder scoring %d candidates (batch_size=%d)", len(pairs), batch_size)
    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)

    if not isinstance(scores, np.ndarray):
        scores = np.array(scores)

    # Pair indices with scores and sort
    results = list(zip(candidate_indices, scores.tolist()))
    results.sort(key=lambda x: x[1], reverse=True)

    if top_k is not None:
        results = results[:top_k]

    logger.info(
        "cross-encoder re-ranking done: top score=%.4f, bottom score=%.4f",
        results[0][1] if results else 0.0,
        results[-1][1] if results else 0.0,
    )
    return results
