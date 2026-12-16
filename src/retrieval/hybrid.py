"""
Hybrid retrieval.
Combines BM25 lexical scores and dense embedding scores using Reciprocal Rank Fusion.

Reference: Cormack et al. (2009) — Reciprocal Rank Fusion outperforms Condorcet
and individual Rank Learning Methods. SIGIR 2009.
"""

import logging

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    result_lists: list[list[tuple[int, float]]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """
    Combine multiple ranked result lists using Reciprocal Rank Fusion.

    For each result list, each item gets score = 1 / (k + rank).
    Scores are summed across all lists.

    Args:
        result_lists: List of ranked result lists, each containing (index, score) tuples.
        k: Smoothing constant (default 60 from original paper).

    Returns:
        Fused ranked list of (index, rrf_score) tuples, sorted descending.
    """
    rrf_scores: dict[int, float] = {}
    for results in result_lists:
        for rank, (idx, _score) in enumerate(results):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)

    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return fused


def shortlist(job, candidates, bm25, dense, career, limit, skill_limit):
    """Fuse independent channels, preserving original row IDs until feature extraction."""
    from src.preprocessing.skill_normalizer import compute_semantic_skill_overlap

    skills = []
    for idx, candidate in enumerate(candidates):
        score, _, _ = compute_semantic_skill_overlap(candidate["skills"], job["required_skills"])
        if score > 0:
            skills.append((idx, score))
    skills.sort(key=lambda item: item[1], reverse=True)
    channels = [bm25, dense, skills[:skill_limit], career]
    fused = reciprocal_rank_fusion(channels)
    logger.info("BM25=%d dense=%d skills=%d career=%d union=%d shortlist=%d",
                *map(len, channels), len(fused), min(len(fused), limit))
    return fused[:limit]


def aligned_scores(indices, bm25, dense):
    lexical, semantic = dict(bm25), dict(dense)
    return {row: (lexical.get(idx, 0.0), semantic.get(idx, 0.0))
            for row, idx in enumerate(indices)}


def expand_shortlist(core, extra, limit):
    """Reserve the original shortlist and fill spare slots from additional channels."""
    seen = {idx for idx, _ in core}
    return (core + [hit for hit in extra if hit[0] not in seen])[:limit]


def combine_rankings(retrieval_ids, feature_results):
    """Give retrieval and feature order equal votes, independent of score scale."""
    positions = {cid: rank for rank, cid in enumerate(retrieval_ids, 1)}
    combined = [
        (cid, 1 / (60 + positions[cid]) + 1 / (60 + rank))
        for rank, (cid, _) in enumerate(feature_results, 1)
    ]
    return sorted(combined, key=lambda pair: (-pair[1], positions[pair[0]]))


def hybrid_search(
    bm25_results: list[tuple[int, float]],
    dense_results: list[tuple[int, float]],
    top_k: int = 50,
    k: int = 60,
) -> list[tuple[int, float]]:
    """
    Run hybrid retrieval combining BM25 and dense search results.

    Args:
        bm25_results: Ranked results from BM25 retrieval.
        dense_results: Ranked results from dense embedding retrieval.
        top_k: Number of candidates to return.
        k: RRF smoothing constant.

    Returns:
        Top-k fused results as (index, score) tuples.
    """
    fused = reciprocal_rank_fusion([bm25_results, dense_results], k=k)
    logger.info(
        "hybrid search: %d BM25 + %d dense → %d fused, returning top %d",
        len(bm25_results),
        len(dense_results),
        len(fused),
        min(top_k, len(fused)),
    )
    return fused[:top_k]
