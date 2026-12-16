"""
CareerMind AI — entry point.

Usage:
    python main.py retrieve --query "NLP engineer with Python experience"
    python main.py evaluate
    python main.py train
    python main.py challenge --sample
    python main.py challenge --full --limit 1000
"""

import argparse
import logging
import time
import os
import sys

# macOS FAISS and PyTorch can load conflicting OpenMP runtimes.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path

import numpy as np

from config import ROOT, TOP_K
from src.data_loader import load_candidates, load_jobs, load_relevance_labels
from src.evaluation import evaluate_pipeline
from src.features.feature_builder import build_feature_matrix, build_redrob_feature_matrix
from src.preprocessing.parser import parse_candidate, parse_job_description, parse_redrob_candidate
from src.ranking.ranker import load_ranker, predict_scores, rank_candidates, train_ranker
from src.retrieval.bm25 import bm25_search, build_bm25_index
from src.retrieval.embeddings import build_faiss_index, dense_search, encode_texts, load_embedding_model
from src.retrieval.hybrid import aligned_scores, combine_rankings, expand_shortlist, hybrid_search, shortlist

logging.basicConfig(
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

MODEL_PATH = ROOT / "outputs" / "ranker.pkl"
EMBEDDINGS_CACHE = ROOT / "outputs" / "candidate_embeddings.npy"
CHALLENGE_EMBEDDINGS_CACHE = ROOT / "outputs" / "challenge_embeddings.npy"
CHALLENGE_MODEL_PATH = ROOT / "outputs" / "challenge_ranker.pkl"


# ── Pipeline Helpers ─────────────────────────────────────────────────

def build_pipeline(candidates_raw: list[dict], parse_fn=parse_candidate, cache_path=None):
    """Pre-build indexes from candidate pool."""
    candidates = [parse_fn(c) for c in candidates_raw]
    corpus = [c["text"] for c in candidates]

    bm25_index = build_bm25_index(corpus)

    embed_model = load_embedding_model()
    embeddings = encode_texts(embed_model, corpus, cache_path=cache_path or EMBEDDINGS_CACHE)
    dense_index = build_faiss_index(embeddings)

    return candidates, corpus, bm25_index, embed_model, dense_index


def retrieve_and_rank(
    job, candidates, corpus, bm25_index, embed_model, dense_index,
    model=None, top_k=50, use_redrob_features=False, preserve_retrieval=True,
):
    """Run hybrid retrieval + feature extraction + ranking for one job."""
    if top_k <= 0 or not candidates:
        return []
    pool_size = max(top_k, TOP_K) if preserve_retrieval else top_k
    bm25_results = bm25_search(bm25_index, job["text"], top_k=pool_size)
    query_emb = encode_texts(embed_model, [job["text"]])
    dense_results = dense_search(dense_index, query_emb, top_k=pool_size)
    hybrid_results = hybrid_search(bm25_results, dense_results, top_k=pool_size)

    scores = aligned_scores([idx for idx, _ in hybrid_results], bm25_results, dense_results)

    retrieved_candidates = [candidates[idx] for idx, _ in hybrid_results]

    if use_redrob_features:
        features = build_redrob_feature_matrix(retrieved_candidates, job, scores)
    else:
        features = build_feature_matrix(retrieved_candidates, job, scores)

    ids = [candidates[idx]["id"] for idx, _ in hybrid_results]
    ranked = rank_candidates(features, ids, model=model)
    if preserve_retrieval:
        ranked = combine_rankings(ids, ranked)
    return ranked[:top_k]


# ── Commands ─────────────────────────────────────────────────────────

def cmd_retrieve(args):
    """Retrieve and rank candidates for a free-text query."""
    candidates_raw = load_candidates()
    candidates, corpus, bm25_index, embed_model, dense_index = build_pipeline(candidates_raw)

    model = None
    if MODEL_PATH.exists():
        model = load_ranker(MODEL_PATH)
        logger.info("using trained ranker from %s", MODEL_PATH.name)

    job = parse_job_description({
        "title": args.query, "description": args.query, "required_skills": args.query,
    })

    results = retrieve_and_rank(
        job, candidates, corpus, bm25_index, embed_model, dense_index,
        model=model, top_k=args.top_k,
    )

    print(f"\nQuery: {args.query}")
    print(f"{'Rank':<6} {'ID':<6} {'Score':>8}")
    print("-" * 22)
    for rank, (cid, score) in enumerate(results[:args.top_k], 1):
        print(f"{rank:<6} {cid:<6} {score:>8.3f}")


def fit_jobs(jobs, labels, candidates, corpus, bm25_index, embed_model, dense_index, path=None):
    all_features, all_labels, group_sizes = [], [], []

    for job in jobs:
        job_id = job["id"]
        if job_id not in labels:
            continue
        bm25_results = bm25_search(bm25_index, job["text"], top_k=len(candidates))
        query_emb = encode_texts(embed_model, [job["text"]])
        dense_results = dense_search(dense_index, query_emb, top_k=len(candidates))
        bm25_dict, dense_dict = dict(bm25_results), dict(dense_results)
        scores = {idx: (bm25_dict.get(idx, 0.0), dense_dict.get(idx, 0.0)) for idx in range(len(candidates))}
        features = build_feature_matrix(candidates, job, scores)
        job_labels = labels[job_id]
        query_labels = [float(job_labels.get(c["id"], 0)) for c in candidates]
        all_features.extend(features)
        all_labels.extend(query_labels)
        group_sizes.append(len(candidates))

    logger.info("training data: %d samples, %d groups", len(all_labels), len(group_sizes))
    return train_ranker(np.array(all_features), np.array(all_labels), group_sizes, model_path=path)


def cmd_train(args):
    jobs = [parse_job_description(j) for j in load_jobs()]
    fit_jobs(jobs, load_relevance_labels(), *build_pipeline(load_candidates()), path=MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


def cmd_evaluate(args):
    """Evaluate pipeline against labeled data."""
    candidates_raw = load_candidates()
    jobs_raw = load_jobs()
    labels = load_relevance_labels()

    candidates, corpus, bm25_index, embed_model, dense_index = build_pipeline(candidates_raw)
    jobs = [parse_job_description(j) for j in jobs_raw]

    def pipeline_fn(job, _):
        train_jobs = [other for other in jobs if other["id"] != job["id"] and other["id"] in labels]
        if not train_jobs:
            raise ValueError("Evaluation requires at least two labeled jobs")
        model = fit_jobs(train_jobs, labels, candidates, corpus, bm25_index, embed_model, dense_index)
        return retrieve_and_rank(job, candidates, corpus, bm25_index, embed_model, dense_index,
                                 model=model, top_k=TOP_K)

    metrics = evaluate_pipeline(jobs, candidates, labels, pipeline_fn)
    tag = "leave-one-job-out"
    print(f"\n{'=' * 44}")
    print(f"  CareerMind AI — Evaluation ({tag})")
    print(f"{'=' * 44}")
    for metric, value in sorted(metrics.items()):
        print(f"  {metric:<16} {value:.4f}")
    print(f"{'=' * 44}")


def career_search(job, candidates, model, limit, cache_path=None):
    texts = [" ".join([c.get("current_title", ""), c.get("experience_text", "")]).strip()
             for c in candidates]
    vectors = encode_texts(model, texts, cache_path=cache_path)
    query = encode_texts(model, [job["title"] + " " + job["description"]])
    hits = dense_search(build_faiss_index(vectors), query, len(texts))
    return [(i, score) for i, score in hits if texts[i]][:limit]


def blend_cross_encoder(job, candidates, ranked):
    from src.retrieval.reranker import rerank

    positions = {c["id"]: i for i, c in enumerate(candidates)}
    indices = [positions[cid] for cid, _ in ranked]
    cross = dict(rerank(job["text"], candidates, indices))

    def normalize(values):
        values = np.asarray(values)
        return (values - values.min()) / (np.ptp(values) or 1.0)

    features = normalize([score for _, score in ranked])
    semantic = normalize([cross[i] for i in indices])
    blended = [(cid, float(score)) for (cid, _), score in zip(ranked, 0.85 * features + 0.15 * semantic)]
    return sorted(blended, key=lambda pair: pair[1], reverse=True)


def cmd_challenge(args):
    """Run pipeline on the Redrob challenge dataset."""
    from src.challenge_loader import load_challenge_candidates, load_job_description
    from src.submit import generate_submission, validate_submission

    t0 = time.time()

    # Load JD
    jd_raw = load_job_description()
    job = {
        "id": jd_raw["id"],
        "title": jd_raw["title"],
        "required_skills": jd_raw["required_skills"],
        "preferred_skills": jd_raw["preferred_skills"],
        "description": jd_raw["description"],
        "experience_required": jd_raw["experience_required"],
        "text": jd_raw["description"],
    }

    # Load candidates
    if args.sample:
        from src.challenge_loader import CHALLENGE_DIR
        candidates_raw = load_challenge_candidates(CHALLENGE_DIR / "sample_candidates.json")
        cache_path = ROOT / "outputs" / "sample_challenge_embeddings.npy"
    else:
        limit = args.limit if args.limit else None
        candidates_raw = load_challenge_candidates(limit=limit)
        cache_path = CHALLENGE_EMBEDDINGS_CACHE

    # Build pipeline
    logger.info("parsing %d candidates...", len(candidates_raw))
    candidates, corpus, bm25_index, embed_model, dense_index = build_pipeline(
        candidates_raw, parse_fn=parse_redrob_candidate, cache_path=cache_path,
    )

    bm25 = bm25_search(bm25_index, job["text"], len(candidates))
    query = encode_texts(embed_model, [job["text"]])
    dense = dense_search(dense_index, query, len(candidates))
    core = hybrid_search(bm25[:500], dense[:500], top_k=500)
    fused = core
    if not args.baseline:
        if args.extra_channels:
            career = career_search(job, candidates, embed_model, args.channel_k,
                                   cache_path.with_suffix(".career.npy"))
            extra = shortlist(job, candidates, bm25[:args.channel_k], dense[:args.channel_k],
                              career, args.pool_k, args.channel_k)
        else:
            extra = hybrid_search(bm25[:args.channel_k], dense[:args.channel_k], top_k=args.pool_k)
        fused = expand_shortlist(core, extra, args.pool_k)
        logger.info("retained %d original candidates, added %d", min(len(core), len(fused)),
                    max(0, len(fused) - len(core)))
    indices = [idx for idx, _ in fused]
    scores = aligned_scores(indices, bm25, dense)
    selected = [candidates[idx] for idx in indices]
    features = build_redrob_feature_matrix(selected, job, scores)
    ids = [candidate["id"] for candidate in selected]
    model = load_ranker(CHALLENGE_MODEL_PATH) if CHALLENGE_MODEL_PATH.exists() else None
    results = rank_candidates(features, ids, model=model)
    if not args.baseline:
        # Reserved slots control admission only. Use wider fusion scores for ranking.
        wider_scores = dict(extra)
        retrieval_order = sorted(fused, key=lambda hit: wider_scores.get(hit[0], 0), reverse=True)
        results = combine_rankings([candidates[i]["id"] for i, _ in retrieval_order], results)
    logger.info("feature-ranked %d candidates", len(results))
    use_cross_encoder = not args.no_rerank
    if use_cross_encoder:
        results = results[:500 if args.baseline else args.rerank_k]
        results = blend_cross_encoder(job, candidates, results)
    elapsed = time.time() - t0

    # Print top results
    n_display = min(args.top_k, len(results))
    print(f"\n{'=' * 70}")
    print(f"  Challenge Results ({len(candidates_raw)} candidates, {elapsed:.1f}s)")
    print(f"{'=' * 70}")
    mode = "trained model" if model else "weighted features"
    if not args.baseline:
        mode = f"retrieval + {mode} (rank fusion)"
    if use_cross_encoder:
        mode += " + cross-encoder (85/15)"
    print(f"  Ranking mode: {mode}")
    print(f"  {'Rank':<6} {'ID':<16} {'Score':>10}  {'Title'}")
    print(f"  {'-' * 64}")

    candidate_lookup = {c["id"]: c for c in candidates}
    for rank, (cid, score) in enumerate(results[:n_display], 1):
        c = candidate_lookup.get(cid, {})
        title = c.get("current_title", c.get("headline", ""))[:30]
        print(f"  {rank:<6} {cid:<16} {score:>10.4f}  {title}")

    print(f"  {'=' * 64}\n")

    # Generate submission CSV with rich reasoning
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = ROOT / "outputs" / "submission.csv"

    generate_submission(results, candidate_lookup, output_path, top_k=100, job=job)
    print(f"Submission saved to: {output_path}")

    # Validate
    all_ids = {c["id"] for c in candidates}
    is_valid, errors = validate_submission(output_path, all_ids, top_k=min(100, len(results)))
    if is_valid:
        print("✓ Submission validation PASSED")
    else:
        print("✗ Submission validation FAILED:")
        for err in errors:
            print(f"  - {err}")


def cmd_ablation(args):
    """Run ablation study comparing pipeline components."""
    candidates_raw = load_candidates()
    jobs_raw = load_jobs()
    labels = load_relevance_labels()

    candidates, corpus, bm25_index, embed_model, dense_index = build_pipeline(candidates_raw)
    jobs = [parse_job_description(j) for j in jobs_raw]

    def bm25_only(job, _):
        results = bm25_search(bm25_index, job["text"], top_k=TOP_K)
        return [(candidates[idx]["id"], score) for idx, score in results]

    def dense_only(job, _):
        query_emb = encode_texts(embed_model, [job["text"]])
        results = dense_search(dense_index, query_emb, top_k=TOP_K)
        return [(candidates[idx]["id"], score) for idx, score in results]

    def hybrid_only(job, _):
        bm25_r = bm25_search(bm25_index, job["text"], top_k=TOP_K)
        query_emb = encode_texts(embed_model, [job["text"]])
        dense_r = dense_search(dense_index, query_emb, top_k=TOP_K)
        hybrid_r = hybrid_search(bm25_r, dense_r, top_k=TOP_K)
        return [(candidates[idx]["id"], score) for idx, score in hybrid_r]

    def multi(job, _, with_features=False, trained=False, preserve=False):
        limit = args.channel_k
        lexical = bm25_search(bm25_index, job["text"], len(candidates))
        dense = dense_search(dense_index, encode_texts(embed_model, [job["text"]]), len(candidates))
        career = career_search(job, candidates, embed_model, limit, ROOT / "outputs" / "career.npy")
        fused = shortlist(job, candidates, lexical[:limit], dense[:limit], career, args.pool_k, limit)
        if preserve:
            core = hybrid_search(lexical[:10], dense[:10], top_k=10)
            fused = expand_shortlist(core, fused, args.pool_k)
        if not with_features:
            # An expanded shortlist reserves core slots, so preserve its order in metrics.
            return [(candidates[i]["id"], -rank) for rank, (i, _) in enumerate(fused)]
        indices = [i for i, _ in fused]
        scores = aligned_scores(indices, lexical, dense)
        rows = build_feature_matrix([candidates[i] for i in indices], job, scores)
        model = None
        if trained:
            others = [j for j in jobs if j["id"] != job["id"] and j["id"] in labels]
            model = fit_jobs(others, labels, candidates, corpus, bm25_index, embed_model, dense_index)
        return rank_candidates(rows, [candidates[i]["id"] for i in indices], model=model)

    configs = [
        ("BM25 Only", bm25_only),
        ("Dense Only", dense_only),
        ("Hybrid (RRF)", hybrid_only),
        ("Aligned baseline", lambda job, _: retrieve_and_rank(job, candidates, corpus, bm25_index,
                                                              embed_model, dense_index, top_k=args.pool_k,
                                                              preserve_retrieval=False)),
        ("V2 complete", lambda job, _: retrieve_and_rank(job, candidates, corpus, bm25_index,
                                                        embed_model, dense_index, top_k=len(candidates))),
        ("Four channels", multi),
        ("Expanded pool", lambda j, p: multi(j, p, preserve=True)),
        ("Expanded + ML", lambda j, p: multi(j, p, True, True, preserve=True)),
        ("Four + features", lambda j, p: multi(j, p, True)),
        ("Four + held-out ML", lambda j, p: multi(j, p, True, True)),
        ("Four + features + CE", lambda j, p: blend_cross_encoder(j, p, multi(j, p, True))),
    ]

    print(f"\n{'=' * 70}")
    print(f"  CareerMind AI — Ablation Study")
    print(f"{'=' * 70}")
    print(f"  {'Model':<20} {'NDCG@5':>8} {'NDCG@10':>8} {'P@10':>8} {'R@10':>8} {'R@5':>8} {'MAP':>8} R@{args.pool_k}")
    print(f"  {'-' * 64}")

    for name, fn in configs:
        metrics = evaluate_pipeline(jobs, candidates, labels, fn, sorted({5, 10, args.pool_k}))
        if metrics:
            print(
                f"  {name:<20}"
                f" {metrics.get('ndcg@5', 0):>8.4f}"
                f" {metrics.get('ndcg@10', 0):>8.4f}"
                f" {metrics.get('precision@10', 0):>8.4f}"
                f" {metrics.get('recall@10', 0):>8.4f}"
                f" {metrics.get('recall@5', 0):>8.4f}"
                f" {metrics.get('map', 0):>8.4f}"
                f" {metrics[f'recall@{args.pool_k}']:>8.4f}"
            )
        else:
            print(f"  {name:<20}  (no labeled data)")

    print(f"  {'=' * 64}\n")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CareerMind AI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_retrieve = subparsers.add_parser("retrieve", help="Retrieve candidates for a query")
    p_retrieve.add_argument("--query", type=str, required=True)
    p_retrieve.add_argument("--top-k", type=int, default=10)

    subparsers.add_parser("train", help="Train ranking model on labeled data")

    p_eval = subparsers.add_parser("evaluate", help="Evaluate pipeline against labeled data")
    p_eval.add_argument("--verbose", action="store_true")

    p_challenge = subparsers.add_parser("challenge", help="Run on Redrob challenge dataset")
    p_challenge.add_argument("--sample", action="store_true", help="Use 50-candidate sample")
    p_challenge.add_argument("--full", action="store_true", help="Use full 100K dataset")
    p_challenge.add_argument("--limit", type=int, default=None, help="Limit number of candidates")
    p_challenge.add_argument("--top-k", type=int, default=20, help="Number of results to display")
    p_challenge.add_argument("--output", type=str, default=None, help="Output CSV path")
    p_challenge.add_argument("--no-rerank", action="store_true", help="Skip cross-encoder re-ranking")
    p_challenge.add_argument("--baseline", action="store_true", help="Two-channel top 500 with aligned scores")
    p_challenge.add_argument("--extra-channels", action="store_true", help="Add skill and career channels")
    p_challenge.add_argument("--channel-k", type=int, default=5000)
    p_challenge.add_argument("--pool-k", type=int, default=5000)
    p_challenge.add_argument("--rerank-k", type=int, default=500)

    ablation = subparsers.add_parser("ablation", help="Compare retrieval and ranking on labeled jobs")
    ablation.add_argument("--channel-k", type=int, default=10)
    ablation.add_argument("--pool-k", type=int, default=10)

    args = parser.parse_args()
    if args.command in {"challenge", "ablation"} and min(args.channel_k, args.pool_k) <= 0:
        parser.error("channel-k and pool-k must be positive")
    if args.command == "challenge":
        if args.rerank_k < 100 or args.pool_k < 500 or args.channel_k < 500:
            parser.error("challenge requires channel-k and pool-k >= 500 and rerank-k >= 100")
        if args.baseline and args.extra_channels:
            parser.error("choose either --baseline or --extra-channels")

    if args.command == "retrieve":
        cmd_retrieve(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "challenge":
        cmd_challenge(args)
    elif args.command == "ablation":
        cmd_ablation(args)


if __name__ == "__main__":
    main()
