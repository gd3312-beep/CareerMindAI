"""
CareerMind AI — Analysis & Results Script

Run this script to generate analysis outputs for the notebook.
Usage: python analysis.py
"""

import json
import csv
import time
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

from config import ROOT
from src.challenge_loader import load_challenge_candidates, load_job_description, CHALLENGE_DIR
from src.preprocessing.parser import parse_redrob_candidate
from src.features.feature_builder import build_redrob_features, build_redrob_feature_matrix, RedrobFeatures
from src.retrieval.bm25 import bm25_search, build_bm25_index
from src.retrieval.embeddings import load_embedding_model, encode_texts, build_faiss_index, dense_search
from src.retrieval.hybrid import hybrid_search
from src.ranking.ranker import rank_candidates, DEFAULT_REDROB_WEIGHTS
from src.submit import generate_submission, validate_submission


def analyze_sample():
    """Run full analysis on the 50-candidate sample and print detailed results."""
    print("=" * 70)
    print("  CareerMind AI — Pipeline Analysis")
    print("=" * 70)

    # ── Load Data ────────────────────────────────────────────────────
    print("\n📂 Loading data...")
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

    candidates_raw = load_challenge_candidates(CHALLENGE_DIR / "sample_candidates.json")
    print(f"  Job: {job['title']}")
    print(f"  Required skills: {len(job['required_skills'])}")
    print(f"  Preferred skills: {len(job['preferred_skills'])}")
    print(f"  Candidates: {len(candidates_raw)}")

    # ── Parse ────────────────────────────────────────────────────────
    print("\n🔄 Parsing candidates...")
    candidates = [parse_redrob_candidate(c) for c in candidates_raw]

    # ── Dataset Statistics ───────────────────────────────────────────
    print("\n📊 Dataset Statistics:")
    exp_years = [c["experience_years"] for c in candidates]
    n_skills = [len(c["skills"]) for c in candidates]
    titles = [c.get("current_title", "Unknown") for c in candidates]

    print(f"  Experience: min={min(exp_years):.1f}, max={max(exp_years):.1f}, mean={np.mean(exp_years):.1f}, median={np.median(exp_years):.1f}")
    print(f"  Skills per candidate: min={min(n_skills)}, max={max(n_skills)}, mean={np.mean(n_skills):.1f}")

    # Title distribution
    title_counts = {}
    for t in titles:
        title_counts[t] = title_counts.get(t, 0) + 1
    print(f"  Unique titles: {len(title_counts)}")
    print("  Top 10 titles:")
    for title, count in sorted(title_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"    {title}: {count}")

    # Education tier distribution
    ed_tiers = [c.get("education_tier", 0) for c in candidates]
    print(f"\n  Education tiers: {dict(sorted([(t, ed_tiers.count(t)) for t in set(ed_tiers)]))}")

    # ── Feature Extraction ───────────────────────────────────────────
    print("\n🧮 Extracting features...")
    corpus = [c["text"] for c in candidates]
    bm25_index = build_bm25_index(corpus)
    embed_model = load_embedding_model()
    embeddings = encode_texts(embed_model, corpus)
    dense_index = build_faiss_index(embeddings)

    retrieve_k = min(len(candidates), 500)
    bm25_results = bm25_search(bm25_index, job["text"], top_k=retrieve_k)
    query_emb = encode_texts(embed_model, [job["text"]])
    dense_results = dense_search(dense_index, query_emb, top_k=retrieve_k)
    hybrid_results = hybrid_search(bm25_results, dense_results, top_k=retrieve_k)

    bm25_dict = dict(bm25_results)
    dense_dict = dict(dense_results)
    scores = {idx: (bm25_dict.get(idx, 0.0), dense_dict.get(idx, 0.0)) for idx, _ in hybrid_results}

    retrieved_candidates = [candidates[idx] for idx, _ in hybrid_results]
    features = build_redrob_feature_matrix(retrieved_candidates, job, scores)
    ids = [candidates[idx]["id"] for idx, _ in hybrid_results]

    # Feature statistics
    feat_matrix = np.array(features, dtype=np.float32)
    feature_names = [
        "bm25", "dense_sim", "skill_jacc", "skill_count", "missing_skills",
        "exp_gap", "title_sim", "edu_match", "proficiency", "endorsement",
        "career_stab", "profile_comp", "days_active", "open_to_work",
        "response_rate", "response_time", "notice_days", "github",
        "interview_rate", "offer_rate", "verify", "saved", "edu_tier",
    ]

    print(f"\n  Feature matrix shape: {feat_matrix.shape}")
    print(f"\n  Feature Statistics (50 candidates):")
    print(f"  {'Feature':<16} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
    print(f"  {'-' * 52}")
    for i, name in enumerate(feature_names):
        col = feat_matrix[:, i]
        print(f"  {name:<16} {col.mean():>8.3f} {col.std():>8.3f} {col.min():>8.3f} {col.max():>8.3f}")

    # ── Ranking ──────────────────────────────────────────────────────
    print("\n🏆 Ranking (normalized weighted sum with 23 Redrob weights):")
    results = rank_candidates(features, ids)

    candidate_lookup = {c["id"]: c for c in candidates}
    print(f"\n  {'Rank':<6} {'ID':<16} {'Score':>8}  {'Title':<32} {'Skills':>6} {'Exp':>5}")
    print(f"  {'-' * 78}")
    for rank, (cid, score) in enumerate(results[:20], 1):
        c = candidate_lookup.get(cid, {})
        title = c.get("current_title", "")[:30]
        n_sk = len(c.get("skills", []))
        exp = c.get("experience_years", 0)
        print(f"  {rank:<6} {cid:<16} {score:>8.4f}  {title:<32} {n_sk:>6} {exp:>5.1f}")

    # ── Skill Analysis (top 5 candidates) ────────────────────────────
    print("\n\n🔍 Top 5 Candidate Skill Analysis:")
    required_set = set(s.lower() for s in job["required_skills"])
    for rank, (cid, score) in enumerate(results[:5], 1):
        c = candidate_lookup.get(cid, {})
        c_skills = set(s.lower() for s in c.get("skills", []))
        matched = required_set & c_skills
        missing = required_set - c_skills
        signals = c.get("signals", {})

        print(f"\n  #{rank} {cid} — {c.get('current_title', 'N/A')}")
        print(f"    Score: {score:.4f}")
        print(f"    Matched skills ({len(matched)}): {', '.join(sorted(matched)[:8])}...")
        print(f"    Missing skills ({len(missing)}): {', '.join(sorted(missing)[:5])}...")
        print(f"    Experience: {c.get('experience_years', 0):.1f} years")
        print(f"    GitHub: {signals.get('github_activity', 0)}")
        print(f"    Response rate: {signals.get('recruiter_response_rate', 0):.2f}")
        print(f"    Verification: email={signals.get('verified_email', False)}, phone={signals.get('verified_phone', False)}")

    # ── Weight Analysis ──────────────────────────────────────────────
    print("\n\n⚖️  Default Redrob Weight Analysis:")
    print(f"  {'Feature':<20} {'Weight':>8}")
    print(f"  {'-' * 30}")
    for name, w in sorted(zip(feature_names, DEFAULT_REDROB_WEIGHTS), key=lambda x: abs(x[1]), reverse=True):
        print(f"  {name:<20} {w:>+8.2f}")

    # ── Submission ───────────────────────────────────────────────────
    output_path = ROOT / "outputs" / "submission.csv"
    generate_submission(results, candidate_lookup, output_path, top_k=min(50, len(results)))
    all_ids = {c["id"] for c in candidates}
    is_valid, errors = validate_submission(output_path, all_ids, top_k=min(50, len(results)))
    print(f"\n\n📄 Submission: {'✓ VALID' if is_valid else '✗ INVALID'}")
    if errors:
        for e in errors:
            print(f"  - {e}")

    print(f"\n{'=' * 70}")
    print("  Analysis complete.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    analyze_sample()
