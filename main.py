import argparse

from config import ROOT
from src.features.feature_builder import build_feature_matrix
from src.preprocessing.parser import parse_candidate, parse_job_description
from src.ranking.ranker import rank_candidates
from src.retrieval.bm25 import bm25_search, build_bm25_index
from src.retrieval.embeddings import build_faiss_index, dense_search, encode_texts, load_embedding_model


SAMPLE_CANDIDATES = [
    {
        "id": "c1",
        "name": "Anika Rao",
        "skills": ["Python", "ML", "pandas", "scikit-learn", "SQL"],
        "experience_years": "2.5 years",
        "education": "BS Computer Science",
        "summary": "Built churn models and cleaned product analytics datasets.",
    },
    {
        "id": "c2",
        "name": "Marco Chen",
        "skills": ["React", "Node.js", "Postgres", "AWS"],
        "experience_years": "3 years",
        "education": "BS Information Systems",
        "summary": "Full-stack developer for internal hiring dashboards.",
    },
    {
        "id": "c3",
        "name": "Priya Nair",
        "skills": ["Python", "NLP", "PyTorch", "data pipelines"],
        "experience_years": "4 years",
        "education": "MS Data Science",
        "summary": "Worked on resume parsing, semantic search, and ranking experiments.",
    },
]


def retrieve_candidates(query: str, top_k: int) -> list[tuple[str, float]]:
    candidates = [parse_candidate(item) for item in SAMPLE_CANDIDATES]
    job = parse_job_description({"title": query, "description": query, "required_skills": query})
    corpus = [candidate["text"] for candidate in candidates]

    bm25_results = dict(bm25_search(build_bm25_index(corpus), job["text"], top_k=top_k))
    model = load_embedding_model()
    candidate_embeddings = encode_texts(model, corpus)
    query_embedding = encode_texts(model, [job["text"]])
    dense_results = dict(dense_search(build_faiss_index(candidate_embeddings), query_embedding, top_k=top_k))

    scores = {
        idx: (bm25_results.get(idx, 0.0), dense_results.get(idx, 0.0))
        for idx in range(len(candidates))
    }
    features = build_feature_matrix(candidates, job, scores)
    ids = [candidate["id"] for candidate in candidates]
    return rank_candidates(features, ids)[:top_k]


def main():
    parser = argparse.ArgumentParser(description="CareerMind AI")
    parser.add_argument(
        "command",
        choices=["retrieve"],
        help="Pipeline stage to run",
    )
    parser.add_argument("--query", type=str, required=True, help="Job description or query text")
    parser.add_argument("--top-k", type=int, default=3, help="Number of candidates to return")
    args = parser.parse_args()

    print(f"CareerMind AI ({ROOT.name})")
    for rank, (candidate_id, score) in enumerate(retrieve_candidates(args.query, args.top_k), start=1):
        print(f"{rank}. {candidate_id}  score={score:.3f}")


if __name__ == "__main__":
    main()
