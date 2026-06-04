from src.features.feature_builder import build_features
from src.ranking.ranker import evaluate_ranking, rank_candidates
from src.retrieval.bm25 import bm25_search, build_bm25_index
from src.retrieval.embeddings import build_faiss_index, dense_search, encode_texts, load_embedding_model


def test_bm25_returns_best_keyword_match():
    corpus = ["python machine learning ranking", "frontend react design"]
    results = bm25_search(build_bm25_index(corpus), "python ranking", top_k=1)

    assert results[0][0] == 0
    assert results[0][1] > 0


def test_hashing_dense_search_returns_scores():
    model = load_embedding_model()
    embeddings = encode_texts(model, ["resume parser nlp", "react dashboard"])
    query = encode_texts(model, ["semantic nlp parser"])
    results = dense_search(build_faiss_index(embeddings), query, top_k=2)

    assert len(results) == 2
    assert results[0][1] >= results[1][1]


def test_feature_builder_and_static_ranker():
    candidate = {"skills": ["Python", "NLP"], "experience_years": 3, "education": "MS", "text": "nlp engineer"}
    job = {"required_skills": ["python"], "experience_required": 2, "title": "NLP engineer", "description": "MS preferred"}
    features = build_features(candidate, job, bm25_score=1.0, dense_similarity=0.8)

    ranked = rank_candidates([features.to_list()], ["c1"])
    assert ranked[0][0] == "c1"
    assert ranked[0][1] > 0


def test_evaluate_ranking_metrics():
    metrics = evaluate_ranking([1, 0, 1], [0.9, 0.2, 0.8], [2])

    assert metrics["precision@2"] == 1.0
    assert metrics["mrr"] == 1.0
