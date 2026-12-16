"""
Tests for data loading and end-to-end integration.
"""

from pathlib import Path

import numpy as np

from src.data_loader import load_candidates, load_jobs, load_relevance_labels
from src.preprocessing.parser import parse_candidate, parse_job_description
from src.retrieval.bm25 import bm25_search, build_bm25_index
from src.retrieval.embeddings import build_faiss_index, dense_search, encode_texts, load_embedding_model
from src.retrieval.hybrid import hybrid_search
from src.features.feature_builder import build_feature_matrix
from src.ranking.ranker import rank_candidates, train_ranker, predict_scores


DATA_DIR = Path(__file__).parent.parent / "data" / "raw"


# ── Data Loading ─────────────────────────────────────────────────────


class TestDataLoading:
    def test_load_candidates(self):
        candidates = load_candidates(DATA_DIR / "candidates.json")
        assert len(candidates) == 15
        assert all("id" in c for c in candidates)

    def test_load_jobs(self):
        jobs = load_jobs(DATA_DIR / "jobs.json")
        assert len(jobs) == 5

    def test_load_relevance_labels(self):
        labels = load_relevance_labels(DATA_DIR / "relevance_labels.csv")
        assert len(labels) == 5

    def test_labels_are_valid_range(self):
        labels = load_relevance_labels(DATA_DIR / "relevance_labels.csv")
        for job_labels in labels.values():
            for score in job_labels.values():
                assert 0 <= score <= 3

    def test_candidate_ids_consistent(self):
        candidates = load_candidates(DATA_DIR / "candidates.json")
        labels = load_relevance_labels(DATA_DIR / "relevance_labels.csv")
        candidate_ids = {c["id"] for c in candidates}
        for job_labels in labels.values():
            for cid in job_labels:
                assert cid in candidate_ids

    def test_job_ids_consistent(self):
        jobs = load_jobs(DATA_DIR / "jobs.json")
        labels = load_relevance_labels(DATA_DIR / "relevance_labels.csv")
        job_ids = {j["id"] for j in jobs}
        for jid in labels:
            assert jid in job_ids


# ── End-to-End Integration ───────────────────────────────────────────


class TestEndToEnd:
    def setup_method(self):
        self.candidates_raw = load_candidates(DATA_DIR / "candidates.json")
        self.candidates = [parse_candidate(c) for c in self.candidates_raw]
        self.corpus = [c["text"] for c in self.candidates]

        self.bm25_index = build_bm25_index(self.corpus)
        self.embed_model = load_embedding_model()
        self.embeddings = encode_texts(self.embed_model, self.corpus)
        self.dense_index = build_faiss_index(self.embeddings)

    def _retrieve(self, query_text, top_k=10):
        job = parse_job_description({"title": query_text, "description": query_text, "required_skills": query_text})
        bm25_results = bm25_search(self.bm25_index, job["text"], top_k=top_k)
        query_emb = encode_texts(self.embed_model, [job["text"]])
        dense_results = dense_search(self.dense_index, query_emb, top_k=top_k)
        hybrid_results = hybrid_search(bm25_results, dense_results, top_k=top_k)
        bm25_dict, dense_dict = dict(bm25_results), dict(dense_results)
        scores = {idx: (bm25_dict.get(idx, 0.0), dense_dict.get(idx, 0.0)) for idx, _ in hybrid_results}
        retrieved = [self.candidates[idx] for idx, _ in hybrid_results]
        features = build_feature_matrix(retrieved, job, scores)
        ids = [self.candidates[idx]["id"] for idx, _ in hybrid_results]
        return rank_candidates(features, ids)

    def test_pipeline_returns_results(self):
        results = self._retrieve("NLP engineer with Python experience")
        assert len(results) > 0

    def test_pipeline_scores_are_floats(self):
        results = self._retrieve("data scientist SQL")
        for cid, score in results:
            assert isinstance(cid, str) and isinstance(score, float)

    def test_different_queries_produce_different_rankings(self):
        nlp = [cid for cid, _ in self._retrieve("NLP transformer BERT")[:3]]
        backend = [cid for cid, _ in self._retrieve("Java Spring Boot microservices")[:3]]
        assert nlp != backend

    def test_top_k_respected(self):
        results = self._retrieve("data science", top_k=3)
        assert len(results) <= 3


class TestTrainAndEvaluate:
    def test_train_evaluate_workflow(self):
        candidates_raw = load_candidates(DATA_DIR / "candidates.json")
        jobs_raw = load_jobs(DATA_DIR / "jobs.json")
        labels = load_relevance_labels(DATA_DIR / "relevance_labels.csv")

        candidates = [parse_candidate(c) for c in candidates_raw]
        corpus = [c["text"] for c in candidates]
        bm25_index = build_bm25_index(corpus)
        embed_model = load_embedding_model()
        embeddings = encode_texts(embed_model, corpus)
        dense_index = build_faiss_index(embeddings)

        all_features, all_labels, group_sizes = [], [], []
        for job_raw in jobs_raw:
            job = parse_job_description(job_raw)
            if job["id"] not in labels:
                continue
            bm25_results = bm25_search(bm25_index, job["text"], top_k=len(candidates))
            query_emb = encode_texts(embed_model, [job["text"]])
            dense_results = dense_search(dense_index, query_emb, top_k=len(candidates))
            bm25_dict, dense_dict = dict(bm25_results), dict(dense_results)
            scores = {idx: (bm25_dict.get(idx, 0.0), dense_dict.get(idx, 0.0)) for idx in range(len(candidates))}
            features = build_feature_matrix(candidates, job, scores)
            job_labels = labels[job["id"]]
            all_features.extend(features)
            all_labels.extend([float(job_labels.get(c["id"], 0)) for c in candidates])
            group_sizes.append(len(candidates))

        model = train_ranker(np.array(all_features), np.array(all_labels), group_sizes)
        scores = predict_scores(model, np.array(all_features[:15]))
        assert len(scores) == 15
