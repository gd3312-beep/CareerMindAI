"""
Tests for retrieval modules: BM25, sentence-transformers, FAISS, and hybrid search.
"""

import numpy as np

from src.retrieval.bm25 import bm25_search, build_bm25_index, tokenize
from src.retrieval.embeddings import (
    build_faiss_index,
    dense_search,
    encode_texts,
    load_embedding_model,
)
from src.retrieval.hybrid import hybrid_search, reciprocal_rank_fusion


# ── Tokenizer ────────────────────────────────────────────────────────


class TestTokenize:
    def test_lowercase(self):
        assert tokenize("Hello World") == ["hello", "world"]

    def test_preserves_special_tokens(self):
        tokens = tokenize("C++ and Node.js developer")
        assert "c++" in tokens
        assert "node.js" in tokens

    def test_handles_punctuation(self):
        tokens = tokenize("python, java; sql")
        assert "python" in tokens
        assert "java" in tokens
        assert "sql" in tokens

    def test_empty_string(self):
        assert tokenize("") == []

    def test_numbers(self):
        assert "3" in tokenize("3 years experience")


# ── BM25 ─────────────────────────────────────────────────────────────


class TestBM25:
    def setup_method(self):
        self.corpus = [
            "python machine learning ranking semantic search",
            "frontend react typescript design css",
            "java spring boot microservices kubernetes",
            "python nlp transformers bert text classification",
            "sql database postgres data warehousing",
        ]
        self.index = build_bm25_index(self.corpus)

    def test_returns_correct_type(self):
        results = bm25_search(self.index, "python machine learning")
        assert isinstance(results, list)
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)

    def test_best_match_first(self):
        results = bm25_search(self.index, "python machine learning", top_k=3)
        assert results[0][0] == 0

    def test_nlp_query_finds_nlp_doc(self):
        results = bm25_search(self.index, "nlp transformers bert", top_k=1)
        assert results[0][0] == 3

    def test_scores_are_positive_for_matches(self):
        results = bm25_search(self.index, "python", top_k=5)
        matching = [r for r in results if r[1] > 0]
        assert len(matching) == 2

    def test_top_k_limits_results(self):
        results = bm25_search(self.index, "python", top_k=2)
        assert len(results) == 2

    def test_no_match_returns_zero_scores(self):
        results = bm25_search(self.index, "golang rust wasm", top_k=5)
        assert all(score == 0.0 for _, score in results)

    def test_single_doc_corpus(self):
        index = build_bm25_index(["hello world"])
        results = bm25_search(index, "hello", top_k=1)
        assert len(results) == 1
        assert results[0][1] > 0


# ── Sentence-Transformer Embeddings ──────────────────────────────────


class TestSentenceTransformerEmbeddings:
    def setup_method(self):
        self.model = load_embedding_model()

    def test_model_loads(self):
        assert self.model is not None

    def test_encode_returns_numpy_array(self):
        embeddings = encode_texts(self.model, ["hello world"])
        assert isinstance(embeddings, np.ndarray)

    def test_encode_correct_shape(self):
        embeddings = encode_texts(self.model, ["hello", "world"])
        assert embeddings.shape[0] == 2
        assert embeddings.shape[1] == 384  # MiniLM dim

    def test_embeddings_are_normalized(self):
        embeddings = encode_texts(self.model, ["python machine learning"])
        norm = np.linalg.norm(embeddings[0])
        assert abs(norm - 1.0) < 1e-5

    def test_semantic_similarity(self):
        texts = [
            "python machine learning NLP engineer",
            "deep learning natural language processing",
            "frontend react typescript CSS designer",
        ]
        embeddings = encode_texts(self.model, texts)
        sim_01 = float(embeddings[0] @ embeddings[1])
        sim_02 = float(embeddings[0] @ embeddings[2])
        assert sim_01 > sim_02, "NLP texts should be more similar than NLP vs frontend"

    def test_batch_encoding(self):
        texts = [f"document number {i}" for i in range(50)]
        embeddings = encode_texts(self.model, texts, batch_size=16)
        assert embeddings.shape == (50, 384)


# ── FAISS Index ──────────────────────────────────────────────────────


class TestFAISS:
    def setup_method(self):
        self.model = load_embedding_model()
        self.corpus = [
            "NLP engineer with transformers and BERT experience",
            "React frontend developer with TypeScript",
            "Java backend microservices with Kubernetes",
        ]
        self.embeddings = encode_texts(self.model, self.corpus)
        self.index = build_faiss_index(self.embeddings)

    def test_index_has_correct_count(self):
        assert self.index.ntotal == 3

    def test_search_returns_correct_format(self):
        query = encode_texts(self.model, ["NLP python text processing"])
        results = dense_search(self.index, query, top_k=3)
        assert isinstance(results, list)
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)

    def test_search_finds_best_match(self):
        query = encode_texts(self.model, ["NLP transformers BERT natural language processing"])
        results = dense_search(self.index, query, top_k=3)
        assert results[0][0] == 0, "NLP query should match NLP document"

    def test_scores_are_sorted_descending(self):
        query = encode_texts(self.model, ["search engine"])
        results = dense_search(self.index, query, top_k=3)
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_limits_results(self):
        query = encode_texts(self.model, ["test"])
        results = dense_search(self.index, query, top_k=1)
        assert len(results) == 1

    def test_backend_query_finds_backend_doc(self):
        query = encode_texts(self.model, ["Java Spring Boot microservices backend"])
        results = dense_search(self.index, query, top_k=1)
        assert results[0][0] == 2


# ── Reciprocal Rank Fusion ───────────────────────────────────────────


class TestReciprocalRankFusion:
    def test_fuses_two_lists(self):
        list_a = [(0, 1.0), (1, 0.8), (2, 0.5)]
        list_b = [(1, 0.9), (0, 0.7), (3, 0.3)]
        result = reciprocal_rank_fusion([list_a, list_b])
        indices = [idx for idx, _ in result]
        assert 0 in indices and 1 in indices and 3 in indices

    def test_item_in_both_lists_scores_higher(self):
        list_a = [(0, 1.0), (1, 0.5)]
        list_b = [(0, 0.9), (2, 0.3)]
        result = reciprocal_rank_fusion([list_a, list_b])
        assert result[0][0] == 0

    def test_scores_are_descending(self):
        result = reciprocal_rank_fusion([[(0, 1.0), (1, 0.5)], [(1, 0.9), (0, 0.3)]])
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)

    def test_empty_lists(self):
        assert reciprocal_rank_fusion([[], []]) == []


class TestHybridSearch:
    def test_combines_bm25_and_dense(self):
        bm25 = [(0, 1.0), (1, 0.5), (2, 0.3)]
        dense = [(1, 0.9), (0, 0.4), (3, 0.2)]
        result = hybrid_search(bm25, dense, top_k=4)
        assert len(result) <= 4
        indices = {idx for idx, _ in result}
        assert 0 in indices and 1 in indices

    def test_top_k_limits_output(self):
        bm25 = [(i, 1.0 / (i + 1)) for i in range(10)]
        dense = [(i, 0.5 / (i + 1)) for i in range(10)]
        result = hybrid_search(bm25, dense, top_k=3)
        assert len(result) == 3
