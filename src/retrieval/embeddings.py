import logging
from dataclasses import dataclass
from hashlib import md5
from math import sqrt

from src.retrieval.bm25 import tokenize

logger = logging.getLogger(__name__)


@dataclass
class HashingEmbeddingModel:
    n_features: int = 384

    def encode_one(self, text: str) -> list[float]:
        vector = [0.0] * self.n_features
        tokens = tokenize(text)
        grams = tokens + [f"{left}_{right}" for left, right in zip(tokens, tokens[1:])]
        for gram in grams:
            idx = int(md5(gram.encode("utf-8")).hexdigest(), 16) % self.n_features
            vector[idx] += 1.0
        norm = sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


def load_embedding_model(model_name: str = "hashing") -> HashingEmbeddingModel:
    logger.info("using lightweight hashing embeddings (%s)", model_name)
    return HashingEmbeddingModel()


def encode_texts(model: HashingEmbeddingModel, texts: list[str], batch_size: int = 64) -> list[list[float]]:
    return [model.encode_one(text) for text in texts]


def build_faiss_index(embeddings: list[list[float]]) -> list[list[float]]:
    return embeddings


def dense_search(
    index: list[list[float]],
    query_embedding: list[list[float]] | list[float],
    top_k: int = 50,
) -> list[tuple[int, float]]:
    query = query_embedding[0] if query_embedding and isinstance(query_embedding[0], list) else query_embedding
    scores = [sum(left * right for left, right in zip(row, query)) for row in index]
    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    return [(idx, float(score)) for idx, score in ranked[:top_k]]
