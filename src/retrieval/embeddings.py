"""
Dense embedding retrieval using sentence-transformers and FAISS.
"""

import logging
from hashlib import sha256
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ── Model loading ────────────────────────────────────────────────────

_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def load_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> SentenceTransformer:
    """Load a sentence-transformer model (cached after first load)."""
    if model_name not in _MODEL_CACHE:
        logger.info("loading sentence-transformer model: %s", model_name)
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
        _MODEL_CACHE[model_name].cache_identity = model_name
    return _MODEL_CACHE[model_name]


# ── Encoding ─────────────────────────────────────────────────────────

def encode_texts(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int = 64,
    cache_path: Path | None = None,
) -> np.ndarray:
    """
    Encode texts into dense vectors using sentence-transformers.

    Args:
        model: Loaded SentenceTransformer model.
        texts: List of text strings.
        batch_size: Batch size for encoding.
        cache_path: If provided, save/load embeddings to/from this .npy file.

    Returns:
        numpy array of shape (len(texts), embedding_dim), L2-normalized.
    """
    if cache_path:
        identity = getattr(model, "cache_identity", None) or getattr(model, "model_name_or_path", None)
        if not identity:
            cache_path = None
    if cache_path:
        digest = sha256(identity.encode())
        for text in texts:
            digest.update(sha256(text.encode()).digest())
        key = digest.hexdigest()
        metadata = cache_path.with_suffix(".sha256")
        if cache_path.exists() and metadata.exists() and metadata.read_text() == key:
            return np.load(cache_path).astype(np.float32)

    # Encode
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 100,
        normalize_embeddings=True,
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    # Cache
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        metadata.unlink(missing_ok=True)
        np.save(cache_path, embeddings)
        metadata.write_text(key)
        logger.info("cached %d embeddings (dim=%d) to %s", embeddings.shape[0], embeddings.shape[1], cache_path.name)

    return embeddings


# ── FAISS index ──────────────────────────────────────────────────────

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS IndexFlatIP (inner product = cosine similarity on normalized vectors).
    """
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    logger.info("built FAISS IndexFlatIP (%d vectors, dim=%d)", embeddings.shape[0], dim)
    return index


# ── Search ───────────────────────────────────────────────────────────

def dense_search(
    index: faiss.IndexFlatIP,
    query_embedding: np.ndarray,
    top_k: int = 50,
) -> list[tuple[int, float]]:
    """
    Retrieve top-k candidates by embedding similarity using FAISS.

    Args:
        index: FAISS index built from candidate embeddings.
        query_embedding: Query vector(s) of shape (1, dim) or (dim,).
        top_k: Number of results to return.

    Returns:
        List of (candidate_index, similarity_score) sorted descending.
    """
    query = np.array(query_embedding, dtype=np.float32)
    if query.ndim == 1:
        query = query.reshape(1, -1)

    k = min(top_k, index.ntotal)
    scores, indices = index.search(query, k)
    return [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0]) if idx >= 0]
