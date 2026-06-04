from collections import Counter
from dataclasses import dataclass
from math import log
import logging
import re

logger = logging.getLogger(__name__)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#.]+", text.lower())


@dataclass
class SimpleBM25:
    docs: list[list[str]]
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        self.doc_freq: Counter[str] = Counter()
        self.doc_len = [len(doc) for doc in self.docs]
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)
        for doc in self.docs:
            self.doc_freq.update(set(doc))

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores: list[float] = []
        n_docs = max(len(self.docs), 1)
        for doc, length in zip(self.docs, self.doc_len):
            counts = Counter(doc)
            score = 0.0
            for token in query_tokens:
                if token not in counts:
                    continue
                idf = log(1 + (n_docs - self.doc_freq[token] + 0.5) / (self.doc_freq[token] + 0.5))
                denom = counts[token] + self.k1 * (1 - self.b + self.b * length / max(self.avgdl, 1))
                score += idf * counts[token] * (self.k1 + 1) / denom
            scores.append(score)
        return scores


def build_bm25_index(corpus: list[str]) -> SimpleBM25:
    tokenized = [tokenize(doc) for doc in corpus]
    return SimpleBM25(tokenized)


def bm25_search(index: SimpleBM25, query: str, top_k: int = 50) -> list[tuple[int, float]]:
    scores = index.get_scores(tokenize(query))
    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    return [(idx, float(score)) for idx, score in ranked[:top_k]]
