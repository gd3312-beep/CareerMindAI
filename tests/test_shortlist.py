import numpy as np
import pytest

from src.evaluation import evaluate_pipeline
from src.retrieval.embeddings import encode_texts
from src.retrieval.hybrid import aligned_scores, combine_rankings, expand_shortlist, shortlist


def test_rank_fusion_breaks_ties_by_retrieval_order():
    ranked = combine_rankings(["a", "b", "c"], [("b", 100), ("a", 1), ("c", 0)])
    assert [cid for cid, _ in ranked] == ["a", "b", "c"]
    assert ranked[0][1] == ranked[1][1] > ranked[2][1]


def test_expansion_retains_core_without_duplicates():
    core = [(8, 0.4), (1, 0.3)]
    extra = [(3, 1), (8, 0.9), (4, 0.8)]
    assert expand_shortlist(core, extra, 3) == core + [(3, 1)]


def test_reordered_scores():
    assert aligned_scores([2, 0], [(0, 4), (2, 9)], [(2, 0.7)]) == {
        0: (9, 0.7), 1: (4, 0.0)
    }


def test_missed_positives():
    scores = evaluate_pipeline([{"id": "j"}], [], {"j": {"a": 1, "b": 3}},
                               lambda job, pool: [("a", 1)], [1])
    assert scores["ndcg@1"] == pytest.approx(1 / 3)
    assert scores["recall@1"] == scores["map"] == 0.5
    assert scores["mrr"] == 1


def test_independent_channels_recover_candidates():
    pool = [{"skills": []}, {"skills": ["Py"]}, {"skills": []}]
    hits = shortlist({"required_skills": ["Python"]}, pool, [(0, 1)], [(0, 1)], [(2, 1)], 3, 1)
    assert [i for i, _ in hits] == [0, 1, 2]


def test_cache_checks_text_order_and_model(tmp_path):
    class Encoder:
        cache_identity = "one"
        calls = 0

        def encode(self, texts, **kwargs):
            self.calls += 1
            return np.array([[len(t)] for t in texts])

    model = Encoder()
    path = tmp_path / "vectors.npy"
    for texts in (["a", "bb"], ["a", "bb"], ["bb", "a"]):
        assert encode_texts(model, texts, cache_path=path)[0, 0] == len(texts[0])
    model.cache_identity = "two"
    encode_texts(model, texts, cache_path=path)
    assert model.calls == 3
