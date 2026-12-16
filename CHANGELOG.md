# CareerMind AI changelog

## [2.0.0] - 2026-12-16

### Changed

- Challenge retrieval keeps the original 500 candidates and expands the feature pool to up to 5,000. This gives additional profiles a chance to compete while keeping the default cross-encoder budget at 500 pairs. Later ranking stages can still drop original candidates.
- Retrieval and feature ranks now contribute equal reciprocal-rank votes with a smoothing constant of 60. This retains search evidence when structured profile fields are sparse. The optional cross-encoder contributes 15% after normalization.
- Optional skill and career retrieval use skill clusters and a separate career embedding. They remain opt-in because four-channel fusion had lower recall at 10 than two-channel fusion on the development set.
- Evaluation refits the ranker with one job held out per fold. The train command still fits all labeled jobs for inference.

### Fixed

- Feature rows receive the correct candidate's retrieval scores after filtering and reordering.
- Recall, average precision and ideal DCG include relevant profiles missed by retrieval.
- Embedding caches check model identity and ordered text content. Junior and intern titles can score below the default seniority level.

### Evidence

Both weighted pipelines ranked the same 15 profiles for five jobs with 75 graded judgments.
The table compares v1's Full Pipeline with v2's V2 complete row. Both include all 15 profiles,
so the change to missed-label accounting has no effect on these numbers.

| Metric | v1 | v2 |
|---|---:|---:|
| NDCG@5 | 0.8846 | 0.9407 |
| NDCG@10 | 0.9286 | 0.9490 |
| Precision@10 | 0.4400 | 0.4400 |
| Recall@10 | 0.9333 | 0.9333 |
| MAP | 0.8251 | 0.8983 |

Retrieval alone scored 0.9716 NDCG@10, ahead of both weighted pipelines.
The separate v2 leave-one-job-out trained model reached 0.9771 NDCG@10 and 1.0000 recall@10.
These are small development-set results. The challenge uses a different feature schema.

On the first 1,000 challenge profiles both versions produced valid CSVs with the cross-encoder enabled.
They shared 80 of the top 100 and five of the top ten. The challenge inputs lack relevance labels.
Full 100,000-profile recall and throughput remain unverified.

### Reproduce and migrate

Use the same private input files described in the README in each checkout. Run with
Python 3.14, sentence-transformers 6.3.0, scikit-learn 1.10.0 and one OpenMP thread.

```bash
export OMP_NUM_THREADS=1
# On release/v1
python main.py ablation
python main.py challenge --full --limit 1000 --output outputs/release-v1.csv

# On release/v2
python main.py ablation --channel-k 15 --pool-k 15
python main.py evaluate
python main.py challenge --full --limit 1000 --output outputs/release-v2.csv
python -m pytest -q
```

CSV columns stay the same. Recalibrate score thresholds because rank fusion changes the score scale.
Existing caches rebuild on first use. The v2 `--baseline` flag retains v2 correctness fixes.
Use the v1 branch for historical comparisons. The unused `--retrain` flag was removed.

## [1.0.0] - 2026-12-16

Archived the original published challenge pipeline at `19f0cd8`. It fuses BM25 and MiniLM
results into a 500-profile shortlist and blends feature scores with optional cross-encoder scores.

[2.0.0]: https://github.com/gd3312-beep/CareerMindAI/compare/release/v1...release/v2
[1.0.0]: https://github.com/gd3312-beep/CareerMindAI/tree/release/v1
