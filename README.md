# CareerMind AI

CareerMind AI ranks candidate profiles against a job description for the Redrob India Runs Data & AI Challenge. See the [changelog](CHANGELOG.md) for the v1 comparison and migration notes.

## Challenge pipeline

```text
Job description + candidate profiles
                |
       BM25 and MiniLM / FAISS
                |
       Reciprocal rank fusion
       Keep the original 500 and expand to 5,000
                |
       Combine retrieval and feature ranks
                |
       Optional cross-encoder on up to 500 pairs
                |
       Top 100 CSV with explanations
```

## Quick Start

### Prerequisites

- Python 3.11+ (tested on 3.14)
- macOS / Linux

### Setup

```bash
git clone --branch release/v2 https://github.com/gd3312-beep/CareerMindAI.git
cd CareerMindAI

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# macOS only: install OpenMP for FAISS
brew install libomp
```

### Run Challenge (100K candidates)

Place the supplied `job_description.docx` and `sample_candidates.json` (sample mode) or `candidates.jsonl` (full mode) in `India_runs_data_and_ai_challenge/`. The challenge files are distributed separately from this repository. The first run downloads the embedding model and, by default, a cross-encoder model. Pass `--no-rerank` to skip the cross-encoder.

```bash
# Sample mode (50 candidates)
python main.py challenge --sample --top-k 10

# Full mode (100,000 candidates)
python main.py challenge --full

# Limited mode (first 1000 candidates)
python main.py challenge --full --limit 1000 --top-k 20
```

### Train & Evaluate (labeled test data)

Place `candidates.json`, `jobs.json`, and `relevance_labels.csv` in `data/raw/` before running these commands.

```bash
# Train ranking model
python main.py train

# Evaluate against ground truth
python main.py evaluate

# Ad-hoc retrieval
python main.py retrieve --query "NLP engineer with Python and transformers"
```

### Run Tests

The challenge and integration tests require the respective local input files above. To run the preprocessing tests without those files, use `python -m pytest tests/test_preprocessing.py -q`.

```bash
python -m pytest tests/ -v
```

---

## Features

### Selected features

| # | Feature | Category | Description |
|---|---------|----------|-------------|
| 1 | `bm25_score` | Retrieval | BM25 lexical match score |
| 2 | `dense_similarity` | Retrieval | Cosine similarity from MiniLM-L6-v2 |
| 3 | `skill_jaccard` | Skills | Jaccard similarity of normalized skill sets |
| 4 | `skill_overlap_count` | Skills | Count of matching required skills |
| 5 | `missing_required_skills` | Skills | Number of required skills candidate lacks |
| 6 | `skill_proficiency_score` | Skills | Weighted score from proficiency levels |
| 7 | `skill_endorsement_score` | Skills | Normalized endorsement count |
| 8 | `experience_years_gap` | Career | Years above/below requirement |
| 9 | `title_similarity` | Career | Token overlap with job title |
| 10 | `education_match` | Career | Degree keyword match score |
| 11 | `education_tier` | Career | 1-5 institution tier |
| 12 | `career_stability` | Career | Inverse of average job hopping |
| 13 | `profile_completeness` | Behavioral | How complete the candidate profile is |
| 14 | `days_since_active` | Behavioral | Recency of last activity |
| 15 | `open_to_work` | Behavioral | Whether actively looking |
| 16 | `recruiter_response_rate` | Behavioral | How often they respond to outreach |
| 17 | `response_time_norm` | Behavioral | Speed of response (lower = better) |
| 18 | `notice_period_days` | Behavioral | Days until available |
| 19 | `github_activity` | Behavioral | GitHub contribution activity |
| 20 | `interview_completion_rate` | Behavioral | Follow-through on interviews |
| 21 | `offer_acceptance_rate` | Behavioral | Likelihood of accepting offers |
| 22 | `verification_score` | Behavioral | Email/phone verification |
| 23 | `saved_by_recruiters` | Behavioral | Number of recruiter saves |

### Retrieval Pipeline

- **BM25**: Skill-aware tokenizer preserving `C++`, `Node.js`, etc.
- **Dense**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim embeddings, FAISS IndexFlatIP)
- **Hybrid**: Reciprocal Rank Fusion (Cormack et al., SIGIR 2009)

### Ranking Model

- **Challenge default**: Equal reciprocal-rank votes from retrieval and feature scoring, followed by an optional 15% cross-encoder blend. A saved challenge ranker takes precedence over the hand-set feature weights.
- **Trainable baseline**: `sklearn.HistGradientBoostingRegressor` (pointwise LTR)
- **Training**: On labeled (job_id, candidate_id, relevance) triplets with 0-3 graded relevance
- **Evaluation**: NDCG@K, Precision@K, MRR

---

## Project Structure

```
CareerMind AI/
├── main.py                          # CLI entry point
├── config.py                        # Hyperparameters & paths
├── requirements.txt                 # Dependencies
├── conftest.py                      # OpenMP thread safety
│
├── src/
│   ├── data_loader.py               # JSON/CSV data loading
│   ├── evaluation.py                # NDCG, Precision, MRR
│   ├── challenge_loader.py          # 100K JSONL + .docx JD loader
│   ├── submit.py                    # Submission CSV generator + validator
│   │
│   ├── preprocessing/
│   │   ├── parser.py                # Candidate & JD parsers (simple + Redrob)
│   │   └── skill_normalizer.py      # Skill canonicalization & overlap
│   │
│   ├── retrieval/
│   │   ├── bm25.py                  # BM25 lexical search
│   │   ├── embeddings.py            # Sentence-BERT + FAISS
│   │   └── hybrid.py                # Reciprocal Rank Fusion
│   │
│   ├── features/
│   │   └── feature_builder.py       # Simple and challenge features
│   │
│   └── ranking/
│       └── ranker.py                # HistGradientBoosting LTR
│
├── tests/
│   ├── test_challenge.py            # challenge data integration
│   ├── test_ranking.py              # features, ranking, evaluation
│   ├── test_retrieval.py            # BM25, FAISS, hybrid
│   ├── test_integration.py          # E2E pipeline
│   └── test_preprocessing.py        # parsing, normalization
│
├── data/raw/                        # 15-candidate test dataset
├── India_runs_data_and_ai_challenge/
│   ├── candidates.jsonl             # 100K candidates (487 MB)
│   ├── sample_candidates.json       # 50-candidate sample
│   ├── job_description.docx         # Target JD
│   └── candidate_schema.json        # Field documentation
│
└── outputs/
    ├── submission.csv               # Generated submission
    ├── ranker.pkl                   # Trained model
    └── challenge_embeddings.npy     # Cached 100K embeddings
```

---

## Evaluation Results

The local development set has 15 profiles and five jobs with 75 graded labels.
Each job contributes equally. Relevance means a grade above zero.
The trained model holds out one job at a time. The challenge dataset lacks relevance judgments.

| Method | Recall@10 | NDCG@10 |
|---|---:|---:|
| Original weighted pipeline (19f0cd8) | 0.9333 | 0.9286 |
| V2 weighted pipeline | 0.9333 | 0.9490 |
| BM25 | 0.9381 | 0.9686 |
| Dense | 0.9333 | 0.9430 |
| BM25 + dense rank fusion | 0.9667 | 0.9716 |
| Four-channel fusion (10 hits per channel) | 0.9333 | 0.9467 |
| Leave-one-job-out boosting (all 15 profiles) | 1.0000 | 0.9771 |

Run `python main.py ablation --channel-k 10 --pool-k 12` for the shortlist experiment
and `python main.py evaluate` for the held-out model. The original pipeline row
uses the old commit with all 15 profiles returned. Interpret these as development
measurements. The five jobs are too few to establish generalization.

### Challenge shortlist

The default keeps the original top 500 from BM25 and dense rank fusion, then fills
up to 5,000 slots from wider retrieval. Structured features score this pool.
The cross-encoder sees the top 500 combined ranks. The final CSV contains up to 100.
Only the first expansion guarantees retention of the original shortlist.

- `--baseline` uses the original shortlist size with corrected feature alignment.
- `--extra-channels` adds clustered skill coverage and separate career embeddings.
- `--channel-k`, `--pool-k` and `--rerank-k` set per-channel, feature and cross-encoder budgets.
- `--no-rerank` exports the feature ranking directly.

## Technical Notes

- **No XGBoost**: Replaced with `sklearn.HistGradientBoostingRegressor` to avoid macOS OpenMP segfault (PyTorch + XGBoost load conflicting `libomp.dylib` on Apple Silicon).
- **Embedding caching**: The `.sha256` sidecar identifies the model and ordered input texts. A mismatch triggers re-encoding.
- **Streaming loader**: `candidates.jsonl` is streamed line-by-line; no need to load 487 MB into memory at once.
- **MPS acceleration**: Sentence-transformers auto-detects Apple MPS for GPU-accelerated encoding.

---

## License

This project was built for the India Runs Data & AI Challenge by Redrob.
