# CareerMind AI

> Intelligent candidate ranking system for the **India Runs Data & AI Challenge** by Redrob.
> Built to rank a challenge pool of up to **100,000 candidate profiles** against a job description and export a top-100 CSV with score explanations.

---

## Architecture

```
                        ┌─────────────────────┐
                        │  Job Description     │
                        │  (Senior AI Eng.)    │
                        └──────────┬──────────┘
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                              ▼
           ┌───────────────┐             ┌────────────────┐
           │  BM25 Lexical │             │ Sentence-BERT  │
           │    Search     │             │ Dense Retrieval │
           │   (TF-IDF)    │             │ (MiniLM-L6-v2) │
           └───────┬───────┘             └───────┬────────┘
                   │                              │
                   └──────────┬───────────────────┘
                              ▼
                   ┌─────────────────────┐
                   │ Reciprocal Rank     │
                   │ Fusion (RRF, k=60)  │
                   │ → Top 500 shortlist │
                   └──────────┬──────────┘
                              ▼
                   ┌─────────────────────┐
                   │   Feature Builder  │
                   │ Skills + Behavioral │
                   │ + Career Signals    │
                   └──────────┬──────────┘
                              ▼
                   ┌─────────────────────┐
                   │ Feature-based      │
                   │ Ranking            │
                   │ → Sorted by score   │
                   └──────────┬──────────┘
                              ▼
                   ┌─────────────────────┐
                   │ Submission CSV      │
                   │ Top 100 + Reasoning │
                   └─────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+ (tested on 3.14)
- macOS / Linux

### Setup

```bash
# Clone and enter
cd "CareerMind AI"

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
# Sample mode (50 candidates, ~9 seconds)
python main.py challenge --sample --top-k 10

# Full mode (100,000 candidates, ~17 minutes)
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

### 23-Dimensional Feature Vector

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

- **Challenge default**: Weighted features, with an optional cross-encoder score blended into the ranking. A saved challenge ranker takes precedence over the hand-set feature weights.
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
│   │   └── feature_builder.py       # 8-feature & 23-feature extraction
│   │
│   └── ranking/
│       └── ranker.py                # HistGradientBoosting LTR
│
├── tests/
│   ├── test_challenge.py            # 28 tests — challenge data integration
│   ├── test_ranking.py              # 49 tests — features, ranking, evaluation
│   ├── test_retrieval.py            # 27 tests — BM25, FAISS, hybrid
│   ├── test_integration.py          # 10 tests — E2E pipeline
│   └── test_preprocessing.py        # 23 tests — parsing, normalization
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

### Test Dataset (15 candidates, 5 jobs, trained model)

| Metric | Score |
|--------|-------|
| MRR | **0.667** |
| NDCG@10 | **0.605** |
| NDCG@5 | **0.434** |
| Precision@10 | **0.420** |
| Precision@5 | **0.440** |

### Feature Importances (trained model)

| Feature | Importance |
|---------|-----------|
| bm25_score | 0.455 |
| dense_similarity | 0.323 |
| title_similarity | 0.097 |
| skill_jaccard | 0.090 |
| experience_years_gap | 0.032 |

---

## Technical Notes

- **No XGBoost**: Replaced with `sklearn.HistGradientBoostingRegressor` to avoid macOS OpenMP segfault (PyTorch + XGBoost load conflicting `libomp.dylib` on Apple Silicon).
- **Embedding caching**: 100K embeddings are cached as `.npy` files (~150 MB) for instant re-runs.
- **Streaming loader**: `candidates.jsonl` is streamed line-by-line; no need to load 487 MB into memory at once.
- **MPS acceleration**: Sentence-transformers auto-detects Apple MPS for GPU-accelerated encoding.

---

## License

This project was built for the India Runs Data & AI Challenge by Redrob.
