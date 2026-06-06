# CareerMind AI

CareerMind AI is a small ML engineering project for matching job descriptions to candidate profiles. The current version focuses on simple preprocessing, lexical retrieval, lightweight embedding features, and a transparent ranking baseline.

The project is intentionally still in progress. The goal is to build up a candidate recommendation pipeline one piece at a time and keep each step easy to inspect.

## Motivation

Resume search often misses good candidates when the wording is different from the job description. A candidate might write "resume parser and semantic search" while a job asks for "NLP retrieval experience". Exact keyword matching alone does not handle that well.

This repo starts with basic retrieval and ranking ideas:

- normalize candidate and job text
- match direct skill overlap
- retrieve candidates with BM25
- add a lightweight dense text signal
- rank candidates with hand-built features

## Current Pipeline

```text
Job Description
↓
Preprocessing
↓
Semantic Retrieval
↓
Feature Engineering
↓
Ranking
↓
Candidate Recommendation
```

## What Works Now

- candidate and job parsing from plain dictionaries
- simple skill normalization for common aliases like `py`, `ml`, `nlp`, and `node.js`
- in-project BM25 implementation for lexical matching
- hashing-vector embeddings as a cheap dense retrieval baseline
- feature builder for skills, experience gap, title overlap, and education signal
- small static ranking baseline
- smoke tests for preprocessing, retrieval, and ranking

This is not trained on a real labeled dataset yet. The ranking weights are just a first-pass baseline so the full pipeline can run.

## Project Structure

```text
CareerMind-AI/
├── README.md
├── requirements.txt
├── config.py
├── main.py
├── src/
│   ├── preprocessing/
│   ├── retrieval/
│   ├── features/
│   ├── ranking/
│   └── utils/
├── data/
│   ├── raw/
│   └── processed/
├── configs/
├── tests/
├── notebooks/
└── outputs/
```

## Running It

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python main.py retrieve --query "NLP engineer with Python and ranking experience" --top-k 3
pytest
```

The CLI currently uses a tiny built-in sample candidate set. Real candidate JSON or CSV loading is the next obvious step.

## Roadmap

- load raw candidate records from `data/raw`
- save parsed candidate profiles into `data/processed`
- compare BM25, hashing embeddings, and combined retrieval
- add a small evaluation set with relevance labels
- tune ranking weights using validation queries
- replace hashing vectors with sentence-transformer embeddings if the dataset is large enough to justify it

## Notes

The repo is kept small on purpose. Heavy pieces like model serving, experiment tracking, monitoring, and large embedding indexes can wait until the retrieval baseline is measured on real data.
