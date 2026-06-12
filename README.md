# CareerMind AI

CareerMind AI explores semantic candidate retrieval and ranking for modern recruitment systems.

Traditional applicant tracking systems rely heavily on exact keyword matching, which often fails to identify candidates with relevant but differently expressed experience. This project investigates whether semantic retrieval and feature-based ranking can produce better candidate recommendations by combining information retrieval and machine learning techniques.

The repository is being developed incrementally as part of an ML engineering project and currently focuses on building a simple retrieval and ranking pipeline before moving toward more advanced models.

---

## Problem

Given a job description and a collection of candidate profiles, retrieve and rank the most relevant candidates based on their skills, experience, education, and overall semantic similarity to the role.

Rather than relying only on keyword overlap, the goal is to incorporate contextual text representations and structured candidate features to improve recommendation quality.

---

## Current Pipeline

```text
Job Description
        │
        ▼
Preprocessing
        │
        ▼
Candidate Retrieval
(BM25 + Semantic Features)
        │
        ▼
Feature Extraction
        │
        ▼
Candidate Ranking
        │
        ▼
Top-K Recommendations
```

---

## Current Progress

Current work focuses on building the retrieval pipeline and establishing a reproducible baseline.

Implemented:

- candidate profile parsing
- text normalization utilities
- skill normalization
- BM25 lexical retrieval
- baseline embedding generation
- feature extraction utilities
- simple ranking baseline
- basic evaluation scripts

The current implementation is intended as a baseline and will be extended as the project evolves.

---

## Repository Structure

```text
CareerMind-AI/

README.md
requirements.txt
config.py
main.py

src/
    preprocessing/
    retrieval/
    features/
    ranking/
    utils/

data/
    raw/
    processed/

configs/
tests/
notebooks/
outputs/
```

---

## Next Steps

- improve candidate preprocessing
- evaluate hybrid retrieval strategies
- expand feature engineering from career history and education
- experiment with learning-to-rank approaches
- compare lexical and semantic retrieval quality
- build a reproducible evaluation benchmark

---

## Technology Stack

- Python
- NumPy
- Pandas
- scikit-learn
- Sentence Transformers
- BM25
- FAISS (planned)

---

## Status

This project is currently under active development and serves as an exploration of semantic search and ranking techniques for talent intelligence systems.
