import logging
import re

logger = logging.getLogger(__name__)

SKILL_ALIASES: dict[str, str] = {
    "react.js": "react",
    "reactjs": "react",
    "node.js": "node",
    "nodejs": "node",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "aws": "amazon web services",
    "gcp": "google cloud platform",
    "tf": "tensorflow",
    "torch": "pytorch",
    "lightning": "pytorch lightning",
    "langchain": "langchain",
    "llamaindex": "llama index",
    "es": "elasticsearch",
}

# ── Semantic Skill Clusters ──────────────────────────────────────────
# Skills in the same cluster are semantically equivalent or closely related.
# Used for partial credit in skill matching.

SKILL_CLUSTERS: dict[str, set[str]] = {
    "vector_database": {
        "faiss", "milvus", "pinecone", "weaviate", "qdrant", "chroma",
        "chromadb", "annoy", "scann", "vector search", "vector database",
        "approximate nearest neighbor", "ann",
    },
    "search_engine": {
        "elasticsearch", "opensearch", "solr", "lucene", "elastic",
        "search engine", "full text search",
    },
    "deep_learning_framework": {
        "pytorch", "tensorflow", "keras", "torch", "pytorch lightning",
        "jax", "mxnet",
    },
    "llm_framework": {
        "langchain", "llama index", "langgraph", "autogen", "crewai",
        "semantic kernel", "haystack",
    },
    "llm_model": {
        "gpt", "gpt-4", "gpt-3", "claude", "llama", "mistral", "gemini",
        "palm", "chatgpt", "openai", "large language model", "llm",
    },
    "ml_ops": {
        "mlflow", "kubeflow", "airflow", "dagster", "prefect",
        "weights and biases", "wandb", "mlops",
    },
    "cloud_ml": {
        "sagemaker", "vertex ai", "azure ml", "amazon web services",
        "google cloud platform", "azure",
    },
    "container_orchestration": {
        "kubernetes", "docker", "k8s", "helm", "container",
        "docker compose", "ecs", "eks", "gke",
    },
    "python_data": {
        "pandas", "numpy", "scipy", "polars", "dask",
    },
    "nlp_technique": {
        "natural language processing", "transformers", "bert", "hugging face",
        "huggingface", "spacy", "nltk", "tokenization", "embeddings",
        "word2vec", "sentence transformers", "text classification",
        "named entity recognition", "ner", "sentiment analysis",
    },
    "computer_vision": {
        "computer vision", "opencv", "yolo", "object detection",
        "image classification", "cnn", "convolutional neural network",
        "image segmentation",
    },
    "rag": {
        "rag", "retrieval augmented generation", "retrieval augmented",
        "document qa", "question answering",
    },
    "web_frontend": {
        "react", "angular", "vue", "svelte", "next.js", "nextjs",
        "frontend", "front end",
    },
    "web_backend": {
        "django", "flask", "fastapi", "express", "spring", "node",
        "backend", "back end", "rest api", "graphql",
    },
    "database": {
        "postgresql", "mysql", "mongodb", "redis", "cassandra",
        "dynamodb", "sql", "nosql",
    },
    "ci_cd": {
        "jenkins", "github actions", "gitlab ci", "circleci",
        "ci/cd", "continuous integration", "continuous deployment",
    },
    "monitoring": {
        "prometheus", "grafana", "datadog", "new relic", "observability",
        "monitoring", "logging", "elk",
    },
    "reinforcement_learning": {
        "reinforcement learning", "rl", "rlhf", "ppo", "dqn",
        "reward model", "preference learning",
    },
}

# Build reverse index: skill -> cluster name
_SKILL_TO_CLUSTER: dict[str, str] = {}
for cluster_name, skills in SKILL_CLUSTERS.items():
    for skill in skills:
        _SKILL_TO_CLUSTER[skill] = cluster_name


def normalize_skill(skill: str) -> str:
    value = skill.lower().strip()
    value = re.sub(r"\s+", " ", value)
    value = value.replace("_", " ").replace("-", " ")
    return SKILL_ALIASES.get(value, value)


def normalize_skills(skills: list[str]) -> list[str]:
    seen: set[str] = set()
    normalized: list[str] = []
    for skill in skills:
        value = normalize_skill(skill)
        if value and value not in seen:
            normalized.append(value)
            seen.add(value)
    return normalized


def compute_skill_overlap(candidate_skills: list[str], job_skills: list[str]) -> float:
    """Exact Jaccard overlap between normalized skill sets."""
    candidate_set = set(normalize_skills(candidate_skills))
    job_set = set(normalize_skills(job_skills))
    if not candidate_set and not job_set:
        return 0.0
    return len(candidate_set & job_set) / len(candidate_set | job_set)


def get_skill_cluster(skill: str) -> str | None:
    """Return the cluster name for a skill, or None if not in any cluster."""
    return _SKILL_TO_CLUSTER.get(normalize_skill(skill))


def compute_semantic_skill_overlap(
    candidate_skills: list[str],
    job_skills: list[str],
    exact_weight: float = 1.0,
    cluster_weight: float = 0.5,
) -> tuple[float, int, int]:
    """
    Compute skill overlap with partial credit for same-cluster matches.

    For each required job skill:
    - Exact match in candidate skills → full credit (1.0)
    - Same-cluster match → partial credit (0.5)
    - No match → 0

    Returns:
        (semantic_jaccard, exact_matches, cluster_matches)
    """
    c_skills = set(normalize_skills(candidate_skills))
    j_skills = set(normalize_skills(job_skills))

    if not j_skills:
        return 0.0, 0, 0

    # Map candidate skills to their clusters
    c_clusters: dict[str, set[str]] = {}
    for skill in c_skills:
        cluster = _SKILL_TO_CLUSTER.get(skill)
        if cluster:
            if cluster not in c_clusters:
                c_clusters[cluster] = set()
            c_clusters[cluster].add(skill)

    exact_matches = 0
    cluster_matches = 0
    total_score = 0.0

    for j_skill in j_skills:
        if j_skill in c_skills:
            # Exact match
            exact_matches += 1
            total_score += exact_weight
        else:
            # Check cluster match
            j_cluster = _SKILL_TO_CLUSTER.get(j_skill)
            if j_cluster and j_cluster in c_clusters:
                cluster_matches += 1
                total_score += cluster_weight

    semantic_jaccard = total_score / len(j_skills)
    return semantic_jaccard, exact_matches, cluster_matches
