from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RAW_DATA = DATA_DIR / "raw"
PROCESSED_DATA = DATA_DIR / "processed"
OUTPUT_DIR = ROOT / "outputs"

EMBEDDING_MODEL = "hashing"
EMBEDDING_DIM = 384
MAX_SEQ_LEN = 512

BM25_K1 = 1.5
BM25_B = 0.75

TOP_K = 50
BM25_WEIGHT = 0.4
DENSE_WEIGHT = 0.6

RANDOM_SEED = 42
