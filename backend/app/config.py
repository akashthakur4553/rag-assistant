import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", str(BASE_DIR / "data" / "documents"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "128"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
EMBEDDING_QUERY_PREFIX = os.getenv(
    "EMBEDDING_QUERY_PREFIX",
    "Represent this sentence for searching relevant passages: ",
)

CHROMA_PATH = os.getenv("CHROMA_PATH", str(BASE_DIR / "data" / "chroma_db"))
TOP_K = int(os.getenv("TOP_K", "5"))
RETRIEVE_CANDIDATES = int(os.getenv("RETRIEVE_CANDIDATES", "20"))

RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-TinyBERT-L-2-v2")

MODELS_DIR = os.getenv("MODELS_DIR", str(BASE_DIR / "data" / "models"))

LLM_MODEL_REPO = os.getenv(
    "LLM_MODEL_REPO", "diodel/Qwen3.5-2B-Q4_K_M-GGUF"
)
LLM_MODEL_FILE = os.getenv(
    "LLM_MODEL_FILE", "qwen3-5-2B-Q4_K_M.gguf"
)
LLM_CONTEXT_LENGTH = int(os.getenv("LLM_CONTEXT_LENGTH", "32768"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
LLM_TOP_P = float(os.getenv("LLM_TOP_P", "0.9"))
LLM_THREADS = int(os.getenv("LLM_THREADS", "4"))

CORS_ORIGINS = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://localhost:3001,http://localhost:8002,http://127.0.0.1:3000"
).split(",")
