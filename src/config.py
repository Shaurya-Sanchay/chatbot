from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "sample_docs"
CHROMA_DIR = ROOT / "chroma_db"
UPLOAD_DIR = ROOT / "data" / "uploaded"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K = 4

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_MODELS = {
    "openai/gpt-oss-20b": "openai/gpt-oss-20b (Fast)",
    "openai/gpt-oss-120b": "openai/gpt-oss-120b (Reasoning)",
}
