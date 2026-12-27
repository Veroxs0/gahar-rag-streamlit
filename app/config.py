import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

class Config:
    # Paths
    BASE_DIR = BASE_DIR
    DATA_DIR = BASE_DIR / "data" / "raw"
    DB_DIR = BASE_DIR / "db"
    CHROMA_DIR = DB_DIR / "chroma"
    BM25_PATH = DB_DIR / "bm25.pkl"

    # Models
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
    RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

    # Retrieval
    DENSE_TOPK = int(os.getenv("DENSE_TOPK", "5"))
    BM25_TOPK = int(os.getenv("BM25_TOPK", "5"))
    FINAL_TOPK = int(os.getenv("FINAL_TOPK", "6"))
    RERANK_THRESHOLD = float(os.getenv("RERANK_THRESHOLD", "0.20"))

    # Chunking
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
