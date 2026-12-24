"""All settings for VisaPilot live here in one place"""

import os
from dotenv import load_dotenv

load_dotenv()


# --- API KEYS / SECRETS ---
GROQ_API_KEY_PRIMARY = os.getenv("GROQ_API_KEY")
GROQ_API_KEY_FALLBACK = os.getenv("GROQ_API_KEY_FALLBACK")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


# --- PATHS 
DATA_DIR = "data"
LOCAL_QDRANT_PATH = os.path.join("database", "qdrant_db")

# --- VECTOR STORE (QDRANT) 
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "visapilot_docs")

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


# --- MODELS ---
LLM_MODEL_PRIMARY = "openai/gpt-oss-120b"
LLM_MODEL_FALLBACK = "openai/gpt-oss-20b"
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 1500
LLM_TIMEOUT = 30
LLM_MAX_RETRIES = 2

EMBEDDING_MODEL_NAME = "gemini-embedding-2"
EMBEDDING_DIMENSIONS = 768
EMBEDDING_BATCH_SIZE = 32

SPARSE_MODEL_NAME = "Qdrant/bm25"
RERANKER_MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"


# --- RECURSIVE TEXT SPLITTER CONFIG ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
ADD_START_INDEX = True
STRIP_WHITESPACE = True

TEXT_SEPARATORS = ["\n# ", "\n## ","\n### ", "\n#### ", "\n\n", "\n", ". "," ", "",]


# --- RETRIEVAL & CHAT CONFIG ---
PREFETCH_LIMIT = 20
FUSION_TOP_K = 15
TOP_K_RESULTS = 5
MAX_CHAT_HISTORY = 6


def check_api_keys() -> None:
    """Stop early with a clear message if a required API key is missing."""
    if not GROQ_API_KEY_PRIMARY:
        raise ValueError("Missing GROQ_API_KEY_PRIMARY in .env")
    if not GEMINI_API_KEY:
        raise ValueError("Missing GEMINI_API_KEY in .env")
    if not QDRANT_URL or not QDRANT_API_KEY:
        raise ValueError("Missing QDRANT_URL or QDRANT_API_KEY in .env")


if __name__ == "__main__":
    try:
        check_api_keys()
        print("Config loaded successfully!")
        print(f"Data Dir: {DATA_DIR} (exists: {os.path.exists(DATA_DIR)})")
        print(f"Collection: {QDRANT_COLLECTION_NAME}")
        print(f"Primary LLM: {LLM_MODEL_PRIMARY}")
        print(f"Embedding Model: {EMBEDDING_MODEL_NAME} ({EMBEDDING_DIMENSIONS}d)")
    except ValueError as err:
        print(f"[Config Error] {err}")
    except Exception as err:
        print(f"[Unexpected Error] {err}")