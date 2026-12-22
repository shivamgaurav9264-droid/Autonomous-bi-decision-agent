import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

DATA_DIR = "data"
DUCKDB_PATH = os.path.join(DATA_DIR, "sample_erp.duckdb")
QDRANT_PATH = os.path.join(DATA_DIR, "qdrant_db")
COLLECTION_NAME = "company_policies"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
