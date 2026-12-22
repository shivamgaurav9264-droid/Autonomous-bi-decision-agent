import os
import re
import duckdb
import pandas as pd
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from config import DATA_DIR, EMBEDDING_MODEL

CUSTOM_DUCKDB_PATH = os.path.join(DATA_DIR, "custom_erp.duckdb")
CUSTOM_QDRANT_PATH = os.path.join(DATA_DIR, "custom_qdrant_db")
CUSTOM_COLLECTION = "custom_policies"

def ingest_tabular_file(uploaded_file) -> dict:
    os.makedirs(DATA_DIR, exist_ok=True)
    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    elif filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file)
    else:
        raise ValueError("Unsupported table format. Upload .csv or .xlsx")

    # Sanitize column names for clean SQL generation
    df.columns = [
        re.sub(r"[^a-zA-Z0-9_]", "_", str(c).strip().lower()).strip("_") or f"col_{i}"
        for i, c in enumerate(df.columns)
    ]

    con = duckdb.connect(CUSTOM_DUCKDB_PATH)
    con.execute("CREATE OR REPLACE TABLE uploaded_data AS SELECT * FROM df")
    con.close()

    return {
        "db_path": CUSTOM_DUCKDB_PATH,
        "table_name": "uploaded_data",
        "rows": len(df),
        "columns": list(df.columns),
    }

def _chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks

def ingest_policy_files(uploaded_files) -> int:
    os.makedirs(DATA_DIR, exist_ok=True)
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    client = QdrantClient(path=CUSTOM_QDRANT_PATH)

    if client.collection_exists(CUSTOM_COLLECTION):
        client.delete_collection(CUSTOM_COLLECTION)

    client.create_collection(
        collection_name=CUSTOM_COLLECTION,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

    points = []
    point_id = 1
    for f in uploaded_files:
        name = f.name
        if name.lower().endswith(".pdf"):
            reader = PdfReader(f)
            raw_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            raw_text = f.read().decode("utf-8", errors="ignore")

        for idx, chunk in enumerate(_chunk_text(raw_text), 1):
            vec = encoder.encode(chunk).tolist()
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vec,
                    payload={"source": f"{name} (Chunk {idx})", "text": chunk},
                )
            )
            point_id += 1

    if points:
        client.upsert(collection_name=CUSTOM_COLLECTION, points=points)
    client.close()
    return len(points)
