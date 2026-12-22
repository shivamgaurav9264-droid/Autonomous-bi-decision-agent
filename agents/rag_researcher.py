import os
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer, CrossEncoder
from config import QDRANT_PATH, COLLECTION_NAME, EMBEDDING_MODEL, RERANKER_MODEL

_encoder = None
_reranker = None

def _get_models():
    global _encoder, _reranker
    if _encoder is None:
        _encoder = SentenceTransformer(EMBEDDING_MODEL)
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _encoder, _reranker

def retrieve_context(
    query: str,
    top_k: int = 3,
    qdrant_path: str = QDRANT_PATH,
    collection_name: str = COLLECTION_NAME,
) -> list[dict]:
    if not os.path.exists(qdrant_path):
        return []

    encoder, reranker = _get_models()
    query_vec = encoder.encode(query).tolist()

    client = QdrantClient(path=qdrant_path)
    try:
        if not client.collection_exists(collection_name):
            return []
        hits = client.query_points(
            collection_name=collection_name,
            query=query_vec,
            limit=5,
        ).points
    finally:
        client.close()

    if not hits:
        return []

    candidates = [h.payload for h in hits]
    pairs = [[query, c["text"]] for c in candidates]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )[:top_k]

    return [
        {
            "source": item["source"],
            "text": item["text"],
            "relevance_score": round(float(score), 4),
        }
        for item, score in ranked
    ]
