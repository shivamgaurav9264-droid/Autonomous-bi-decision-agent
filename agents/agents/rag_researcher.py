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

def retrieve_context(query: str, top_k: int = 3) -> list[dict]:
    encoder, reranker = _get_models()
    query_vec = encoder.encode(query).tolist()

    client = QdrantClient(path=QDRANT_PATH)
    hits = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vec,
        limit=5,
    )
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