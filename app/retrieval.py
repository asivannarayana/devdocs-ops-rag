from dataclasses import dataclass
from rank_bm25 import BM25Okapi
from app.db import get_connection
from app.embeddings import embed_texts


@dataclass
class RetrievedChunk:
    id: int
    source: str
    doc_type: str
    chunk_index: int
    content: str
    rrf_score: float


def _vector_search(query: str, top_k: int = 10) -> list[dict]:
    query_vec = embed_texts([query])[0]
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, source, doc_type, chunk_index, content
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (query_vec, top_k),
            )
            rows = cur.fetchall()
    return [
        {"id": r[0], "source": r[1], "doc_type": r[2], "chunk_index": r[3], "content": r[4]}
        for r in rows
    ]


def _bm25_search(query: str, top_k: int = 10) -> list[dict]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, source, doc_type, chunk_index, content FROM documents;")
            rows = cur.fetchall()

    if not rows:
        return []

    docs = [
        {"id": r[0], "source": r[1], "doc_type": r[2], "chunk_index": r[3], "content": r[4]}
        for r in rows
    ]
    tokenized_corpus = [d["content"].lower().split() for d in docs]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query.lower().split())

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:top_k]]


def hybrid_search(query: str, top_k: int = 5, rrf_k: int = 60) -> list[RetrievedChunk]:
    vec_hits = _vector_search(query, top_k=max(top_k * 2, 10))
    bm25_hits = _bm25_search(query, top_k=max(top_k * 2, 10))

    scores: dict[int, float] = {}
    doc_map: dict[int, dict] = {}

    for rank, doc in enumerate(vec_hits, start=1):
        doc_id = doc["id"]
        doc_map[doc_id] = doc
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

    for rank, doc in enumerate(bm25_hits, start=1):
        doc_id = doc["id"]
        doc_map[doc_id] = doc
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

    sorted_ids = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)[:top_k]
    return [
        RetrievedChunk(
            id=doc_map[i]["id"],
            source=doc_map[i]["source"],
            doc_type=doc_map[i]["doc_type"],
            chunk_index=doc_map[i]["chunk_index"],
            content=doc_map[i]["content"],
            rrf_score=round(scores[i], 6),
        )
        for i in sorted_ids
    ]
