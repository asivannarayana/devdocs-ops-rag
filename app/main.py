from typing import Any, Literal
from fastapi import FastAPI, HTTPException
from google import genai
from pydantic import BaseModel, Field
from app.chunking import chunk_text
from app.config import settings
from app.db import check_db_health, upsert_chunks
from app.embeddings import embed_texts
from app.retrieval import hybrid_search

app = FastAPI(title="DevDocs Ops RAG API", version="0.2.0")


class IngestRequest(BaseModel):
    source: str = Field(..., examples=["github-actions-deploy.log"])
    content: str = Field(..., min_length=1)
    doc_type: Literal["log", "doc"] = "log"
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    source: str
    chunks_indexed: int
    doc_type: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["Why did PostgreSQL connection fail on port 5432?"])
    top_k: int = Field(default=3, ge=1, le=10)


class SourceChunk(BaseModel):
    id: int
    source: str
    doc_type: str
    chunk_index: int
    rrf_score: float
    content: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: list[SourceChunk]


def _generate_answer(query: str, chunks: list[Any]) -> str:
    if not chunks:
        return "No relevant logs or documentation found in the index."

    key = settings.gemini_api_key.strip()
    if not key or key == "your_api_key_here":
        return "Retrieval succeeded, but GEMINI_API_KEY is not configured in .env. Returning top matched chunks."

    context = "\n\n".join(
        f"[Source: {c.source} | chunk {c.chunk_index} | RRF {c.rrf_score}]\n{c.content}"
        for c in chunks
    )
    prompt = (
        "You are DevDocs Ops, a concise DevOps and CI/CD troubleshooting assistant. "
        "Answer the user's question using ONLY the context below. Cite source filenames. "
        "If the context is insufficient, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}"
    )

    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
    )
    return response.text or "No response text returned by the model."


@app.get("/health")
def health() -> dict[str, str]:
    import psycopg
    from app.config import settings
    try:
        with psycopg.connect(settings.database_url, connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return {"status": "ok", "database": "connected"}
    except Exception as exc:
        print(f"HEALTHCHECK DB ERROR: {exc}", flush=True)
        raise HTTPException(status_code=503, detail=f"Database unreachable: {exc}")

@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest) -> IngestResponse:
    chunks = chunk_text(
        payload.content,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="No text content to ingest")

    embeddings = embed_texts(chunks)
    count = upsert_chunks(
        source=payload.source,
        doc_type=payload.doc_type,
        chunks=chunks,
        embeddings=embeddings,
        metadata=payload.metadata,
    )
    return IngestResponse(
        source=payload.source,
        chunks_indexed=count,
        doc_type=payload.doc_type,
    )


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest) -> QueryResponse:
    hits = hybrid_search(payload.query, top_k=payload.top_k)
    answer = _generate_answer(payload.query, hits)
    return QueryResponse(
        query=payload.query,
        answer=answer,
        sources=[
            SourceChunk(
                id=h.id,
                source=h.source,
                doc_type=h.doc_type,
                chunk_index=h.chunk_index,
                rrf_score=h.rrf_score,
                content=h.content,
            )
            for h in hits
        ],
    )
