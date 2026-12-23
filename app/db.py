import json
from typing import Any
import psycopg
from pgvector.psycopg import register_vector

from app.config import settings


def get_connection() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


def check_db_health() -> bool:
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                return cur.fetchone()[0] == 1
    except Exception:
        return False


def upsert_chunks(
    source: str,
    doc_type: str,
    chunks: list[str],
    embeddings: list[list[float]],
    metadata: dict[str, Any] | None = None,
) -> int:
    meta_json = json.dumps(metadata or {})
    inserted = 0

    with get_connection() as conn:
        with conn.cursor() as cur:
            for idx, (content, embedding) in enumerate(zip(chunks, embeddings)):
                cur.execute(
                    """
                    INSERT INTO documents (source, doc_type, chunk_index, content, metadata, embedding)
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (source, chunk_index)
                    DO UPDATE SET
                        doc_type = EXCLUDED.doc_type,
                        content = EXCLUDED.content,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding;
                    """,
                    (source, doc_type, idx, content, meta_json, embedding),
                )
                inserted += 1
        conn.commit()

    return inserted
