-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Main documents/chunks table
CREATE TABLE IF NOT EXISTS documents (
    id BIGSERIAL PRIMARY KEY,
    source TEXT NOT NULL,
    doc_type TEXT NOT NULL DEFAULT 'doc',
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    embedding vector(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (source, chunk_index)
);

-- HNSW index for fast approximate cosine similarity search
CREATE INDEX IF NOT EXISTS idx_documents_embedding_hnsw
    ON documents USING hnsw (embedding vector_cosine_ops);

-- Helpful B-tree index for filtering by source or type
CREATE INDEX IF NOT EXISTS idx_documents_source
    ON documents (source);
