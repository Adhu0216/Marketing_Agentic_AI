"""
Creates the two document tables if they do not exist.

The LangGraph checkpoint tables are created by checkpointer.setup().
To change a table later, add a line at the end such as:
    ALTER TABLE documents ADD COLUMN IF NOT EXISTS file_size INTEGER;
"""

from database.connection import get_db_connection

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    filename     VARCHAR(500) NOT NULL,
    storage_path TEXT,
    status       VARCHAR(50) DEFAULT 'uploaded',
    created_at   TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id   UUID NOT NULL REFERENCES documents(id),
    chunk_index   INTEGER NOT NULL,
    content       TEXT NOT NULL,
    embedding     VECTOR(768),  -- size used by nomic-embed-text
    created_at    TIMESTAMPTZ DEFAULT now(),
    search_vector TSVECTOR
        GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON document_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_chunks_search_vector
    ON document_chunks USING gin (search_vector);
"""


def create_tables():
    with get_db_connection() as connection:
        connection.execute(SCHEMA_SQL)
