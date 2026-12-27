
from pgvector.psycopg import register_vector

from database.connection import get_db_connection
from rag.embedding import generate_query_embedding


def hybrid_search(
    query: str,
    document_id: str | None = None,
    top_k: int = 5
) -> list[dict]:
    """
    Search the knowledge base using vector and keyword search.

    If document_id is provided, search only that document.
    Otherwise, search across all uploaded documents.

    Combine results using Reciprocal Rank Fusion (RRF).
    """

    query_vector = generate_query_embedding(query)

    with get_db_connection() as connection:

        register_vector(connection)

        with connection.cursor() as cursor:

            # 1. Vector search
            cursor.execute(
                """
                SELECT id, content
                FROM document_chunks
                WHERE (%s::uuid IS NULL OR document_id = %s::uuid)
                  AND embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (document_id, document_id, query_vector, top_k * 3)
            )

            vector_results = cursor.fetchall()

            # 2. Keyword search
            # Match ANY word of the query (plainto_tsquery alone needs ALL words)
            cursor.execute(
                """
                SELECT id, content
                FROM document_chunks,
                     CAST(replace(plainto_tsquery('english', %s)::text,
                                  '&', '|') AS tsquery) AS words
                WHERE (%s::uuid IS NULL OR document_id = %s::uuid)
                  AND search_vector @@ words
                ORDER BY ts_rank_cd(search_vector, words) DESC
                LIMIT %s
                """,
                (query, document_id, document_id, top_k * 3)
            )

            keyword_results = cursor.fetchall()

    # 3. Reciprocal Rank Fusion (RRF)
    scores = {}
    contents = {}

    for results in [vector_results, keyword_results]:

        for rank, (chunk_id, content) in enumerate(
            results, start=1
        ):

            scores[chunk_id] = scores.get(chunk_id, 0) + (
                1 / (60 + rank)
            )

            contents[chunk_id] = content

    # 4. Sort results by combined score
    ranked_results = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    # 5. Return top results
    return [
        {
            "chunk_id": str(chunk_id),
            "content": contents[chunk_id],
            "score": scores[chunk_id]
        }
        for chunk_id in ranked_results[:top_k]
    ]
