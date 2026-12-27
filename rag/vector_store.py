
from pgvector.psycopg import register_vector

from database.connection import get_db_connection


def store_chunks(
    document_id: str,
    chunks: list[str],
    vectors: list[list[float]]
) -> None:
    """
    Store document chunks and their embeddings
    in the PostgreSQL document_chunks table.
    """

    if len(chunks) != len(vectors):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    if not chunks:
        return

    with get_db_connection() as connection:

        register_vector(connection)

        with connection.cursor() as cursor:

            for index, (chunk, vector) in enumerate(
                zip(chunks, vectors)
            ):

                cursor.execute(
                    """
                    INSERT INTO document_chunks (
                        document_id,
                        chunk_index,
                        content,
                        embedding
                    )
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        document_id,
                        index,
                        chunk,
                        vector
                    )
                )
