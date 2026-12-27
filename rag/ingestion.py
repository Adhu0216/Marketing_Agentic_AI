
import uuid
from pathlib import Path

from database.connection import get_db_connection
from rag.document_loader import load_pdf
from rag.document_processor import split_document
from rag.embedding import generate_embeddings
from rag.vector_store import store_chunks
from tools.s3_storage import save_to_s3


def ingest_document(file_path: str) -> dict:
    """
    Process a PDF and store its chunks and embeddings.
    """

    # 1. Generate document ID
    document_id = str(uuid.uuid4())

    # 2. Get PDF filename
    filename = Path(file_path).name

    # Keep the original PDF in S3
    storage_path = save_to_s3(file_path, "documents")

    # 3. Create document record
    with get_db_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                """
                INSERT INTO documents (
                    id,
                    filename,
                    storage_path,
                    status
                )
                VALUES (%s, %s, %s, %s)
                """,
                (
                    document_id,
                    filename,
                    storage_path,
                    "processing"
                )
            )

    # 4. Extract text from PDF
    text = load_pdf(file_path)

    if not text.strip():
        raise ValueError("No text found in the PDF.")

    # 5. Split text into chunks
    chunks = split_document(text)

    if not chunks:
        raise ValueError("No chunks generated from the PDF.")

    # 6. Generate embeddings
    vectors = generate_embeddings(chunks)

    # 7. Store chunks and embeddings
    store_chunks(
        document_id=document_id,
        chunks=chunks,
        vectors=vectors
    )

    # 8. Update document status
    with get_db_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                """
                UPDATE documents
                SET status = 'completed'
                WHERE id = %s
                """,
                (document_id,)
            )

    return {
        "document_id": document_id,
        "filename": filename,
        "total_chunks": len(chunks),
        "status": "success"
    }
