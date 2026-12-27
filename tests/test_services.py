"""
Live check of the services needed after deployment, using .env:
database tables, embeddings, hybrid RAG, S3 and the supervisor.

It creates small test files and removes them again.
Run:  python -m tests.test_services
"""

import shutil
import tempfile
import uuid
from pathlib import Path

from database.connection import get_db_connection
from database.schema import create_tables
from main import create_llm
from agents.agents import build_supervisor_agent
from rag.embedding import DIMENSIONS, generate_query_embedding
from rag.ingestion import ingest_document
from tools.rag_tools import search_product_knowledge
from tools.s3_media_upload import AWS_S3_BUCKET, get_s3_client
from tools.s3_storage import restore_from_s3, save_to_s3
from workflow import nodes


def test_database():
    create_tables()
    with get_db_connection() as connection:
        connection.execute("SELECT count(*) FROM documents")
        connection.execute("SELECT count(*) FROM document_chunks")


def test_embedding():
    size = len(generate_query_embedding("test"))
    assert size == DIMENSIONS, f"embedding size is {size}"


def test_hybrid_rag():
    """Ingest a PDF, search it, then delete the test copy."""

    name = f"servicetest_{uuid.uuid4().hex[:8]}.pdf"
    path = Path(tempfile.gettempdir()) / name
    shutil.copy("knowledge/cognivoice_apps_overview.pdf", path)
    document_id = None

    try:
        document_id = ingest_document(str(path))["document_id"]
        answer = search_product_knowledge.invoke(
            {"query": "BullMQ worker", "document_name": name})
        assert "BullMQ" in answer, answer[:200]
    finally:
        path.unlink(missing_ok=True)
        if document_id:
            with get_db_connection() as connection:
                connection.execute(
                    "DELETE FROM document_chunks WHERE document_id = %s", (document_id,))
                connection.execute("DELETE FROM documents WHERE id = %s", (document_id,))
        get_s3_client().delete_object(Bucket=AWS_S3_BUCKET, Key=f"documents/{name}")


def test_s3_images():
    path = Path(f"generated_media/images/servicetest_{uuid.uuid4().hex[:8]}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"test image")

    try:
        save_to_s3(str(path), "images")
        path.unlink()
        restore_from_s3(str(path), "images")
        assert path.read_bytes() == b"test image"
    finally:
        path.unlink(missing_ok=True)
        get_s3_client().delete_object(Bucket=AWS_S3_BUCKET, Key=f"images/{path.name}")


def test_supervisor():
    nodes.agents["supervisor"] = build_supervisor_agent(create_llm())

    expected = {
        "Who are the competitors of CogniVoice?": ["competitor_analysis_node"],
        "Find 5 function halls in Musheerabad with contact details": ["lead_node"],
        "hi how are you, what is 5+3": [],
    }

    for query, agents in expected.items():
        selected = nodes.supervisor({"user_request": query})["selected_agents"]
        assert selected == agents, f"{query}: {selected}"


def main():
    failed = []

    for test in [test_database, test_embedding, test_hybrid_rag,
                 test_s3_images, test_supervisor]:
        try:
            test()
            print(f"PASSED {test.__name__}")
        except Exception as error:
            failed.append(test.__name__)
            print(f"FAILED {test.__name__}: {type(error).__name__}: {error}")

    if failed:
        raise SystemExit(f"\nFAILED: {', '.join(failed)}")

    print("\nALL SERVICE TESTS PASSED")


if __name__ == "__main__":
    main()
