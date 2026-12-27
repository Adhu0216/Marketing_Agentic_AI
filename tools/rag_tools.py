
import re

from langchain_core.tools import tool

from database.connection import get_db_connection
from rag.retriever import hybrid_search


def get_document_id(filename: str) -> str | None:
    """
    Find the internal document ID using the uploaded filename.
    Only completed documents are considered.
    """

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id
                FROM documents
                -- uploads are saved as <32 character id>_<filename>
                WHERE regexp_replace(filename, '^[0-9a-f]{32}_', '') ILIKE %s
                  AND status = 'completed'
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (re.sub(r"^[0-9a-f]{32}_", "", filename),)
            )

            result = cursor.fetchone()

    return str(result[0]) if result else None


@tool
def search_product_knowledge(
    query: str,
    document_name: str
) -> str:
    """
    Retrieve relevant product knowledge from an uploaded document.

    Use this tool when you need product information such as
    features, benefits, pricing, use cases, target customers,
    product capabilities, and other product details.

    Provide the document filename mentioned by the user
    and a search query describing the required information.
    """

    # STEP 1: FIND THE DOCUMENT
    document_id = get_document_id(document_name)

    if not document_id:
        return (
            f"No completed document found with filename: "
            f"{document_name}"
        )

    # STEP 2: RETRIEVE RELEVANT KNOWLEDGE
    results = hybrid_search(
        query=query,
        document_id=document_id,
        top_k=5
    )

    if not results:
        return (
            f"No relevant product knowledge found in "
            f"{document_name} for the query: {query}"
        )

    # STEP 3: FORMAT THE RESULTS
    knowledge = []

    for index, result in enumerate(results, start=1):
        knowledge.append(
            f"Knowledge {index}:\n{result['content']}"
        )

    return "\n\n".join(knowledge)
