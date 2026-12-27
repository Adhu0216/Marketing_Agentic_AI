
from rag.ingestion import ingest_document


if __name__ == "__main__":

    pdf_path = "knowledge/cognivoice_apps_overview.pdf"

    print("\nStarting PDF ingestion...\n")

    result = ingest_document(pdf_path)

    print("\nIngestion Result:")
    print(result)
