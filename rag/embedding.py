import os

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# Embedding settings come from .env:
#   EMBEDDING_PROVIDER = ollama | openai | gemini   (default: ollama)
#   EMBEDDING_MODEL    = nomic-embed-text, text-embedding-3-small, gemini-embedding-001
#   EMBEDDING_API_KEY  = API key for OpenAI / Gemini (default: LLM_API_KEY)
#   EMBEDDING_BASE_URL = optional (Ollama default: http://localhost:11434)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "ollama").strip().lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL")

# Must match the VECTOR(768) column in database/schema.py
DIMENSIONS = 768


def create_embeddings():
    """Create the embedding model selected in .env."""

    if EMBEDDING_PROVIDER == "openai":
        return OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=EMBEDDING_API_KEY,
            dimensions=DIMENSIONS,
        )

    if EMBEDDING_PROVIDER in ("gemini", "google"):
        return GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=EMBEDDING_API_KEY,
            output_dimensionality=DIMENSIONS,
        )

    if EMBEDDING_PROVIDER == "ollama":
        return OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=EMBEDDING_BASE_URL or "http://localhost:11434",
        )

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER '{EMBEDDING_PROVIDER}'. "
        "Use ollama, openai or gemini."
    )


embeddings = create_embeddings()


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for multiple text chunks."""

    return embeddings.embed_documents(texts)


def generate_query_embedding(query: str) -> list[float]:
    """Generate embedding for a user search query."""

    return embeddings.embed_query(query)
