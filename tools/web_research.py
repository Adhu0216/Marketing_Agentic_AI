
import os
from urllib.parse import urlparse

from dotenv import load_dotenv
from tavily import TavilyClient
from langchain_core.tools import tool


load_dotenv()


def get_tavily_client():
    """Create a Tavily client using the API key from .env."""

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise ValueError("TAVILY_API_KEY is missing from .env")

    return TavilyClient(api_key=api_key)


@tool
def web_search(query: str) -> str:
    """
    Search the internet for current information.

    Use this tool to research market trends, customer segments,
    customer pain points, competitors, industry information,
    and buying behaviour.
    """

    client = get_tavily_client()

    response = client.search(
        query=query,
        max_results=5,
        search_depth="basic"
    )

    results = response.get("results", [])

    if not results:
        return "No relevant web search results found."

    formatted_results = []

    for index, result in enumerate(results, start=1):

        formatted_results.append(
            f"""
            Result {index}
            Title: {result.get('title', 'N/A')}
            URL: {result.get('url', 'N/A')}
            Content: {result.get('content', 'N/A')}
            """
        )

    return "\n".join(formatted_results)


@tool
def scrape_url(url: str) -> str:
    """
    Extract detailed content from a webpage.

    Use this tool when you need more information from a
    specific webpage discovered during web research.
    """

    parsed_url = urlparse(url)

    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        return "Invalid URL. Please provide a valid HTTP or HTTPS webpage URL."

    client = get_tavily_client()

    response = client.extract(
        urls=[url],
        extract_depth="basic",
        format="markdown"
    )

    results = response.get("results", [])

    if not results:
        return f"Could not extract content from: {url}"

    extracted_content = []

    for result in results:
        content = result.get("raw_content", "")

        if content:
            extracted_content.append(
                f"Source: {result.get('url', url)}\n\n{content}"
            )

    return "\n\n".join(extracted_content) or "No webpage content extracted."
