
import os
import requests

from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

BASE_URL = "https://graph.facebook.com/v25.0"

INSTAGRAM_USER_ID = os.getenv("INSTAGRAM_USER_ID")
ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN")


def _make_graph_request(endpoint, params=None):
    """Make an authenticated request to the Instagram Graph API."""

    if not INSTAGRAM_USER_ID:
        return {"error": "INSTAGRAM_USER_ID is missing from .env"}

    if not ACCESS_TOKEN:
        return {"error": "INSTAGRAM_ACCESS_TOKEN is missing from .env"}

    request_params = params or {}
    request_params["access_token"] = ACCESS_TOKEN

    try:
        response = requests.get(
            f"{BASE_URL}/{endpoint}",
            params=request_params,
            timeout=30
        )

        data = response.json()

        if not response.ok:
            return {
                "error": data.get("error", {}).get(
                    "message", "Instagram API request failed"
                )
            }

        return data

    except requests.RequestException as exc:
        return {"error": str(exc)}


@tool
def get_instagram_account_info() -> dict:
    """
    Get basic information about the connected Instagram
    Professional account.
    """

    return _make_graph_request(
        INSTAGRAM_USER_ID,
        {
            "fields": "id,username,followers_count,media_count"
        }
    )


@tool
def get_recent_instagram_media(limit: int = 10) -> dict:
    """
    Retrieve recent Instagram posts and reels.

    Args:
        limit: Number of recent media items to retrieve.
    """

    limit = max(1, min(limit, 50))

    return _make_graph_request(
        f"{INSTAGRAM_USER_ID}/media",
        {
            "fields": (
                "id,caption,media_type,media_url,"
                "permalink,timestamp"
            ),
            "limit": limit
        }
    )


@tool
def get_instagram_account_insights() -> dict:
    """
    Retrieve Instagram Professional account insights.
    """

    return _make_graph_request(
        f"{INSTAGRAM_USER_ID}/insights",
        {
            "metric": (
                "views,reach,accounts_engaged,"
                "total_interactions,profile_views"
            ),
            "period": "day",
            "metric_type": "total_value"
        }
    )

@tool
def get_instagram_media_insights(media_id: str) -> dict:
    """
    Retrieve lifetime performance metrics for an individual
    Instagram post or reel.

    Args:
        media_id: Instagram media ID returned by
                  get_recent_instagram_media.
    """

    if not media_id or not media_id.strip():
        return {"error": "A valid Instagram media ID is required."}

    return _make_graph_request(
        f"{media_id}/insights",
        {
            "metric": (
                "views,reach,likes,comments,"
                "saved,shares,total_interactions"
            )
        }
    )
