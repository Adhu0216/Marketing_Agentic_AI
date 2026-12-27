
import os
import time
import requests

from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN")
USER_ID = os.getenv("INSTAGRAM_USER_ID")

BASE_URL = "https://graph.facebook.com/v25.0"


# ============================================================
# INTERNAL INSTAGRAM PUBLISHING FUNCTION
# ============================================================

def _publish_image(image_url: str, caption: str) -> str:
    """
    Internal function that performs actual Instagram publishing.
    Must only be called through the human-approved Python function.
    """

    if not ACCESS_TOKEN or not USER_ID:
        return "Error: Instagram credentials are missing."

    if not image_url.startswith("https://"):
        return "Error: A valid HTTPS image URL is required."

    try:
        print("[STEP 1] Creating Instagram media container...")

        response = requests.post(
            f"{BASE_URL}/{USER_ID}/media",
            data={
                "image_url": image_url,
                "caption": caption,
                "access_token": ACCESS_TOKEN
            },
            timeout=60
        )

        data = response.json()

        if not response.ok:
            return (
                "Container creation failed: "
                f"{data.get('error', {}).get('message', 'Unknown error')}"
            )

        container_id = data.get("id")

        if not container_id:
            return "Error: Media container ID not returned."

        print("[SUCCESS] Media container created.")

        print("[STEP 2] Checking media processing status...")

        for attempt in range(20):

            status_response = requests.get(
                f"{BASE_URL}/{container_id}",
                params={
                    "fields": "status_code",
                    "access_token": ACCESS_TOKEN
                },
                timeout=30
            )

            status_data = status_response.json()

            if not status_response.ok:
                return "Error: Unable to check container status."

            status = status_data.get("status_code")

            print(f"[INFO] Media status: {status}")

            if status == "FINISHED":
                break

            if status in ("ERROR", "EXPIRED"):
                return f"Media processing failed: {status}"

            time.sleep(5)

        else:
            return "Error: Media processing timed out."

        print("[STEP 3] Publishing Instagram post...")

        publish_response = requests.post(
            f"{BASE_URL}/{USER_ID}/media_publish",
            data={
                "creation_id": container_id,
                "access_token": ACCESS_TOKEN
            },
            timeout=60
        )

        result = publish_response.json()

        if not publish_response.ok:
            return (
                "Publishing failed: "
                f"{result.get('error', {}).get('message', 'Unknown error')}"
            )

        post_id = result.get("id")

        if not post_id:
            return "Error: Publishing confirmation not received."

        print("[SUCCESS] Instagram post published!")

        return (
            "Instagram post published successfully. "
            f"Post ID: {post_id}"
        )

    except requests.exceptions.RequestException as error:
        print(f"[ERROR] Instagram API request failed: {error}")
        return "Error: Instagram API request failed."

    except Exception as error:
        print(f"[ERROR] Publishing error: {error}")
        return f"Publishing error: {error}"


# ============================================================
# AI AGENT TOOL
# ============================================================

@tool
def publish_instagram_image(
    image_url: str,
    caption: str
) -> str:
    """
    Instagram publishing tool available to the AI agent.

    Direct publishing is blocked here.
    Human approval must be handled by the Python application.
    """

    print("[BLOCKED] AI agent cannot directly publish Instagram posts.")

    return (
        "Publishing blocked: Explicit human approval through "
        "the application is required. No post was published."
    )


# ============================================================
# LANGGRAPH-APPROVED PUBLISHING FUNCTION
# ============================================================

def publish_approved_instagram_image(
    image_url: str,
    caption: str,
    approval_decision: str,
    qa_status: str
) -> str:
    """
    Application-controlled publishing function.

    Called by the LangGraph publishing node,
    not directly by the AI agent.
    """

    print("\n" + "=" * 60)
    print("LANGGRAPH PUBLISHING APPROVAL CHECK")
    print("=" * 60)

    decision = approval_decision.strip().upper()
    qa = qa_status.strip().upper()

    if decision != "APPROVE":
        print("[BLOCKED] Human approval is missing.")
        return "Publishing blocked: Human approval required."

    if qa != "APPROVED":
        print("[BLOCKED] Quality Assurance has not approved.")
        return "Publishing blocked: QA approval required."

    print("[SUCCESS] Approval decision verified.")
    print("[SUCCESS] QA status verified.")

    print("\n[INFO] Starting Instagram publishing...")

    return _publish_image(image_url, caption)
