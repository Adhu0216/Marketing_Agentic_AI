
import os
import base64
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")

MODEL_ID = "@cf/black-forest-labs/flux-1-schnell"

API_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/"
    f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{MODEL_ID}"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "generated_media"
    / "images"
)


@tool
def generate_image(prompt: str, filename: str = "generated_image.png") -> str:
    """
    Generate a marketing image using Cloudflare FLUX.1 schnell.

    Args:
        prompt: Description of the image to generate.
        filename: Name for the generated PNG image.
    """

    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        return "Error: Cloudflare credentials are missing from .env."

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # Prevent directory traversal through the filename.
        filename = Path(filename).name

        if not filename.lower().endswith(".png"):
            filename += ".png"

        response = requests.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
                "Content-Type": "application/json",
            },
            json={
                "prompt": prompt,
                "steps": 4,
            },
            timeout=180,
        )

        response.raise_for_status()

        # Cloudflare may return image bytes or JSON containing Base64.
        if response.headers.get("Content-Type", "").startswith("image/"):
            image_bytes = response.content
        else:
            data = response.json()

            if not data.get("success", True):
                return f"Image generation failed: {data.get('errors')}"

            image_base64 = data.get("result", {}).get("image")

            if not image_base64:
                return f"Image data not found in API response: {data}"

            image_bytes = base64.b64decode(image_base64)

        output_path = OUTPUT_DIR / filename
        output_path.write_bytes(image_bytes)

        return f"Image generated successfully: {output_path.resolve()}"

    except requests.exceptions.HTTPError as error:
        response = error.response

        try:
            error_details = response.json()
        except Exception:
            error_details = response.text

        return (
            f"Cloudflare API request failed "
            f"(HTTP {response.status_code}): {error_details}"
        )

    except requests.exceptions.RequestException as error:
        return f"Cloudflare API request failed: {error}"

    except Exception as error:
        return f"Image generation error: {error}"
