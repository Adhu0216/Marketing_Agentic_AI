
import os
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

AGNES_API_KEY = os.getenv("AGNES_API_KEY")
AGNES_BASE_URL = os.getenv(
    "AGNES_BASE_URL",
    "https://apihub.agnes-ai.com/v1"
).rstrip("/")

MODEL_ID = "agnes-video-2.5-flash"

OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "generated_media"
    / "videos"
)


@tool
def generate_video(
    prompt: str,
    filename: str = "generated_video.mp4",
    seconds: int = 5
) -> str:
    """
    Generate a marketing video using Agnes AI.

    Args:
        prompt: Description of the video to generate.
        filename: Name of the output MP4 file.
        seconds: Video duration, between 4 and 12 seconds.
    """

    if not AGNES_API_KEY:
        return "Error: AGNES_API_KEY is missing from .env."

    if not 4 <= seconds <= 12:
        return "Error: Video duration must be between 4 and 12 seconds."

    filename = Path(filename).name

    if not filename.lower().endswith(".mp4"):
        filename += ".mp4"

    if not re.fullmatch(r"[\w.-]+\.mp4", filename, re.IGNORECASE):
        return "Error: Invalid video filename."

    headers = {
        "Authorization": f"Bearer {AGNES_API_KEY}",
        "Content-Type": "application/json"
    }

    create_url = f"{AGNES_BASE_URL}/videos"

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # STEP 1: Submit video generation request
        print("[VIDEO] Submitting generation request...")

        payload = {
            "model": MODEL_ID,
            "prompt": prompt,
            "mode": "text",
            "seconds": str(seconds),
            "size": "720P",
            "aspect_ratio": "16:9",
            "n": 1
        }

        response = requests.post(
            create_url,
            headers=headers,
            json=payload,
            timeout=120
        )

        if not response.ok:
            print("[VIDEO ERROR] HTTP Status:", response.status_code)
            print("[VIDEO ERROR] Response:", response.text)

            return (
                f"Agnes API Error: HTTP {response.status_code}\n"
                f"Details: {response.text}"
            )

        task_data = response.json()

        if task_data.get("error"):
            return f"Video generation failed: {task_data['error']}"

        video_id = task_data.get("video_id")

        if not video_id:
            return (
                "Error: Video ID was not returned by Agnes AI. "
                f"Response: {task_data}"
            )

        print(f"[VIDEO] Task created: {video_id}")

        # STEP 2: Poll video generation status
        poll_url = (
            "https://apihub.agnes-ai.com/agnesapi"
        )

        print("[VIDEO] Waiting for video generation...")

        max_wait_seconds = 900
        poll_interval = 10
        start_time = time.time()

        while time.time() - start_time < max_wait_seconds:

            status_response = requests.get(
                poll_url,
                headers=headers,
                params={
                    "video_id": video_id,
                    "model_name": MODEL_ID
                },
                timeout=60
            )

            status_response.raise_for_status()
            status_data = status_response.json()

            status = status_data.get("status", "").lower()

            print(f"[VIDEO] Current status: {status}")

            if status == "completed":
                video_url = status_data.get("url")

                if not video_url:
                    return (
                        "Error: Video completed but no download URL "
                        "was returned."
                    )

                break

            if status == "failed":
                return (
                    "Video generation failed: "
                    f"{status_data.get('error', status_data)}"
                )

            time.sleep(poll_interval)

        else:
            return (
                f"Video generation timed out. "
                f"Video ID: {video_id}"
            )

        # STEP 3: Download generated video
        print("[VIDEO] Downloading generated video...")

        video_response = requests.get(
            video_url,
            timeout=180,
            stream=True
        )

        video_response.raise_for_status()

        output_path = OUTPUT_DIR / filename

        with open(output_path, "wb") as video_file:
            for chunk in video_response.iter_content(
                chunk_size=1024 * 1024
            ):
                if chunk:
                    video_file.write(chunk)

        print("[VIDEO] Download completed.")

        return (
            "Video generated successfully!\n"
            f"Video ID: {video_id}\n"
            f"Saved location: {output_path.resolve()}"
        )

    except requests.exceptions.RequestException as error:
        return f"Agnes API request failed: {error}"

    except Exception as error:
        return f"Video generation error: {error}"
