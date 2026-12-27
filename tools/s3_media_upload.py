import os
import uuid
import mimetypes
from pathlib import Path

import boto3
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
AWS_S3_BUCKET = os.getenv("AWS_S3_BUCKET")

# Temporary URL validity: 1 hour
URL_EXPIRATION = 3600


def get_s3_client():
    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
    )


@tool("upload_media_to_s3")
def upload_media_to_s3(file_path: str) -> str:
    """
    Upload a generated image or video to AWS S3
    and return a temporary presigned URL.
    """

    try:
        print("\n[STEP 1] Validating media file...")

        path = Path(file_path)

        if not path.is_file():
            return f"[ERROR] File not found: {file_path}"

        if not AWS_S3_BUCKET:
            return "[ERROR] AWS_S3_BUCKET is missing in .env"

        print("[SUCCESS] Media file found.")

        print("\n[STEP 2] Detecting media type...")

        content_type, _ = mimetypes.guess_type(str(path))

        if not content_type or not content_type.startswith(
            ("image/", "video/")
        ):
            return "[ERROR] Only image and video files are supported."

        print(f"[INFO] Content type: {content_type}")

        print("\n[STEP 3] Initializing AWS S3 client...")

        s3 = get_s3_client()

        print("[SUCCESS] S3 client initialized.")

        # Generate a unique S3 object key
        unique_id = uuid.uuid4().hex

        s3_key = f"generated-media/{unique_id}_{path.name}"

        print("\n[STEP 4] Uploading media to S3...")

        s3.upload_file(
            str(path),
            AWS_S3_BUCKET,
            s3_key,
            ExtraArgs={
                "ContentType": content_type
            }
        )

        print("[SUCCESS] Media uploaded successfully.")
        print(f"[INFO] S3 object key: {s3_key}")

        print("\n[STEP 5] Generating presigned URL...")

        media_url = s3.generate_presigned_url(
            ClientMethod="get_object",
            Params={
                "Bucket": AWS_S3_BUCKET,
                "Key": s3_key
            },
            ExpiresIn=URL_EXPIRATION
        )

        print("[SUCCESS] Presigned URL generated.")
        print("[INFO] URL expires in 1 hour.")

        return media_url

    except Exception as e:
        print(f"[ERROR] S3 media upload failed: {e}")
        return f"[ERROR] S3 media upload failed: {e}"