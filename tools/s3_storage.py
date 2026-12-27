"""Permanent S3 storage for generated images and uploaded documents."""

import mimetypes
from pathlib import Path

from tools.s3_media_upload import AWS_S3_BUCKET, get_s3_client


def save_to_s3(file_path: str, folder: str) -> str:
    """Upload a file to <folder>/<filename> and return its S3 address."""

    if not AWS_S3_BUCKET:
        raise ValueError("AWS_S3_BUCKET is missing in .env")

    key = f"{folder}/{Path(file_path).name}"
    content_type = mimetypes.guess_type(file_path)[0] or "application/octet-stream"

    get_s3_client().upload_file(
        str(file_path), AWS_S3_BUCKET, key,
        ExtraArgs={"ContentType": content_type},
    )

    return f"s3://{AWS_S3_BUCKET}/{key}"


def restore_from_s3(file_path: str, folder: str) -> None:
    """Download the file again if the server no longer has it."""

    if not file_path or Path(file_path).is_file():
        return

    path = Path(file_path)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        get_s3_client().download_file(AWS_S3_BUCKET, f"{folder}/{path.name}", str(path))
    except Exception as error:
        print(f"Could not restore {path.name} from S3: {error}")
