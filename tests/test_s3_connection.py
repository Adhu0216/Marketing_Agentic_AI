
import os
import boto3
from dotenv import load_dotenv
from botocore.exceptions import ClientError

load_dotenv()

print("=" * 60)
print("TESTING AMAZON S3 CONNECTION")
print("=" * 60)

try:
    print("\n[STEP 1] Loading AWS configuration...")

    region = os.getenv("AWS_REGION")
    bucket = os.getenv("AWS_S3_BUCKET")

    if not region or not bucket:
        raise ValueError("AWS region or bucket name missing in .env")

    print(f"[INFO] Region: {region}")
    print(f"[INFO] Bucket: {bucket}")

    print("\n[STEP 2] Connecting to AWS S3...")

    s3 = boto3.client("s3", region_name=region)

    print("[INFO] S3 client initialized.")

    print("\n[STEP 3] Checking bucket access...")

    s3.head_bucket(Bucket=bucket)

    print("[SUCCESS] S3 bucket is accessible!")
    print(f"[INFO] Connected to: {bucket}")

except ClientError as error:
    print("[ERROR] AWS request failed.")
    print(error.response.get("Error", {}).get("Message"))

except Exception as error:
    print(f"[ERROR] {error}")

print("\n[STEP 4] Test completed.")
