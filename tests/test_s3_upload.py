import os
import boto3
from dotenv import load_dotenv

load_dotenv()

bucket = os.environ["AWS_S3_BUCKET"]
s3 = boto3.client("s3", region_name=os.environ["AWS_REGION"])
key = "connection-test/test.txt"
content = b"S3 connection test successful."

print("[STEP 1] Uploading test file...")
s3.put_object(Bucket=bucket, Key=key, Body=content)
print("[SUCCESS] Upload complete.")

print("\n[STEP 2] Reading test file...")
response = s3.get_object(Bucket=bucket, Key=key)
with response["Body"] as body:
    downloaded = body.read()

if downloaded != content:
    raise RuntimeError("Downloaded content does not match.")

print("[SUCCESS] Download verified.")