import os
import requests
from dotenv import load_dotenv

load_dotenv()

ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN")
USER_ID = os.getenv("INSTAGRAM_USER_ID")

print("=" * 60)
print("TESTING INSTAGRAM API CONNECTION")
print("=" * 60)

try:
    print("\n[STEP 1] Checking environment variables...")

    if not ACCESS_TOKEN or not USER_ID:
        raise ValueError("Instagram credentials missing in .env")

    print("[INFO] Access token loaded.")
    print("[INFO] Instagram User ID loaded.")

    print("\n[STEP 2] Connecting to Instagram API...")

    url = f"https://graph.facebook.com/v25.0/{USER_ID}"

    response = requests.get(
        url,
        params={
            "fields": "id,username",
            "access_token": ACCESS_TOKEN.strip()
        },
        timeout=30
    )

    print(f"[INFO] HTTP Status: {response.status_code}")

    data = response.json()

    if response.ok:
        print("\n[SUCCESS] Instagram API connected!")
        print(f"[INFO] Username: {data.get('username')}")
        print(f"[INFO] User ID: {data.get('id')}")

        if str(data.get("id")) == USER_ID:
            print("[SUCCESS] Instagram User ID matches.")
        else:
            print("[WARNING] Check Instagram User ID.")

    else:
        print("[ERROR] Instagram API connection failed.")
        print(data.get("error", {}).get("message"))

except Exception as error:
    print(f"[ERROR] {error}")

print("\n[STEP 3] Connection test completed.")