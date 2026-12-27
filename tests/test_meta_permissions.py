
import requests
from getpass import getpass

BASE_URL = "https://graph.facebook.com/v25.0"


def main():
    print("=" * 55)
    print("VERIFYING NEW INSTAGRAM INSIGHTS TOKEN")
    print("=" * 55)

    token = input("Paste your NEW access token: ").strip()

    if not token:
        print("[ERROR] Token is empty.")
        return

    response = requests.get(
        f"{BASE_URL}/me/permissions",
        params={"access_token": token},
        timeout=30
    )

    data = response.json()

    if not response.ok:
        print("[FAILED]", data.get("error", {}).get("message"))
        return

    granted = [
        item["permission"]
        for item in data.get("data", [])
        if item.get("status") == "granted"
    ]

    required = [
        "instagram_basic",
        "instagram_manage_insights",
        "pages_read_engagement",
        "pages_show_list"
    ]

    print("\nGRANTED PERMISSIONS:")
    for permission in granted:
        print("[GRANTED]", permission)

    print("\nREQUIRED PERMISSION CHECK:")
    for permission in required:
        status = "GRANTED" if permission in granted else "MISSING"
        print(f"[{status}] {permission}")

    missing = [p for p in required if p not in granted]

    if not missing:
        print("\n[SUCCESS] All four required permissions are granted.")
    else:
        print("\n[WARNING] Some permissions are missing.")


if __name__ == "__main__":
    main()
