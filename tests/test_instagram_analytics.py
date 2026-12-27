
from tools.instagram_analytics import (
    get_instagram_account_info,
    get_recent_instagram_media
)


def main():
    print("=" * 60)
    print("TESTING INSTAGRAM ORGANIC ANALYTICS")
    print("=" * 60)

    print("\n[STEP 1] Checking Instagram account information...")

    account = get_instagram_account_info.invoke({})

    if "error" in account:
        print("[FAILED]", account["error"])
        return

    print("[SUCCESS] Account information retrieved.")
    print("Username:", account.get("username"))
    print("Followers:", account.get("followers_count"))
    print("Media count:", account.get("media_count"))

    print("\n[STEP 2] Retrieving recent Instagram posts...")

    media = get_recent_instagram_media.invoke({"limit": 5})

    if "error" in media:
        print("[FAILED]", media["error"])
        return

    posts = media.get("data", [])

    print("[SUCCESS] Retrieved", len(posts), "posts.")

    for index, post in enumerate(posts, start=1):
        print(f"\nPOST {index}")
        print("ID:", post.get("id"))
        print("Type:", post.get("media_type"))
        print("Date:", post.get("timestamp"))
        print("Permalink:", post.get("permalink"))

    print("\n[COMPLETED] Instagram analytics connection test.")


if __name__ == "__main__":
    main()
