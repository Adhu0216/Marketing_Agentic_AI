
from tools.instagram_analytics import (
    get_recent_instagram_media,
    get_instagram_media_insights
)


def main():
    print("=" * 60)
    print("TESTING INSTAGRAM POST AND REEL INSIGHTS")
    print("=" * 60)

    print("\n[STEP 1] Retrieving recent Instagram media...")

    media_result = get_recent_instagram_media.invoke({"limit": 10})

    if "error" in media_result:
        print("[FAILED]", media_result["error"])
        return

    posts = media_result.get("data", [])

    if not posts:
        print("[INFO] No Instagram posts or reels available.")
        print("[INFO] Publish a post or reel to test media insights.")
        return

    print(f"[SUCCESS] Retrieved {len(posts)} media items.")

    for index, post in enumerate(posts, start=1):
        media_id = post.get("id")

        print("\n" + "-" * 60)
        print(f"MEDIA {index}")
        print("Media ID:", media_id)
        print("Type:", post.get("media_type"))
        print("Date:", post.get("timestamp"))

        print("\n[STEP 2] Fetching media insights...")

        result = get_instagram_media_insights.invoke(
            {"media_id": media_id}
        )

        if "error" in result:
            print("[FAILED]", result["error"])
            continue

        metrics = result.get("data", [])

        if not metrics:
            print("[INFO] No insights available for this media.")
            continue

        for metric in metrics:
            print(
                f"{metric.get('name')}: "
                f"{metric.get('values', metric.get('total_value'))}"
            )

    print("\n" + "=" * 60)
    print("MEDIA INSIGHTS TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
