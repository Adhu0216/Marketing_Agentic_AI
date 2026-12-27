from tools.instagram_publishing import publish_instagram_image

print("=" * 60)
print("TESTING INSTAGRAM PUBLISHING TOOL")
print("=" * 60)

print("\n[STEP 1] Checking publishing approval...")

result = publish_instagram_image.invoke({
    "image_url": "https://example.com/test.jpg",
    "caption": "Testing Cognivoice marketing content.",
    "approved": False
})

print(f"[RESULT] {result}")

print("\n[STEP 2] Test completed.")