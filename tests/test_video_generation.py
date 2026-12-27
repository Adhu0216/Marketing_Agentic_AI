
from tools.video_generation import generate_video
import time
import traceback

print("=" * 55)
print("TESTING AGNES AI VIDEO GENERATION")
print("=" * 55)

prompt = (
    "Create a cinematic marketing video for an AI voice assistant. "
    "Show a professional Indian business team working in a modern "
    "office and interacting with an AI voice assistant. "
    "Show natural human movement, smooth camera motion, "
    "professional blue and white corporate colors, "
    "realistic lighting and premium advertising quality."
)

try:
    print("\n[STEP 1] Initializing Agnes AI video generation...")

    start_time = time.time()

    print("\n[STEP 2] Sending video generation request...")

    result = generate_video.invoke({
        "prompt": prompt,
        "filename": "cognivoice_test.mp4",
        "seconds": 5
    })

    print("\n[STEP 3] VIDEO GENERATION RESULT:")
    print(result)

    elapsed = time.time() - start_time

    print(f"\n[INFO] Total execution time: {elapsed:.2f} seconds")

    print("\n[STEP 4] TEST COMPLETED")

except Exception:
    print("\n[ERROR] Video generation test failed.")
    traceback.print_exc()
