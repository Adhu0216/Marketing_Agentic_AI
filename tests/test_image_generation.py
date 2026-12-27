
from tools.image_generation import generate_image

print("=" * 50)
print("TESTING CLOUDFLARE IMAGE GENERATION")
print("=" * 50)

prompt = (
    "Create a professional marketing advertisement for an AI voice "
    "assistant designed for Indian businesses. Show a modern Indian "
    "office team using voice AI technology. Premium corporate design, "
    "blue and white color palette, realistic photography, "
    "professional lighting. No distorted text."
)

print("\n[STEP 1] Sending image generation request...")

result = generate_image.invoke({
    "prompt": prompt,
    "filename": "cognivoice_test.png"
})

print("\n[STEP 2] API RESULT:")
print(result)

print("\n[STEP 3] TEST COMPLETED")
