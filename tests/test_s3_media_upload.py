from tools.s3_media_upload import upload_media_to_s3


def main():
    print("=" * 60)
    print("TESTING S3 MEDIA UPLOAD TOOL")
    print("=" * 60)

    file_path = input(
        "\nEnter the generated image file path: "
    ).strip().strip('"')

    print("\n[TEST] Starting media upload...")

    result = upload_media_to_s3.invoke({
        "file_path": file_path
    })

    if result.startswith("[ERROR]"):
        print("\n[FAILED] Media upload failed.")
        print(result)
    else:
        print("\n[SUCCESS] Media uploaded successfully.")
        print("[SUCCESS] Presigned URL generated.")
        print("[INFO] URL received and kept private.")

    print("\n" + "=" * 60)
    print("TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()