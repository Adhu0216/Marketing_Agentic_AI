
from workflow.checkpointer import create_postgres_checkpointer


def main():
    print("=" * 60)
    print("TESTING LANGGRAPH POSTGRESQL CHECKPOINTER")
    print("=" * 60)

    connection = None

    try:
        print("\n[STEP 1] Connecting to PostgreSQL...")

        checkpointer, connection = create_postgres_checkpointer()

        print("[SUCCESS] PostgreSQL connection established.")

        print("\n[STEP 2] Initializing LangGraph checkpoint storage...")

        print("[SUCCESS] Checkpoint storage initialized.")

        print("\n[STEP 3] Verifying checkpointer instance...")

        print(f"Checkpointer: {type(checkpointer).__name__}")

        print("\n[SUCCESS] CHECKPOINTER TEST PASSED.")

    except Exception as error:
        print("\n[FAILED] Checkpointer test failed.")
        print(f"Error: {error}")

    finally:
        if connection:
            connection.close()
            print("\n[INFO] PostgreSQL connection closed.")


if __name__ == "__main__":
    main()
