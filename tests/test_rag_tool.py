
from tools.rag_tools import search_product_knowledge


def main():

    print("\nTesting Product Knowledge Tool")
    print("-" * 40)

    document_name = input("Enter PDF filename: ").strip()
    query = input("Enter search query: ").strip()

    print("\n[1] Searching product knowledge...")

    try:
        result = search_product_knowledge.invoke({
            "query": query,
            "document_name": document_name
        })

        print("\n[2] Retrieved Knowledge:")
        print("-" * 40)
        print(result)

        print("\n[3] Test completed successfully.")

    except Exception as error:
        print("\nTest failed!")
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
