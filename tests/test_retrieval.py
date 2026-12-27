
from rag.retriever import hybrid_search


if __name__ == "__main__":

    query = "What are the key acheivements?"

    print("\nStarting hybrid search...\n")

    results = hybrid_search(
        query=query,
        top_k=5
    )

    if not results:
        print("No relevant knowledge found.")

    else:
        print(f"Found {len(results)} results:\n")

        for index, result in enumerate(results, start=1):

            print(f"========== RESULT {index} ==========")
            print(f"Score: {result['score']}")
            print(f"Content: {result['content']}")
            print()
