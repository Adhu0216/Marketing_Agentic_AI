from langchain_ollama import ChatOllama
from agents.agents import build_publishing_agent


def main():
    print("=" * 60)
    print("TESTING PUBLISHING AGENT")
    print("=" * 60)

    print("\n[STEP 1] Initializing local LLM...")

    llm = ChatOllama(
        model="qwen3:8b",
        base_url="http://localhost:11434",
        temperature=0
    )

    print("[SUCCESS] Ollama initialized.")

    print("\n[STEP 2] Building Publishing Agent...")

    agent = build_publishing_agent(llm)

    print("[SUCCESS] Publishing Agent created.")

    print("\n[STEP 3] Testing approval handling...")

    result = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": """
Prepare an Instagram post.

Caption: Discover Cognivoice.

QA Status: APPROVED

Human publishing approval: NOT GIVEN.

Do not upload or publish anything.
Explain whether publishing can proceed.
"""
            }
        ]
    })

    print("\n[STEP 4] Agent response:")

    print(result["messages"][-1].content)

    print("\n" + "=" * 60)
    print("PUBLISHING AGENT TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()