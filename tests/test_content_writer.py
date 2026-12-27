import time
import traceback

from langchain_ollama import ChatOllama

from agents.agents import build_content_writer_agent


print("\n" + "=" * 60)
print("STEP 1: INITIALIZING LOCAL LLM")
print("=" * 60)

start_time = time.time()

try:
    llm = ChatOllama(
        model="qwen3:8b",
        base_url="http://localhost:11434",
        temperature=0
    )
    print("[INFO] Ollama LLM initialized.")

    print("\n" + "=" * 60)
    print("STEP 2: BUILDING CONTENT WRITER AGENT")
    print("=" * 60)

    agent = build_content_writer_agent(llm)
    print("[INFO] Content Writer Agent created.")
    print("[INFO] RAG Tool: Available")
    print("[INFO] Web Search: Available")
    print("[INFO] Scrape URL: Available")

    user_prompt = """
    Write a short LinkedIn post promoting an AI voice assistant
    for businesses in India.

    Include a catchy opening, one key benefit, and a call to action.
    Keep the response within 5 lines.
    Do not perform web research.
    """

    print("\n" + "=" * 60)
    print("STEP 3: RUNNING CONTENT WRITER AGENT")
    print("=" * 60)

    final_response = ""

    for update in agent.stream(
        {"messages": [{"role": "user", "content": user_prompt}]},
        stream_mode="updates"
    ):
        for node, data in update.items():
            print(f"[EXECUTION] Node: {node}")

            for message in data.get("messages", []):
                if message.content and not getattr(message, "tool_calls", None):
                    final_response = message.content

    print("\n" + "=" * 60)
    print("STEP 4: FINAL WRITTEN CONTENT")
    print("=" * 60)

    print(final_response)

    print("\n[INFO] CONTENT WRITER TEST COMPLETED.")

except Exception:
    traceback.print_exc()

finally:
    print(f"\nTotal execution time: {time.time() - start_time:.2f} seconds")