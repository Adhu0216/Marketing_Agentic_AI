import time
import traceback

from langchain_ollama import ChatOllama

from agents.agents import build_creative_media_agent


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
    print("STEP 2: BUILDING CREATIVE MEDIA AGENT")
    print("=" * 60)

    agent = build_creative_media_agent(llm)

    print("[INFO] Creative Media Agent created.")
    print("[INFO] RAG Tool: Available")
    print("[INFO] Web Search: Available")
    print("[INFO] Scrape URL: Available")


    user_prompt = """
    Generate an actual marketing image for Cognivoice.

    Create a professional advertisement showing an Indian business
    team using an AI voice assistant.

    Requirements:
    - Modern corporate office with small kids.
    - Blue and white color palette.
    - Premium advertising style.
    - Realistic photography.
    - Suitable for LinkedIn marketing.

    Use the image generation tool to generate and save the image.
    Do not just provide a creative concept.
    """



    print("\n" + "=" * 60)
    print("STEP 3: RUNNING CREATIVE MEDIA AGENT")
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
    print("STEP 4: FINAL CREATIVE CONCEPT")
    print("=" * 60)

    print(final_response)

    print("\n[INFO] CREATIVE MEDIA TEST COMPLETED.")

except Exception:
    traceback.print_exc()

finally:
    print(f"\nTotal execution time: {time.time() - start_time:.2f} seconds")