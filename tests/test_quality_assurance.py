
import time
import traceback

from langchain_ollama import ChatOllama
from agents.agents import build_quality_assurance_agent


print("=" * 60)
print("TESTING QUALITY ASSURANCE AGENT")
print("=" * 60)

try:
    # STEP 1: Initialize LLM
    print("\n[STEP 1] Initializing local LLM...")

    llm = ChatOllama(
        model="qwen3:8b",
        base_url="http://localhost:11434",
        temperature=0
    )

    print("[INFO] Ollama LLM initialized.")

    # STEP 2: Build QA Agent
    print("\n[STEP 2] Building Quality Assurance Agent...")

    agent = build_quality_assurance_agent(llm)

    print("[INFO] Quality Assurance Agent created.")
    print("[INFO] RAG Tool: Available")

    # STEP 3: Prepare marketing content for review
    print("\n[STEP 3] Preparing marketing content...")

    marketing_content = """
    Revolutionize your business with Cognivoice!

    Our AI voice assistant supports every language in the world
    and guarantees 100% customer satisfaction.

    Increase your business productivity by 80% instantly.

    Contact us today and transform your business!
    """

    print("[INFO] Marketing content prepared.")

    # STEP 4: Execute QA Agent
    print("\n[STEP 4] Sending content for quality review...")

    start_time = time.time()
    final_response = ""

    for update in agent.stream(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Review the following marketing content. "
                        "Do not use web research. Identify unsupported "
                        "claims and suggest corrections:\n\n"
                        + marketing_content
                    )
                }
            ]
        },
        stream_mode="updates"
    ):
        for node, data in update.items():
            print(f"[EXECUTION] Node: {node}")

            for message in data.get("messages", []):
                if message.content and not getattr(
                    message, "tool_calls", None
                ):
                    final_response = message.content

    elapsed = time.time() - start_time

    # STEP 5: Display result
    print("\n" + "=" * 60)
    print("QUALITY ASSURANCE REPORT")
    print("=" * 60)

    print(final_response)

    print(f"\n[INFO] Execution time: {elapsed:.2f} seconds")

    print("\n[STEP 5] TEST COMPLETED")

except Exception:
    print("\n[ERROR] Quality Assurance test failed.")
    traceback.print_exc()
