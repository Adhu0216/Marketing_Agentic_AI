
import time
import traceback

from langchain_ollama import ChatOllama
from agents.agents import build_analytics_agent


def main():
    start_time = time.time()

    print("=" * 65, flush=True)
    print("TESTING MARKETING ANALYTICS AGENT", flush=True)
    print("=" * 65, flush=True)

    try:
        # STEP 1: Initialize LLM
        print("\n[STEP 1] Initializing local LLM...", flush=True)

        llm = ChatOllama(
            model="qwen3:8b",
            base_url="http://localhost:11434",
            temperature=0,
            streaming=True
        )

        print("[SUCCESS] Ollama LLM initialized.", flush=True)

        # STEP 2: Build Analytics Agent
        print("\n[STEP 2] Building Analytics Agent...", flush=True)

        agent = build_analytics_agent(llm)

        print("[SUCCESS] Analytics Agent created.", flush=True)

        # STEP 3: Prepare analytics request
        print("\n[STEP 3] Preparing analytics request...", flush=True)

        user_prompt = """
        Generate an organic Instagram analytics report
        for my connected Instagram Professional account.

        You must:
        1. Retrieve account information.
        2. Retrieve recent posts and reels.
        3. Retrieve account-level Instagram insights.
        4. Analyze views, reach, accounts engaged,
           total interactions and profile visits.
        5. Identify any available content performance.
        6. Provide practical recommendations.

        Use the actual data returned by the tools.
        Do not invent or assume any metrics.

        Clearly explain if the account has no posts
        or insufficient performance data.
        """

        print("[INFO] Request prepared.", flush=True)

        # STEP 4: Invoke Analytics Agent
        print("\n[STEP 4] Executing Analytics Agent...", flush=True)
        print("[INFO] Waiting for agent response...", flush=True)

        response = agent.invoke(
            {
                "messages": [
                    {"role": "user", "content": user_prompt}
                ]
            },
            config={"recursion_limit": 15}
        )

        # STEP 5: Inspect execution
        print("\n[STEP 5] Inspecting agent execution...", flush=True)

        messages = response.get("messages", [])

        for message in messages:

            if getattr(message, "type", "") == "ai":

                for tool_call in getattr(message, "tool_calls", []):
                    print(
                        "[TOOL CALL]",
                        tool_call.get("name"),
                        flush=True
                    )

            elif getattr(message, "type", "") == "tool":

                print(
                    "[TOOL COMPLETED]",
                    getattr(message, "name", "unknown"),
                    flush=True
                )

        # STEP 6: Display final report
        print("\n" + "=" * 65, flush=True)
        print("ANALYTICS AGENT REPORT", flush=True)
        print("=" * 65, flush=True)

        if messages:
            print(messages[-1].content, flush=True)
        else:
            print("[WARNING] No response messages returned.")

        elapsed = time.time() - start_time

        print("\n" + "=" * 65, flush=True)
        print("ANALYTICS AGENT TEST COMPLETED", flush=True)
        print(f"Execution Time: {elapsed:.2f} seconds", flush=True)
        print("=" * 65, flush=True)

    except Exception as exc:
        print("\n[ERROR] Analytics Agent test failed.", flush=True)
        print(str(exc), flush=True)
        traceback.print_exc()


if __name__ == "__main__":
    main()
