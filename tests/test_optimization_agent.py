
import time
import traceback

from langchain_ollama import ChatOllama
from agents.agents import build_optimization_agent


def main():
    start_time = time.time()

    print("=" * 65, flush=True)
    print("TESTING MARKETING OPTIMIZATION AGENT", flush=True)
    print("=" * 65, flush=True)

    try:
        # STEP 1: Initialize LLM
        print("\n[STEP 1] Initializing local LLM...", flush=True)

        llm = ChatOllama(
            model="qwen3:8b",
            base_url="http://localhost:11434",
            temperature=0
        )

        print("[SUCCESS] Ollama LLM initialized.", flush=True)

        # STEP 2: Build Optimization Agent
        print("\n[STEP 2] Building Optimization Agent...", flush=True)

        agent = build_optimization_agent(llm)

        print("[SUCCESS] Optimization Agent created.", flush=True)

        # STEP 3: Prepare analytics input
        print("\n[STEP 3] Preparing campaign performance data...", flush=True)

        analytics_report = """
        ORGANIC INSTAGRAM ANALYTICS REPORT

        Account: @sss_m0216

        Account Information:
        Followers: 0
        Published Media: 0

        Account Insights:
        Views: 0
        Reach: 0
        Accounts Engaged: 0
        Total Interactions: 0
        Profile Visits: 0

        Recent Posts:
        No posts or reels are currently available.

        Reporting Period:
        Daily account insights.

        Important:
        These are actual retrieved API values.
        No individual content performance data is available.
        """

        user_prompt = f"""
        Analyze the following Instagram analytics report
        and generate an optimization strategy.

        {analytics_report}

        Your tasks:
        1. Identify the current marketing performance situation.
        2. Identify limitations in the available data.
        3. Recommend an initial Instagram content strategy.
        4. Suggest practical engagement improvements.
        5. Prioritize the next actions.

        Do not invent metrics or claim that content has
        underperformed when no content has been published.

        Provide actionable recommendations.
        """

        print("[SUCCESS] Analytics input prepared.", flush=True)

        # STEP 4: Execute Optimization Agent
        print("\n[STEP 4] Executing Optimization Agent...", flush=True)
        print("[INFO] Waiting for response...", flush=True)

        response = agent.invoke(
            {
                "messages": [
                    {"role": "user", "content": user_prompt}
                ]
            },
            config={"recursion_limit": 10}
        )

        # STEP 5: Display final report
        print("\n" + "=" * 65, flush=True)
        print("OPTIMIZATION AGENT REPORT", flush=True)
        print("=" * 65, flush=True)

        messages = response.get("messages", [])

        if messages:
            print(messages[-1].content, flush=True)
        else:
            print("[WARNING] No response received.", flush=True)

        elapsed = time.time() - start_time

        print("\n" + "=" * 65, flush=True)
        print("OPTIMIZATION AGENT TEST COMPLETED", flush=True)
        print(f"Execution Time: {elapsed:.2f} seconds", flush=True)
        print("=" * 65, flush=True)

    except Exception as exc:
        print("\n[ERROR] Optimization Agent test failed.", flush=True)
        print(str(exc), flush=True)
        traceback.print_exc()


if __name__ == "__main__":
    main()
