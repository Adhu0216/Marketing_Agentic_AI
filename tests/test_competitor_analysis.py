
import time
import traceback

from langchain_ollama import ChatOllama

from agents.agents import build_competitor_analysis_agent


def show_step(message):
    print("\n" + "=" * 60, flush=True)
    print(message, flush=True)
    print("=" * 60, flush=True)


def main():

    start_time = time.time()

    try:
        # ====================================================
        # STEP 1: INITIALIZE LLM
        # ====================================================

        show_step("STEP 1: INITIALIZING LOCAL LLM")

        llm = ChatOllama(
            model="qwen3:8b",
            base_url="http://localhost:11434",
            temperature=0
        )

        print("[INFO] Ollama LLM initialized.", flush=True)

        # ====================================================
        # STEP 2: BUILD COMPETITOR ANALYSIS AGENT
        # ====================================================

        show_step("STEP 2: BUILDING COMPETITOR ANALYSIS AGENT")

        agent = build_competitor_analysis_agent(llm)

        print("[INFO] Competitor Analysis Agent created.", flush=True)
        print("[INFO] RAG Tool: Available", flush=True)
        print("[INFO] Web Search: Available", flush=True)
        print("[INFO] Scrape URL: Available", flush=True)

        # ====================================================
        # STEP 3: SELECT TEST SCENARIO
        # ====================================================

        show_step("STEP 3: SELECT TEST SCENARIO")

        print("1. Test without uploaded document")
        print("2. Test with uploaded document")

        choice = input("\nEnter your choice (1 or 2): ").strip()

        if choice == "1":

            user_prompt = """
            Analyze competitors in the Indian AI voice assistant market.

            Identify:
            - Direct and indirect competitors
            - Competitor products and features
            - Pricing and positioning
            - Competitor strengths and weaknesses
            - Marketing strategies
            - Market gaps and opportunities

            Provide reliable source URLs.
            """

        elif choice == "2":

            document_name = input(
                "\nEnter the exact uploaded PDF filename: "
            ).strip()

            user_prompt = f"""
            Read the uploaded product document named
            {document_name}.

            Understand the product and identify its direct
            and indirect competitors.

            Analyze:
            - Competitor products and features
            - Pricing and positioning
            - Competitor strengths and weaknesses
            - Marketing strategies
            - Market gaps and opportunities

            Provide reliable source URLs.
            """

        else:
            print("[ERROR] Invalid choice.")
            return

        print("\nUSER PROMPT:")
        print(user_prompt, flush=True)

        # ====================================================
        # STEP 4: RUN COMPETITOR ANALYSIS AGENT
        # ====================================================

        show_step("STEP 4: RUNNING COMPETITOR ANALYSIS AGENT")

        print("[INFO] Agent execution started.", flush=True)

        final_response = None

        for event in agent.stream(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ]
            },
            config={"recursion_limit": 15},
            stream_mode="updates"
        ):

            for node_name, node_output in event.items():

                print(
                    f"\n[EXECUTION] Node: {node_name}",
                    flush=True
                )

                for message in node_output.get("messages", []):

                    if message.type == "ai":

                        if message.tool_calls:

                            for tool_call in message.tool_calls:
                                print(
                                    f"[TOOL CALL] {tool_call['name']}",
                                    flush=True
                                )

                        elif message.content:

                            final_response = message.content

                            print(
                                "[INFO] AI response generated.",
                                flush=True
                            )

                    elif message.type == "tool":

                        print(
                            f"[TOOL COMPLETED] {message.name}",
                            flush=True
                        )

                        print(
                            str(message.content)[:1000],
                            flush=True
                        )

        # ====================================================
        # STEP 5: DISPLAY FINAL RESULT
        # ====================================================

        show_step("STEP 5: FINAL COMPETITOR ANALYSIS REPORT")

        if final_response:
            print(final_response, flush=True)
        else:
            print(
                "[WARNING] No final AI response was captured.",
                flush=True
            )

        # ====================================================
        # STEP 6: EXECUTION SUMMARY
        # ====================================================

        elapsed_time = time.time() - start_time

        show_step("TEST COMPLETED")

        print(
            f"Total execution time: {elapsed_time:.2f} seconds",
            flush=True
        )

    except Exception as error:

        show_step("TEST FAILED")

        print(f"Error: {error}", flush=True)
        traceback.print_exc()


if __name__ == "__main__":
    main()
