
import time
import traceback

from langchain_ollama import ChatOllama

from agents.agents import build_market_research_agent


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
        # STEP 2: BUILD MARKET RESEARCH AGENT
        # ====================================================

        show_step("STEP 2: BUILDING MARKET RESEARCH AGENT")

        agent = build_market_research_agent(llm)

        print("[INFO] Market Research Agent created.", flush=True)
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
            Research the Indian AI voice assistant market.

            Analyze:
            - Industry overview
            - Current market trends
            - Market demand
            - Growth opportunities
            - Industry challenges
            - Potential business opportunities

            Provide reliable sources for your findings.
            """

        elif choice == "2":

            document_name = input(
                "\nEnter the exact uploaded PDF filename: "
            ).strip()

            user_prompt = f"""
            Read the uploaded product document named
            {document_name}.

            Understand the product and research the market
            relevant to its features, capabilities and use cases.

            Analyze:
            - Relevant industry
            - Current market trends
            - Market demand
            - Target market segments
            - Growth opportunities
            - Industry challenges

            Provide reliable sources for your findings.
            """

        else:
            print("[ERROR] Invalid choice.")
            return

        print("\nUSER PROMPT:")
        print(user_prompt, flush=True)

        # ====================================================
        # STEP 4: RUN MARKET RESEARCH AGENT
        # ====================================================

        show_step("STEP 4: RUNNING MARKET RESEARCH AGENT")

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

        show_step("STEP 5: FINAL MARKET RESEARCH REPORT")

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
