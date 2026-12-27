
import time
import traceback

from langchain_ollama import ChatOllama

from agents.agents import build_content_planner_agent


def show_step(message):
    print("\n" + "=" * 60, flush=True)
    print(message, flush=True)
    print("=" * 60, flush=True)


def main():
    start_time = time.time()

    try:
        show_step("STEP 1: INITIALIZING LOCAL LLM")

        llm = ChatOllama(
            model="qwen3:8b",
            base_url="http://localhost:11434",
            temperature=0
        )

        print("[INFO] Ollama LLM initialized.", flush=True)

        show_step("STEP 2: BUILDING CONTENT PLANNER AGENT")

        agent = build_content_planner_agent(llm)

        print("[INFO] Content Planner Agent created.", flush=True)
        print("[INFO] RAG Tool: Available", flush=True)
        print("[INFO] Web Search: Available", flush=True)
        print("[INFO] Scrape URL: Available", flush=True)

        show_step("STEP 3: SELECT TEST SCENARIO")

        print("1. Test without uploaded document")
        print("2. Test with uploaded document")

        choice = input("\nEnter your choice (1 or 2): ").strip()

        if choice == "1":
            user_prompt = """
            Create a short content plan for an AI voice assistant
            targeting businesses in India.

            Provide only:
            1. Three content ideas.
            2. Suitable platforms for each idea.
            3. One content objective.

            Keep the entire response within 5 lines.
            Do not perform web research. Use your existing knowledge.
            """


        elif choice == "2":
            document_name = input(
                "\nEnter the exact uploaded PDF filename: "
            ).strip()

            user_prompt = f"""
            Read the uploaded product document named
            {document_name}.

            Create a content plan for this product.

            Include:
            - Content pillars
            - 10 content ideas
            - Recommended platforms and formats
            - A one-week content calendar
            - Content objectives

            Keep the response concise.
            """

        else:
            print("[ERROR] Invalid choice.")
            return

        print("\nUSER PROMPT:")
        print(user_prompt, flush=True)

        show_step("STEP 4: RUNNING CONTENT PLANNER AGENT")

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

                print(f"\n[EXECUTION] Node: {node_name}", flush=True)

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
                        print(str(message.content)[:1000], flush=True)

        show_step("STEP 5: FINAL CONTENT PLAN")

        if final_response:
            print(final_response, flush=True)
        else:
            print(
                "[WARNING] No final AI response was captured.",
                flush=True
            )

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
