from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

from workflow.nodes import human_approval as human_approval_node
from workflow.checkpointer import create_postgres_checkpointer


class TestState(TypedDict, total=False):
    final_content: str
    media_path: str
    qa_status: str
    approval_decision: str
    approval_status: str
    publishing_status: str
    workflow_status: str


def main():
    print("=" * 60)
    print("TESTING HITL WITH POSTGRESQL CHECKPOINTER")
    print("=" * 60)

    checkpointer, connection = create_postgres_checkpointer()

    try:
        # Build a small graph containing only the HITL node.
        workflow = StateGraph(TestState)

        workflow.add_node("human_approval", human_approval_node)
        workflow.add_edge(START, "human_approval")
        workflow.add_edge("human_approval", END)

        app = workflow.compile(checkpointer=checkpointer)

        print("\n[SUCCESS] HITL test graph compiled.")

        decisions = ["CANCEL", "APPROVE", "RECHECK"]

        for decision in decisions:
            print(f"\n{'=' * 50}")
            print(f"TESTING DECISION: {decision}")
            print("=" * 50)

            config = {
                "configurable": {
                    "thread_id": f"hitl-test-{decision.lower()}"
                }
            }

            initial_state = {
                "final_content": "Test marketing content",
                "media_path": "test_image.png",
                "qa_status": "APPROVED",
            }

            # First invocation should pause at interrupt().
            paused_result = app.invoke(initial_state, config)

            if not paused_result.get("__interrupt__"):
                raise RuntimeError(
                    f"Graph did not pause for {decision}."
                )

            print("[SUCCESS] Graph paused at HITL interrupt.")

            # Resume the same thread with the human decision.
            final_result = app.invoke(
                Command(resume={"decision": decision}),
                config
            )

            actual_decision = final_result.get("approval_decision")

            print("Expected decision:", decision)
            print("Actual decision:", actual_decision)
            print("Workflow status:", final_result.get("workflow_status"))
            print("Publishing status:", final_result.get("publishing_status"))

            if actual_decision != decision:
                raise RuntimeError(
                    f"Decision mismatch for {decision}."
                )

            print(f"[SUCCESS] {decision} decision passed.")

        print("\n" + "=" * 60)
        print("SUCCESS: ALL THREE HITL DECISIONS PASSED")
        print("PostgreSQL pause/resume test completed.")
        print("=" * 60)

    finally:
        connection.close()


if __name__ == "__main__":
    main()