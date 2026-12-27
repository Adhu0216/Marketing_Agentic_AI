
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from workflow.nodes import human_approval as human_approval_node


# --------------------------------------------------
# 1. Define the test state
# --------------------------------------------------

class HITLState(TypedDict, total=False):
    final_content: str
    media_path: str
    qa_status: str
    approval_decision: str
    workflow_status: str
    publishing_status: str


# --------------------------------------------------
# 2. Build a small graph for HITL testing
# --------------------------------------------------

def build_test_graph():

    builder = StateGraph(HITLState)

    builder.add_node("human_approval", human_approval_node)

    builder.add_edge(START, "human_approval")
    builder.add_edge("human_approval", END)

    checkpointer = InMemorySaver()

    graph = builder.compile(checkpointer=checkpointer)

    return graph


# --------------------------------------------------
# 3. Test one human decision
# --------------------------------------------------

def test_decision(graph, decision, thread_id):

    print("\n" + "=" * 55)
    print(f"TESTING DECISION: {decision}")
    print("=" * 55)

    initial_state = {
        "final_content": "Test marketing campaign content",
        "media_path": "generated_media/test_image.png",
        "qa_status": "APPROVED",
    }

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Start graph execution.
    print("\n[STEP 1] Starting HITL graph...")

    result = graph.invoke(initial_state, config=config)

    # Check whether graph paused for human input.
    if "__interrupt__" not in result:
        print("[ERROR] Graph did not pause for approval.")
        return

    print("[SUCCESS] Graph paused for human approval.")
    print("[INTERRUPT]", result["__interrupt__"])

    # Simulate human decision.
    print(f"\n[STEP 2] Resuming with decision: {decision}")

    result = graph.invoke(
        Command(resume={"decision": decision}),
        config=config
    )

    # Display final state.
    print("\n[STEP 3] Final result")

    print("Approval Decision:", result.get("approval_decision"))
    print("Workflow Status:", result.get("workflow_status"))
    print("Publishing Status:", result.get("publishing_status"))

    print("\n[SUCCESS] Test completed.")


# --------------------------------------------------
# 4. Run all three tests
# --------------------------------------------------

if __name__ == "__main__":

    print("\n")
    print("#" * 55)
    print("LANGGRAPH HUMAN-IN-THE-LOOP TEST")
    print("#" * 55)

    graph = build_test_graph()

    test_decision(
        graph,
        "CANCEL",
        "hitl-cancel-test"
    )

    test_decision(
        graph,
        "APPROVE",
        "hitl-approve-test"
    )

    test_decision(
        graph,
        "RECHECK",
        "hitl-recheck-test"
    )

    print("\n" + "#" * 55)
    print("ALL HITL TESTS FINISHED")
    print("#" * 55)
