"""
Routing test: the supervisor runs only the selected agents.
No LLM, database or external service is used.

Run:  python -m tests.test_supervisor_routing
"""

import json

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from workflow.graph import build_marketing_graph
from workflow.nodes import AGENT_ORDER


class MockAgent:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, payload):
        return {"messages": [AIMessage(content=self.reply)]}


def run(selected, allowed=True, run_all=False):
    """Run the graph with a supervisor that selects `selected`."""

    agents = {
        node.removesuffix("_node"): MockAgent("Overall Status: APPROVED")
        for node in AGENT_ORDER
    }
    agents["supervisor"] = MockAgent(json.dumps(
        {"allowed": allowed, "selected_agents": selected, "reason": "test"}))

    # These cases never select the image agent, so no image is generated
    graph = build_marketing_graph(agents, InMemorySaver())
    config = {"configurable": {"thread_id": "routing"}}

    executed = [
        node
        for chunk in graph.stream(
            {"user_request": "test", "run_all": run_all}, config,
            stream_mode="updates")
        for node in chunk
    ]

    return executed, graph.get_state(config).values


def check(name, selected, expected, **options):
    executed, state = run(selected, **options)
    assert executed == ["supervisor_node"] + expected, f"{name}: {executed}"
    print(f"PASSED {name}")
    return state


def main():
    for node in ["customer_persona_node", "market_research_node",
                 "competitor_analysis_node", "lead_node", "analytics_node"]:
        check(f"only {node}", [node], [node, "finalize_node"])

    check("content always includes QA", ["content_writer_node"],
          ["content_writer_node", "quality_assurance_node", "finalize_node"])

    check("optimization includes analytics", ["optimization_node"],
          ["analytics_node", "optimization_node", "finalize_node"])

    state = check("no agent needed", [], ["finalize_node"])
    assert state["final_response"]

    state = check("guardrail blocks, even for a full campaign", [],
                  ["guardrail_blocked_node"], allowed=False, run_all=True)
    assert state["workflow_status"] == "BLOCKED"
    assert state["selected_agents"] == []

    print("\nALL ROUTING TESTS PASSED")


if __name__ == "__main__":
    main()
