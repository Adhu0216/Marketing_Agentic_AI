"""
Mock integration test:
HITL APPROVE -> Instagram Publishing -> Analytics -> Optimization

No real LLM call, S3 upload or Instagram API request is made.
External integrations are patched inside the workflow.nodes module,
and any HTTP request through requests or boto3 fails the test.
"""

import base64
import json
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.types import Command

from agents.agents import build_all_agents
from workflow.checkpointer import create_postgres_checkpointer
from workflow.nodes import instagram_publish
from workflow.graph import build_marketing_graph
import workflow.nodes

# Mock runs never upload to S3
workflow.nodes.save_to_s3 = lambda path, folder: ""


# ============================================================
# CONSTANTS
# ============================================================

MOCK_S3_URL = (
    "https://mock-bucket.s3.amazonaws.com/"
    "mock-image.png?X-Amz-Signature=mock"
)

MOCK_INSTAGRAM_SUCCESS = (
    "Instagram post published successfully.\n"
    "Post ID: MOCK_POST_12345"
)

MOCK_POST_ID = "MOCK_POST_12345"

MOCK_CAPTION = "Discover CogniVoice: smarter conversations for your business."

# Valid 1x1 transparent PNG.
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)

AGENT_NAMES = [
    "supervisor",
    "customer_persona",
    "market_research",
    "competitor_analysis",
    "marketing_strategist",
    "lead",
    "content_planner",
    "content_writer",
    "creative_media",
    "quality_assurance",
    "publishing",
    "analytics",
    "optimization",
]

PRE_HITL_NODES = [
    "supervisor_node",
    "customer_persona_node",
    "market_research_node",
    "competitor_analysis_node",
    "marketing_strategist_node",
    "lead_node",
    "content_planner_node",
    "content_writer_node",
    "creative_media_node",
    "quality_assurance_node",
    "publishing_node",
]

SIMPLE_RESPONSES = {
    "customer_persona": "Customer persona completed",
    "market_research": "Market research completed",
    "competitor_analysis": "Competitor analysis completed",
    "marketing_strategist": "Strategy completed",
    "lead": "Leads found",
    "content_planner": "Content plan completed",
    "content_writer": "Marketing content generated",
    "analytics": (
        "Mock Analytics Report\n"
        "Post ID: MOCK_POST_12345\n"
        "Reach: 1000\nLikes: 120\nComments: 15"
    ),
    "optimization": (
        "Mock Optimization Recommendations\n"
        "1. Post during peak hours.\n"
        "2. Use stronger call-to-action."
    ),
}


# ============================================================
# MOCK AGENT
# ============================================================

class MockAgent:
    """Predictable replacement for a real marketing agent."""

    def __init__(self, name: str, media_path: str):
        self.name = name
        self.media_path = media_path
        self.call_count = 0

    def invoke(self, payload, config=None):
        self.call_count += 1

        if self.name == "supervisor":
            return {"messages": [AIMessage(content=json.dumps({"allowed": True, "selected_agents": [
                "customer_persona_node", "market_research_node",
                "competitor_analysis_node", "marketing_strategist_node",
                "lead_node", "content_planner_node", "content_writer_node",
                "creative_media_node", "quality_assurance_node",
                "publishing_node", "analytics_node", "optimization_node"]}))]}

        if self.name == "creative_media":
            return {
                "messages": [
                    ToolMessage(
                        content=(
                            "Image generated successfully: "
                            f"{self.media_path}"
                        ),
                        tool_call_id="mock_image_generation",
                    ),
                    AIMessage(content="Image generated successfully."),
                ]
            }

        if self.name == "quality_assurance":
            return {
                "messages": [
                    AIMessage(
                        content="Overall Status: APPROVED\n"
                                "All quality checks passed."
                    )
                ]
            }

        if self.name == "publishing":
            # Order expected by the workflow:
            # S3 URL ToolMessage first, caption AIMessage last.
            return {
                "messages": [
                    ToolMessage(
                        content=MOCK_S3_URL,
                        tool_call_id="mock_s3_upload",
                    ),
                    AIMessage(
                        content=(
                            f"Caption:\n{MOCK_CAPTION}\n\n"
                            "Media Upload Status:\n"
                            "Mock S3 upload successful."
                        )
                    ),
                ]
            }

        return {
            "messages": [
                AIMessage(content=SIMPLE_RESPONSES[self.name])
            ]
        }


# ============================================================
# HELPERS
# ============================================================

def check(condition: bool, message: str):
    if not condition:
        raise AssertionError(message)


def blocked_network_call(*args, **kwargs):
    raise AssertionError(
        "A real network request was attempted during a mock test."
    )


def build_mock_agents(real_agents: dict, media_path: str) -> dict:
    """Replace every real agent with a mock agent of the same name."""

    check(
        sorted(real_agents) == sorted(AGENT_NAMES),
        f"build_all_agents() returned unexpected agents: "
        f"{sorted(real_agents)}",
    )

    return {
        name: MockAgent(name, media_path)
        for name in real_agents
    }


def new_config(scenario: str) -> dict:
    return {
        "configurable": {
            "thread_id": f"hitl-approve-{scenario}-{uuid.uuid4().hex}"
        }
    }


def initial_state() -> dict:
    return {
        "task_type": "FULL_CAMPAIGN",
        "user_request": "Create an Instagram campaign for CogniVoice.",
        "campaign_objective": "Increase product awareness.",
        "product_name": "CogniVoice",
        "target_platform": "INSTAGRAM",
        "target_audience": "Small and medium business owners",
        "content_type": "IMAGE",
    }


def run_stream(app, graph_input, config) -> tuple[list[str], list]:
    """
    Run the graph and return:
        - executed node names, in order
        - interrupts raised
    """

    executed = []
    interrupts = []

    for chunk in app.stream(graph_input, config, stream_mode="updates"):
        for node_name, value in chunk.items():
            if node_name == "__interrupt__":
                interrupts.extend(value)
            else:
                executed.append(node_name)

    return executed, interrupts


def run_until_hitl(app, config) -> list[str]:
    """Start a FULL_CAMPAIGN run and verify it pauses at HITL."""

    executed, interrupts = run_stream(app, initial_state(), config)

    check(
        executed == PRE_HITL_NODES,
        f"Unexpected pre-HITL execution order: {executed}",
    )

    check(
        len(interrupts) == 1,
        f"Expected one HITL interrupt, got {len(interrupts)}.",
    )

    snapshot = app.get_state(config)

    check(
        snapshot.next == ("human_approval_node",),
        f"Workflow is not paused at human approval: {snapshot.next}",
    )

    check(
        interrupts[0].value.get("type") == "HUMAN_PUBLISHING_APPROVAL",
        "Interrupt is not a human publishing approval request.",
    )

    return executed


def make_s3_mock(return_value: str = MOCK_S3_URL) -> MagicMock:
    s3_mock = MagicMock()
    s3_mock.invoke.return_value = return_value
    return s3_mock


def make_instagram_mock(
    return_value: str = MOCK_INSTAGRAM_SUCCESS,
) -> MagicMock:
    return MagicMock(return_value=return_value)


# ============================================================
# MAIN SCENARIO: APPROVE -> PUBLISH -> ANALYTICS
# ============================================================

def test_approve_flow(real_agents, checkpointer, media_path):

    agents = build_mock_agents(real_agents, media_path)

    print("\n[STEP 1] Initializing workflow...")
    app = build_marketing_graph(agents, checkpointer)
    print("[SUCCESS] Workflow compiled.")

    config = new_config("approve")
    s3_mock = make_s3_mock()
    instagram_mock = make_instagram_mock()

    with patch("workflow.nodes.upload_media_to_s3", s3_mock), \
         patch("workflow.nodes.publish_approved_instagram_image",
               instagram_mock):

        print("\n[STEP 2] Running campaign...")
        run_until_hitl(app, config)

        # No publishing before human approval.
        check(s3_mock.invoke.call_count == 0,
              "S3 upload ran before human approval.")
        check(instagram_mock.call_count == 0,
              "Instagram publishing ran before human approval.")
        print("[SUCCESS] Workflow paused at HITL.")

        print("\n[STEP 3] Resuming with APPROVE...")
        executed, interrupts = run_stream(
            app,
            Command(resume={"decision": "APPROVE"}),
            config,
        )

    final = app.get_state(config)
    state = final.values

    check(not interrupts, "Workflow paused again after APPROVE.")

    check(
        executed == [
            "human_approval_node",
            "instagram_publish_node",
            "analytics_node",
            "optimization_node",
            "finalize_node",
        ],
        f"Unexpected post-approval execution order: {executed}",
    )

    check(state.get("approval_decision") == "APPROVE",
          "Human approval decision is not APPROVE.")
    print("[SUCCESS] Human approval accepted.")

    print("\n[STEP 4] Mock S3 upload...")
    check(executed.count("instagram_publish_node") == 1,
          "Instagram publishing node did not execute exactly once.")
    check(s3_mock.invoke.call_count == 1,
          f"S3 upload mock called {s3_mock.invoke.call_count} times.")
    s3_mock.invoke.assert_called_once_with({"file_path": media_path})
    check(state.get("media_url") == MOCK_S3_URL,
          "Fresh mock S3 URL was not stored in state.")
    print("[SUCCESS] Mock S3 upload completed.")

    print("\n[STEP 5] Mock Instagram publishing...")
    check(instagram_mock.call_count == 1,
          f"Instagram mock called {instagram_mock.call_count} times.")
    instagram_mock.assert_called_once_with(
        image_url=MOCK_S3_URL,
        caption=MOCK_CAPTION,
        approval_decision="APPROVE",
        qa_status="APPROVED",
    )
    check(state.get("publishing_status") == "PUBLISHED",
          f"Publishing status is {state.get('publishing_status')}.")
    check(state.get("instagram_post_id") == MOCK_POST_ID,
          f"Post ID is {state.get('instagram_post_id')}.")
    print("[SUCCESS] Mock Instagram publishing completed.")
    print(f"Post ID: {state.get('instagram_post_id')}")

    print("\n[STEP 6] Running Analytics...")
    check(agents["analytics"].call_count == 1,
          f"Analytics called {agents['analytics'].call_count} times.")
    check(bool(state.get("analytics_report")),
          "Analytics report was not stored.")
    print("[SUCCESS] Analytics agent executed.")

    print("\n[STEP 7] Running Optimization...")
    check(agents["optimization"].call_count == 1,
          f"Optimization called "
          f"{agents['optimization'].call_count} times.")
    check(bool(state.get("optimization_output")),
          "Optimization output was not stored.")
    print("[SUCCESS] Optimization agent executed.")

    # Completed state: graph finished after optimization.
    check(final.next == (), f"Workflow still has pending nodes: {final.next}")
    check(state.get("workflow_status") not in {"ERROR", "CANCELLED"},
          f"Final workflow status is {state.get('workflow_status')}.")
    check(not state.get("errors"),
          f"Workflow errors found: {state.get('errors')}")

    # Every pre-HITL agent ran exactly once.
    for name in AGENT_NAMES:
        check(agents[name].call_count == 1,
              f"{name} called {agents[name].call_count} times.")


# ============================================================
# SAFETY SCENARIOS
# ============================================================

def test_cancel_never_publishes(real_agents, checkpointer, media_path):

    print("\n[SAFETY 1] CANCEL never calls publishing...")

    agents = build_mock_agents(real_agents, media_path)
    app = build_marketing_graph(agents, checkpointer)
    config = new_config("cancel")

    s3_mock = make_s3_mock()
    instagram_mock = make_instagram_mock()

    with patch("workflow.nodes.upload_media_to_s3", s3_mock), \
         patch("workflow.nodes.publish_approved_instagram_image",
               instagram_mock):

        run_until_hitl(app, config)

        executed, _ = run_stream(
            app,
            Command(resume={"decision": "CANCEL"}),
            config,
        )

    state = app.get_state(config).values

    check(executed == ["human_approval_node"],
          f"Unexpected nodes after CANCEL: {executed}")
    check(state.get("approval_decision") == "CANCEL",
          "Decision was not CANCEL.")
    check(state.get("workflow_status") == "CANCELLED",
          "Workflow was not cancelled.")
    check(s3_mock.invoke.call_count == 0, "S3 upload ran after CANCEL.")
    check(instagram_mock.call_count == 0,
          "Instagram publishing ran after CANCEL.")
    check(agents["analytics"].call_count == 0,
          "Analytics ran after CANCEL.")

    print("[SUCCESS] CANCEL did not publish.")


def test_approve_without_qa_cannot_publish(
    real_agents, checkpointer, media_path
):

    print("\n[SAFETY 2] APPROVE without QA approval cannot publish...")

    agents = build_mock_agents(real_agents, media_path)
    app = build_marketing_graph(agents, checkpointer)
    config = new_config("qa-not-approved")

    s3_mock = make_s3_mock()
    instagram_mock = make_instagram_mock()

    with patch("workflow.nodes.upload_media_to_s3", s3_mock), \
         patch("workflow.nodes.publish_approved_instagram_image",
               instagram_mock):

        run_until_hitl(app, config)

        # Simulate QA status changing to non-approved before review.
        app.update_state(
            config,
            {"qa_status": "REJECTED"},
            as_node="publishing_node",
        )

        # Re-enter HITL with the updated state.
        _, interrupts = run_stream(app, None, config)
        check(len(interrupts) == 1,
              "Workflow did not pause at HITL after QA change.")

        # Human tries to APPROVE: HITL must block it.
        executed, interrupts = run_stream(
            app,
            Command(resume={"decision": "APPROVE"}),
            config,
        )

        check("instagram_publish_node" not in executed,
              "Publishing node ran without QA approval.")
        check(len(interrupts) == 1,
              "HITL did not re-prompt after blocked APPROVE.")
        check("blocked" in interrupts[0].value.get("message", "").lower(),
              "HITL did not report that publishing is blocked.")
        check(interrupts[0].value.get("options") == ["CANCEL", "RECHECK"],
              "APPROVE is still offered without QA approval.")

        # Close the thread safely.
        run_stream(app, Command(resume={"decision": "CANCEL"}), config)

        # Second layer: the publishing node guardrail itself.
        node_result = instagram_publish({
            "approval_decision": "APPROVE",
            "qa_status": "REJECTED",
            "caption": MOCK_CAPTION,
            "target_platform": "INSTAGRAM",
            "media_path": media_path,
        })

    check(node_result.get("publishing_status") == "FAILED",
          "Publishing node did not fail without QA approval.")
    check(s3_mock.invoke.call_count == 0,
          "S3 upload ran without QA approval.")
    check(instagram_mock.call_count == 0,
          "Instagram publishing ran without QA approval.")

    print("[SUCCESS] Non-approved QA content was not published.")


def test_s3_failure_skips_instagram(real_agents, checkpointer, media_path):

    print("\n[SAFETY 3] Failed S3 upload does not call Instagram...")

    agents = build_mock_agents(real_agents, media_path)
    app = build_marketing_graph(agents, checkpointer)
    config = new_config("s3-failure")

    s3_mock = make_s3_mock("[ERROR] Mock S3 upload failure.")
    instagram_mock = make_instagram_mock()

    with patch("workflow.nodes.upload_media_to_s3", s3_mock), \
         patch("workflow.nodes.publish_approved_instagram_image",
               instagram_mock):

        run_until_hitl(app, config)

        executed, _ = run_stream(
            app,
            Command(resume={"decision": "APPROVE"}),
            config,
        )

    state = app.get_state(config).values

    check(s3_mock.invoke.call_count == 1, "S3 upload mock was not called.")
    check(instagram_mock.call_count == 0,
          "Instagram publishing ran after S3 failure.")
    check(state.get("publishing_status") == "FAILED",
          f"Publishing status is {state.get('publishing_status')}.")
    check("analytics_node" not in executed,
          "Analytics ran after S3 failure.")

    print("[SUCCESS] S3 failure stopped publishing.")


def test_instagram_failure_marks_failed(
    real_agents, checkpointer, media_path
):

    print("\n[SAFETY 4] Failed Instagram response marks FAILED...")

    agents = build_mock_agents(real_agents, media_path)
    app = build_marketing_graph(agents, checkpointer)
    config = new_config("instagram-failure")

    s3_mock = make_s3_mock()
    instagram_mock = make_instagram_mock(
        "[ERROR] Mock Instagram API failure."
    )

    with patch("workflow.nodes.upload_media_to_s3", s3_mock), \
         patch("workflow.nodes.publish_approved_instagram_image",
               instagram_mock):

        run_until_hitl(app, config)

        executed, _ = run_stream(
            app,
            Command(resume={"decision": "APPROVE"}),
            config,
        )

    state = app.get_state(config).values

    check(instagram_mock.call_count == 1,
          "Instagram publishing mock was not called.")
    check(state.get("publishing_status") == "FAILED",
          f"Publishing status is {state.get('publishing_status')}.")
    check(state.get("workflow_status") == "ERROR",
          f"Workflow status is {state.get('workflow_status')}.")
    check(not state.get("instagram_post_id"),
          "A post ID was stored after a failed publish.")
    check("analytics_node" not in executed,
          "Analytics ran after Instagram failure.")

    print("[SUCCESS] Instagram failure recorded as FAILED.")


# ============================================================
# ENTRY POINT
# ============================================================

def main():
    print("=" * 60)
    print("TESTING HITL APPROVAL AND MOCK INSTAGRAM PUBLISHING")
    print("=" * 60)

    # Temporary dummy PNG for media validation.
    image_path = Path(
        f"generated_media/images/hitl_approve_{uuid.uuid4().hex}.png"
    ).resolve()
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(PNG_BYTES)
    media_path = str(image_path)

    # Existing Ollama configuration. Agents are built but never invoked.
    llm = ChatOllama(
        model="qwen3:8b",
        base_url="http://localhost:11434",
        temperature=0,
        streaming=True,
    )

    real_agents = build_all_agents(llm)

    checkpointer, connection = create_postgres_checkpointer()

    try:
        # Any real S3 or HTTP (Instagram Graph API) request fails the test.
        with patch("requests.sessions.Session.request",
                   side_effect=blocked_network_call), \
             patch("botocore.endpoint.Endpoint.make_request",
                   side_effect=blocked_network_call):

            test_approve_flow(real_agents, checkpointer, media_path)

            print("\n" + "-" * 60)
            print("SAFETY TESTS")
            print("-" * 60)

            test_cancel_never_publishes(
                real_agents, checkpointer, media_path
            )
            test_approve_without_qa_cannot_publish(
                real_agents, checkpointer, media_path
            )
            test_s3_failure_skips_instagram(
                real_agents, checkpointer, media_path
            )
            test_instagram_failure_marks_failed(
                real_agents, checkpointer, media_path
            )

        print("\n" + "=" * 60)
        print("SUCCESS: HITL APPROVAL AND PUBLISHING TEST PASSED")
        print("=" * 60)

    finally:
        connection.close()
        image_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
