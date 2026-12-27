
import json
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from workflow.checkpointer import create_postgres_checkpointer
from workflow.graph import build_marketing_graph
import workflow.nodes

# Mock runs never upload to S3
workflow.nodes.save_to_s3 = lambda path, folder: ""


class MockAgent:
    """Simulates a marketing agent without external API calls."""

    def __init__(self, name):
        self.name = name
        self.call_count = 0

    def invoke(self, payload):
        self.call_count += 1

        if self.name == "supervisor":
            return {"messages": [AIMessage(content=json.dumps({"allowed": True, "selected_agents": [
                "customer_persona_node", "market_research_node",
                "competitor_analysis_node", "marketing_strategist_node",
                "lead_node", "content_planner_node", "content_writer_node",
                "creative_media_node", "quality_assurance_node",
                "publishing_node", "analytics_node", "optimization_node"]}))]}

        if self.name == "creative_media":
            media_path = str(
                Path("generated_media/images/mock_workflow_test.png").resolve()
            )

            return {
                "messages": [
                    AIMessage(content="Mock creative image generated."),
                    ToolMessage(
                        content=f"Image generated successfully: {media_path}",
                        tool_call_id="mock_image_generation"
                    )
                ]
            }

        if self.name == "quality_assurance":
            return {
                "messages": [
                    AIMessage(
                        content="Overall Status: APPROVED\n"
                                "Quality checks passed."
                    )
                ]
            }

        if self.name == "publishing":
            return {
                "messages": [
                    ToolMessage(
                        content=(
                            "https://mock-bucket.s3.amazonaws.com/"
                            "mock-image.png?X-Amz-Signature=mock"
                        ),
                        tool_call_id="mock_s3_upload"
                    ),
                    AIMessage(
                        content="Caption:\n"
                                "Mock campaign caption for testing.\n\n"
                                "Media Upload Status:\n"
                                "Mock S3 upload successful."
                    )
                ]
            }

        return {
            "messages": [
                AIMessage(
                    content=f"Mock output from {self.name} agent."
                )
            ]
        }


def main():
    print("=" * 65)
    print("FULL MARKETING WORKFLOW - MOCK INTEGRATION TEST")
    print("=" * 65)

    # Create a dummy image file for media-path validation.
    image_path = Path("generated_media/images/mock_workflow_test.png")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(b"mock image data")

    # Create all 11 mock agents.
    agent_names = [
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

    agents = {
        name: MockAgent(name)
        for name in agent_names
    }

    checkpointer, connection = create_postgres_checkpointer()

    try:
        print("\n[STEP 1] Building full marketing graph...")
        app = build_marketing_graph(agents, checkpointer)

        print("\n[STEP 2] Starting workflow...")

        config = {
            "configurable": {
                "thread_id": "mock-full-workflow-test-005"
            }
        }

        initial_state = {
            "task_type": "FULL_CAMPAIGN",
            "user_request": "Create a mock marketing campaign.",
            "campaign_objective": "Test full workflow integration.",
            "product_name": "Test Product",
            "target_platform": "INSTAGRAM",
            "target_audience": "Test audience",
            "content_type": "IMAGE",
        }

        paused_result = app.invoke(initial_state, config)

        print("\n[STEP 3] Checking HITL interrupt...")

        if not paused_result.get("__interrupt__"):
            print("\n[DEBUG] Workflow did not pause.")
            print("[DEBUG] Returned state keys:", list(paused_result.keys()))
            print("[DEBUG] Workflow status:", paused_result.get("workflow_status"))
            print("[DEBUG] Current stage:", paused_result.get("current_stage"))
            print("[DEBUG] QA status:", paused_result.get("qa_status"))
            print("[DEBUG] Caption:", paused_result.get("caption"))
            print("[DEBUG] Media path:", paused_result.get("media_path"))
            print("[DEBUG] Publishing status:", paused_result.get("publishing_status"))
            print("[DEBUG] Errors:", paused_result.get("errors"))
            print("[DEBUG] Execution logs:", paused_result.get("execution_logs"))

            raise RuntimeError(
                "Workflow did not pause at human approval."
            )

        print("[SUCCESS] Workflow paused at HITL.")

        print("\n[STEP 4] Checking agent execution...")

        expected_agents = [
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
        ]

        for name in expected_agents:
            count = agents[name].call_count
            print(f"{name}: {count} call(s)")

            if count != 1:
                raise RuntimeError(
                    f"Unexpected call count for {name}: {count}"
                )

        print("\n[STEP 5] Checking approval data...")

        print("QA status:", paused_result.get("qa_status"))
        print("Caption:", paused_result.get("caption"))
        print("Media path:", paused_result.get("media_path"))

        if paused_result.get("qa_status") != "APPROVED":
            raise RuntimeError("QA approval was not recorded.")

        if not paused_result.get("caption"):
            raise RuntimeError("Caption was not extracted.")

        if not paused_result.get("media_path"):
            raise RuntimeError("Media path was not extracted.")

        print("\n[STEP 6] Cancelling safely at HITL...")

        final_result = app.invoke(
            Command(resume={"decision": "CANCEL"}),
            config
        )

        if final_result.get("approval_decision") != "CANCEL":
            raise RuntimeError("HITL cancellation failed.")

        if final_result.get("workflow_status") != "CANCELLED":
            raise RuntimeError("Workflow was not cancelled.")

        print("[SUCCESS] Workflow cancelled safely.")

        print("\n" + "=" * 65)
        print("SUCCESS: FULL WORKFLOW MOCK INTEGRATION TEST PASSED")
        print("=" * 65)

    finally:
        connection.close()


if __name__ == "__main__":
    main()
