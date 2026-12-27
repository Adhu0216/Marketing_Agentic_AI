
import json
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from workflow.checkpointer import create_postgres_checkpointer
from workflow.graph import build_marketing_graph
import workflow.nodes

# Mock runs never upload to S3
workflow.nodes.save_to_s3 = lambda path, folder: ""


class MockAgent:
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
            path = str(
                Path("generated_media/images/mock_workflow_test.png").resolve()
            )
            return {
                "messages": [
                    AIMessage(content="Mock image generated."),
                    ToolMessage(
                        content=f"Image generated successfully: {path}",
                        tool_call_id="mock_image"
                    )
                ]
            }

        if self.name == "quality_assurance":
            if self.call_count == 1:
                status = "NEEDS REVISION"
                feedback = "Please improve the campaign caption."
            else:
                status = "APPROVED"
                feedback = "All quality checks passed."

            return {
                "messages": [
                    AIMessage(
                        content=f"Overall Status: {status}\n{feedback}"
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
                        content=(
                            "Caption:\nMock revised campaign caption.\n\n"
                            "Media Upload Status:\nMock S3 upload successful."
                        )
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
    print("TESTING QA REVISION AND RETRY")
    print("=" * 65)

    image = Path("generated_media/images/mock_workflow_test.png")
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"mock image data")

    names = [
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

    agents = {name: MockAgent(name) for name in names}

    checkpointer, connection = create_postgres_checkpointer()

    try:
        app = build_marketing_graph(agents, checkpointer)

        config = {
            "configurable": {
                "thread_id": "mock-qa-revision-test-002"
            }
        }

        initial_state = {
            "task_type": "FULL_CAMPAIGN",
            "user_request": "Test QA revision workflow.",
            "campaign_objective": "Verify revision and retry.",
            "product_name": "Test Product",
            "target_platform": "INSTAGRAM",
            "target_audience": "Test audience",
            "content_type": "IMAGE",
        }

        print("\n[STEP 1] Starting workflow...")
        result = app.invoke(initial_state, config)

        print("\n[STEP 2] Checking final QA result...")
        print("QA calls:", agents["quality_assurance"].call_count)
        print("Writer calls:", agents["content_writer"].call_count)
        print("QA status:", result.get("qa_status"))
        print("QA retry count:", result.get("qa_retry_count"))

        if agents["quality_assurance"].call_count != 2:
            raise RuntimeError("QA did not execute exactly twice.")

        if agents["content_writer"].call_count != 2:
            raise RuntimeError("Content Writer did not execute twice.")

        if result.get("qa_status") != "APPROVED":
            raise RuntimeError("Final QA status is not APPROVED.")

        print("\n[STEP 3] Checking HITL pause...")

        if not result.get("__interrupt__"):
            print("Workflow status:", result.get("workflow_status"))
            print("Errors:", result.get("errors"))
            print("Execution logs:", result.get("execution_logs"))
            raise RuntimeError("Workflow did not reach HITL.")

        print("[SUCCESS] Workflow paused at HITL.")

        print("\n[STEP 4] Cancelling safely...")

        from langgraph.types import Command

        final_result = app.invoke(
            Command(resume={"decision": "CANCEL"}),
            config
        )

        if final_result.get("approval_decision") != "CANCEL":
            raise RuntimeError("HITL cancellation failed.")

        print("[SUCCESS] Workflow cancelled safely.")

        print("\n" + "=" * 65)
        print("SUCCESS: QA REVISION AND RETRY TEST PASSED")
        print("=" * 65)

    finally:
        connection.close()


if __name__ == "__main__":
    main()
