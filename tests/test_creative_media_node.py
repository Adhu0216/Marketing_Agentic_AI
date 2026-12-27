
from pathlib import Path

from langchain_core.messages import AIMessage
from workflow import nodes


# --------------------------------------------------
# MOCK AGENT
# --------------------------------------------------

class MockAgent:
    def invoke(self, payload):
        return {
            "messages": [
                AIMessage(
                    content="Create a premium promotional poster for natural herbal hair oil."
                )
            ]
        }


# --------------------------------------------------
# BUILD ALL REQUIRED AGENTS
# --------------------------------------------------

agent_names = [
    "customer_persona",
    "market_research",
    "competitor_analysis",
    "marketing_strategist",
    "content_planner",
    "content_writer",
    "creative_media",
    "quality_assurance",
    "publishing",
    "analytics",
    "optimization",
]

agents = {name: MockAgent() for name in agent_names}

nodes.agents.update(agents)


# --------------------------------------------------
# TEST CREATIVE MEDIA NODE
# --------------------------------------------------

state = {
    "task_type": "FULL_CAMPAIGN",
    "user_request": "Create a campaign for natural herbal hair oil",
    "product_name": "Natural herbal hair oil",
    "campaign_objective": "Product promotion",
    "target_audience": "General consumers",
    "target_platform": "Instagram",
    "content_type": "Promotional poster",
    "campaign_requirements": {},
    "content_output": "Promote natural herbal hair oil.",
    "execution_logs": [],
    "errors": [],
}

print("\nStarting Creative Media node test...\n")

try:
    result = nodes.creative_media(state)

    print("\nCREATIVE MEDIA RESULT")
    print("=" * 50)

    media_path = result.get("media_path")

    print("Media path:", media_path)
    print("Workflow status:", result.get("workflow_status"))
    print("Errors:", result.get("errors"))

    if media_path and Path(media_path).is_file():
        print("\nSUCCESS: Generated image file exists.")
    else:
        print("\nFAILED: No valid generated image file found.")

except Exception as error:
    print("\nCREATIVE MEDIA TEST FAILED")
    print(str(error))
