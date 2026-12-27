from typing import TypedDict


class MarketingWorkflowState(TypedDict, total=False):

    # user request
    user_request: str
    document_name: str
    run_all: bool

    # guardrail + supervisor
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    supervisor_reason: str
    final_response: str

    # agent outputs, in the order they are filled
    persona_output: str
    market_research_output: str
    competitor_analysis_output: str
    marketing_strategy_output: str
    lead_output: str
    content_plan_output: str
    content_output: str
    creative_media_output: str
    media_path: str

    # quality assurance
    qa_status: str
    qa_feedback: str
    qa_retry_count: int
    max_retries: int

    # publishing
    publishing_output: str
    caption: str
    approval_decision: str
    media_url: str
    publishing_status: str
    instagram_post_id: str

    # reporting
    analytics_report: str
    optimization_output: str

    workflow_status: str
