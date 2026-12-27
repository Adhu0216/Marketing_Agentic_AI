
import hashlib
import os
import uuid
from pathlib import Path

import streamlit as st
from langgraph.types import Command

from main import (
    initialize_application,
    get_workflow_config,
    get_workflow_status,
)

from rag.ingestion import ingest_document
from tools.s3_storage import restore_from_s3


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Marketing Agentic AI",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Marketing Agentic AI")
st.caption(
    "Upload optional product knowledge and describe your "
    "marketing requirement."
)


# ============================================================
# AGENT CONFIGURATION
# ============================================================

AGENTS = {
    "customer_persona_node": "Customer Persona",
    "market_research_node": "Market Research",
    "competitor_analysis_node": "Competitor Analysis",
    "marketing_strategist_node": "Marketing Strategist",
    "lead_node": "Lead Agent",
    "content_planner_node": "Content Planner",
    "content_writer_node": "Content Writer",
    "creative_media_node": "Creative Media",
    "quality_assurance_node": "Quality Assurance",
    "publishing_node": "Publishing Preparation",
    "analytics_node": "Analytics",
    "optimization_node": "Optimization",
}

OUTPUT_KEYS = {
    "customer_persona_node": "persona_output",
    "market_research_node": "market_research_output",
    "competitor_analysis_node": "competitor_analysis_output",
    "marketing_strategist_node": "marketing_strategy_output",
    "lead_node": "lead_output",
    "content_planner_node": "content_plan_output",
    "content_writer_node": "content_output",
    "creative_media_node": "creative_media_output",
    "quality_assurance_node": "qa_feedback",
    "publishing_node": "publishing_output",
    "analytics_node": "analytics_report",
    "optimization_node": "optimization_output",
}

FAILED_WORKFLOW_STATUSES = {
    "ERROR",
    "QA_FAILED",
    "QA_REJECTED",
}


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "thread_id": None,
    "agent_results": {},
    "agent_status": {},
    "selected_agents": [],
    "workflow_state": {},
    "workflow_paused": False,
    "workflow_error": None,
    "document_name": None,
    "document_id": None,
    "document_hash": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# BACKEND INITIALIZATION
# ============================================================

try:
    backend = initialize_application()
    graph = backend["graph"]

except Exception as error:
    st.error(f"Backend initialization failed: {error}")
    st.stop()


# ============================================================
# AGENT CARD
# ============================================================

def render_agent_card(node: str, container):
    """Render an individual agent's current status and output."""

    name = AGENTS[node]

    status = st.session_state.agent_status.get(
        node,
        "Pending",
    )

    result = st.session_state.agent_results.get(node, {})

    icons = {
        "Pending": "⚪",
        "Running": "🔵",
        "Completed": "🟢",
        "Failed": "🔴",
    }

    with container:
        with st.expander(
            f"{icons.get(status, '⚪')} {name} — {status}",
            expanded=len(st.session_state.selected_agents) == 1,
        ):
            if not result:
                st.caption("No response available yet.")
                return

            output_key = OUTPUT_KEYS.get(node)
            output = result.get(output_key) if output_key else None

            if output:
                st.write(output)
            else:
                st.write("No agent output was returned.")

            if node == "quality_assurance_node":
                qa_status = result.get("qa_status")

                if qa_status:
                    st.write(f"**QA Status:** {qa_status}")

                if result.get("qa_feedback"):
                    st.write("**QA Report**")
                    st.write(result["qa_feedback"])


# ============================================================
# WORKFLOW STATUS REFRESH
# ============================================================

def refresh_workflow_status(thread_id: str):
    """Read the persisted graph state and update the UI."""

    status = get_workflow_status(thread_id)

    if not status or not status.get("found"):
        raise RuntimeError(
            "Could not retrieve the workflow state for this thread."
        )

    state = status.get("state") or {}
    next_nodes = status.get("next") or []

    st.session_state.workflow_state = state

    # The graph's next nodes are authoritative. Do not infer
    # progress from the fixed visual order of the agent cards.
    for node in AGENTS:
        if node in next_nodes:
            if st.session_state.agent_status.get(node) == "Pending":
                st.session_state.agent_status[node] = "Running"

    st.session_state.workflow_paused = bool(
        status.get("is_paused")
        or "human_approval_node" in next_nodes
    )

    return status


# ============================================================
# WORKFLOW EXECUTION
# ============================================================

def execute_workflow(graph_input, thread_id: str):
    """Execute or resume the graph and synchronize the Streamlit UI."""

    config = get_workflow_config(thread_id)

    for event in graph.stream(
        graph_input,
        config=config,
        stream_mode="updates",
    ):
        if not isinstance(event, dict):
            continue

        for node, update in event.items():

            # LangGraph can emit an interrupt event when HITL pauses.
            if node == "__interrupt__":
                st.session_state.workflow_paused = True
                continue

            # Show cards only for the agents the supervisor selected.
            if node == "supervisor_node":
                st.session_state.selected_agents = update["selected_agents"]
                for selected in update["selected_agents"]:
                    render_agent_card(selected, card_slots[selected])
                continue

            # Human approval and actual Instagram publishing are
            # graph nodes, but not part of the 11 agent cards.
            if node not in AGENTS:
                continue

            if not isinstance(update, dict):
                continue

            st.session_state.agent_results[node] = update

            workflow_status = str(
                update.get("workflow_status", "")
            ).strip().upper()

            if workflow_status in FAILED_WORKFLOW_STATUSES:
                st.session_state.agent_status[node] = "Failed"
            else:
                st.session_state.agent_status[node] = "Completed"

            render_agent_card(node, card_slots[node])

    # Always read the persisted state after streaming. This is
    # important for interrupts and for workflows that end early.
    refresh_workflow_status(thread_id)

    # Refresh cards for nodes whose state was restored from the
    # checkpointer or updated during a retry.
    for node in AGENTS:
        if node in st.session_state.agent_results:
            render_agent_card(node, card_slots[node])


# ============================================================
# DOCUMENT UPLOAD
# ============================================================

st.subheader("1. Product knowledge")

uploaded_file = st.file_uploader(
    "Upload a product document (optional)",
    type=["pdf"],
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    if file_hash != st.session_state.document_hash:
        if st.button("Add document to knowledge base"):
            try:
                with st.spinner("Processing product document..."):
                    folder = Path("knowledge/uploads")
                    folder.mkdir(parents=True, exist_ok=True)

                    filename = Path(uploaded_file.name).name
                    file_path = folder / (
                        f"{uuid.uuid4().hex}_{filename}"
                    )

                    file_path.write_bytes(file_bytes)

                    try:
                        result = ingest_document(str(file_path))
                    finally:
                        # The permanent copy is in S3
                        file_path.unlink(missing_ok=True)

                    st.session_state.document_name = filename
                    st.session_state.document_id = result.get(
                        "document_id"
                    )
                    st.session_state.document_hash = file_hash

                st.success("Document added to knowledge base.")

            except Exception as error:
                st.error(f"Document ingestion failed: {error}")

    else:
        st.success(
            f"Knowledge ready: {uploaded_file.name}"
        )

elif st.session_state.document_name:
    st.caption(
        f"Current knowledge: {st.session_state.document_name}"
    )

    if st.button("Remove document from this request"):
        st.session_state.document_name = None
        st.session_state.document_id = None
        st.session_state.document_hash = None
        st.rerun()


# ============================================================
# USER PROMPT
# ============================================================

st.divider()
st.subheader("2. Marketing requirement")

prompt = st.text_area(
    "Enter your requirement",
    height=180,
    placeholder=(
        "Example: Create an Instagram marketing campaign "
        "for our new product. Research competitors, identify "
        "the target audience, create a caption and generate "
        "a promotional image."
    ),
)


# ============================================================
# AGENT EXECUTION CARDS
# ============================================================

st.divider()
st.subheader("3. Agent execution")

if st.session_state.workflow_state.get("supervisor_reason"):
    st.info(st.session_state.workflow_state["supervisor_reason"])

card_slots = {}

for node in AGENTS:
    card_slots[node] = st.empty()
    if node in st.session_state.selected_agents:
        render_agent_card(node, card_slots[node])

run_all = st.checkbox("Run full campaign (all agents)")


# ============================================================
# START WORKFLOW
# ============================================================

if st.button(
    "▶ Run Marketing Workflow",
    type="primary",
    use_container_width=True,
):
    if not prompt.strip():
        st.warning("Enter your marketing requirement first.")

    else:
        thread_id = str(uuid.uuid4())

        st.session_state.thread_id = thread_id
        st.session_state.agent_results = {}
        st.session_state.agent_status = {}
        st.session_state.selected_agents = []
        for slot in card_slots.values():
            slot.empty()
        st.session_state.workflow_state = {}
        st.session_state.workflow_paused = False
        st.session_state.workflow_error = None

        request = prompt.strip()

        if st.session_state.document_name:
            request += (
                "\n\nProduct knowledge document: "
                + st.session_state.document_name
            )

        initial_state = {
            "user_request": request,
            "document_name": (
                st.session_state.document_name or ""
            ),
            "max_retries": 2,
            "qa_retry_count": 0,
            "workflow_status": "RUNNING",
            "run_all": run_all,
        }

        try:
            with st.spinner("Marketing agents are working..."):
                execute_workflow(initial_state, thread_id)

            st.rerun()

        except Exception as error:
            st.session_state.workflow_error = str(error)
            st.error(f"Workflow failed: {error}")


# ============================================================
# HUMAN APPROVAL
# ============================================================

if st.session_state.workflow_paused:
    st.divider()
    st.subheader("4. Human approval")

    st.warning(
        "The workflow is paused. Review the generated content "
        "and media before making a decision."
    )

    state = st.session_state.workflow_state

    content = (
        state.get("content_output")
        or state.get("final_content")
        or ""
    )

    st.write("**Generated content**")
    st.write(content)

    if state.get("qa_status"):
        st.write(f"**QA Status:** {state['qa_status']}")

    if state.get("qa_feedback"):
        with st.expander("Review QA report"):
            st.write(state["qa_feedback"])

    if state.get("caption"):
        st.write("**Publishing caption**")
        st.write(state["caption"])

    media_path = state.get("media_path")
    restore_from_s3(media_path, "images")

    if media_path and os.path.isfile(media_path):
        st.image(
            media_path,
            caption="Generated campaign image",
            use_container_width=True,
        )

    st.warning(
        "Selecting Approve can publish this image to Instagram "
        "using the configured account credentials. Only approve "
        "when you are ready to publish a real post."
    )

    col1, col2, col3 = st.columns(3)

    decision = None

    with col1:
        if st.button("Approve", type="primary"):
            decision = "APPROVE"

    with col2:
        if st.button("Recheck"):
            decision = "RECHECK"

    with col3:
        if st.button("Cancel"):
            decision = "CANCEL"

    if decision:
        try:
            with st.spinner("Resuming workflow..."):
                execute_workflow(
                    Command(
                        resume={"decision": decision}
                    ),
                    st.session_state.thread_id,
                )

            st.rerun()

        except Exception as error:
            st.session_state.workflow_error = str(error)
            st.error(f"Resume failed: {error}")


# ============================================================
# FINAL RESULTS
# ============================================================

if st.session_state.thread_id:
    st.divider()
    st.subheader("Workflow status")

    state = st.session_state.workflow_state

    workflow_status = state.get(
        "workflow_status",
        "Unknown",
    )

    st.write(f"**Status:** {workflow_status}")

    if st.session_state.workflow_error:
        st.error(st.session_state.workflow_error)

    if state.get("final_response"):
        st.info(state["final_response"])

    content = (
        state.get("content_output")
        or state.get("final_content")
        or ""
    )

    if content:
        with st.expander("Generated content", expanded=True):
            st.write(content)

    if state.get("qa_status"):
        st.write(f"**QA Status:** {state['qa_status']}")

    if state.get("caption"):
        with st.expander("Publishing caption"):
            st.write(state["caption"])

    media_path = state.get("media_path")
    restore_from_s3(media_path, "images")

    if media_path and os.path.isfile(media_path):
        st.image(
            media_path,
            caption="Generated campaign image",
            use_container_width=True,
        )

    if state.get("media_url"):
        st.write("**Uploaded media URL:**")
        st.write(state["media_url"])

    if state.get("publishing_status"):
        st.write(
            f"**Instagram publishing:** "
            f"{state['publishing_status']}"
        )
