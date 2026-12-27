
"""
Main backend for Marketing Agentic AI.

Connects:
- Ollama LLM
- 11 marketing agents
- LangGraph workflow
- PostgreSQL checkpointer
- Human-in-the-loop approval
"""

import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.types import Command

from agents.agents import build_all_agents
from workflow.checkpointer import create_postgres_checkpointer
from workflow.graph import build_marketing_graph
from database.schema import create_tables


load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

# LLM settings come from .env:
#   LLM_PROVIDER    = ollama | openai | gemini   (default: ollama)
#   LLM_MODEL       = model name (e.g. gpt-4o-mini, gemini-2.0-flash, qwen3:8b)
#   LLM_API_KEY     = API key (OpenAI / Gemini)
#   LLM_BASE_URL    = optional (Ollama default: http://localhost:11434)
#   LLM_TEMPERATURE = optional (default: 0)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "6"))  # retries on 429/503 errors
LLM_MAX_OUTPUT_TOKENS = int(
    os.getenv("LLM_MAX_OUTPUT_TOKENS", "1600")
)


def create_llm():
    """Create the chat model selected in .env with an output-token limit."""

    if LLM_PROVIDER == "openai":
        kwargs = {
            "model": LLM_MODEL,
            "api_key": LLM_API_KEY,
            "temperature": LLM_TEMPERATURE,
            "max_retries": LLM_MAX_RETRIES,
            "max_tokens": LLM_MAX_OUTPUT_TOKENS,
        }

        if LLM_BASE_URL:
            kwargs["base_url"] = LLM_BASE_URL

        return ChatOpenAI(**kwargs)

    if LLM_PROVIDER in ("gemini", "google"):
        return ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            google_api_key=LLM_API_KEY,
            temperature=LLM_TEMPERATURE,
            max_retries=LLM_MAX_RETRIES,
            max_output_tokens=LLM_MAX_OUTPUT_TOKENS,
        )

    if LLM_PROVIDER == "ollama":
        return ChatOllama(
            model=LLM_MODEL,
            base_url=LLM_BASE_URL or "http://localhost:11434",
            temperature=LLM_TEMPERATURE,
            num_predict=LLM_MAX_OUTPUT_TOKENS,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. "
        "Use ollama, openai or gemini."
    )



# ============================================================
# INITIALIZE APPLICATION
# ============================================================

@lru_cache(maxsize=1)
def initialize_application():
    """
    Initialize the LLM, agents, PostgreSQL checkpointer
    and compiled LangGraph workflow.

    Cached so Streamlit reruns do not rebuild everything.
    """

    print("\n" + "=" * 65)
    print("INITIALIZING MARKETING AGENTIC AI")
    print("=" * 65)

    # 1. Initialize LLM (provider and model from .env)
    print(f"\n[1/4] Initializing LLM ({LLM_PROVIDER}: {LLM_MODEL})...")

    llm = create_llm()

    print("[SUCCESS] LLM initialized.")

    # 2. Build all agents
    print("\n[2/4] Building marketing agents...")

    agents = build_all_agents(llm)

    print(f"[SUCCESS] {len(agents)} agents initialized.")

    # 3. Initialize PostgreSQL checkpointer
    print("\n[3/4] Initializing PostgreSQL checkpointer...")

    checkpointer, connection = create_postgres_checkpointer()

    # Create the document tables if this is a new database
    create_tables()

    print("[SUCCESS] PostgreSQL connected.")

    # 4. Compile workflow
    print("\n[4/4] Compiling LangGraph workflow...")

    graph = build_marketing_graph(
        agents=agents,
        checkpointer=checkpointer,
    )

    print("[SUCCESS] Marketing workflow compiled.")

    print("\n" + "=" * 65)
    print("MARKETING AGENTIC AI READY")
    print("=" * 65 + "\n")

    # Keep the PostgreSQL connection alive.
    return {
        "llm": llm,
        "agents": agents,
        "checkpointer": checkpointer,
        "connection": connection,
        "graph": graph,
    }


# ============================================================
# WORKFLOW CONFIGURATION
# ============================================================

def get_workflow_config(thread_id: str) -> dict:
    """
    Generate LangGraph configuration for a conversation.
    The same thread_id must be used when resuming HITL.
    """

    if not thread_id:
        raise ValueError("A valid thread_id is required.")

    return {
        "configurable": {
            "thread_id": str(thread_id)
        }
    }


# ============================================================
# START WORKFLOW
# ============================================================

def start_workflow(
    initial_state: dict,
    thread_id: str,
) -> dict:
    """
    Start a new marketing workflow.

    Returns the workflow result.
    If HITL is reached, the workflow remains paused
    until resume_workflow() is called.
    """

    application = initialize_application()

    graph = application["graph"]

    config = get_workflow_config(thread_id)

    print("\n[MAIN] Starting marketing workflow...")
    print(f"[MAIN] Thread ID: {thread_id}")

    try:
        result = graph.invoke(
            initial_state,
            config=config,
        )

        print("[MAIN] Workflow execution returned.")

        return result

    except Exception as error:
        print(f"[MAIN ERROR] Workflow execution failed: {error}")
        raise


# ============================================================
# RESUME WORKFLOW AFTER HITL
# ============================================================

def resume_workflow(
    thread_id: str,
    decision: str,
) -> dict:
    """
    Resume a paused workflow using a human decision.

    Supported decisions:
        APPROVE
        CANCEL
        RECHECK
    """

    decision = str(decision).strip().upper()

    valid_decisions = {
        "APPROVE",
        "CANCEL",
        "RECHECK",
    }

    if decision not in valid_decisions:
        raise ValueError(
            f"Invalid decision: {decision}. "
            f"Choose one of {sorted(valid_decisions)}."
        )

    application = initialize_application()

    graph = application["graph"]

    config = get_workflow_config(thread_id)

    # Confirm that this thread has a paused workflow.
    snapshot = graph.get_state(config)

    if not snapshot or not snapshot.values:
        raise ValueError(
            f"No saved workflow state found for thread: {thread_id}"
        )

    if not snapshot.next:
        raise ValueError(
            "This workflow is not paused and cannot be resumed."
        )

    print(f"\n[MAIN] Resuming workflow with decision: {decision}")
    print(f"[MAIN] Thread ID: {thread_id}")

    try:
        result = graph.invoke(
            Command(
                resume={
                    "decision": decision
                }
            ),
            config=config,
        )

        print("[MAIN] Workflow resumed successfully.")

        return result

    except Exception as error:
        print(f"[MAIN ERROR] Workflow resumption failed: {error}")
        raise


# ============================================================
# GET WORKFLOW STATUS
# ============================================================

def get_workflow_status(thread_id: str) -> dict:
    """
    Retrieve the latest saved state of a workflow.
    """

    application = initialize_application()

    graph = application["graph"]

    config = get_workflow_config(thread_id)

    snapshot = graph.get_state(config)

    if not snapshot or not snapshot.values:
        return {
            "found": False,
            "thread_id": thread_id,
            "status": "NOT_FOUND",
            "state": {},
            "next": [],
            "is_paused": False,
        }

    state = dict(snapshot.values)

    return {
        "found": True,
        "thread_id": thread_id,
        "status": state.get("workflow_status", "UNKNOWN"),
        "current_stage": state.get("current_stage"),
        "state": state,
        "next": list(snapshot.next),
        "is_paused": bool(snapshot.next),
    }


# ============================================================
# HEALTH CHECK
# ============================================================

def health_check() -> dict:
    """
    Check whether the application backend initializes.
    """

    try:
        application = initialize_application()

        return {
            "status": "HEALTHY",
            "agents": len(application["agents"]),
            "database": "CONNECTED",
            "workflow": "COMPILED",
            "llm": LLM_MODEL,
        }

    except Exception as error:
        return {
            "status": "UNHEALTHY",
            "error": str(error),
        }


# ============================================================
# DIRECT EXECUTION TEST
# ============================================================

if __name__ == "__main__":

    print("\nMARKETING AGENTIC AI BACKEND TEST\n")

    result = health_check()

    for key, value in result.items():
        print(f"{key}: {value}")
