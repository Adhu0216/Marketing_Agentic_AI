# Multi-Agent-Marketing-System-using-LangGraph-Supervisor-Guardrails-RAG-HITL

A multi-agent system that uses LangGraph and LangChain to implement a marketing assistant with a Supervisor, input Guardrails, RAG over product documents, and Human-In-The-Loop (HITL) approval. You describe what you need in plain English, the supervisor picks the right agents, and nothing is posted to Instagram until you approve it.

## Key ideas

- Multi-agent coordination using LangGraph
- Supervisor agent that selects only the agents a request needs
- Input guardrails to block unrelated, harmful or misleading requests
- RAG so agents take product facts from your own PDF
- Quality assurance loop that sends weak content back to be rewritten
- Human-in-the-loop approval before publishing

## Contents

- `app.py`: Streamlit web interface
- `main.py`: builds the model, agents, checkpointer and workflow
- `agents/`: the supervisor and 12 marketing agents
- `workflow/`: state, nodes, graph (edges and routing) and PostgreSQL checkpointer
- `tools/`: web research, lead finding, image and video generation, S3 upload, Instagram
- `rag/`: PDF loading, chunking, embeddings and hybrid search
- `database/`: PostgreSQL connection
- `tests/`: test and utility scripts
- [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md): full explanation of agents, tools, state, nodes and edges

## Features

- Web UI for sending marketing requests and viewing each agent's output
- Customer personas, market research and competitor analysis
- Marketing strategy, content planning and content writing
- Business lead finding with source links
- Campaign image generation
- Approve, Recheck or Cancel before anything is posted to Instagram
- Instagram analytics and improvement suggestions
- Optional PDF upload as product knowledge

## Prerequisites

- Python 3.12 (recommended)
- Git
- PostgreSQL with the pgvector extension
- [Ollama](https://ollama.com), needed for document embeddings
- API keys for the services you want to use (see [Configuration](#configuration--environment))

## Quick start (Windows)

1. Create and activate a virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Download the Ollama models:

   ```powershell
   ollama pull nomic-embed-text
   ollama pull qwen3:8b   # only if Ollama is also your language model
   ```

4. Create a `.env` file (see below).

5. Prepare the database. The `documents` and `document_chunks` tables must exist before you upload a PDF. The workflow's checkpoint tables are created automatically.

6. Run the app:

   ```powershell
   streamlit run app.py
   ```

7. Open http://localhost:8501 in your browser.

## Example requests

- "Who are the competitors for our product?"
- "Find 10 gyms in Hyderabad with contact details."
- "Write an Instagram caption for our herbal hair oil."
- "Create a poster and publish it to Instagram."

Tick **Run full campaign** to run all agents.

## How the workflow runs

```
Request → Supervisor + Guardrail → Selected agents → Quality check
        → Publishing preparation → Human approval → Instagram → Analytics → Optimization
```

Only the selected agents run. See [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) for the routing rules and diagram.

## Backend functions

The project has no REST API. `app.py` uses the backend directly, and `main.py` provides these functions:

- `start_workflow(initial_state, thread_id)`: start a run
- `resume_workflow(thread_id, decision)`: continue a paused run with `APPROVE`, `RECHECK` or `CANCEL`
- `get_workflow_status(thread_id)`: read the saved state
- `health_check()`: check that the backend starts (`python main.py`)

## Configuration & environment

Secrets and API keys are not included in the repo. Put them in a `.env` file and never commit it.

```env
DATABASE_URL=

# Language model: ollama, openai or gemini
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:8b
LLM_API_KEY=

# Research and leads
TAVILY_API_KEY=
FIRECRAWL_API_KEY=

# Images and video
CLOUDFLARE_ACCOUNT_ID=
CLOUDFLARE_API_TOKEN=
AGNES_API_KEY=

# Media hosting
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
AWS_REGION=
AWS_S3_BUCKET=

# Instagram
INSTAGRAM_USER_ID=
INSTAGRAM_ACCESS_TOKEN=
```

## Development notes

- The embedding address is fixed to `http://localhost:11434`, so Ollama must run on the same machine as the app.
- After two rewrites, content that still needs revision is treated as approved. Read the QA report before approving a post.
- Video generation is available as a tool but no agent uses it yet.
- Some scripts in `tests/` call real services, including Instagram. Read a script before running it.

## Contributing

Contributions are welcome. Please open issues or pull requests for bug fixes, documentation improvements or new agents and tools.

## License

This repository follows the license in the [LICENSE](LICENSE) file.

## Acknowledgements

Built as a demonstration of LangGraph multi-agent patterns with supervisor, guardrail, RAG and human approval concepts.

## Contact

For questions or suggestions, open an issue or contact the repository owner.
