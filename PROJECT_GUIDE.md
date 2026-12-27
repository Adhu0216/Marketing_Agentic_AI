# Marketing Agentic AI

A team of AI agents that handles marketing work. You type a request in plain English, a supervisor picks the agents needed, and they run one after another. Nothing is posted to Instagram until a person approves it.

## Contents

1. [How it works](#1-how-it-works)
2. [Technology](#2-technology)
3. [Folder map](#3-folder-map)
4. [Agents](#4-agents)
5. [Tools](#5-tools)
6. [State](#6-state)
7. [Nodes](#7-nodes)
8. [Edges and routing](#8-edges-and-routing)
9. [Quality check and human approval](#9-quality-check-and-human-approval)
10. [RAG: product knowledge](#10-rag-product-knowledge)
11. [Connections](#11-connections)
12. [Setup and running](#12-setup-and-running)
13. [Known limitations](#13-known-limitations)

---

## 1. How it works

1. You enter a request in the web app (`app.py`). You can also upload a product PDF.
2. The **supervisor** checks that the request is allowed (the *guardrail*) and chooses the agents needed.
3. The chosen agents run in a fixed order. Each one reads earlier results from a shared **state** and adds its own.
4. If content is going to be published, the workflow pauses for your decision: Approve, Recheck or Cancel.
5. Progress is saved in PostgreSQL after every step, so a paused run can be resumed.

Words used in this document:

| Word | Meaning |
|---|---|
| Agent | A language model with its own instructions and, sometimes, tools |
| Tool | A Python function an agent can call, such as web search |
| State | A shared notebook that every step reads and writes |
| Node | One step in the workflow |
| Edge | The path from one node to the next |

## 2. Technology

| Purpose | Technology |
|---|---|
| Web app | Streamlit |
| Agents | LangChain `create_agent` |
| Workflow | LangGraph `StateGraph` |
| Language model | Ollama (default `qwen3:8b`), OpenAI or Gemini, chosen in `.env` |
| Embeddings | Ollama `nomic-embed-text` |
| Database | PostgreSQL with pgvector |
| Web research | Tavily |
| Lead finding | Firecrawl |
| Images | Cloudflare Workers AI, FLUX.1 schnell |
| Video (not connected to any agent) | Agnes AI |
| Media hosting | AWS S3 |
| Posting and analytics | Instagram Graph API v25.0 |

## 3. Folder map

```
Marketing_Agentic_AI/
├── app.py                    Streamlit web app
├── main.py                   Builds the model, agents, database link and workflow
├── agents/agents.py          Instructions and tool lists for all agents
├── workflow/
│   ├── state.py              The shared state
│   ├── nodes.py              What each step does
│   ├── graph.py              Nodes, edges and routing rules
│   └── checkpointer.py       Saves progress in PostgreSQL
├── tools/                    Functions the agents and workflow call
├── rag/                      Reads, splits, embeds, stores and searches PDFs
├── database/connection.py    PostgreSQL connection
├── knowledge/                Product PDFs (uploads go to knowledge/uploads)
├── generated_media/          Images and videos that were created
├── tests/                    Test and utility scripts
└── requirements.txt          Python packages
```

## 4. Agents

There is one supervisor and 12 marketing agents. All are defined in `agents/agents.py`.

| # | Agent | What it does | Tools | Saves to state |
|---|---|---|---|---|
| 0 | Supervisor | Blocks unsuitable requests and picks agents | None | `guardrail_allowed`, `selected_agents` |
| 1 | Customer Persona | Who buys the product and why | Product search, web search, page reader | `persona_output` |
| 2 | Market Research | Trends, demand, opportunities, risks | Product search, web search, page reader | `market_research_output` |
| 3 | Competitor Analysis | Compares competitors and finds gaps | Product search, web search, page reader | `competitor_analysis_output` |
| 4 | Marketing Strategist | Objectives, positioning, messaging, channels | Product search, web search, page reader | `marketing_strategy_output` |
| 5 | Lead | Finds businesses and their contact details | Lead finder | `lead_output` |
| 6 | Content Planner | Content ideas and publishing calendar | Product search, web search, page reader | `content_plan_output` |
| 7 | Content Writer | Captions, posts, ad copy, emails | Product search, web search, page reader | `content_output` |
| 8 | Creative Media | Creates the campaign image | Product search, web search, page reader, image generator | `creative_media_output`, `media_path` |
| 9 | Quality Assurance | Checks accuracy and quality | Product search | `qa_status`, `qa_feedback` |
| 10 | Publishing | Uploads the image and prepares the caption. It cannot post | S3 upload | `publishing_output`, `caption` |
| 11 | Analytics | Reports real Instagram performance | Four Instagram read tools | `analytics_report` |
| 12 | Optimization | Suggests improvements | None | `optimization_output` |

Every marketing agent also follows shared rules: stick to its own job, never invent product details, prices, statistics or links, mark missing information as `NOT PROVIDED`, and never claim a tool worked when it didn't.

The supervisor replies in JSON, for example `{"allowed": true, "selected_agents": [...], "reason": "..."}`. It blocks unrelated, harmful or illegal requests and requests for misleading claims.

## 5. Tools

| Tool | File | What it does | Used by |
|---|---|---|---|
| `search_product_knowledge` | `tools/rag_tools.py` | Returns the 5 most relevant passages from an uploaded PDF | Agents 1-4 and 6-9 |
| `web_search` | `tools/web_research.py` | Tavily search, 5 results | Agents 1-4 and 6-8 |
| `scrape_url` | `tools/web_research.py` | Reads the content of one web page | Agents 1-4 and 6-8 |
| `find_business_leads` | `tools/lead_finder.py` | Searches and scrapes pages for business contacts | Lead |
| `generate_image` | `tools/image_generation.py` | Creates a PNG in `generated_media/images/` | Creative Media, and its node as a backup |
| `upload_media_to_s3` | `tools/s3_media_upload.py` | Uploads a file and returns a link valid for 1 hour | Publishing, and the Instagram publish step |
| `get_instagram_account_info` | `tools/instagram_analytics.py` | Username, followers, post count | Analytics |
| `get_recent_instagram_media` | same | Recent posts and reels (1 to 50) | Analytics |
| `get_instagram_account_insights` | same | Daily views, reach, interactions, profile views | Analytics |
| `get_instagram_media_insights` | same | Lifetime figures for one post | Analytics |
| `publish_approved_instagram_image` | `tools/instagram_publishing.py` | Posts to Instagram after checking both approvals. Not an agent tool | Instagram publish step only |
| `publish_instagram_image` | same | Always refuses to post. No agent has it | Nobody |
| `generate_video` | `tools/video_generation.py` | Creates a 4 to 12 second video | Nobody yet |

**Lead finder details:** it reads at most 5 pages per request and skips Justdial, Facebook, Instagram and YouTube. A phone number or email is kept only if it appears on the page. Obvious placeholder numbers are dropped, as are details shared by several businesses. Missing values are shown as `not_found`.

## 6. State

The state (`workflow/state.py`) is how agents share work. Agents never call each other. Each writes to the state, and later steps read from it.

| Group | Fields | Meaning |
|---|---|---|
| Your request | `user_request`, `document_name`, `run_all` | What you asked, the PDF name, and the "full campaign" checkbox |
| Supervisor | `guardrail_allowed`, `guardrail_reason`, `selected_agents`, `supervisor_reason`, `final_response` | Whether the request is allowed and which agents run |
| Agent results | `persona_output`, `market_research_output`, `competitor_analysis_output`, `marketing_strategy_output`, `lead_output`, `content_plan_output`, `content_output`, `creative_media_output`, `media_path` | The work each agent produced |
| Quality | `qa_status`, `qa_feedback`, `qa_retry_count`, `max_retries` | QA verdict, report, attempts so far, rewrite limit (2) |
| Publishing | `publishing_output`, `caption`, `approval_decision`, `media_url`, `publishing_status`, `instagram_post_id` | Approval and posting details |
| Reporting | `analytics_report`, `optimization_output` | Performance and suggestions |
| Progress | `workflow_status` | `RUNNING`, `BLOCKED`, `APPROVED`, `REVISION_REQUIRED`, `CANCELLED`, `QA_REJECTED`, `ERROR` or `COMPLETED` |

## 7. Nodes

The graph has 17 nodes. Their code is in `workflow/nodes.py`.

| Node | What happens in this step | What it reads |
|---|---|---|
| `supervisor_node` | Checks the request, selects agents, adds required ones, clears old approval and QA values | Request, `run_all` |
| `guardrail_blocked_node` | Marks the run as `BLOCKED` | - |
| `customer_persona_node` | Builds personas | Request, document |
| `market_research_node` | Researches the market | Request, document, personas |
| `competitor_analysis_node` | Studies competitors | Request, document, market research |
| `marketing_strategist_node` | Writes the strategy | Request, personas, market research, competitors |
| `lead_node` | Finds leads | Request |
| `content_planner_node` | Plans Instagram content | Request, strategy |
| `content_writer_node` | Writes or rewrites content | Request, document, plan, QA feedback |
| `creative_media_node` | Creates the image. Calls the image tool directly if the agent produced no file | Request, content |
| `quality_assurance_node` | Reads the verdict from the report and counts the attempt | Request, document, content, image path |
| `publishing_node` | Uploads the image and extracts the caption | Content, image path |
| `human_approval_node` | Pauses and waits for your decision. No AI | Content, image path |
| `instagram_publish_node` | Uploads a fresh copy and posts. No AI | Approval, QA status, caption, image |
| `analytics_node` | Collects Instagram figures | Request, post ID |
| `optimization_node` | Recommends improvements | Request, strategy, content, analytics |
| `finalize_node` | Marks the run `COMPLETED`, or explains that only marketing requests are supported | Selected agents |

## 8. Edges and routing

The routing rules are in `workflow/graph.py`. Selected agents always run in this order:

```
persona → market research → competitors → strategy → leads → content plan
→ content writing → image → quality check → publishing → analytics → optimization
```

Agents that were not selected are skipped.

Some agents bring others with them:

| If selected | Also added |
|---|---|
| Publishing | Content Writer, Creative Media and Quality Assurance |
| Content Writer | Quality Assurance |
| Optimization | Analytics |

The diagram shows the path for a full campaign:

```mermaid
flowchart TD
    START([Start]) --> S[supervisor]
    S -->|blocked| B[guardrail_blocked] --> E0([End])
    S -->|allowed| P[customer_persona]
    P --> M[market_research] --> C[competitor_analysis] --> ST[marketing_strategist]
    ST --> L[lead] --> CP[content_planner] --> CW[content_writer]
    CW -->|first draft or Recheck| CM[creative_media]
    CW -->|QA rewrite| QA[quality_assurance]
    CM --> QA
    QA -->|needs revision| CW
    QA -->|rejected or unreadable| E1([End])
    QA -->|approved| PUB[publishing]
    PUB --> H[human_approval: pause]
    H -->|Approve| IG[instagram_publish]
    H -->|Recheck| CW
    H -->|Cancel| E2([End])
    IG -->|published| AN[analytics] --> OP[optimization] --> F[finalize]
    IG -->|failed| E3([End])
    F --> E4([End])
```

| After | Condition | Goes to |
|---|---|---|
| Start | Always | Supervisor |
| Supervisor | Request blocked | Guardrail blocked, then end |
| Supervisor | Allowed | First selected agent, or finalize if none |
| Persona, market, competitors, strategy, leads, plan, image, analytics, optimization | Always | Next selected agent, or finalize |
| Content writer | First draft or Recheck, and image agent selected | Creative media |
| Content writer | Otherwise | Quality assurance |
| Quality assurance | Needs revision, and writer selected | Content writer |
| Quality assurance | Approved, or needs revision with no writer | Next selected agent, or finalize |
| Quality assurance | Rejected or unreadable verdict | End |
| Publishing | Always | Human approval |
| Human approval | Approve / Recheck / Cancel | Instagram publish / Content writer / End |
| Instagram publish | Published | Next selected agent, or finalize |
| Instagram publish | Failed | End |
| Finalize | Always | End |

Examples:

| Request | What runs |
|---|---|
| "Who are my competitors?" | Competitor analysis only |
| "Find 10 gyms in Hyderabad" | Lead only |
| "Write a caption" | Content writer, quality assurance |
| "Publish a post about our product" | Content writer, image, quality assurance, publishing, human approval, Instagram publish |
| "Run full campaign" box ticked | All 12 agents |

## 9. Quality check and human approval

**Quality check.** The QA report must contain `Overall Status: APPROVED`, `NEEDS REVISION` or `REJECTED`.

- *Needs revision* sends the content back to the writer with the QA report.
- After 2 rewrites (`max_retries`), a third "needs revision" is **treated as approved**.
- *Rejected*, or a report with no readable status, ends the run.

**Human approval.** The workflow pauses and the app shows the content, caption, image and QA report.

- **Approve** posts to Instagram.
- **Recheck** rewrites the content and creates a new image.
- **Cancel** (or any other answer) stops without posting.

**Safety checks before posting:** the decision is Approve, the QA status is Approved, a caption exists and the image file exists. The publishing function checks the first two again. The publishing agent is not allowed to hold a tool that posts.

## 10. RAG: product knowledge

RAG (retrieval-augmented generation) lets agents look things up in your PDF instead of guessing.

**Adding a document** (`rag/ingestion.py`):

1. Record it in the `documents` table as `processing`.
2. Extract the text with `pypdf`.
3. Split it into pieces of about 1000 characters, overlapping by 200.
4. Turn each piece into a vector (a list of numbers that captures meaning) with `nomic-embed-text`.
5. Save the pieces and vectors in `document_chunks`.
6. Mark the document `completed`. Only completed documents are searched.

**Searching** (`rag/retriever.py`):

1. A meaning search finds pieces with similar vectors.
2. A keyword search finds pieces containing any of the query's words.
3. The two lists are merged with Reciprocal Rank Fusion: each piece scores `1 / (60 + rank)` per list, and the scores are added.
4. The top 5 pieces go to the agent.

## 11. Connections

```
app.py ──> main.py ──> model (Ollama / OpenAI / Gemini)
                  ├──> agents ──> tools ──> Tavily, Firecrawl, Cloudflare, S3, Instagram
                  ├──> workflow graph
                  └──> checkpointer ──> PostgreSQL
app.py ──> rag ingestion ──> Ollama embeddings + PostgreSQL
```

- **Database:** `database/connection.py` opens connections for RAG using `DATABASE_URL`. The checkpointer keeps its own connection open and creates its tables automatically.
- **RAG tables:** the code does **not** create `documents` or `document_chunks`. They must already exist. It uses `documents(id, filename, storage_path, status, created_at)` and `document_chunks(id, document_id, chunk_index, content, embedding, search_vector)`.
- **Threads:** each run gets a unique `thread_id`. The same ID is needed to resume it.
- **`main.py` functions:** `start_workflow`, `resume_workflow`, `get_workflow_status`, `health_check`.

## 12. Setup and running

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull qwen3:8b        # only if Ollama is your language model
streamlit run app.py
```

Create a `.env` file in the project folder. Never commit it.

| Variable | Used for |
|---|---|
| `DATABASE_URL` | PostgreSQL |
| `LLM_PROVIDER` | `ollama` (default), `openai` or `gemini` |
| `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL` | Model name, key and optional address |
| `LLM_TEMPERATURE`, `LLM_MAX_RETRIES`, `LLM_MAX_OUTPUT_TOKENS` | Optional model settings (defaults 0, 6, 1600) |
| `TAVILY_API_KEY` | Web research |
| `FIRECRAWL_API_KEY` | Lead finding |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | Image generation |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_S3_BUCKET` | Media upload |
| `INSTAGRAM_USER_ID`, `INSTAGRAM_ACCESS_TOKEN` | Posting and analytics |
| `AGNES_API_KEY`, `AGNES_BASE_URL` | Video generation |

Useful commands:

```powershell
python main.py                              # check that the backend starts
python -m tests.check_thread <thread_id>    # show a saved run
```

Some scripts in `tests/` call real services, including Instagram. Read a script before running it.

## 13. Known limitations

- The embedding model address is fixed to `http://localhost:11434`, so Ollama must run on the same machine as the app, whichever language model you pick.
- Content that still needs revision after the rewrite limit is marked approved. Read the QA report before approving.
- Recheck does not let you type a comment. The writer only receives the last QA report.
- Quality assurance receives the image's file path, not the picture, so check the image yourself.
- Video generation is not connected, and only images can be posted.
