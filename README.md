# Campus AI Assistant

**Live Demo:** [https://sigmacampusai.duckdns.org](https://sigmacampusai.duckdns.org)

A full-stack **Agentic RAG + SQL** campus chatbot built with **LangGraph**, **Google Gemini**, **ChromaDB**, **SQLite**, **LangSmith**, **FastAPI**, and **React (Vite)**.

It answers natural-language questions across **10 campus policy documents**, **400 students (8 branches)**, **17 faculty members**, **24 subjects**, **enrollments**, and **historical semester performance**—with real-time token streaming, self-correcting retrieval, inline citations, and confidence-aware responses.

---

## Features

- **Hybrid RAG Pipeline:** Dense vector search (ChromaDB + `models/gemini-embedding-001`) + sparse BM25 lexical ranking → **Reciprocal Rank Fusion (RRF)** → **Reranking** (lightweight zero-RAM pairwise reranker by default for AWS Free Tier; optional `CrossEncoder` via `USE_CROSS_ENCODER=true`).
- **Incremental, Versioned Ingestion:** Section-aware & per-page chunking with SHA-256 content-hash manifest (`backend/chroma_db/manifest.json`) storing `filename`, `document_id`, `page`, `section`, `version`, and `chunk_size`.
- **7-Node Self-Correcting LangGraph Agent:** Explicit question understanding, multi-turn follow-up resolution, multi-query decomposition, routing (`policy` / `database` / `both` / `general`), context validation, 1-step self-correction retry loop, and confidence-aware generation.
- **Dual-Budget Gemini Setup:** `thinking_budget=0` for fast routing/understanding/validation, and `thinking_budget=512` (`reasoning_llm`) for accurate multi-hop policy checks and calculations.
- **Normalized SQLite + Historical Analytics:** Foreign keys, `CHECK` constraints, `schema_migrations`, performance indexes, branch/subject alias normalization (`cs`, `ds`, `cybersecurity`, `DBMS`, `DSA`), and analytics for semester CGPA trends, subject failure rates, department attendance analysis, and low-attendance filtering.
- **Real-Time Streaming UI:** Clean 2-column React interface with `New Chat`, `localStorage` chat history, inline `+` policy uploader (`.txt` / `.pdf`), markdown rendering, and **Server-Sent Events (SSE)** token streaming.
- **Observability & Evaluation:** Native **LangSmith** background tracing + a **62-question** evaluation suite measuring retrieval (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`), SQL analytics, latency, and answer quality.
- **API Safeguards:** Per-IP sliding-window rate limiting on `/chat` and `/chat/stream` (`20 req / 60s`), plus optional `ADMIN_API_KEY` (`X-Admin-Key`) protection on `/upload-policy`.

---

## Architecture

### System Flow
```text
React UI (Vite) ──► FastAPI (/chat, /chat/stream, /analytics, /upload-policy)
                        │
                        ▼
                 LangGraph Agent ────────────────► LangSmith Tracing
                        │
        START → understand_question → router
                        │
            ┌───────────┼───────────┐
            ▼           ▼           ▼
        rag_node     db_node     (general)
            │           │           │
            └─────┬─────┘           │
                  ▼                 │
          validate_context          │
                  │                 │
        ┌─────────┴─────────┐       │
        ▼ (if incomplete)   ▼       │
   self_correct      generate_answer ◄┘
   (max 1 retry)            │
                            ▼
                           END
```

### RAG Retrieval Pipeline
```text
User Query (Dynamic K = 4–8)
    ├── Dense Search (ChromaDB) ──┐
    └── Sparse BM25 Search ───────┤
                                  ▼
                     Reciprocal Rank Fusion (RRF)
                                  ▼
             Reranking (Pairwise / Optional CrossEncoder)
                                  ▼
           Confidence Scoring (high / medium / low) → LLM
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Agent Orchestration** | LangGraph, LangChain Core |
| **LLM & Embeddings** | Google Gemini (`gemini-2.5-flash`, `models/gemini-embedding-001`) |
| **Vector Database** | ChromaDB (persistent local storage + BM25 RRF) |
| **Structured Database** | SQLite (with migrations, constraints, foreign keys, indexes) |
| **Monitoring** | LangSmith (`LANGCHAIN_CALLBACKS_BACKGROUND=true`) |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Frontend UI** | React 19, Vite |
| **Cloud Target** | AWS EC2 Free Tier (`t2.micro` / `t3.micro` Ubuntu + Nginx + `systemd`) |

---

## Project Structure

```text
CampusAiBot/
├── backend/
│   ├── agent/
│   │   ├── state.py          # Shared LangGraph AgentState (TypedDict)
│   │   ├── nodes.py          # 7 workflow nodes + prompt builder
│   │   └── graph.py          # Compiled StateGraph workflow
│   ├── api/
│   │   ├── schemas.py        # Pydantic request/response models
│   │   └── main.py           # FastAPI app, SSE stream, rate limit, upload guard
│   ├── db/
│   │   ├── database.py       # SQLite connection, migrations, constraints, indexes
│   │   ├── seed.py           # Synthetic seed (8 depts, 17 faculty, 400 students)
│   │   └── queries.py        # Lookups, filters, enrollments, historical analytics
│   └── rag/
│       ├── ingest.py         # Section-aware chunking, versioning, incremental sync
│       └── retriever.py      # Dynamic K, Hybrid RRF, reranker, confidence score
├── data/
│   └── policies/             # 10 synthetic campus policy documents (.txt / .pdf)
├── eval/
│   ├── test_dataset.json     # 62 curated questions (policy, SQL, both, follow-up, unanswerable)
│   ├── chunk_experiment.py   # Offline comparison of chunk sizes 400 / 600 / 800
│   ├── evaluate.py           # Retrieval, SQL analytics, latency & --with-llm evaluator
│   └── last_report.json      # Latest saved evaluation report
├── frontend/
│   └── src/
│       ├── api.js            # REST + SSE stream client (VITE_API_URL)
│       ├── App.jsx           # 2-column chat UI + sidebar history + inline uploader
│       └── App.css           # Clean minimal styling
├── .env.example
├── requirements.txt
└── README.md
```

---

## Getting Started (Local Development)

### Prerequisites
- Python 3.11+
- Node.js 18+ and npm
- Free API keys: [Google AI Studio (Gemini)](https://aistudio.google.com/apikey) and [LangSmith](https://smith.langchain.com)

### 1. Backend Setup
```powershell
git clone https://github.com/Manju-05/CampusAi-Bot.git
cd CampusAi-Bot

python -m venv venv
.\venv\Scripts\Activate.ps1    # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your keys:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=campus-ai-bot
ADMIN_API_KEY=optional_secret_for_policy_uploads
```

Seed the SQLite database and index the policy documents:
```powershell
python -m backend.db.seed
python -m backend.rag.ingest
```

Start the FastAPI backend:
```powershell
uvicorn backend.api.main:app --reload
```
API docs will be available at `http://127.0.0.1:8000/docs`.

### 2. Frontend Setup
Open a second terminal:
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `GET` | `/stats` | Branch-wise student counts, averages, and subjects |
| `GET` | `/analytics` | Semester CGPA trends, subject failure rates, department attendance |
| `POST` | `/chat` | Full LangGraph response (`answer`, `route`, `sources`, `citations`, `confidence`, `references`) |
| `POST` | `/chat/stream` | Real-time SSE streaming (`meta` → `token` → `done`) |
| `POST` | `/upload-policy` | Upload & incrementally index a `.txt`/`.pdf` policy (protected by `X-Admin-Key` when `ADMIN_API_KEY` is set) |

---

## Evaluation & Experiments

Run the chunk-size experiment (`400` / `600` / `800`):
```powershell
python -m eval.chunk_experiment
```

Run retrieval & SQL analytics evaluation:
```powershell
python -m eval.evaluate
```

Run full end-to-end LangGraph evaluation (uses Gemini quota):
```powershell
python -m eval.evaluate --with-llm --limit 15
```

### Latest Evaluation Snapshot (`eval/last_report.json`)

| Category | Metric | Value |
| :--- | :--- | :--- |
| **Retrieval** (`22` policy Qs) | Recall@5 | `1.0` |
| | Precision@5 | `0.5` |
| | MRR | `0.9773` |
| | nDCG@5 | `0.9649` |
| | Avg / P95 Latency | `607.4 ms` / `962.6 ms` |
| | API Failure Rate | `0.0` |
| **SQL Analytics** | All Checks Passed | `true` (`8` depts, `8` trend rows) |
| **End-to-End** (`15` Qs) | Route Accuracy | `1.0` |
| | Correctness Rate | `1.0` |
| | Citation Accuracy | `1.0` |
| | Avg / P95 Latency | `3589.2 ms` / `7536.3 ms` |
| | API Failure Rate | `0.4`* |

> \*The `0.4` end-to-end failure rate occurred during rapid back-to-back `--with-llm` testing without delay, reflecting Gemini Free Tier per-minute rate limits (`429`).

---

## Deployment (AWS EC2 Free Tier)

**Live URL:** [https://sigmacampusai.duckdns.org](https://sigmacampusai.duckdns.org) *(AWS EC2 Ubuntu + Nginx + `systemd` + DuckDNS + Let's Encrypt HTTPS)*

1. Launch an **Ubuntu 24.04 LTS** `t2.micro` or `t3.micro` instance with HTTP (`80`), HTTPS (`443`), and SSH (`22`) open.
2. Add a **2 GB swap file** to protect 1 GB RAM during `pip install` / `npm run build`.
3. Clone the repo, create `.env`, install Python dependencies, run `python -m backend.db.seed` and `python -m backend.rag.ingest`.
4. Build the React frontend with `VITE_API_URL=/api npm run build`.
5. Run FastAPI with **`systemd`** (`uvicorn backend.api.main:app --host 127.0.0.1 --port 8000`).
6. Serve `frontend/dist` with **Nginx** and proxy `/api/` to FastAPI with `proxy_buffering off;` so SSE token streaming works smoothly.

---

## Security & Data Notice

- All student, faculty, subject, and policy data in this repository is **100% synthetic** (created for learning and demonstration).
- This v1 demo intentionally omits **Role-Based Access Control (RBAC)** so campus information is openly accessible. Before connecting real student PII or confidential faculty records, add authentication and RBAC enforcement on both SQL queries and policy retrieval.
- Never commit `.env` or API keys to version control.
