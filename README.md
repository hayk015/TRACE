# TRACE — Traceable Reasoning & Compliance Engine

> An enterprise AI system that continuously retrieves organizational documents and legal/regulatory information, extracts and normalizes obligations, identifies cross-document conflicts and compliance gaps, reasons over them using AI and deterministic verification, calculates explainable risk, and provides evidence-backed answers through a dashboard and conversational copilot.

## Architecture

```
TRACE/
├── backend/          # Python FastAPI backend
├── frontend/         # Next.js TypeScript frontend
├── scripts/          # Setup & utility scripts
└── docs/             # Documentation
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | Next.js 15, TypeScript, Tailwind CSS, shadcn/ui, Recharts, React Flow, Cytoscape.js |
| **Backend** | Python, FastAPI, Pydantic v2, SQLAlchemy 2.x (async) |
| **AI** | Local Llama 3.1 through Ollama, with deterministic keyword retrieval |
| **Databases** | PostgreSQL + pgvector, Neo4j, Redis |
| **Task Queue** | Taskiq + Redis |
| **Auth** | JWT + RBAC |

## Prerequisites

- Python 3.11+
- Node.js 18.17+
- PostgreSQL 15+ with pgvector extension
- Redis (or Memurai on Windows)
- Neo4j Community Edition 5.x+
- Ollama with the `llama3.1` model
- Tesseract OCR (optional, for scanned documents)

## Quick Start

### 1. Clone & Setup Backend

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate    # Windows
pip install -e ".[dev]"
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your database URLs and local Ollama settings
```

### Local Copilot model

Install Ollama, then download and start the local model before launching TRACE:

```bash
ollama pull llama3.1
ollama serve
```

The default backend settings are `OLLAMA_BASE_URL=http://localhost:11434` and
`OLLAMA_MODEL=llama3.1`. TRACE never sends Copilot prompts to a hosted model.
If Ollama is unavailable, the UI clearly labels the response as
**Offline evidence-only mode** instead of presenting a fabricated answer.

The local model is used for explanation only. TRACE performs retrieval,
provenance checks, risk values, and citation selection in the application so
the model cannot invent a source citation or silently replace a verified
finding.

### 3. Initialize Databases

```bash
# PostgreSQL
python scripts/setup_db.py

# Run migrations
cd backend
alembic upgrade head

# Neo4j Aura (set NEO4J_PASSWORD in backend/.env first)
python scripts/setup_neo4j.py
python scripts/seed_neo4j_demo.py
```

### 4. Setup Frontend

```bash
cd frontend
npm install
```

### 5. Start Services

```cmd
# Easiest way on Windows: Just double-click or run:
run.bat

# Or using the PowerShell script:
.\scripts\start_services.ps1

# Or manually:
# Terminal 1: Backend
cd backend && uvicorn app.main:app --reload --port 8000

# Terminal 2: Task Worker
cd backend && taskiq worker app.workers.broker:broker

# Terminal 3: Frontend
cd frontend && npm run dev
```

### 6. Access

- **Dashboard**: http://localhost:3000
- **API Docs**: http://localhost:8000/docs
- **Neo4j Aura Query API**: https://97f720ce.databases.neo4j.io/db/97f720ce/query/v2
- **Neo4j MCP endpoint**: https://97f720ce.mcp-instances.neo4j.io

TRACE uses the Aura Bolt URI from 'backend/.env' for application graph reads
and writes. The MCP endpoint is for MCP-capable AI clients and is not a Bolt
database connection. Replace 'NEO4J_PASSWORD' with the Aura database password;
the URI alone is not sufficient to authenticate.

## Hackathon dynamic workspace

The hackathon build uses **Manual Upload Mode** as the document source. Upload a
PDF, DOCX, TXT, Markdown, or HTML file from the Documents screen and TRACE will:

1. store the source document;
2. extract searchable text and obligation candidates;
3. create a review finding with source evidence;
4. add document, obligation, regulation, system, and finding relationships to the graph;
5. refresh the dashboard and Copilot automatically.

The production company-server connector can be added later by sending documents
into the same ingestion pipeline. The frontend reads `NEXT_PUBLIC_API_URL` when
set, and the backend can auto-create the PostgreSQL schema for a fresh demo
database with `AUTO_CREATE_SCHEMA=true`.

## Copilot data flow

TRACE Copilot follows this path for every question:

```text
User question
    ↓
Keyword retrieval over documents, chunks, obligations, rules, findings, and graph entities
    ↓
Neo4j relationship context is added when Aura is reachable; TRACE workspace graph is the fallback
    ↓
Evidence and graph context sent to local Llama 3.1 through Ollama
    ↓
Answer streamed to the UI
    ↓
Verified citations attached from TRACE records
```

The backend exposes both response styles:

```text
POST /api/v1/copilot/message   JSON response
POST /api/v1/copilot/stream    Server-Sent Events response
```

The streaming endpoint emits status updates, answer tokens, metadata, source
citations, and a final `done` event. Citations contain the source id, document,
section, page when available, excerpt, source kind, and a verification flag.
Each answer also reports whether its graph context came from Neo4j or the local
TRACE workspace graph. Ollama must be running with the configured model, for
example `ollama pull llama3.1` followed by `ollama serve`.
When no relevant records are found, TRACE states that evidence is insufficient.

## Recommended judge demonstration

1. Open the Documents screen and upload a contract, policy, or regulation.
2. Wait for extraction to reach `READY`.
3. Show the generated obligations and finding.
4. Open Knowledge Graph and show the new document and finding relationships.
5. Ask Copilot a question using wording from the uploaded document.
6. Show the streamed answer and verified source evidence cards.

This demonstrates that the dashboard, findings, graph, and Copilot are reading
the same changing workspace rather than separate hardcoded screens.

## Core Modules

| Module | Description |
|--------|------------|
| M1 Enterprise Connector | Connect to document repositories (filesystem, SharePoint, etc.) |
| M2 Document Intelligence | Extract, chunk, classify, and index documents |
| M3 Obligation Extraction | Identify WHO must do WHAT, WHEN, under WHAT CONDITIONS |
| M4 Legal Intelligence | Ingest and index legal/regulatory sources |
| M5 Applicability Engine | Determine which regulations apply to the company |
| M6 Knowledge Graph | Cross-document relationship graph in Neo4j |
| M7 Reasoning + Verification | Hybrid AI reasoning with proof bundles |
| M8 Conflict + Risk Engine | Explainable conflict confidence and risk scores |
| M9 Dashboard | KPIs, risk overview, proof view, graph explorer |
| M10 TRACE Copilot | Agentic conversational interface |

## Testing

Backend tests cover document ingestion, invalid uploads, authentication,
database fallback behavior, keyword retrieval, Copilot citations, local-model
failure fallback, invalid chat input, and streaming events.

```bash
cd backend
pytest

cd ../frontend
npm run build
```

## Core Principle

> **No important TRACE conclusion should exist without a traceable path back to evidence.**

Extract with evidence → Normalize with provenance → Retrieve with applicability → Reason through the graph → Assess with explicit factors → Prioritize with a documented model → Act with human oversight → Prove through an auditable reasoning chain.

## License

Proprietary — All rights reserved.
