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

For local development, start Ollama and choose it in `.env`:

```bash
ollama pull llama3.1
ollama serve
```

```text
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.1
```

For a hosted backend (including a backend paired with a Vercel frontend), use an
OpenAI-compatible provider such as Groq instead. Set `LLM_PROVIDER=openai`,
`OPENAI_BASE_URL`, `OPENAI_MODEL`, and `OPENAI_API_KEY` in the backend host's
environment settings. The API key must remain on the backend and must not use a
`NEXT_PUBLIC_` name. See the repository's `VERCEL_DEPLOYMENT.md` for the full
frontend/backend deployment steps.

### 3. Initialize Databases

```bash
# PostgreSQL
python scripts/setup_db.py

# Run migrations
cd backend
alembic upgrade head

# Neo4j (ensure Neo4j is running)
python scripts/setup_neo4j.py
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
- **Neo4j Browser**: http://localhost:7474

## Core Modules

| Module | Description |
|--------|------------|
| M1 Enterprise Connector | Connect to document repositories (filesystem, SharePoint, etc.) |
| M2 Document Intelligence | Extract, chunk, classify, and embed documents |
| M3 Obligation Extraction | Identify WHO must do WHAT, WHEN, under WHAT CONDITIONS |
| M4 Legal Intelligence | Ingest and index legal/regulatory sources |
| M5 Applicability Engine | Determine which regulations apply to the company |
| M6 Knowledge Graph | Cross-document relationship graph in Neo4j |
| M7 Reasoning + Verification | Hybrid AI reasoning with proof bundles |
| M8 Conflict + Risk Engine | Explainable conflict confidence and risk scores |
| M9 Dashboard | KPIs, risk overview, proof view, graph explorer |
| M10 TRACE Copilot | Agentic conversational interface |

## Core Principle

> **No important TRACE conclusion should exist without a traceable path back to evidence.**

Extract with evidence → Normalize with provenance → Retrieve with applicability → Reason through the graph → Assess with explicit factors → Prioritize with a documented model → Act with human oversight → Prove through an auditable reasoning chain.

## License

Proprietary — All rights reserved.
