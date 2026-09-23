# TRACE — Traceable Reasoning & Compliance Engine

<div align="center">

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Next.js 15](https://img.shields.io/badge/Next.js-15-black?style=for-the-badge&logo=next.js&logoColor=white)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Neo4j](https://img.shields.io/badge/Neo4j-Aura%20%2F%205.x-008CC1?style=for-the-badge&logo=neo4j&logoColor=white)](https://neo4j.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Llama%203.1-FF6F00?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.ai/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15+%20pgvector-336791?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)

**An enterprise legal, regulatory, contractual, and IT-compliance intelligence platform.**  
Continuously retrieves organizational documents, normalizes obligations, detects cross-document conflicts & statutory gaps, computes explainable multi-factor risk, and provides evidence-backed conversational assistance with verifiable citations.

[Key Features](#key-features) • [Architecture](#architecture) • [Quick Start](#quick-start) • [Live Demo Guide](#recommended-demonstration-walkthrough) • [API Reference](#api-reference) • [Deployment](#deployment-architecture)

</div>

---

## Core Principle

> **"No important TRACE conclusion should exist without a traceable path back to evidence."**
>
> Extract with evidence → Normalize with provenance → Retrieve with applicability → Reason through the graph → Assess with explicit factors → Prioritize with a documented model → Act with human oversight → Prove through an auditable reasoning chain.

---

## Executive Summary

Organizations fragment critical compliance obligations across Master Service Agreements (MSAs), Statements of Work (SOWs), Data Processing Addenda (DPAs), cybersecurity incident playbooks, and statutory directives (e.g., CERT-In, DPDP, TRAI, IT Act).

TRACE unifies this fragmented landscape into a single, continuously updated, evidence-backed workspace. Rather than delegating compliance decisions to an unconstrained black-box LLM, **TRACE combines deterministic software rules with a local Llama 3.1 model**:
- **Deterministic verification** calculates conflict confidence, deadline urgency, financial liability, and risk scores.
- **Local Ollama (Llama 3.1)** generates explanations and synthesizes context without transmitting sensitive corporate documents to third-party hosted APIs.
- **Strict citation entailment** guarantees that every assertion points to verified document IDs, clauses, pages, and graph relationships.

---

## Architecture

### System Topology

```text
┌──────────────────────────────────────────────────────────────────────────────────┐
│                                 TRACE FRONTEND                                   │
│    Next.js 15 (TypeScript, Tailwind CSS, shadcn/ui, React Flow, Cytoscape.js)     │
│    ├── Executive Dashboard    ├── Knowledge Graph Explorer   ├── Action Center   │
│    ├── Document Ingestion     ├── Risk Intelligence Matrix   ├── TRACE Copilot   │
│    └── Findings & Proof View  ├── Deadlines & SLAs           └── Settings        │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │ HTTP REST / SSE Stream
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                                 FASTAPI BACKEND                                  │
│    FastAPI (Async SQLAlchemy 2.x, Pydantic v2, Taskiq Worker Pipeline)           │
│    ├── Document Ingestion & Chunking (PyMuPDF, python-docx, Tesseract OCR)       │
│    ├── Obligation Extraction Engine (Actor, Action, Object, Trigger, Deadline)   │
│    ├── Cross-Document Conflict & Gap Detector (Deterministic Verification)       │
│    ├── Explainable Multi-Factor Risk Assessment Engine                           │
│    └── Citation & Provenance Attribution Manager                                │
└──────────────┬─────────────────────────┬───────────────────────────┬─────────────┘
               │                         │                           │
               ▼                         ▼                           ▼
┌───────────────────────────┐ ┌────────────────────┐ ┌─────────────────────────────┐
│    RELATIONAL / VECTOR    │ │  KNOWLEDGE GRAPH   │ │      LOCAL AI ENGINE        │
│   PostgreSQL 15+ / pgvector│ │ Neo4j Aura / Bolt  │ │   Ollama (Llama 3.1 local)  │
│   (Documents, Chunks,     │ │ (Entities, Clauses,│ │ (Language explanation only; │
│    Obligations, Findings) │ │  Obligations, Laws)│ │  no unverified citations)   │
│   *In-Memory Demo Fallback│ │ *Local Graph Fallbk│ │ *Offline Evidence Fallback  │
└───────────────────────────┘ └────────────────────┘ └─────────────────────────────┘
```

### Copilot Ingestion & Reasoning Flow

```text
User Question
    │
    ▼
Deterministic Keyword & Semantic Retrieval (over Documents, Chunks, Obligations, Findings)
    │
    ▼
Knowledge Graph Context Injection (Neo4j Aura relationships; fallback to workspace graph)
    │
    ▼
Strict Evidence Bundle Assembled (Source clauses, statutory rules, conflict metrics)
    │
    ▼
Local Llama 3.1 Synthesis via Ollama (Explanation generation with bounded context)
    │
    ▼
Server-Sent Events (SSE) Stream / JSON Response with Verified Provenance Citations
```

---

## Core Functional Modules

| Module | Name | Responsibility |
|:---:|---|---|
| **M1** | **Enterprise Connector** | Multi-source document ingestion (manual upload for PDF, DOCX, TXT, MD, HTML; extensible to SharePoint & S3). |
| **M2** | **Document Intelligence** | Structural text extraction, semantic chunking, classification, and OCR preprocessing. |
| **M3** | **Obligation Extraction** | Extracts structured obligations: **WHO** must do **WHAT**, for **WHOM**, **WHEN**, after which **TRIGGER**, under which **CONDITION**. |
| **M4** | **Legal Intelligence** | Ingests statutory baselines (e.g., CERT-In 6-hour cybersecurity reporting, DPDP Act, TRAI, IT Act). |
| **M5** | **Applicability Engine** | Determines legal jurisdiction, entity scope, and operational applicability of requirements. |
| **M6** | **Knowledge Graph** | Builds cross-document relationship graph in Neo4j connecting documents, clauses, systems, vendors, and findings. |
| **M7** | **Reasoning & Verification**| Hybrid AI reasoning compiling auditable proof bundles with claim-to-evidence verification. |
| **M8** | **Conflict & Risk Engine** | Detects contradictory terms (e.g., vendor 72h SLA vs statutory 6h mandate) and calculates multi-factor risk scores. |
| **M9** | **Executive Workspaces** | Comprehensive interactive operational views: Dashboard, Documents, Findings, Graph, and Action Center. |
| **M10**| **TRACE Copilot** | Privacy-first conversational agent with real-time SSE token streaming, risk indicators, and clickable citations. |

---

## Key Workspaces

### 1. Executive Dashboard
- High-level compliance KPIs, active risk distribution, and regulatory pulse.
- Real-time statutory deadline counters (e.g., CERT-In mandatory incident windows).
- Dynamic API snapshot linking backend records directly to UI cards.

### 2. Document Intelligence & Ingestion
- Document repository supporting PDF, DOCX, TXT, Markdown, and HTML.
- Automatic chunking, text classification, and extraction progress tracking (`PENDING` → `PROCESSING` → `READY`).

### 3. Findings & Proof View
- Comprehensive review queue for non-compliant clauses and regulatory gaps.
- Side-by-side comparison: Contract clause vs. Internal Policy vs. Statutory Mandate.
- Step-by-step reasoning chain, authority mechanisms, and suggested remediation actions.

### 4. Interactive Knowledge Graph
- Visual exploration of organizational dependencies using Neo4j and Cytoscape.js.
- Inspect how a single vendor SLA breach impacts downstream customer contracts, production systems, and regulatory penalties.

### 5. Risk Intelligence & Action Center
- Multi-factor risk scoring incorporating:
  - Cybersecurity impact
  - Legal & statutory liability
  - Financial exposure
  - Deadline urgency & contractual penalties
  - Evidence confidence
- One-click SecOps dispatch, reviewer delegation, and compliance export.

### 6. TRACE Copilot
- Conversational interface powered by local Llama 3.1.
- Provides answers strictly grounded in retrieved evidence.
- Full offline fallback mode: if Ollama is unreachable, TRACE displays **Offline Evidence-Only Mode** instead of hallucinating.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | Next.js 15, React 19, TypeScript, Tailwind CSS, shadcn/ui, Radix UI, Lucide Icons, Recharts, Cytoscape.js, React Flow |
| **Backend** | Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy 2.x (Asyncio), asyncpg, Alembic, python-multipart, PyMuPDF, python-docx |
| **Databases** | PostgreSQL 15+ (with `pgvector`), Neo4j Community Edition 5.x / Neo4j Aura (Bolt & Query API), Redis / Memurai |
| **Asynchronous Tasks** | Taskiq + Redis Broker |
| **AI / LLM** | Ollama running `llama3.1` (100% local, zero data egress) |
| **Authentication** | OAuth2 Password Bearer with JWT (HS256) & Role-Based Access Control (RBAC) |

---

## Prerequisites

- **Python 3.11+**
- **Node.js 18.17+** & **npm**
- **PostgreSQL 15+** with `pgvector` extension *(Optional for standalone demo mode)*
- **Redis** or **Memurai** on Windows *(Optional for standalone demo mode)*
- **Neo4j 5.x+** or **Neo4j Aura** cloud instance *(Optional for standalone demo mode)*
- **Ollama** with `llama3.1` model *(Optional for offline evidence mode)*
- **Tesseract OCR** *(Optional, for scanned document processing)*

> [!NOTE]
> **Built-in Resilience**: When databases (PostgreSQL, Neo4j, Redis) or Ollama are not running, TRACE automatically runs in **In-Memory Standalone Demo Mode** with pre-seeded enterprise compliance scenarios.

---

## Quick Start

### Option A: 1-Click Windows Launcher (Recommended)

Simply execute `run.bat` in the root directory:

```cmd
run.bat
```

This interactive launcher lets you:
1. Start the complete platform (Backend on `:8000` + Frontend on `:3000`).
2. Start the Backend API only.
3. Start the Next.js Frontend only.
4. Automatically install/update Python virtual environment and npm packages.
5. Launch TRACE in your default browser.

---

### Option B: PowerShell Automation

```powershell
.\scripts\start_services.ps1
```

---

### Option C: Manual Step-by-Step Setup

#### 1. Backend Setup

```bash
cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
```

#### 2. Configure Local AI (Ollama)

```bash
# Pull and start local model
ollama pull llama3.1
ollama serve
```

#### 3. Database Initialization (Optional)

```bash
# Initialize PostgreSQL schema
python scripts/setup_db.py

# Run Alembic migrations
cd backend
alembic upgrade head

# Setup & seed Neo4j graph
python scripts/setup_neo4j.py
python scripts/seed_neo4j_demo.py
```

#### 4. Frontend Setup

```bash
cd frontend
npm install
```

#### 5. Start Application Services

```bash
# Terminal 1: Backend API
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2: Task Worker (Optional)
cd backend
taskiq worker app.workers.broker:broker

# Terminal 3: Next.js Frontend
cd frontend
npm run dev
```

---

## Access Points

| Service | URL | Description |
|---|---|---|
| **TRACE Dashboard** | `http://localhost:3000` | Complete Next.js Web Interface |
| **API Documentation** | `http://localhost:8000/docs` | Interactive Swagger / OpenAPI Documentation |
| **API Health Check** | `http://localhost:8000/health` | Backend Service Health Endpoint |
| **Neo4j Aura Query** | `https://97f720ce.databases.neo4j.io` | Live Graph Cloud Instance |

---

## Configuration (`.env`)

Key backend configuration settings in `backend/.env`:

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://postgres:...@localhost:5432/trace_db` | Asynchronous PostgreSQL connection string. |
| `AUTO_CREATE_SCHEMA` | `true` | Automatically synchronizes relational tables on startup. |
| `DEMO_MODE` | `true` | Enables fallback in-memory state when DB is absent. |
| `NEO4J_URI` | `neo4j+s://97f720ce.databases.neo4j.io` | Neo4j Aura Bolt protocol URI. |
| `NEO4J_USER` | `neo4j` | Neo4j username. |
| `NEO4J_PASSWORD` | `...` | Neo4j Aura password. |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama local API base URL. |
| `OLLAMA_MODEL` | `llama3.1` | Local model name. |
| `FRONTEND_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Permitted CORS origins for local and deployed frontends. |
| `FRONTEND_ORIGIN_REGEX`| `https://.*\.vercel\.app` | Auto-permits all Vercel preview and production deployments. |

Frontend configuration in `frontend/.env.local`:
```text
NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1
```

---

## Recommended Demonstration Walkthrough

Follow this 5-minute evaluator playbook to test end-to-end integration:

1. **Open Dashboard**:
   - Navigate to `http://localhost:3000/dashboard`.
   - Inspect the **Live API Snapshot**, active risk distribution, and upcoming statutory reporting countdowns (e.g., CERT-In 6h alert).
2. **Ingest a Document**:
   - Navigate to **Documents** (`/documents`).
   - Drag and drop a contract, policy, or legal regulation (`.pdf`, `.docx`, `.txt`, `.md`).
   - Observe real-time status change to `READY`.
3. **Inspect Extracted Obligations & Conflicts**:
   - Navigate to **Findings** (`/findings`).
   - Open a finding detail (e.g., *"CloudHost SLA vs CERT-In Reporting Mismatch"*).
   - Review the **Proof View**: observe the side-by-side comparison of the vendor's 72-hour notification clause against the mandatory CERT-In 6-hour statutory directive.
   - Inspect the explainable risk breakdown and remediation action.
4. **Explore the Knowledge Graph**:
   - Navigate to **Knowledge Graph** (`/graph`).
   - Observe how the uploaded document links to obligation nodes, vendor entities, affected production systems, and statutory authorities.
5. **Query TRACE Copilot**:
   - Navigate to **Copilot** (`/copilot`).
   - Ask: *"Which obligations in the vendor agreement create the highest risk, and what source evidence supports them?"*
   - Observe the streamed response with citations, confidence scores, and source clause links.

---

## API Reference

The backend exposes a clean REST API under `/api/v1`:

```text
Authentication
  POST   /api/v1/auth/login             OAuth2 JWT password login
  GET    /api/v1/auth/me                Get current authenticated user

Documents
  GET    /api/v1/documents              List all documents with extraction status
  POST   /api/v1/documents/upload       Upload & ingest source file (PDF, DOCX, TXT, MD)
  GET    /api/v1/documents/{id}         Get document details and metadata
  GET    /api/v1/documents/{id}/chunks  Get indexed text chunks
  GET    /api/v1/documents/{id}/obligations  Get normalized obligation records

Findings & Proofs
  GET    /api/v1/findings               List compliance findings and conflicts
  GET    /api/v1/findings/{id}          Retrieve complete proof bundle with evidence chain
  PATCH  /api/v1/findings/{id}/status   Update finding status (e.g. Under Review, Resolved)

Dashboard & Analytics
  GET    /api/v1/dashboard/overview     Aggregated KPIs, risk distribution & activity
  GET    /api/v1/dashboard/kpis         Key compliance performance metrics
  POST   /api/v1/dashboard/demo/reset   Reset workspace demo records

Knowledge Graph
  GET    /api/v1/graph                  Fetch Neo4j nodes and relationship edges

TRACE Copilot
  POST   /api/v1/copilot/message        Submit query and receive JSON response with citations
  POST   /api/v1/copilot/stream         Stream real-time SSE tokens, status, and citations
  GET    /api/v1/copilot/history        Retrieve conversation history
```

---

## Testing & Verification

Run automated test suites across both backend and frontend:

```bash
# 1. Backend unit and integration tests
cd backend
pytest

# 2. Frontend Next.js build validation
cd ../frontend
npm run build

# 3. End-to-End system verification
cd ..
python scripts/e2e_verify.py
```

---

## Deployment Architecture

TRACE is designed for decoupled cloud deployment:

- **Frontend → Vercel**:
  - Set root directory to `frontend`.
  - Add environment variable: `NEXT_PUBLIC_API_URL=https://your-backend.domain.com/api/v1`.
  - For detailed Vercel instructions, see [VERCEL_DEPLOYMENT.md](file:///d:/projects/trace/VERCEL_DEPLOYMENT.md).
- **Backend → Container Host** (Render, Railway, Fly.io, Cloud Run):
  - Use `backend/Dockerfile`.
  - Configure environment variables from `backend/.env.example`.
  - Worker process (optional): `taskiq worker app.workers.broker:broker`.

---

## License

Proprietary — All rights reserved.
