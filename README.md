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

[Key Features](#key-features) • [Architecture](#architecture) • [Dataset & Ingestion](#dataset--document-requirements) • [Quick Start](#quick-start) • [Live Demo Guide](#recommended-demonstration-walkthrough) • [API Reference](#api-reference) • [Deployment](#deployment-architecture)

</div>

---

## Core Principle

> **"No important TRACE conclusion should exist without a traceable path back to evidence."**
>
> Extract with evidence → Normalize with provenance → Retrieve with applicability → Reason through the graph → Assess with explicit factors → Prioritize with a documented model → Act with human oversight → Prove through an auditable reasoning chain.

---

## Executive Summary

Organizations fragment critical compliance obligations across Master Service Agreements (MSAs), Statements of Work (SOWs), Data Processing Addenda (DPAs), cybersecurity incident playbooks, and statutory directives (e.g., CERT-In, DPDP, TRAI, IT Act).

TRACE unifies this fragmented landscape into a single, evidence-backed workspace. Rather than delegating compliance decisions to an unconstrained black-box LLM, **TRACE combines deterministic software rules with a configurable OpenAI-compatible model in production**:
- **Deterministic verification** calculates conflict confidence, deadline urgency, financial liability, and risk scores.
- **OpenAI-compatible API in production, optional local Ollama for development** generates explanations and synthesizes context. Choose and assess the provider according to your data-handling requirements.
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
│   PostgreSQL 15+ / pgvector│ │ Neo4j Aura / Bolt  │ │   OpenAI-compatible API     │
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
  Configured OpenAI-compatible synthesis (optional local Ollama for development)
    │
    ▼
Server-Sent Events (SSE) Stream / JSON Response with Verified Provenance Citations
```

---

## Core Functional Modules

| Module  | Name                         | Responsibility                                                                                                                         |
| :-----: | ---------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| **M1**  | **Enterprise Connector**     | Multi-source document ingestion (manual upload for PDF, DOCX, TXT, MD, HTML; extensible to SharePoint & S3).                           |
| **M2**  | **Document Intelligence**    | Structural text extraction, semantic chunking, classification, and OCR preprocessing.                                                  |
| **M3**  | **Obligation Extraction**    | Extracts structured obligations: **WHO** must do **WHAT**, for **WHOM**, **WHEN**, after which **TRIGGER**, under which **CONDITION**. |
| **M4**  | **Legal Intelligence**       | Ingests statutory baselines (e.g., CERT-In 6-hour cybersecurity reporting, DPDP Act, TRAI, IT Act).                                    |
| **M5**  | **Applicability Engine**     | Determines legal jurisdiction, entity scope, and operational applicability of requirements.                                            |
| **M6**  | **Knowledge Graph**          | Builds cross-document relationship graph in Neo4j connecting documents, clauses, systems, vendors, and findings.                       |
| **M7**  | **Reasoning & Verification** | Hybrid AI reasoning compiling auditable proof bundles with claim-to-evidence verification.                                             |
| **M8**  | **Conflict & Risk Engine**   | Detects contradictory terms (e.g., vendor 72h SLA vs statutory 6h mandate) and calculates multi-factor risk scores.                    |
| **M9**  | **Executive Workspaces**     | Comprehensive interactive operational views: Dashboard, Documents, Findings, Graph, and Action Center.                                 |
| **M10** | **TRACE Copilot**            | Privacy-first conversational agent with real-time SSE token streaming, risk indicators, and clickable citations.                       |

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
- Conversational interface powered by the configured OpenAI-compatible provider; local Ollama is optional for development.
- Provides answers strictly grounded in retrieved evidence.
- Evidence-only fallback mode: if the configured provider is missing or unreachable, TRACE displays **Offline Evidence-Only Mode** instead of hallucinating.

---

## Tech Stack

| Layer                  | Technologies                                                                                                           |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| **Frontend**           | Next.js 15, React 19, TypeScript, Tailwind CSS, shadcn/ui, Radix UI, Lucide Icons, Recharts, Cytoscape.js, React Flow  |
| **Backend**            | Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy 2.x (Asyncio), asyncpg, Alembic, python-multipart, PyMuPDF, python-docx |
| **Databases**          | PostgreSQL 15+ (with `pgvector`), Neo4j Community Edition 5.x / Neo4j Aura (Bolt & Query API), Redis / Memurai         |
| **Asynchronous Tasks** | Taskiq + Redis Broker                                                                                                  |
| **AI / LLM**           | Configurable OpenAI-compatible endpoint; local Ollama is optional for development                                      |
| **Authentication**     | Firebase Authentication ID tokens verified by Firebase Admin on FastAPI                                                |

---

## Dataset & Document Requirements

TRACE is an **evidence-backed compliance, regulatory, and contract intelligence platform**. Unlike statistical ML systems that train weights on numeric CSV tables or labeled image sets, TRACE operates over **unstructured and semi-structured enterprise documents, statutory regulatory baselines, and organizational system metadata**.

### 1. The Three Essential Document Layers

To detect cross-document conflicts, assess risk, and generate verified reasoning chains, TRACE ingests documents across three operational layers:

```text
┌────────────────────────────────────────────────────────────────────────┐
│ 1. STATUTORY & REGULATORY DIRECTIVES (External Ground Truth)           │
│    • CERT-In Cyber Security Directions (6h incident reporting, logs)    │
│    • Digital Personal Data Protection Act 2023 (DPDP Act)              │
│    • IT Act 2000 & SPDI Rules 2011                                     │
│    • Sectoral Rules: RBI IT Governance, SEBI Cyber Directives, GDPR   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Cross-Referenced Against
┌───────────────────────────────────▼────────────────────────────────────┐
│ 2. INTERNAL CORPORATE GOVERNANCE POLICIES (Internal Operating Rules)    │
│    • Information Security Policies (InfoSec v4.2 / ISO 27001)           │
│    • Cyber Security Incident Response Plans & Escalation Playbooks     │
│    • Data Retention, Archival & Disposal Policies (180-day logs)       │
│    • Privacy & Access Control Policies                                 │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Cross-Referenced Against
┌───────────────────────────────────▼────────────────────────────────────┐
│ 3. COMMERCIAL, VENDOR & CUSTOMER CONTRACTS (External Commitments)      │
│    • Master Service Agreements (MSAs) & Statements of Work (SOWs)      │
│    • Cloud Infrastructure & SaaS Vendor Agreements (AWS, CloudHost)    │
│    • Service Level Agreements (SLAs: 99.9% vendor vs 99.99% customer)  │
│    • Data Processing Addenda (DPAs: Sub-processor clauses, EU/DPDP)    │
└────────────────────────────────────────────────────────────────────────┘
```

#### Category A: Statutory & Regulatory Frameworks (External Ground Truth)
- **Role**: Serves as non-derogable legal ground truth.
- **Key Examples**:
  - `CERT-In Cyber Security Directions 2022`: Section 5(1) (Mandatory 6-hour reporting for 20 types of cybersecurity incidents), Section 5(2) (180-day ICT system log retention within Indian jurisdiction).
  - `DPDP Act 2023`: Section 8(6) (Breach notice to DPBI & Data Principals without unreasonable delay), Section 8(7) (Mandatory data erasure upon purpose fulfillment).
  - `IT Act (SPDI Rules) 2011`: Rule 8 (Reasonable security practices & ISO/IEC 27001 alignment).
  - *Extensible to*: EU GDPR (72h reporting, Art 33), RBI Master Directions, HIPAA, PCI-DSS.

#### Category B: Corporate Governance & Security Policies (Internal Rules)
- **Role**: Establishes organizational duties, operational SLAs, and internal escalation protocols.
- **Key Examples**:
  - `Incident Response Plan & Playbook`: Specifies internal triage windows (e.g. Tier-1 security anomaly must escalate to Incident Commander within 2 hours).
  - `Data Retention, Archival & Disposal Policy`: Specifies rolling log archival timeframes and safe disposal rules.
  - `Corporate Information Security Policy`: Encryption standards, access control, password rules, backup frequencies.

#### Category C: Commercial Contracts & Vendor Agreements (External Commitments)
- **Role**: Defines contractual obligations, uptime guarantees, support SLAs, and liability caps between the enterprise and third parties.
- **Key Examples**:
  - `Vendor / Cloud Infrastructure Agreements`: Third-party hosting terms (e.g., CloudHost Agreement with a 72-hour security incident notification clause).
  - `Customer Master Service Agreements (MSAs)`: Enterprise B2B commitments.
  - `Service Level Agreements (SLAs)`: Uptime commitments (e.g., 99.99% customer SLA vs 99.9% upstream vendor SLA).
  - `Data Processing Addenda (DPAs)`: Customer PII handling, sub-processor approvals, cross-border transfer safeguards.

---

### 2. Organizational Profile & Asset Metadata

In addition to text documents, TRACE incorporates structured enterprise context:
- **Company Profile**: Entity name, jurisdiction (e.g., India, USA, EU), regulatory classification (e.g., *Significant Data Fiduciary*).
- **Critical Production Systems**: System IDs mapped to documents and findings (e.g., `prod-db-cluster-01`, `auth-token-service`, `payments-webhook-receiver`, `staging-vpc-ap-south-1`).
- **Data Categories Handled**: Financial records, customer PII, biometric hashes, telemetry logs.
- **Jurisdictional Footprint**: Customer, vendor, and infrastructure regions (`AWS ap-south-1 Mumbai`, `AWS ap-south-2 Hyderabad`).

---

### 3. Supported File Types & Technical Ingestion Specifications

| Attribute | Specification |
| :--- | :--- |
| **Supported Formats** | `.pdf` (Portable Document Format with page-aware text/OCR)<br>`.docx` (Microsoft Word paragraphs)<br>`.txt` (Plain UTF-8 text)<br>`.md` (Markdown files)<br>`.html` (Standard HTML markup) |
| **Extraction Engine** | `PyMuPDF` (`fitz`) for PDFs, `python-docx` for Word documents, standard HTML parser for HTML |
| **Page-Boundary Tracking** | Preserves `[Page X]` boundaries to guarantee auditable, clickable citations |
| **Chunking Strategy** | Configurable character chunking (default: 1200 characters) preserving sentence integrity and page tags |
| **Obligation Extraction** | Heuristic & NLP extraction scanning modal keywords (`shall`, `must`, `required`, `within`, `retain`, `notify`, `report`) parsing **Actor**, **Action**, **Object**, **Recipient**, **Trigger**, and **Deadline** (Hours / Days) |
| **File Size Limit** | Recommended up to **25 MB** per document for synchronous API processing |

---

### 4. Built-in Benchmark Scenario (`CloudNova Technologies`)

TRACE ships with a pre-seeded corporate benchmark dataset located in [`backend/data/seed/it_demo_scenario.py`](backend/data/seed/it_demo_scenario.py):

- **Company Profile**: `CloudNova Technologies Pvt Ltd` (Enterprise FinTech SaaS provider subject to Indian and international regulations).
- **12 Seeded Organizational Documents**:
  1. `DOC-MSA-01`: Enterprise MSA — Apex Global Corp
  2. `DOC-MSA-02`: FinTech Banking Services Agreement — BharatPay
  3. `DOC-VENDOR-01`: Cloud Infrastructure Vendor Agreement — CloudHost Corp
  4. `DOC-VENDOR-02`: Identity & Auth SaaS Agreement — AuthGuard Inc
  5. `DOC-SLA-01`: High Availability Service Level Agreement (99.99%)
  6. `DOC-DPA-01`: Customer Data Processing Addendum (EU GDPR & DPDP)
  7. `DOC-POL-01`: Corporate Information Security Policy v4.2
  8. `DOC-POL-02`: Enterprise Data Privacy & Protection Policy
  9. `DOC-POL-03`: Data Retention, Archival & Disposal Policy
  10. `DOC-POL-04`: Cyber Security Incident Response Plan & Playbook
  11. `DOC-REG-01`: CERT-In Cyber Security Directions (April 28, 2022)
  12. `DOC-REG-02`: Digital Personal Data Protection Act, 2023 (DPDP)
- **Pre-computed Intentional Compliance Conflicts & Proof Bundles**:
  - **FIND-1024 (CRITICAL)**: **Breach Notification Mismatch** — CloudHost Vendor Agreement allows 72 hours for notice, directly violating the mandatory CERT-In 6-hour statutory deadline and 2-hour internal triage policy.
  - **FIND-1025 (HIGH)**: **Cross-Border Transfer Safeguards Gap** under DPDP Act 2023.
  - **FIND-1026 (HIGH)**: **SLA Disparity** — 99.9% upstream vendor availability vs 99.99% customer promise.
  - **FIND-1027 (MEDIUM)**: **180-Day Log Archival Gap** on staging VPC infrastructure.

---

### 5. How to Ingest Custom Datasets

1. **Via the Web Interface**:
   - Navigate to `http://localhost:3000/documents`.
   - Drag and drop your contracts, security playbooks, or statutory directives (`.pdf`, `.docx`, `.txt`, `.md`).
   - The platform parses text, segments chunks, extracts obligation candidates, and updates the knowledge graph.
2. **Via REST API**:
   - For local development / demo:
     ```bash
     curl -X POST "http://localhost:8000/api/v1/documents/upload" \
       -H "Authorization: Bearer <token>" \
       -F "file=@path/to/contract.pdf"
     ```
   - For production / Firebase: Upload directly to Firebase Storage bucket under `documents/{uid}/` and notify the backend via `POST /api/v1/documents/upload/storage`.
3. **Via Custom Seed Data**:
   - Place documents into [`backend/data/sample_documents/`](backend/data/sample_documents/).
   - Add custom statutory sources into [`backend/app/legal/sources/`](backend/app/legal/sources/).

---

## Prerequisites

- **Python 3.11+**
- **Node.js 18.17+** & **npm**
- **PostgreSQL 15+** with `pgvector` extension *(Optional for standalone demo mode)*
- **Redis** or **Memurai** on Windows *(Optional for standalone demo mode)*
- **Neo4j 5.x+** or **Neo4j Aura** cloud instance *(Optional for standalone demo mode)*
- **Ollama** *(optional for local development only)*
- **Tesseract OCR** *(Optional, for scanned document processing)*

> [!NOTE]
> Demo data and password-based demo login are disabled by default. Set `DEMO_MODE=true` only for isolated local demonstrations; production uses PostgreSQL and Firebase Authentication.

---

## Quick Start

### Option A: 1-Click Windows Launcher (Recommended)

Simply execute `run.bat` in the root directory (or double-click it in File Explorer):

```cmd
run.bat
```

Or run non-interactively with a direct command:
```cmd
run.bat start
```

This launcher automatically:
1. Verifies/creates the Python virtual environment and npm packages if missing.
2. Creates `.env` and `.env.local` from templates if needed.
3. Launches the Backend API on `http://127.0.0.1:8000` in its own window.
4. Launches the Next.js Frontend on `http://localhost:3000` in its own window.
5. Automatically opens TRACE in your default browser.

Other available flags:
- `run.bat backend` — Start Backend API only
- `run.bat frontend` — Start Frontend only
- `run.bat install` — Install/reinstall all dependencies
- `run.bat test` — Run pytest and build validation

---

### Option B: PowerShell Automation

Run from the project root in either **Command Prompt** or **PowerShell**:

```cmd
powershell -ExecutionPolicy Bypass -File .\scripts\start_services.ps1
```

> [!NOTE]
> Using `-ExecutionPolicy Bypass` prevents Windows from blocking the script due to the default PowerShell execution policy. The script checks system prerequisites, launches both services in separate titled windows, waits for health checks to pass, and opens your browser to `http://localhost:3000`.

---

### Option C: Manual Step-by-Step Setup (Windows CMD)

#### 1. Clone & Navigate

```cmd
git clone <repository-url>
cd TRACE
```

#### 2. Backend Setup

```cmd
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
```

> [!TIP]
> After copying, edit `backend\.env` and set `DEMO_MODE=true` and `AUTO_CREATE_SCHEMA=true` to run locally without PostgreSQL or Firebase. The backend will use in-memory fallbacks.

#### 3. Frontend Setup

```cmd
cd ..\frontend
npm install
copy .env.example .env.local
```

#### 4. Configure Copilot (Optional)

Production uses an OpenAI-compatible provider. Set `LLM_PROVIDER`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, and `OPENAI_API_KEY` in `backend\.env`. Missing credentials leave Copilot in evidence-only mode. To use Ollama locally, set `LLM_PROVIDER=ollama` in `backend\.env`, then run:

```cmd
ollama pull llama3.1
ollama serve
```

#### 5. Database Initialization (Optional — skip for demo mode)

```cmd
cd backend
.venv\Scripts\activate
alembic upgrade head

REM Setup & seed Neo4j graph (requires NEO4J_URI configured in .env)
python scripts\setup_neo4j.py
python scripts\seed_neo4j_demo.py
```

#### 6. Start Application Services

Open **two separate terminals** from the project root:

**Terminal 1 — Backend API:**

```cmd
cd backend
.venv\Scripts\activate
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — Frontend:**

```cmd
cd frontend
npm run dev
```

---

## Access Points

| Service               | URL                            | Description                                 |
| --------------------- | ------------------------------ | ------------------------------------------- |
| **TRACE Dashboard**   | `http://localhost:3000`        | Complete Next.js Web Interface              |
| **API Documentation** | `http://localhost:8000/docs`   | Interactive Swagger / OpenAPI Documentation |
| **API Health Check**  | `http://localhost:8000/health` | Backend Service Health Endpoint             |
| **Neo4j Aura Query**  | Configured in `NEO4J_URI`      | Optional live graph integration             |

---

## Environment Configuration

Start from [`backend/.env.example`](backend/.env.example) and [`frontend/.env.example`](frontend/.env.example). Keep backend credentials in the backend runtime only; only Firebase web-app settings and the relative API path belong in `NEXT_PUBLIC_*` variables. Never commit `.env`, service-account JSON, database URLs, private API keys, or passwords.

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
  POST   /api/v1/firebase/auth/sync     Verify Firebase ID token and sync user profile
  GET    /api/v1/auth/me                Get current authenticated user
  POST   /api/v1/auth/login             Local demo only; disabled in production

Documents
  GET    /api/v1/documents              List all documents with extraction status
  POST   /api/v1/documents/upload/storage Register a Firebase Storage object and process it
  POST   /api/v1/documents/upload       Local demo only; production bytes use Firebase Storage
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

```cmd
REM 1. Backend unit and integration tests
cd backend
.venv\Scripts\activate
pytest

REM 2. Frontend Next.js build validation
cd ..\frontend
npm run build

REM 3. End-to-End system verification
cd ..
python scripts\e2e_verify.py
```

---

## Deployment Architecture

TRACE deploys as two Vercel projects from the existing monorepo. This does not use Docker.

### Local Setup

1. Install Python 3.11+, Node.js 18+, and (optionally) PostgreSQL with `pgvector`, Neo4j Aura, and Ollama.
2. Create `backend\.env` from `backend\.env.example`. For local demo mode, set `DEMO_MODE=true` and `AUTO_CREATE_SCHEMA=true` — no PostgreSQL or Firebase required. For production, set `DATABASE_URL`, a random `SECRET_KEY`, and Firebase Admin configuration.
3. Create `frontend\.env.local` from `frontend\.env.example`. For local development use `NEXT_PUBLIC_API_URL=/api/v1` and leave `BACKEND_API_URL=http://127.0.0.1:8000`.
4. Install dependencies:

```cmd
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
cd ..\frontend
npm install
```

5. (Optional — production only) Migrate PostgreSQL:

```cmd
cd backend
.venv\Scripts\activate
alembic upgrade head
```

6. Start services — run each in a separate terminal from the project root:

```cmd
REM Terminal 1: Backend
cd backend
.venv\Scripts\activate
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

REM Terminal 2: Frontend
cd frontend
npm run dev
```

### Vercel Deployment

Create two Vercel projects linked to the same repository:

- Frontend project root directory: `frontend` (Next.js). Set `NEXT_PUBLIC_API_URL=/api/v1` and `BACKEND_API_URL=https://<backend-project>.vercel.app`. `BACKEND_API_URL` is server-only; Next rewrites `/api/v1/*` to the backend.
- Backend project root directory: `backend` (Python). Its Vercel configuration exposes `api/index.py` as FastAPI and routes `/api/v1/*` to the app. Do not set a `NEXT_PUBLIC_API_URL` on this project.
- Add production environment variables to both Vercel projects as listed below, then redeploy. Configure preview variables separately if previews need access to a backend.
- Add the frontend production and preview origins to backend `FRONTEND_ORIGINS` as comma-separated exact origins. Avoid a broad origin regex in production.
- Vercel functions have bounded execution time. Upload bytes go directly from the authenticated browser to Firebase Storage; the API then downloads and extracts the object synchronously. Keep document size reasonable and use a future external queue for longer workloads.
- Pushing changes to the `main` branch automatically triggers a new Vercel deployment for the connected projects.

### Required Vercel Environment Variables

Set these on the **frontend Vercel project**:

| Variable                                   | Value                                   |
| ------------------------------------------ | --------------------------------------- |
| `NEXT_PUBLIC_API_URL`                      | `/api/v1`                               |
| `BACKEND_API_URL`                          | `https://<backend-project>.vercel.app`  |
| `NEXT_PUBLIC_FIREBASE_API_KEY`             | Firebase Web App API key                |
| `NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN`         | `<firebase-project-id>.firebaseapp.com` |
| `NEXT_PUBLIC_FIREBASE_PROJECT_ID`          | Firebase project ID                     |
| `NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET`      | Firebase Storage bucket name            |
| `NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID` | Firebase Web App sender ID              |
| `NEXT_PUBLIC_FIREBASE_APP_ID`              | Firebase Web App ID                     |

Set these on the **backend Vercel project**:

| Variable             | Value                                                                                        |
| -------------------- | -------------------------------------------------------------------------------------------- |
| `ENVIRONMENT`        | `production`                                                                                 |
| `DATABASE_URL`       | Managed PostgreSQL connection URL (TLS enabled; pooled URL where required)                   |
| `AUTO_CREATE_SCHEMA` | `false`                                                                                      |
| `DEMO_MODE`          | `false`                                                                                      |
| `FRONTEND_ORIGINS`   | Exact frontend origin(s), e.g. `https://trace.example.com`                                   |
| `SECRET_KEY`         | Random server-only secret (required only for explicit local/demo JWT auth; do not expose it) |
| `FIREBASE_PROJECT_ID`       | Firebase project ID                                                                          |
| `FIREBASE_STORAGE_BUCKET`   | Same bucket configured in the frontend                                                       |
| `FIREBASE_STORAGE_PREFIX`   | `documents`                                                                                  |
| `FIREBASE_CREDENTIALS_JSON` | Firebase Admin service-account JSON stored as a Vercel secret                                |
| `LLM_PROVIDER`              | `openai`                                                                                     |
| `OPENAI_BASE_URL`           | Provider's OpenAI-compatible API base, e.g. `https://api.openai.com/v1`                      |
| `OPENAI_API_KEY`            | Provider API key (server-only Vercel secret)                                                 |
| `OPENAI_MODEL`              | A model supported by that endpoint                                                           |
| `OPENAI_TIMEOUT_SECONDS`    | `45`                                                                                         |
| `OPENAI_MAX_TOKENS`         | `512`                                                                                        |
| `NEO4J_URI`                 | Neo4j Bolt URI, e.g. `neo4j+s://<instance>.databases.neo4j.io`                               |
| `NEO4J_USER`                | Neo4j user                                                                                   |
| `NEO4J_PASSWORD`            | Neo4j password (Vercel secret)                                                               |
| `NEO4J_DATABASE`            | Neo4j database name, usually `neo4j`                                                         |

`REDIS_URL` is not required by the live upload flow. Taskiq jobs in this repository are placeholders and must not be used for live document processing. `OLLAMA_*` are local-development-only. Firebase Admin credentials, PostgreSQL credentials, Neo4j credentials, and LLM API keys are server-only and must never be prefixed with `NEXT_PUBLIC_`.

### Firebase Setup

1. Create/select a Firebase project and register a Web App; copy its six public configuration values to the frontend variables above.
2. Enable Email/Password under Firebase Authentication providers.
3. Enable Firebase Storage. Add Storage rules that permit authenticated users to create/read only `documents/{request.auth.uid}/...`, limit object size (25 MiB), and allow only the supported PDF, DOCX, TXT, Markdown, and HTML content types.
4. Create a Firebase Admin service account and store its JSON only in backend `FIREBASE_CREDENTIALS_JSON`. Never place Admin credentials in the frontend project.
5. Configure the Firebase Authentication authorized domains for the deployed Vercel domain. See [FIREBASE_SETUP.md](FIREBASE_SETUP.md) for Firebase Console details.

### PostgreSQL Setup

Provision managed PostgreSQL with the `vector` extension available, then set its TLS connection URL as backend `DATABASE_URL` (asyncpg URLs are normalized automatically). Run migrations from the backend project before production traffic:

```cmd
cd backend
.venv\Scripts\activate
alembic upgrade head
```

Schema auto-creation is disabled in production; `AUTO_CREATE_SCHEMA=true` is honored only for non-Vercel local development. Back up the database and test migrations against a staging database before upgrades.

### Neo4j Setup

Create a Neo4j Aura database or managed Neo4j instance and set `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, and `NEO4J_DATABASE` on the backend. TRACE keeps its workspace graph fallback if Neo4j is unavailable; graph write/read errors are logged and Neo4j credentials are never sent to the browser.

### LLM Setup

Configure `LLM_PROVIDER=openai`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `OPENAI_MODEL` in the backend. The endpoint can be any OpenAI-compatible provider; only change environment values to switch provider/model. If credentials are missing or the endpoint fails, Copilot returns its evidence-only response with verified stored citations. Do not use a `NEXT_PUBLIC_*` name for provider credentials.

### Production Troubleshooting

- `DATABASE_URL is not configured` or database-backed dashboard errors: confirm backend Vercel variables, TLS/allowlisting, and run `alembic upgrade head`.
- Firebase auth unavailable: verify `FIREBASE_PROJECT_ID`, Admin JSON, Authentication provider, and authorized domains. Token failures return 401; missing Admin setup returns 503.
- Storage upload denied: check Firebase Storage is enabled and rules allow the signed-in user's UID prefix and supported file types.
- `404` or failed `/api/v1/*`: verify frontend `BACKEND_API_URL` points to the backend project origin (without `/api/v1`) and redeploy the frontend.
- Browser CORS errors on direct API requests: add the exact frontend origin to backend `FRONTEND_ORIGINS`; do not use `*` in production.
- Empty/offline Copilot: check backend `LLM_PROVIDER`, provider URL, key, and model. Missing/invalid credentials intentionally fall back to evidence-only answers.
- Empty graph or graph fallback notice: verify Neo4j URI, credentials, database, network access, and that the configured database contains TRACE graph data.
- Processing failure: inspect backend function logs and the document's `processing_status` and `metadata_json.error`; failed extraction is persisted as `FAILED`, not reported as ready.

---

## License

Proprietary — All rights reserved.
