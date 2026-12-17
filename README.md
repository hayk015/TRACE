# TRACE

**Traceable Reasoning & Compliance Engine** — a self-hosted document intelligence workspace for contracts, policies, standards and regulatory materials.

TRACE ingests uploaded files, preserves their source text, reconstructs document sections, extracts candidate provisions, indexes evidence, builds a relationship graph, flags potential cross-document inconsistencies and provides evidence-grounded question answering.

## What is included

- Next.js web interface with a deliberately restrained workspace UX.
- FastAPI backend with local email/password authentication.
- PostgreSQL as the persistent source of truth for documents, clauses, chunks, extracted provisions, findings, graph mirror and chat history.
- Neo4j for document, clause, provision and entity relationships. PostgreSQL retains a graph mirror so the application remains usable if Neo4j is temporarily unavailable.
- PDF (including OCR fallback for scanned pages), DOCX, TXT, Markdown and HTML ingestion.
- Hierarchical/heading-aware segmentation, sentence-level candidate provision extraction, deadline extraction, condition/exception capture and source provenance.
- Local BM25 retrieval and evidence-only Copilot mode. No external model is required to run the application.
- Optional OpenAI-compatible model configuration through environment variables. No API-key configuration screen is exposed in the UI.
- A fictional five-document test pack in `samples/test-pack/`.

## Start with Docker

Requirements: Docker Desktop with Docker Compose v2, and at least 6 GB RAM available to Docker. Neo4j and the frontend/backend are all started by Compose.

### 1. Configure local credentials

PowerShell:

```powershell
Copy-Item .env.example .env
notepad .env
```

Change `ADMIN_PASSWORD`, `SECRET_KEY`, `POSTGRES_PASSWORD` and `NEO4J_PASSWORD`. The V2 Compose project and volumes are named separately from older TRACE deployments, so the new workspace starts with a clean database without reusing an earlier project volume. Use a long random secret for `SECRET_KEY`. The default values are development placeholders, not production credentials.

### 2. Start TRACE

```powershell
docker compose up --build -d
```

Check service health:

```powershell
docker compose ps
docker compose logs -f backend
```

Open:

- TRACE workspace: http://localhost:3000
- Backend health: http://localhost:8000/health
- API documentation: http://localhost:8000/docs
- Neo4j browser: http://localhost:7474

Sign in with the `ADMIN_EMAIL` and `ADMIN_PASSWORD` values from `.env`.

### 3. Upload the sample documents

In TRACE, open **Documents**, select all five files from `samples/test-pack/`, and choose **Upload and process**. Processing begins automatically. The pack is fictional and intentionally includes related clauses and different time limits for testing.

Expected test observations:

- The Master Services Agreement and Data Processing Addendum contain 24-hour and 8-hour incident notice provisions.
- The Master Services Agreement and Data Processing Addendum state a 90-day log retention period, while the Information Retention Standard states 180 days.
- The Customer Service Level Schedule states a 99.95% availability commitment, while the upstream Master Services Agreement states 99.9%.
- TRACE should retrieve the relevant original passages and show their source document citations.

Differences are presented as **potential inconsistencies requiring review**. TRACE does not assume that two clauses apply to the same event, party, jurisdiction or scope merely because their wording is similar.

## Supported document formats and limits

| Format | Handling |
|---|---|
| PDF | Page-aware text extraction; OCR fallback for scanned pages |
| DOCX | Paragraph and table extraction |
| TXT / Markdown | UTF-8 text extraction and heading-aware segmentation |
| HTML | Script/style removal and readable text extraction |

Default upload limit: 50 MB per file; up to 30 files per batch. Change `MAX_UPLOAD_MB` in the backend environment if needed.

## Offline intelligence and optional model

By default, TRACE uses local document parsing, deterministic extraction, BM25 retrieval, structured records, graph relationships and evidence-only response synthesis. It does not make outbound AI calls and does not require an API key.

To enable optional LLM synthesis later, set these values in `.env` and recreate the backend container:

```dotenv
LLM_API_KEY=your-provider-key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

Then run:

```powershell
docker compose up -d --force-recreate backend
```

The provider must expose an OpenAI-compatible `/chat/completions` endpoint. TRACE still supplies retrieved source evidence and instructs the model not to invent unsupported facts. If the provider is unreachable, TRACE falls back to local evidence synthesis.

## Data persistence

Docker named volumes (isolated under the `trace-v2` Compose project):

- `trace-v2-postgres`: relational records and evidence index.
- `trace-v2-neo4j`: graph database.
- `trace-v2-uploads`: original uploaded files.

To stop without deleting data:

```powershell
docker compose down
```

To remove the application and **permanently delete all stored workspace data**:

```powershell
docker compose down -v
```

Do not use `-v` unless you intend to erase the database, graph and uploaded files.

## Authentication and security notes

- Authentication is local to this application. No Firebase or external identity provider is used.
- The initial administrator is created once from environment variables at first startup.
- The UI intentionally does not expose user registration or account-management screens.
- Change all default passwords and secrets before exposing the service to a network.
- This initial release is a single-workspace deployment. Do not expose it as a multi-tenant service without adding tenant isolation, role-based access controls, backups, audit hardening and security review.
- Configure HTTPS and restrict access to PostgreSQL and Neo4j in production. Do not expose database ports publicly.

## Current intelligence boundaries

TRACE preserves source text and citations, but automated extraction is a candidate interpretation. Clause boundaries, actors, recipients, triggers, exceptions, deadlines and relationships can be ambiguous. Extracted provisions are marked for review. Cross-document matching identifies candidates; it does not establish legal precedence or statutory applicability.

Offline Copilot is a local evidence retrieval and synthesis assistant, not a general-purpose language model. It can retrieve and summarize source passages, but complex legal consequences, jurisdictional analysis and drafting decisions require an appropriately configured model and qualified human review. TRACE does not treat sample documents as law.

## Development

Backend (Python 3.12 recommended):

```bash
cd backend
python -m venv .venv
# activate the environment, then:
pip install -r requirements-dev.txt
pytest -q
uvicorn app.main:app --reload --port 8000
```

The backend expects PostgreSQL and Neo4j settings in the environment. Docker Compose is the recommended complete local setup.

Frontend:

```bash
cd frontend
npm ci
npm run dev
```

Set `BACKEND_API_URL=http://localhost:8000/api/v1` for the Next.js API proxy when running the frontend outside Docker.

## Project structure

```text
TRACE/
├── backend/
│   ├── app/core/             # DB, auth, ingestion, analysis, graph and API
│   ├── app/main.py
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/app/              # Workspace routes
│   ├── src/components/       # Shared interface
│   └── Dockerfile
├── samples/test-pack/        # Fictional test contracts and policies
├── docker-compose.yml
└── .env.example
```


## Frontend dependency installation note

The frontend uses React 18.3.1 with Next.js 15.0.7. If you are upgrading an earlier V2 archive that contained a React 19 release-candidate lockfile, regenerate the lockfile once before building:

```powershell
cd frontend
npm install
cd ..
docker compose up --build -d
```

Do not use `--force` or `--legacy-peer-deps`; those flags suppress peer-dependency validation instead of resolving the version mismatch. The regenerated `frontend/package-lock.json` should be kept alongside `frontend/package.json`.
