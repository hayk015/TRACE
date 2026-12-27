# TRACE FastAPI Backend

The FastAPI service is the existing `/backend` application in the TRACE monorepo. It serves `/api/v1/*`, verifies Firebase ID tokens, stores document metadata and analysis results in PostgreSQL, optionally syncs graph data to Neo4j, and uses a configurable OpenAI-compatible Copilot provider.

## Local Setup

1. Install Python 3.11+ and PostgreSQL with the `vector` extension.
2. Create and activate a virtual environment, then install the project:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

3. Configure `DATABASE_URL`, a private `SECRET_KEY`, Firebase Admin settings, and `FRONTEND_ORIGINS=http://localhost:3000` in `.env`.
4. Apply the existing schema migrations and run the API:

```powershell
alembic upgrade head
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

For local Ollama, set `LLM_PROVIDER=ollama` and configure `OLLAMA_BASE_URL` and `OLLAMA_MODEL`. Otherwise configure an OpenAI-compatible provider with `LLM_PROVIDER=openai`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, and `OPENAI_API_KEY`. Missing credentials leave Copilot in evidence-only mode.

Password-based local demo auth is off by default. Enable it only for an isolated demo by setting backend `DEMO_MODE=true`, a non-empty `SECRET_KEY` and `DEMO_LOGIN_PASSWORD`, plus frontend `NEXT_PUBLIC_DEMO_MODE=true`. Demo auth and local filesystem uploads are automatically disabled on Vercel and when `ENVIRONMENT=production`.

## Production Deployment

Deploy `frontend/` and `backend/` as separate Vercel projects from this repository. The Next.js project uses `NEXT_PUBLIC_API_URL=/api/v1` and server-only `BACKEND_API_URL=https://<backend-project>.vercel.app` to rewrite same-origin API calls. The backend project serves `api/index.py` through `@vercel/python`; see the root [`README.md`](../README.md) for the complete deployment walkthrough and environment-variable list.

Configure Firebase Web App settings only as frontend `NEXT_PUBLIC_FIREBASE_*` values. Store Firebase Admin JSON, PostgreSQL credentials, Neo4j credentials, and LLM keys only as backend server secrets. Documents are uploaded directly to Firebase Storage; FastAPI verifies ownership, downloads bytes for awaited processing, and stores metadata/status in PostgreSQL. The current Taskiq handlers are placeholders and do not process live uploads.

## Migrations and Checks

Run migrations using the backend environment's `DATABASE_URL`:

```powershell
alembic upgrade head
```

Production never creates schema automatically. `AUTO_CREATE_SCHEMA=true` is honored only for local non-Vercel development. The live upload path performs extraction, chunking, obligation candidate generation, evidence-backed finding creation, status updates, and optional Neo4j sync inline within the configured Vercel function duration.