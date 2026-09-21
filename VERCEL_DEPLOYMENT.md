# TRACE Deployment Architecture

TRACE is intentionally split into two deployable applications:

```text
TRACE/
├── frontend/       Next.js application → Vercel
├── backend/        FastAPI application → Container host (Render, Railway, Fly.io, Cloud Run …)
├── scripts/        Local setup, seed, and verification tools
└── VERCEL_DEPLOYMENT.md
```

---

## 1. Deploy the backend first

Use the `backend/Dockerfile` with any container host.

API start command (if the host does not use the Dockerfile):

```text
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

### Backend environment variables

Copy `backend/.env.example` into the host's environment settings and replace the
local values. At minimum configure:

```text
DATABASE_URL=postgresql+asyncpg://...
REDIS_URL=redis://...
NEO4J_URI=neo4j+s://...
NEO4J_USER=neo4j
NEO4J_PASSWORD=...
NEO4J_DATABASE=neo4j
SECRET_KEY=<random 32-byte hex>
OLLAMA_BASE_URL=https://YOUR-OLLAMA-HOST
OLLAMA_MODEL=llama3.1
```

**CORS — choose one of the two approaches below:**

| Approach | Variable | Value |
|---|---|---|
| Exact URL | `FRONTEND_ORIGINS` | `https://YOUR-PROJECT.vercel.app` (comma-separated for multiple) |
| Wildcard regex (default) | `FRONTEND_ORIGIN_REGEX` | `https://.*\.vercel\.app` (already the default — works for all Vercel preview URLs automatically) |

You do **not** need to change `FRONTEND_ORIGIN_REGEX` unless you are using a custom domain — in that case set `FRONTEND_ORIGINS=https://your-custom-domain.com` alongside it.

Note the backend start command for workers (only needed when background document processing is enabled):

```text
taskiq worker app.workers.broker:broker
```

Both services must share the same `REDIS_URL`.

---

## 2. Deploy the frontend to Vercel

Create a Vercel project from this repository and set **Root Directory** to `frontend`.
Vercel will use `frontend/vercel.json` and the existing `package-lock.json`.

Build settings (Vercel auto-detects these from `vercel.json`):

```text
Framework preset: Next.js
Install command:  npm ci
Build command:    npm run build
```

### Required environment variable

In **Vercel Project Settings → Environment Variables**, add:

```text
NEXT_PUBLIC_API_URL = https://YOUR-BACKEND-DOMAIN/api/v1
```

The value **must end in `/api/v1`** because the frontend API client and the static
SPA append paths such as `/dashboard/overview` and `/copilot/stream`.

> **Why is this required?**  
> Without this variable the frontend iframe has no way to reach the backend —
> it would send requests to `/api/v1/*` which on Vercel only has the Next.js
> rewrite proxy (useful in local dev). Set this to your actual backend URL.

---

## 3. How the frontend↔backend link works

```
Browser
  └── Vercel (Next.js app)
        ├── Serves Next.js pages
        ├── Serves public/trace/index.html (static SPA) inside an iframe
        │     └── script.js reads ?api= URL param → uses it as the API base URL
        └── Next.js rewrites /api/v1/* → backend (dev only / fallback)
              ↓
           FastAPI backend (separate host)
```

The `NEXT_PUBLIC_API_URL` env var flows like this:

1. Vercel bakes it into the Next.js bundle at build time.
2. `trace-workspace-frame.tsx` always passes it as `?api=<value>` into the iframe's URL.
3. `public/trace/script.js` reads `?api=` on load and uses it as the fetch base URL.

---

## 4. Local development

```powershell
.\scripts\start_services.ps1
```

For local frontend configuration, copy `frontend/.env.example` to
`frontend/.env.local` and keep the default API URL:

```text
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000/api/v1
```

In local dev, Next.js also rewrites `/api/v1/*` to the FastAPI backend, so the
static SPA works even if the `?api=` param resolves to a relative path.

---

## 5. Known production limitations

| Issue | Status |
|---|---|
| Uploaded files are written to `UPLOAD_DIR` (ephemeral in containers) | Move to S3/Cloudflare R2 in production |
| Ollama must be on a separately reachable host | `localhost:11434` is not reachable from Vercel or most container hosts |
| Worker and API must share `REDIS_URL` | Managed Redis service required |
