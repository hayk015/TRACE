from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import logging
import os
from app.database import engine
from app.api.router import api_router
from app.config import settings
from app.models.base import Base
from app.neo4j_service import close_driver
from app.firebase_service import is_firebase_auth_available, verify_firebase_id_token
import app.models  # noqa: F401 - register all SQLAlchemy models before create_all

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    try:
        if engine is None:
            raise RuntimeError("DATABASE_URL is not configured")
        async with engine.begin() as conn:
            allow_schema_creation = (
                settings.AUTO_CREATE_SCHEMA
                and settings.ENVIRONMENT.lower() != "production"
                and not os.getenv("VERCEL")
            )
            if allow_schema_creation:
                await conn.run_sync(Base.metadata.create_all)
        import app.database as db_mod
        db_mod.is_database_available = True
        logger.info("Connected to PostgreSQL")
    except Exception as e:
        import app.database as db_mod
        db_mod.is_database_available = False
        logger.warning("PostgreSQL unavailable; database-backed features are disabled: %s", e)
    yield
    # Shutdown
    try:
        if engine is not None:
            await engine.dispose()
    except Exception:
        pass
    try:
        await close_driver()
    except Exception:
        pass


app = FastAPI(
    title="TRACE API",
    description="Traceable Reasoning & Compliance Engine",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in settings.FRONTEND_ORIGINS.split(",")
        if origin.strip()
    ],
    allow_origin_regex=settings.FRONTEND_ORIGIN_REGEX or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if request.url.path.startswith("/api/"):
        response.headers.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
        response.headers.setdefault("Cache-Control", "no-store, no-cache, must-revalidate, private")
        response.headers.setdefault("Pragma", "no-cache")
    else:
        response.headers.setdefault("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
    if settings.ENVIRONMENT.lower() == "production":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


@app.middleware("http")
async def verify_production_api_auth(request: Request, call_next):
    path = request.url.path
    public_paths = {
        "/api/v1/firebase/status",
        "/api/v1/firebase/auth/sync",
        "/api/v1/copilot/status",
        "/api/v1/copilot/models",
        "/api/v1/auth/login",
        "/api/v1/auth/register",
        "/health",
    }
    if (
        settings.demo_mode_enabled
        or not path.startswith("/api/v1/")
        or path in public_paths
        or request.method == "OPTIONS"
    ):
        return await call_next(request)

    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return JSONResponse(status_code=401, content={"detail": "A Firebase ID token is required."})
    if not is_firebase_auth_available():
        return JSONResponse(status_code=503, content={"detail": "Firebase Authentication is not configured."})
    try:
        verify_firebase_id_token(token)
    except Exception:
        logger.warning("Rejected invalid Firebase ID token for %s", path)
        return JSONResponse(status_code=401, content={"detail": "Firebase ID token is invalid or expired."})
    return await call_next(request)

app.include_router(api_router, prefix="/api/v1")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}
