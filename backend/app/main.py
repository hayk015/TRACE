from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.database import engine
from app.api.router import api_router
from app.config import settings
from app.models.base import Base
from app.neo4j_service import close_driver
import app.models  # noqa: F401 - register all SQLAlchemy models before create_all

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    try:
        async with engine.begin() as conn:
            if settings.AUTO_CREATE_SCHEMA:
                await conn.run_sync(Base.metadata.create_all)
        import app.database as db_mod
        db_mod.is_database_available = True
        print("[TRACE Backend] Successfully connected to PostgreSQL database.")
    except Exception as e:
        import app.database as db_mod
        db_mod.is_database_available = False
        print(f"[TRACE Backend] Note: PostgreSQL not available ({e.__class__.__name__}). Running in standalone demo/in-memory mode.")
    yield
    # Shutdown
    try:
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
    # Configure the deployed Vercel origin through FRONTEND_ORIGINS while
    # retaining localhost for the local development runner.
    allow_origins=[
        origin.strip()
        for origin in settings.FRONTEND_ORIGINS.split(",")
        if origin.strip()
    ],
    # Regex that covers all Vercel preview and production deployments
    # (e.g. https://trace-abc123.vercel.app) without listing each URL.
    # Override via the FRONTEND_ORIGIN_REGEX environment variable.
    allow_origin_regex=settings.FRONTEND_ORIGIN_REGEX or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api/v1")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}
