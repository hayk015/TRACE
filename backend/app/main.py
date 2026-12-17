from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.db import Base, engine, SessionLocal
from app.core.models import User
from app.core.security import hash_password
from app.core.api import router
from app.core.graph import close_graph

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("trace")

@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        existing = db.query(User).filter(User.email == settings.ADMIN_EMAIL.lower()).first()
        if not existing:
            if len(settings.ADMIN_PASSWORD) < 12:
                raise RuntimeError("ADMIN_PASSWORD must contain at least 12 characters")
            db.add(User(email=settings.ADMIN_EMAIL.lower(), full_name=settings.ADMIN_NAME, password_hash=hash_password(settings.ADMIN_PASSWORD), role="ADMIN", active=True))
            db.commit()
            log.info("Initial local administrator account created")
    finally:
        db.close()
    yield
    close_graph()
    engine.dispose()

app = FastAPI(title="TRACE", description="Traceable Reasoning & Compliance Engine", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"], allow_credentials=True, allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"], allow_headers=["Authorization", "Content-Type"])
app.include_router(router, prefix="/api/v1")

@app.get("/health")
def health(): return {"status": "healthy", "application": "TRACE", "version": "2.0.0"}
