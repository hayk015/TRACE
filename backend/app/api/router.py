from fastapi import APIRouter
from app.api.auth import router as auth_router
from app.api.documents import router as documents_router
from app.api.findings import router as findings_router
from app.api.dashboard import router as dashboard_router
from app.api.copilot import router as copilot_router
from app.api.graph import router as graph_router
from app.api.firebase import router as firebase_router
# Obligations, Risk can be added here as well, mapped to finding/dashboard

api_router = APIRouter()

api_router.include_router(auth_router, prefix="/auth", tags=["auth"])
api_router.include_router(documents_router, prefix="/documents", tags=["documents"])
api_router.include_router(findings_router, prefix="/findings", tags=["findings"])
api_router.include_router(dashboard_router, prefix="/dashboard", tags=["dashboard"])
api_router.include_router(copilot_router, prefix="/copilot", tags=["copilot"])
api_router.include_router(graph_router, prefix="/graph", tags=["graph"])
api_router.include_router(firebase_router, prefix="/firebase", tags=["firebase"])
