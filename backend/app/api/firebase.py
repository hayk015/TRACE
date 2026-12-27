from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field

from app.dependencies import get_current_user, require_role
from app.models.user import User, UserRole

from app.firebase_service import (
    get_graph_snapshot_from_firebase,
    get_policy_report_from_firebase,
    is_firebase_auth_available,
    is_firebase_available,
    is_firebase_storage_available,
    list_policy_reports_from_firebase,
    save_graph_snapshot_to_firebase,
    save_policy_report_to_firebase,
    sync_neo4j_graph_to_firebase,
    sync_user_to_firestore,
    verify_firebase_id_token,
)

router = APIRouter()
logger = logging.getLogger(__name__)


class FirebaseAuthSyncRequest(BaseModel):
    id_token: str
    full_name: Optional[str] = None
    role: str = "ANALYST"


class PolicyReportCreate(BaseModel):
    title: str
    description: Optional[str] = ""
    status: str = "DETECTED"
    legal_domain: Optional[str] = "IT_POLICIES"
    conflict_confidence: Optional[float] = 0.0
    risk_score: Optional[float] = 0.0
    priority: Optional[str] = "MEDIUM"
    findings: list[dict[str, Any]] = Field(default_factory=list)
    affected_documents: list[str] = Field(default_factory=list)


class GraphSyncRequest(BaseModel):
    snapshot_id: Optional[str] = None
    report_id: Optional[str] = None


@router.get("/status")
async def check_firebase_status():
    auth_available = is_firebase_auth_available()
    firestore_available = is_firebase_available()
    storage_available = is_firebase_storage_available()
    return {
        "firebase_connected": auth_available or firestore_available or storage_available,
        "features": {
            "auth": auth_available,
            "firestore": firestore_available,
            "storage": storage_available,
        },
    }


@router.post("/auth/sync")
async def sync_firebase_user(payload: FirebaseAuthSyncRequest):
    if not is_firebase_auth_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Firebase Admin is not configured or unavailable",
        )
    try:
        decoded = verify_firebase_id_token(payload.id_token)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Firebase ID token",
        ) from exc

    email = decoded.get("email", "")
    full_name = payload.full_name or decoded.get("name") or email.split("@")[0]
    try:
        user_record = sync_user_to_firestore(
            uid=decoded["uid"], email=email, full_name=full_name, role="ANALYST"
        )
    except Exception as exc:
        logger.exception("Failed to sync Firebase user profile")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Firebase Authentication succeeded, but profile storage is unavailable.",
        ) from exc
    return {"status": "success", "message": "User verified and synced", "user": user_record}


ALLOWED_REPORT_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}
MAX_REPORT_BYTES = 25 * 1024 * 1024


def _safe_report_filename(filename: str | None) -> str:
    value = Path(filename or "report").name
    sanitized = re.sub(r"[^A-Za-z0-9._ -]", "_", value)[:180]
    if not sanitized or sanitized in {".", ".."}:
        return "report"
    return sanitized


@router.post("/reports")
async def create_policy_report(
    report: PolicyReportCreate,
    current_user: User = Depends(require_role(UserRole.ANALYST)),
):
    if not is_firebase_available():
        raise HTTPException(status_code=503, detail="Firebase Firestore is not configured")
    report_id = f"report_{uuid.uuid4().hex[:10]}"
    try:
        saved = save_policy_report_to_firebase(
            report_id=report_id, data=report.model_dump(), user_uid=str(current_user.id)
        )
    except Exception as exc:
        logger.exception("Failed to save Firebase policy report")
        raise HTTPException(status_code=503, detail="Could not save the policy report") from exc
    return {"status": "success", "report": saved}


@router.post("/reports/upload")
async def upload_policy_report_with_file(
    title: str = Form(...),
    description: str = Form(""),
    risk_score: float = Form(0.0),
    conflict_confidence: float = Form(0.0),
    priority: str = Form("MEDIUM"),
    file: UploadFile = File(...),
    current_user: User = Depends(require_role(UserRole.ANALYST)),
):
    if not is_firebase_available():
        raise HTTPException(status_code=503, detail="Firebase Firestore is not configured")
    safe_name = _safe_report_filename(file.filename)
    if Path(safe_name).suffix.lower() not in ALLOWED_REPORT_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Upload a PDF, DOCX, TXT, Markdown, or HTML report file.",
        )
    file_bytes = await file.read()
    if len(file_bytes) > MAX_REPORT_BYTES:
        raise HTTPException(status_code=413, detail="Report files must be smaller than 25 MB.")
    report_id = f"report_{uuid.uuid4().hex[:10]}"
    data = {
        "title": title,
        "description": description,
        "risk_score": risk_score,
        "conflict_confidence": conflict_confidence,
        "priority": priority,
    }
    try:
        saved = save_policy_report_to_firebase(
            report_id=report_id,
            data=data,
            user_uid=str(current_user.id),
            file_bytes=file_bytes,
            file_name=safe_name,
        )
    except Exception as exc:
        logger.exception("Failed to save Firebase policy report upload")
        raise HTTPException(status_code=503, detail="Could not save the policy report") from exc
    return {"status": "success", "report": saved}


@router.get("/reports")
async def get_policy_reports(
    limit: int = Query(default=50, ge=1, le=100),
    _user: User = Depends(get_current_user),
):
    if not is_firebase_available():
        raise HTTPException(status_code=503, detail="Firebase Firestore is not configured")
    try:
        reports = list_policy_reports_from_firebase(limit=limit)
    except Exception as exc:
        logger.exception("Failed to list Firebase policy reports")
        raise HTTPException(status_code=503, detail="Could not retrieve policy reports") from exc
    return {"reports": reports, "count": len(reports)}


@router.get("/reports/{report_id}")
async def get_policy_report(report_id: str, _user: User = Depends(get_current_user)):
    if not is_firebase_available():
        raise HTTPException(status_code=503, detail="Firebase Firestore is not configured")
    try:
        report = get_policy_report_from_firebase(report_id)
    except Exception as exc:
        logger.exception("Failed to retrieve Firebase policy report %s", report_id)
        raise HTTPException(status_code=503, detail="Could not retrieve the policy report") from exc
    if not report:
        raise HTTPException(status_code=404, detail="Policy report not found in Firestore")
    return report


@router.post("/graph/sync")
async def sync_graph(
    payload: GraphSyncRequest = GraphSyncRequest(),
    _admin: User = Depends(require_role(UserRole.ADMIN)),
):
    if not is_firebase_available():
        raise HTTPException(status_code=503, detail="Firebase Firestore is not configured")
    snapshot_id = payload.snapshot_id or f"snap_{uuid.uuid4().hex[:10]}"
    try:
        snapshot = await sync_neo4j_graph_to_firebase(
            snapshot_id=snapshot_id, report_id=payload.report_id
        )
    except Exception as exc:
        logger.exception("Failed to sync Neo4j graph snapshot to Firebase")
        raise HTTPException(status_code=503, detail="Could not sync the graph snapshot") from exc
    return {
        "status": "success",
        "message": "Neo4j graph snapshot stored in Cloud Firestore",
        "snapshot_id": snapshot_id,
        "node_count": snapshot.get("node_count", 0),
        "edge_count": snapshot.get("edge_count", 0),
    }


@router.get("/graph/latest")
async def get_latest_graph_from_firebase(_user: User = Depends(get_current_user)):
    if not is_firebase_available():
        raise HTTPException(status_code=503, detail="Firebase Firestore is not configured")
    try:
        graph = get_graph_snapshot_from_firebase("latest")
    except Exception as exc:
        logger.exception("Failed to retrieve Firebase graph snapshot")
        raise HTTPException(status_code=503, detail="Could not retrieve the graph snapshot") from exc
    if not graph:
        raise HTTPException(status_code=404, detail="No graph snapshot found in Firestore")
    return graph