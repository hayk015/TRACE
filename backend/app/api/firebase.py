from __future__ import annotations

import uuid
from typing import Any, Optional
from pydantic import BaseModel, Field
from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, File, Form, status

from app.firebase_service import (
    is_firebase_available,
    verify_firebase_id_token,
    sync_user_to_firestore,
    save_policy_report_to_firebase,
    list_policy_reports_from_firebase,
    get_policy_report_from_firebase,
    save_graph_snapshot_to_firebase,
    get_graph_snapshot_from_firebase,
    sync_neo4j_graph_to_firebase,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# 1. Email ID & Login Credentials
# ---------------------------------------------------------------------------

@router.get("/status")
async def check_firebase_status():
    """Verify if Firebase Admin is connected and initialized."""
    available = is_firebase_available()
    return {
        "firebase_connected": available,
        "features": {
            "auth": available,
            "firestore": available,
            "storage": available,
        },
    }


@router.post("/auth/sync")
async def sync_firebase_user(payload: FirebaseAuthSyncRequest):
    """
    Verify Firebase ID token from frontend login/registration,
    and persist/update user profile in Cloud Firestore (/users/{uid}).
    """
    if not is_firebase_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Firebase Admin is not configured or unavailable",
        )

    try:
        decoded = verify_firebase_id_token(payload.id_token)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid Firebase ID token: {e}",
        )

    uid = decoded["uid"]
    email = decoded.get("email", "")
    full_name = payload.full_name or decoded.get("name") or email.split("@")[0]

    user_record = sync_user_to_firestore(
        uid=uid,
        email=email,
        full_name=full_name,
        role=payload.role,
    )

    return {
        "status": "success",
        "message": "User verified and synced to Firebase Firestore",
        "user": user_record,
    }


# ---------------------------------------------------------------------------
# 2. Policy Reports
# ---------------------------------------------------------------------------

@router.post("/reports")
async def create_policy_report(
    report: PolicyReportCreate,
    user_uid: Optional[str] = Query(default=None),
):
    """Save a structured policy report with findings to Cloud Firestore."""
    if not is_firebase_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Firebase Admin is not configured",
        )

    report_id = f"report_{uuid.uuid4().hex[:10]}"
    saved = save_policy_report_to_firebase(
        report_id=report_id,
        data=report.model_dump(),
        user_uid=user_uid,
    )
    return {"status": "success", "report": saved}


@router.post("/reports/upload")
async def upload_policy_report_with_file(
    title: str = Form(...),
    description: str = Form(""),
    risk_score: float = Form(0.0),
    conflict_confidence: float = Form(0.0),
    priority: str = Form("MEDIUM"),
    file: UploadFile = File(...),
    user_uid: Optional[str] = Form(None),
):
    """Save policy report with an attached PDF or report document to Firebase Storage & Firestore."""
    if not is_firebase_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Firebase Admin is not configured",
        )

    report_id = f"report_{uuid.uuid4().hex[:10]}"
    file_bytes = await file.read()

    data = {
        "title": title,
        "description": description,
        "risk_score": risk_score,
        "conflict_confidence": conflict_confidence,
        "priority": priority,
    }

    saved = save_policy_report_to_firebase(
        report_id=report_id,
        data=data,
        user_uid=user_uid,
        file_bytes=file_bytes,
        file_name=file.filename,
    )
    return {"status": "success", "report": saved}


@router.get("/reports")
async def get_policy_reports(limit: int = Query(default=50, ge=1, le=100)):
    """Retrieve policy reports stored in Cloud Firestore."""
    if not is_firebase_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Firebase Admin is not configured",
        )

    reports = list_policy_reports_from_firebase(limit=limit)
    return {"reports": reports, "count": len(reports)}


@router.get("/reports/{report_id}")
async def get_policy_report(report_id: str):
    """Get single policy report details from Cloud Firestore."""
    if not is_firebase_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Firebase Admin is not configured",
        )

    report = get_policy_report_from_firebase(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Policy report not found in Firestore")
    return report


# ---------------------------------------------------------------------------
# 3. Neo4j Graph Data Storage & Synchronization
# ---------------------------------------------------------------------------

@router.post("/graph/sync")
async def sync_graph(payload: GraphSyncRequest = GraphSyncRequest()):
    """
    Export current Neo4j graph nodes and edges into Cloud Firestore.
    Provides fast UI loading and realtime graph synchronization.
    """
    if not is_firebase_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Firebase Admin is not configured",
        )

    snapshot_id = payload.snapshot_id or f"snap_{uuid.uuid4().hex[:10]}"
    snapshot = await sync_neo4j_graph_to_firebase(
        snapshot_id=snapshot_id,
        report_id=payload.report_id,
    )
    return {
        "status": "success",
        "message": "Neo4j graph snapshot stored in Cloud Firestore",
        "snapshot_id": snapshot_id,
        "node_count": snapshot.get("node_count", 0),
        "edge_count": snapshot.get("edge_count", 0),
    }


@router.get("/graph/latest")
async def get_latest_graph_from_firebase():
    """Retrieve latest serialized Neo4j graph snapshot stored in Cloud Firestore."""
    if not is_firebase_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Firebase Admin is not configured",
        )

    graph = get_graph_snapshot_from_firebase("latest")
    if not graph:
        raise HTTPException(status_code=404, detail="No graph snapshot found in Firestore")
    return graph
