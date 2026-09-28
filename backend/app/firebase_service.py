"""Firebase Admin integration for TRACE.

Handles:
1. Firebase Authentication token verification and Firestore user profiles.
2. Storing and retrieving policy reports in Firestore and file binaries in Firebase Storage.
3. Syncing and storing Neo4j graph snapshots (nodes & edges) in Firestore for fast frontend access and realtime hydration.
"""

from __future__ import annotations

import logging
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import firebase_admin
from firebase_admin import auth as fb_auth
from firebase_admin import credentials, firestore, storage
from google.cloud.firestore import Client as FirestoreClient

from app.config import settings

logger = logging.getLogger(__name__)

_app: Optional[firebase_admin.App] = None
_db: Optional[FirestoreClient] = None
_bucket = None


def get_firebase_credentials_path() -> Path | None:
    """Resolve only the explicitly configured server-side credential file."""
    if not settings.FIREBASE_CREDENTIALS_PATH:
        return None
    path = Path(settings.FIREBASE_CREDENTIALS_PATH)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    return path if path.is_file() else None


def init_firebase() -> bool:
    """Initialize Firebase Admin app if not already initialized."""
    global _app, _db, _bucket

    if _app is not None:
        return True

    cred_path = get_firebase_credentials_path()
    credentials_json = (settings.FIREBASE_CREDENTIALS_JSON or os.environ.get("FIREBASE_CREDENTIALS_JSON", "")).strip()
    if not credentials_json and (not cred_path or not cred_path.exists()):
        logger.warning("Firebase credentials not found. Firebase features will be disabled.")
        return False

    try:
        if not firebase_admin._apps:
            cred = credentials.Certificate(json.loads(credentials_json)) if credentials_json else credentials.Certificate(str(cred_path))
            storage_bucket = settings.FIREBASE_STORAGE_BUCKET or f"{settings.FIREBASE_PROJECT_ID}.firebasestorage.app"
            _app = firebase_admin.initialize_app(cred, {
                "storageBucket": storage_bucket,
                "projectId": settings.FIREBASE_PROJECT_ID,
            })
        else:
            _app = firebase_admin.get_app()

        try:
            _db = firestore.client()
        except Exception as e:
            _db = None
            logger.warning("Firebase Firestore is unavailable: %s", e)
        try:
            _bucket = storage.bucket()
        except Exception as e:
            logger.warning("Firebase storage bucket could not be initialized: %s", e)

        logger.info("Firebase Admin successfully initialized (Project: %s)", settings.FIREBASE_PROJECT_ID)
        return True
    except Exception as e:
        logger.error("Failed to initialize Firebase Admin: %s", e)
        return False


def is_firebase_available() -> bool:
    return init_firebase() and _db is not None


def is_firebase_auth_available() -> bool:
    return init_firebase() and _app is not None


def is_firebase_storage_available() -> bool:
    return init_firebase() and _bucket is not None


def get_firestore_client() -> Optional[FirestoreClient]:
    if init_firebase():
        return _db
    return None


# ---------------------------------------------------------------------------
# 1. Authentication & User Credentials
# ---------------------------------------------------------------------------

def verify_firebase_id_token(id_token: str) -> dict[str, Any]:
    """Verify a client-provided Firebase ID token."""
    if not init_firebase():
        raise RuntimeError("Firebase is not initialized")
    return fb_auth.verify_id_token(id_token)


def download_document_from_storage(storage_path: str, uid: str) -> bytes:
    """Download a document only from the authenticated user's Storage prefix."""
    if not init_firebase() or _bucket is None:
        raise RuntimeError("Firebase Storage is not configured")
    prefix = f"{settings.FIREBASE_STORAGE_PREFIX}/{uid}/"
    if not storage_path.startswith(prefix) or ".." in Path(storage_path).parts:
        raise ValueError("Storage path is outside the authenticated user's document area")
    blob = _bucket.blob(storage_path)
    if not blob.exists():
        raise FileNotFoundError("Uploaded document was not found in Firebase Storage")
    return blob.download_as_bytes()


def sync_user_to_firestore(uid: str, email: str, full_name: Optional[str] = None, role: str = "ANALYST") -> dict[str, Any]:
    """Store or update user profile and email metadata in Firestore."""
    db = get_firestore_client()
    if not db:
        return {"uid": uid, "email": email, "full_name": full_name, "role": role}

    user_ref = db.collection("users").document(uid)
    doc = user_ref.get()

    now = datetime.now(timezone.utc)
    user_data = {
        "uid": uid,
        "email": email,
        "full_name": full_name or "",
        "role": role,
        "updated_at": now.isoformat(),
    }

    if not doc.exists:
        user_data["created_at"] = now.isoformat()
        user_ref.set(user_data)
    else:
        user_ref.update(user_data)

    return user_data


# ---------------------------------------------------------------------------
# 2. Policy Reports (Firestore + Cloud Storage)
# ---------------------------------------------------------------------------

def save_policy_report_to_firebase(
    report_id: str,
    data: dict[str, Any],
    user_uid: Optional[str] = None,
    file_bytes: Optional[bytes] = None,
    file_name: Optional[str] = None,
) -> dict[str, Any]:
    """Save policy report metadata and findings to Firestore and upload report file to Storage."""
    if not init_firebase():
        raise RuntimeError("Firebase is not available")

    db = get_firestore_client()
    file_url = None

    if file_bytes and _bucket and file_name:
        try:
            blob = _bucket.blob(f"policy_reports/{report_id}/{file_name}")
            content_type = "application/pdf" if file_name.endswith(".pdf") else "application/octet-stream"
            blob.upload_from_string(file_bytes, content_type=content_type)
            try:
                blob.make_public()
                file_url = blob.public_url
            except Exception:
                # If bucket does not permit public ACLs, leave internal path
                file_url = f"gs://{_bucket.name}/policy_reports/{report_id}/{file_name}"
        except Exception as e:
            logger.warning("Failed to upload report file to Firebase Storage: %s", e)

    doc_data = {
        "report_id": report_id,
        "title": data.get("title", f"Policy Report {report_id}"),
        "description": data.get("description", ""),
        "status": data.get("status", "DETECTED"),
        "legal_domain": data.get("legal_domain", "IT_POLICIES"),
        "conflict_confidence": data.get("conflict_confidence", 0.0),
        "risk_score": data.get("risk_score", 0.0),
        "priority": data.get("priority", "MEDIUM"),
        "findings": data.get("findings", []),
        "affected_documents": data.get("affected_documents", []),
        "file_url": file_url,
        "created_by_uid": user_uid,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "created_at": data.get("created_at") or datetime.now(timezone.utc).isoformat(),
    }

    db.collection("policy_reports").document(report_id).set(doc_data)
    return doc_data


def list_policy_reports_from_firebase(limit: int = 50) -> list[dict[str, Any]]:
    """Retrieve recent policy reports from Firestore."""
    db = get_firestore_client()
    if not db:
        return []

    reports_ref = db.collection("policy_reports").order_by("updated_at", direction=firestore.Query.DESCENDING).limit(limit)
    docs = reports_ref.stream()
    return [doc.to_dict() for doc in docs]


def get_policy_report_from_firebase(report_id: str) -> Optional[dict[str, Any]]:
    """Get a single policy report by ID from Firestore."""
    db = get_firestore_client()
    if not db:
        return None

    doc = db.collection("policy_reports").document(report_id).get()
    return doc.to_dict() if doc.exists else None


# ---------------------------------------------------------------------------
# 3. Neo4j Graph Data Storage & Sync in Firebase
# ---------------------------------------------------------------------------

def save_graph_snapshot_to_firebase(
    snapshot_id: str,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Persist a Neo4j graph snapshot in Firestore for fast UI rendering and real-time listening."""
    db = get_firestore_client()
    if not db:
        raise RuntimeError("Firestore is not available")

    now_iso = datetime.now(timezone.utc).isoformat()
    snapshot = {
        "snapshot_id": snapshot_id,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "nodes": nodes,
        "edges": edges,
        "metadata": metadata or {},
        "updated_at": now_iso,
    }

    # Save specific snapshot
    db.collection("graph_snapshots").document(snapshot_id).set(snapshot)
    # Update latest pointer for direct frontend subscription
    db.collection("graphs").document("latest").set(snapshot)

    logger.info("Saved graph snapshot '%s' with %d nodes and %d edges to Firestore", snapshot_id, len(nodes), len(edges))
    return snapshot


def get_graph_snapshot_from_firebase(snapshot_id: str = "latest") -> Optional[dict[str, Any]]:
    """Retrieve graph snapshot from Firestore."""
    db = get_firestore_client()
    if not db:
        return None

    if snapshot_id == "latest":
        doc = db.collection("graphs").document("latest").get()
        if doc.exists:
            return doc.to_dict()

    doc = db.collection("graph_snapshots").document(snapshot_id).get()
    return doc.to_dict() if doc.exists else None


async def sync_neo4j_graph_to_firebase(snapshot_id: str = "latest", report_id: Optional[str] = None) -> dict[str, Any]:
    """Fetch current graph from Neo4j (via existing neo4j_service) and save snapshot to Firebase."""
    from app.neo4j_service import fetch_graph
    from app.demo_runtime import get_graph as get_demo_graph

    graph_data = await fetch_graph()
    if not graph_data or (not graph_data.get("nodes") and not graph_data.get("edges")):
        # Fall back to demo graph if Neo4j is offline
        graph_data = get_demo_graph()

    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])

    meta = {
        "synced_from": "neo4j_bolt" if graph_data.get("nodes") else "demo_runtime",
        "report_id": report_id,
    }

    return save_graph_snapshot_to_firebase(
        snapshot_id=snapshot_id,
        nodes=nodes,
        edges=edges,
        metadata=meta,
    )
