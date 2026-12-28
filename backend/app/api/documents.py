from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import async_session_maker, get_db
from app.demo_runtime import add_uploaded_document, fail_uploaded_document, finish_uploaded_document, get_document, get_proof, list_documents
from app.ingestion import chunk_text, extract_obligation_candidates, extract_text
from app.models.document import Document, DocumentChunk, DocumentProcessingStatus, DocumentStatus, DocumentType
from app.models.finding import (
    Action, ActionStatus, ActionType, AuthorityMechanism, Conflict, Evidence, EvidenceType, Finding,
    FindingPriority, FindingStatus, FindingType, LegalDomain, ReasoningTrace, StepType,
    VerificationResult, VerificationResultType,
)
from app.models.obligation import Obligation, ObligationStatus
from app.models.risk import RiskAssessment, RiskLevel
from app.schemas.document import DocumentListResponse, DocumentResponse, DocumentChunkResponse
from app.schemas.obligation import ObligationResponse
from app.dependencies import get_current_user, oauth2_scheme, require_role
from app.models.user import User, UserRole
from app.neo4j_service import sync_uploaded_document
from app.firebase_service import download_document_from_storage, verify_firebase_id_token

router = APIRouter()
logger = logging.getLogger(__name__)


class StorageDocumentUpload(BaseModel):
    storage_path: str
    filename: str
    content_type: str | None = None


def _safe_filename(filename: str | None) -> str:
    value = Path(filename or "uploaded-document").name
    return re.sub(r"[^A-Za-z0-9._ -]", "_", value)[:180] or "uploaded-document"


def _get_writable_upload_dir() -> Path:
    """Use configured UPLOAD_DIR when writable, falling back to /tmp on read-only serverless hosts."""
    preferred = Path(settings.UPLOAD_DIR)
    if not os.environ.get("VERCEL"):
        try:
            preferred.mkdir(parents=True, exist_ok=True)
            return preferred
        except OSError:
            pass
    fallback = Path(tempfile.gettempdir()) / "trace_uploads"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _document_type(filename: str) -> DocumentType:
    lower = filename.lower()
    if any(word in lower for word in ("regulation", "cert", "trai", "dpdp", "circular", "gazette")) or re.search(r"(^|[_ -])act([_. -]|$)", lower):
        return DocumentType.REGULATION
    if any(word in lower for word in ("policy", "playbook", "security")):
        return DocumentType.SECURITY_POLICY
    if any(word in lower for word in ("vendor", "supplier")):
        return DocumentType.VENDOR_AGREEMENT
    return DocumentType.OTHER


def _merge_documents(db_documents: list[Document]) -> list[dict | Document]:
    merged: list[dict | Document] = []
    seen: set[str] = set()
    for item in list_documents() + db_documents:
        item_id = str(item.id) if isinstance(item, Document) else str(item["id"])
        if item_id in seen:
            continue
        seen.add(item_id)
        merged.append(item)
    return merged


@router.get("", response_model=DocumentListResponse)
async def list_documents_endpoint(
    skip: int = 0, limit: int = 20,
    db: Optional[AsyncSession] = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List seeded demo documents plus documents uploaded during the session."""
    db_documents: list[Document] = []
    if db is not None:
        try:
            query = select(Document).order_by(Document.created_at.desc())
            if current_user and current_user.company_id:
                query = query.where(Document.company_id == current_user.company_id)
            result = await db.execute(query)
            db_documents = list(result.scalars().all())
        except Exception:
            db_documents = []
    merged = _merge_documents(db_documents)
    return {"items": merged[skip:skip + limit], "total": len(merged)}


@router.get("/{id}", response_model=DocumentResponse)
async def get_document_endpoint(id: str, db: Optional[AsyncSession] = Depends(get_db), current_user: User = Depends(get_current_user)):
    runtime_document = get_document(id)
    if runtime_document:
        return runtime_document
    document = None
    if db is not None:
        try:
            document = await db.get(Document, UUID(id))
        except Exception:
            document = None
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    if current_user and current_user.company_id and document.company_id != current_user.company_id:
        raise HTTPException(status_code=403, detail="Not authorized")
    return document


async def _process_database_document(
    document_id: str,
    content: bytes,
    filename: str,
    runtime_document_id: str | None = None,
) -> None:
    """Extract text, chunks, obligations, and one reviewable finding."""
    try:
        async with async_session_maker() as session:
            document = await session.get(Document, UUID(document_id))
            if not document:
                raise RuntimeError("Document record disappeared before processing began")
            document.processing_status = DocumentProcessingStatus.PROCESSING
            document.metadata_json = {**(document.metadata_json or {}), "processing_stage": "extracting"}
            await session.commit()

            text = extract_text(content, filename)
            chunks = chunk_text(text)
            candidates = extract_obligation_candidates(text)
            for item in chunks:
                session.add(DocumentChunk(document_id=document.id, **item))
            await session.flush()
            obligations: list[Obligation] = []
            for item in candidates:
                obligation = Obligation(
                    document_id=document.id, actor=item["actor"], action=item["action"],
                    object_description=item["object_description"], recipient=item["recipient"],
                    trigger_event=item["trigger_event"], condition_text=item["condition_text"],
                    deadline_text=item["deadline_text"], deadline_days=item["deadline_days"],
                    source_text=item["source_text"], source_page=item["source_page"],
                    source_section=item["source_section"], confidence=item["confidence"],
                    requires_review=item["requires_review"], review_reason=item["review_reason"],
                    status=ObligationStatus.REQUIRES_REVIEW,
                )
                session.add(obligation)
                obligations.append(obligation)
            await session.flush()

            finding: Finding | None = None
            if text or candidates:
                relevant = any(word in f"{document.filename} {text}".lower() for word in ("incident", "breach", "security", "notify", "personal data", "retention", "hours"))
                priority = FindingPriority.HIGH if relevant else FindingPriority.MEDIUM
                risk = 71.0 if relevant else 52.0
                confidence = 82.0 if relevant else 68.0
                finding = Finding(
                    finding_type=FindingType.CONFLICT if relevant else FindingType.GAP,
                    title=f"Review required: {document.title}",
                    description=f"TRACE extracted {len(candidates)} obligation(s) from {document.filename} and created an evidence-backed review item.",
                    status=FindingStatus.DETECTED,
                    legal_domain=LegalDomain.CYBERSECURITY if relevant else LegalDomain.DATA_PROTECTION,
                    applicable_it_requirement="CERT-In Cyber Security Directions 2022 / DPDP Act 2023",
                    conflict_confidence=confidence, risk_score=risk, priority=priority,
                    priority_reason="Generated from source evidence and deterministic review rules.",
                    affected_document_count=1, affected_systems=["uploaded-document-scope"], affected_customers_count=0,
                )
                session.add(finding)
                await session.flush()
                excerpt = re.sub(r"\s+", " ", text).strip()[:420] or f"TRACE analyzed {document.filename}."
                session.add(Evidence(
                    finding_id=finding.id, evidence_type=EvidenceType.DOCUMENT_TEXT, content=excerpt,
                    source_document_id=document.id, source_page=1, source_section="Extracted source text", confidence=confidence / 100,
                ))
                session.add(ReasoningTrace(
                    finding_id=finding.id, step_number=1, step_type=StepType.OBSERVATION,
                    description=f"The document contains {len(candidates)} obligation candidate(s) across {len(chunks)} searchable chunk(s).",
                    agent_name="TRACE Ingestion Agent",
                ))
                session.add(VerificationResult(
                    finding_id=finding.id, verification_type="TEXTUAL_EXISTENCE",
                    claim="Does the uploaded document contain extractable source text?", result=VerificationResultType.SUPPORTED,
                    checks=[{"name": "text_extracted", "passed": bool(text)}], confidence=confidence / 100,
                ))
                session.add(Conflict(
                    finding_id=finding.id, document_a_id=document.id,
                    obligation_a_id=obligations[0].id if obligations else None,
                    evidence_strength=confidence, applicability_confidence=72.0,
                    semantic_incompatibility=65.0 if relevant else 40.0, verification_confidence=confidence,
                    conflict_type="DOCUMENT_VS_REQUIREMENT", source_text_a=excerpt,
                    source_text_b="Validate this source against the active regulatory profile.",
                ))
                session.add(AuthorityMechanism(
                    finding_id=finding.id, authority_name="TRACE Regulatory Profile", jurisdiction="India",
                    reporting_channel="Requires analyst confirmation", procedural_rules="Validate the applicable authority before taking action.",
                ))
                session.add(Action(
                    finding_id=finding.id, action_type=ActionType.REVIEW_CONTRACT_CLAUSE,
                    description="Review extracted obligations against the active regulatory source set.",
                    reason="Human review is required before treating an AI-assisted extraction as a legal conclusion.",
                    affected_documents=[document.filename], status=ActionStatus.SUGGESTED,
                ))
                session.add(RiskAssessment(
                    finding_id=finding.id, overall_score=risk,
                    risk_level=RiskLevel.HIGH if priority == FindingPriority.HIGH else RiskLevel.MEDIUM,
                    cybersecurity_impact=risk, data_privacy_impact=max(0, risk - 3), legal_impact=risk,
                    financial_exposure=max(0, risk - 8), operational_impact=max(0, risk - 4), contractual_impact=max(0, risk - 6),
                    deadline_urgency=max(0, risk - 2), affected_systems_score=45, affected_customers_score=35,
                    document_scope_score=35, evidence_confidence=confidence,
                    explanation="Score is calculated from evidence confidence, source relevance, and operational scope.",
                ))

            document.processing_status = DocumentProcessingStatus.READY
            document.metadata_json = {
                **(document.metadata_json or {}), "processing_stage": "ready",
                "chunks_created": len(chunks), "obligations_extracted": len(candidates),
            }
            await session.commit()
            graph_document = {
                "id": str(document.id),
                "title": document.title,
                "filename": document.filename,
                "file_hash": document.file_hash,
                "processing_status": "READY",
                "source_connector": document.source_connector or "FIREBASE_STORAGE",
            }
            graph_proof = {
                "summary": {
                    "reference": str(finding.id),
                    "title": finding.title,
                    "priority": finding.priority.value,
                    "risk_score": finding.risk_score,
                } if finding else {},
                "obligations": [
                    {
                        "id": str(item.id),
                        "action": item.action,
                        "deadline_text": item.deadline_text,
                        "source_text": item.source_text,
                    }
                    for item in obligations
                ],
            }
            if runtime_document_id:
                finish_uploaded_document(runtime_document_id, text, len(chunks), len(candidates), chunks, candidates)
                runtime_document = get_document(runtime_document_id)
                if runtime_document:
                    graph_document = runtime_document
                    graph_proof = get_proof(runtime_document_id)
            await sync_uploaded_document(graph_document, graph_proof)
    except Exception as exc:
        logger.exception("Document processing failed for %s", document_id)
        if runtime_document_id:
            fail_uploaded_document(runtime_document_id, str(exc))
        try:
            async with async_session_maker() as session:
                document = await session.get(Document, UUID(document_id))
                if document:
                    document.processing_status = DocumentProcessingStatus.FAILED
                    document.metadata_json = {**(document.metadata_json or {}), "processing_stage": "failed", "error": str(exc)}
                    await session.commit()
        except Exception:
            logger.exception("Failed to persist FAILED processing status for %s", document_id)


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: Optional[AsyncSession] = Depends(get_db),
    current_user: User = Depends(require_role(UserRole.ANALYST)),
):
    if not settings.demo_mode_enabled:
        raise HTTPException(status_code=400, detail="Production uploads must use authenticated Firebase Storage.")
    filename = _safe_filename(file.filename)
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}:
        raise HTTPException(status_code=400, detail="Upload a PDF, DOCX, TXT, Markdown, or HTML document.")
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Documents must be smaller than 25 MB.")
    upload_dir = _get_writable_upload_dir()
    digest = hashlib.sha256(content).hexdigest()
    stored_path = upload_dir / f"{digest[:16]}_{filename}"
    stored_path.write_bytes(content)

    if db is None:
        runtime_document = add_uploaded_document(filename, str(stored_path), file.content_type, file_hash=digest)
        await _process_runtime_document(runtime_document["id"], content, filename)
        return get_document(runtime_document["id"]) or runtime_document

    try:
        document = Document(
            title=Path(filename).stem.replace("_", " "), filename=filename, file_path=str(stored_path), file_hash=digest,
            document_type=_document_type(filename), status=DocumentStatus.ACTIVE,
            processing_status=DocumentProcessingStatus.PROCESSING, source_connector="MANUAL_UPLOAD",
            company_id=current_user.company_id if current_user else None,
            metadata_json={"source_type": "MANUAL_UPLOAD", "processing_stage": "processing", "content_type": file.content_type},
        )
        db.add(document)
        await db.commit()
        await db.refresh(document)
        runtime_document = add_uploaded_document(filename, str(stored_path), file.content_type, str(document.id), digest)
        await _process_database_document(str(document.id), content, filename, str(document.id))
        await db.refresh(document)
        return document
    except Exception as exc:
        logger.exception("Demo upload persistence failed")
        await db.rollback()
        if not settings.demo_mode_enabled:
            raise HTTPException(status_code=503, detail="Could not persist uploaded document metadata.") from exc
        runtime_document = add_uploaded_document(filename, str(stored_path), file.content_type, file_hash=digest)
        await _process_runtime_document(runtime_document["id"], content, filename)
        return get_document(runtime_document["id"]) or runtime_document


@router.post("/upload/storage", response_model=DocumentResponse)
async def upload_document_from_storage(
    payload: StorageDocumentUpload,
    token: str | None = Depends(oauth2_scheme),
    db: Optional[AsyncSession] = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user),
):
    if not token:
        raise HTTPException(status_code=401, detail="A Firebase ID token is required.")
    if db is None or async_session_maker is None:
        raise HTTPException(status_code=503, detail="PostgreSQL is required to register production documents.")
    try:
        claims = verify_firebase_id_token(token)
    except Exception as exc:
        logger.info("Rejected invalid Firebase upload token: %s", exc)
        raise HTTPException(status_code=401, detail="Firebase ID token could not be verified.") from exc

    filename = _safe_filename(payload.filename)
    if Path(filename).suffix.lower() not in {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}:
        raise HTTPException(status_code=400, detail="Upload a PDF, DOCX, TXT, Markdown, or HTML document.")
    try:
        content = await asyncio.to_thread(download_document_from_storage, payload.storage_path, claims["uid"])
    except Exception as exc:
        logger.warning("Could not retrieve Firebase document for uid %s: %s", claims.get("uid"), exc)
        raise HTTPException(status_code=400, detail=f"Could not retrieve uploaded document: {exc}") from exc
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Documents must be smaller than 25 MB.")

    digest = hashlib.sha256(content).hexdigest()
    bucket_name = settings.FIREBASE_STORAGE_BUCKET
    document = Document(
        title=Path(filename).stem.replace("_", " "), filename=filename,
        file_path=f"gs://{bucket_name}/{payload.storage_path}", file_hash=digest,
        document_type=_document_type(filename), status=DocumentStatus.ACTIVE,
        processing_status=DocumentProcessingStatus.PROCESSING, source_connector="FIREBASE_STORAGE",
        company_id=current_user.company_id if current_user else None,
        metadata_json={
            "source_type": "FIREBASE_STORAGE", "storage_path": payload.storage_path,
            "processing_stage": "processing", "content_type": payload.content_type,
        },
    )
    try:
        db.add(document)
        await db.commit()
        await db.refresh(document)
    except Exception as exc:
        await db.rollback()
        logger.exception("Could not persist Firebase document metadata")
        raise HTTPException(status_code=503, detail="Could not persist document metadata in PostgreSQL.") from exc

    await _process_database_document(str(document.id), content, filename)
    await db.refresh(document)
    return document


async def _process_runtime_document(document_id: str, content: bytes, filename: str) -> None:
    try:
        text = extract_text(content, filename)
        chunks = chunk_text(text)
        obligations = extract_obligation_candidates(text)
        finish_uploaded_document(document_id, text, len(chunks), len(obligations), chunks, obligations)
        document = get_document(document_id)
        if document:
            await sync_uploaded_document(document, get_proof(document_id))
    except Exception as exc:
        logger.exception("Demo document processing failed for %s", document_id)
        fail_uploaded_document(document_id, str(exc))


@router.post("/scan", response_model=dict)
async def scan_documents(_user: User = Depends(require_role(UserRole.ANALYST))):
    return {"status": "Scan initiated", "source": "MANUAL_UPLOAD", "message": "Upload mode is active for this workspace."}


@router.get("/{id}/chunks", response_model=list[DocumentChunkResponse])
async def get_document_chunks(id: str, db: Optional[AsyncSession] = Depends(get_db), _user: User = Depends(get_current_user)):
    if db is None:
        return []
    try:
        doc_uuid = UUID(id)
        result = await db.execute(select(DocumentChunk).where(DocumentChunk.document_id == doc_uuid).order_by(DocumentChunk.chunk_index))
        return list(result.scalars().all())
    except Exception:
        return []


@router.get("/{id}/obligations", response_model=list[ObligationResponse])
async def get_document_obligations(id: str, db: Optional[AsyncSession] = Depends(get_db), _user: User = Depends(get_current_user)):
    if db is None:
        return []
    try:
        doc_uuid = UUID(id)
        result = await db.execute(select(Obligation).where(Obligation.document_id == doc_uuid))
        return list(result.scalars().all())
    except Exception:
        return []
