from __future__ import annotations
import os, re, uuid, logging
from datetime import datetime
from pathlib import Path
import httpx
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from app.core.config import settings
from app.core.db import get_db
from app.core.models import User, Document, Clause, Chunk, Obligation, Finding, ChatMessage, GraphEdge
from app.core.security import hash_password, verify_password, issue_token, current_user
from app.core.document_engine import extract_document, classify_document, segment_document, make_chunks, extract_provisions, extract_entities, sha256
from app.core.analysis import retrieve, cross_document_analysis
from app.core.graph import sync_workspace, graph_snapshot

log = logging.getLogger(__name__)
router = APIRouter()

class LoginBody(BaseModel):
    email: str
    password: str
class ChatBody(BaseModel):
    message: str = Field(min_length=2, max_length=6000)
    document_id: str | None = None

@router.post("/auth/login")
def login(body: LoginBody, db: Session = Depends(get_db)):
    user = db.query(User).filter(func.lower(User.email) == body.email.lower().strip()).first()
    if not user or not user.active or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Incorrect email or password")
    return {"access_token": issue_token(user), "token_type": "bearer", "user": {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role}}

@router.get("/auth/me")
def me(user: User = Depends(current_user)):
    return {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role}

@router.get("/system/status")
def system_status(db: Session = Depends(get_db), user: User = Depends(current_user)):
    from app.core.graph import driver
    neo4j_ok = driver() is not None
    return {"database": "connected", "graph": "connected" if neo4j_ok else "postgresql-fallback", "llm": "configured" if settings.LLM_API_KEY else "offline-evidence-mode", "external_ai_enabled": bool(settings.LLM_API_KEY)}

async def _save_upload(file: UploadFile, db: Session) -> dict:
    filename = Path(file.filename or "document").name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}:
        raise HTTPException(415, f"Unsupported format for {filename}. Use PDF, DOCX, TXT, MD or HTML.")
    data = await file.read()
    if not data: raise HTTPException(400, f"{filename} is empty")
    if len(data) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"{filename} exceeds the {settings.MAX_UPLOAD_MB} MB limit")
    digest = sha256(data)
    existing = db.query(Document).filter_by(sha256=digest).first()
    if existing:
        return {"id": existing.id, "filename": existing.filename, "title": existing.title, "status": existing.status, "duplicate": True}
    try:
        text, pages = extract_document(data, filename)
    except Exception as exc:
        raise HTTPException(422, f"Could not read {filename}: {exc}")
    if len(text.strip()) < 30:
        raise HTTPException(422, f"{filename} contains insufficient readable text")
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    doc_id = str(uuid.uuid4())
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", filename)[:180]
    file_path = str(Path(settings.UPLOAD_DIR) / f"{doc_id}_{safe_name}")
    Path(file_path).write_bytes(data)
    title = Path(filename).stem.replace("_", " ").replace("-", " ").strip().title()
    doc = Document(id=doc_id, filename=filename, title=title, document_type=classify_document(filename, text), sha256=digest, file_path=file_path, source_text=text, page_count=pages, status="PROCESSING", metadata_json={"format": suffix, "characters": len(text)})
    db.add(doc); db.flush()
    raw_clauses = segment_document(text)
    clause_rows = []
    for i, item in enumerate(raw_clauses):
        row = Clause(document_id=doc.id, clause_ref=item.get("clause_ref"), heading=item.get("heading"), body=item.get("body", "").strip(), page_number=item.get("page"), ordinal=i, clause_type=item.get("clause_type", "PROVISION"), start_char=item.get("start", 0), end_char=item.get("end", 0))
        db.add(row); clause_rows.append(row)
    db.flush()
    clause_by_ref = {c.clause_ref: c for c in clause_rows if c.clause_ref}
    for row in clause_rows:
        if row.clause_ref and "." in row.clause_ref:
            parent_ref = row.clause_ref.rsplit(".", 1)[0]
            if parent_ref in clause_by_ref: row.parent_clause_id = clause_by_ref[parent_ref].id
    for item in make_chunks(text):
        parent_clause = next((c for c in clause_rows if c.start_char <= item["start"] < max(c.end_char, c.start_char + 1)), None)
        db.add(Chunk(document_id=doc.id, clause_id=parent_clause.id if parent_clause else None, content=item["content"], page_number=item.get("page"), start_char=item["start"], end_char=item["end"], ordinal=item["ordinal"]))
    provisions = extract_provisions(raw_clauses)
    for p in provisions:
        ci = p.pop("clause_index", 0)
        p.pop("review_required", None)
        db.add(Obligation(document_id=doc.id, clause_id=clause_rows[ci].id if ci < len(clause_rows) else None, **p, review_required=True))
    doc.status = "PROCESSED"; doc.processed_at = datetime.utcnow()
    db.flush()
    entities = extract_entities(text)
    for entity in entities:
        edge = GraphEdge(source_id=f"doc:{doc.id}", source_type="Document", target_id=f"entity:{entity.lower()}", target_type="Entity", relation="MENTIONS", provenance="EXTRACTED_ENTITY", confidence=0.65, review_status="UNVERIFIED", metadata_json={"entity": entity})
        db.add(edge)
    cross_document_analysis(db, doc)
    db.commit()
    graph_synced = sync_workspace(db)
    return {"id": doc.id, "filename": doc.filename, "title": doc.title, "document_type": doc.document_type, "status": doc.status, "pages": pages, "clauses": len(clause_rows), "chunks": len(make_chunks(text)), "provisions": len(provisions), "entities": len(entities), "graph_synced": graph_synced, "duplicate": False}

@router.post("/documents/upload")
async def upload_documents(files: list[UploadFile] = File(...), db: Session = Depends(get_db), user: User = Depends(current_user)):
    if len(files) > 30: raise HTTPException(413, "Upload up to 30 files per batch")
    results, errors = [], []
    for file in files:
        try: results.append(await _save_upload(file, db))
        except HTTPException as exc: errors.append({"filename": file.filename, "error": exc.detail})
        except Exception as exc:
            db.rollback(); log.exception("Document processing failed for %s", file.filename)
            errors.append({"filename": file.filename, "error": str(exc)})
    return {"processed": len([x for x in results if not x.get("duplicate")]), "duplicates": len([x for x in results if x.get("duplicate")]), "documents": results, "errors": errors}

@router.get("/documents")
def list_documents(skip: int = 0, limit: int = 100, db: Session = Depends(get_db), user: User = Depends(current_user)):
    q = db.query(Document).order_by(desc(Document.created_at))
    total = q.count()
    rows = q.offset(skip).limit(min(limit, 200)).all()
    return {"items": [{"id": d.id, "filename": d.filename, "title": d.title, "document_type": d.document_type, "status": d.status, "page_count": d.page_count, "created_at": d.created_at.isoformat(), "clause_count": len(d.clauses), "provision_count": len(d.obligations)} for d in rows], "total": total}

@router.get("/documents/{document_id}")
def document_detail(document_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    d = db.get(Document, document_id)
    if not d: raise HTTPException(404, "Document not found")
    return {"id": d.id, "filename": d.filename, "title": d.title, "document_type": d.document_type, "status": d.status, "source_text": d.source_text, "page_count": d.page_count,
        "clauses": [{"id": c.id, "reference": c.clause_ref, "heading": c.heading, "text": c.body, "page": c.page_number, "type": c.clause_type, "parent_clause_id": c.parent_clause_id} for c in d.clauses],
        "provisions": [{"id": o.id, "modality": o.modality, "actor": o.actor, "action": o.action, "recipient": o.recipient, "trigger": o.trigger_text, "condition": o.condition_text, "exception": o.exception_text, "deadline": o.deadline_text, "deadline_date": o.deadline_date, "source_text": o.source_text, "confidence": o.confidence, "review_required": o.review_required} for o in d.obligations]}

@router.delete("/documents/{document_id}")
def delete_document(document_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    d = db.get(Document, document_id)
    if not d: raise HTTPException(404, "Document not found")
    path = d.file_path
    related_ids = [f"doc:{d.id}"] + [f"provision:{o.id}" for o in d.obligations] + [f"clause:{c.id}" for c in d.clauses]
    db.query(GraphEdge).filter((GraphEdge.source_id.in_(related_ids)) | (GraphEdge.target_id.in_(related_ids))).delete(synchronize_session=False)
    for finding in db.query(Finding).all():
        if d.id in (finding.document_ids or []): db.delete(finding)
    db.delete(d); db.commit()
    try: Path(path).unlink(missing_ok=True)
    except OSError: pass
    return {"deleted": True, "id": document_id}

@router.get("/dashboard/overview")
def dashboard(db: Session = Depends(get_db), user: User = Depends(current_user)):
    docs = db.query(Document).count(); provisions = db.query(Obligation).count(); findings = db.query(Finding).filter(Finding.status == "OPEN").count()
    pending = db.query(Obligation).filter(Obligation.review_required == True).count(); deadline_count = db.query(Obligation).filter(Obligation.deadline_text.isnot(None)).count()
    return {"kpis": {"total_documents": docs, "total_provisions": provisions, "open_findings": findings, "review_required": pending, "total_deadlines": deadline_count},
        "recent_documents": [{"id": d.id, "title": d.title, "filename": d.filename, "status": d.status, "created_at": d.created_at.isoformat()} for d in db.query(Document).order_by(desc(Document.created_at)).limit(5).all()],
        "recent_findings": [{"id": f.id, "title": f.title, "severity": f.severity, "status": f.status, "finding_type": f.finding_type} for f in db.query(Finding).order_by(desc(Finding.created_at)).limit(5).all()]}

@router.get("/deadlines")
def deadlines(db: Session = Depends(get_db), user: User = Depends(current_user)):
    rows = db.query(Obligation, Document, Clause).join(Document, Obligation.document_id == Document.id).outerjoin(Clause, Obligation.clause_id == Clause.id).filter(Obligation.deadline_text.isnot(None)).order_by(Document.title.asc()).all()
    return {"items": [{"id": o.id, "document_id": d.id, "document": d.title, "filename": d.filename, "section": (c.clause_ref or c.heading) if c else "Extracted provision", "actor": o.actor, "action": o.action, "deadline": o.deadline_text, "deadline_date": o.deadline_date, "source_text": o.source_text, "confidence": o.confidence, "review_required": o.review_required} for o, d, c in rows], "total": len(rows)}

@router.get("/findings")
def findings(db: Session = Depends(get_db), user: User = Depends(current_user)):
    return {"items": [{"id": f.id, "title": f.title, "description": f.description, "severity": f.severity, "status": f.status, "finding_type": f.finding_type, "document_ids": f.document_ids, "evidence": f.evidence, "confidence": f.confidence, "created_at": f.created_at.isoformat()} for f in db.query(Finding).order_by(desc(Finding.created_at)).all()], "total": db.query(Finding).count()}

@router.patch("/findings/{finding_id}")
def update_finding(finding_id: str, status: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    f = db.get(Finding, finding_id)
    if not f: raise HTTPException(404, "Finding not found")
    if status not in {"OPEN", "IN_REVIEW", "RESOLVED", "DISMISSED"}: raise HTTPException(400, "Invalid status")
    f.status = status; db.commit()
    return {"id": f.id, "status": f.status}

@router.get("/graph")
def graph(db: Session = Depends(get_db), user: User = Depends(current_user)):
    return graph_snapshot(db)

async def _llm_answer(question: str, evidence: list[dict]) -> str | None:
    if not settings.LLM_API_KEY.strip(): return None
    context = "\n\n".join(f"[{e['document']} | {e['section']} | page {e.get('page') or 'n/a'}]\n{e.get('title', '')}\n{e['excerpt']}" for e in evidence[:12])
    payload = {"model": settings.LLM_MODEL, "temperature": 0.1, "messages": [
        {"role": "system", "content": "You are TRACE, a document-grounded enterprise compliance assistant. Answer only from supplied evidence. Distinguish explicit text from inference, identify missing facts, do not invent laws or penalties, and cite sources by document and section. If evidence is insufficient, say so. This is not a substitute for legal counsel."},
        {"role": "user", "content": f"Question: {question}\n\nEvidence:\n{context}"}]}
    try:
        async with httpx.AsyncClient(timeout=settings.LLM_TIMEOUT_SECONDS) as client:
            r = await client.post(settings.LLM_BASE_URL.rstrip("/") + "/chat/completions", json=payload, headers={"Authorization": f"Bearer {settings.LLM_API_KEY}", "Content-Type": "application/json"})
            r.raise_for_status(); return r.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        log.exception("Configured LLM request failed; using local evidence synthesis")
        return None

def _offline_answer(question: str, evidence: list[dict]) -> str:
    if not evidence:
        return "I could not find supporting passages in the documents currently indexed. Upload the relevant agreement, policy or regulation, or try a more specific term. I will not infer an obligation without source evidence."
    q = question.lower()
    if any(k in q for k in ["conflict", "contradict", "inconsistent", "mismatch", "difference", "compare"]):
        relevant = [e for e in evidence if e.get("kind") == "provision"]
        if any(k in q for k in ["incident", "notification", "notify", "breach"]): relevant = [e for e in relevant if re.search(r"\b(incident|notify|notification|breach)\b", e.get("excerpt", ""), re.I)]
        elif any(k in q for k in ["retention", "retain", "logs"]): relevant = [e for e in relevant if re.search(r"\b(retain|retention|logs?)\b", e.get("excerpt", ""), re.I)]
        elif any(k in q for k in ["availability", "uptime", "service level"]): relevant = [e for e in relevant if re.search(r"\b(availability|uptime|service level)\b", e.get("excerpt", ""), re.I)]
        findings = [e for e in evidence if e.get("kind") == "finding"]
        graph_paths = [e for e in evidence if e.get("kind") == "graph_relationship"]
        if relevant or findings:
            answer = "I found related provisions and workspace analysis records. These are candidate relationships, not a final legal determination:\n\n"
            if findings:
                answer += "**Potential issues already flagged by TRACE**\n" + "\n".join(f"- {e.get('title')}: {e['excerpt']}" for e in findings[:5]) + "\n\n"
            answer += "**Source provisions**\n" + "\n\n".join(f"**{e['document']} — {e['section']}**\n> {e['excerpt']}" for e in relevant[:8])
            if graph_paths:
                answer += "\n\n**Relevant graph relationships**\n" + "\n".join(f"- {e['excerpt']} ({e.get('review_status', 'unverified')})" for e in graph_paths[:8])
            return answer + "\n\nCheck the parties, triggering event, scope, exceptions, precedence and effective versions before treating these as a conflict."
    if any(k in q for k in ["deadline", "how long", "within how", "time limit", "notice period"]):
        rows = [e for e in evidence if e.get("kind") == "provision" and e.get("deadline")]
        if any(k in q for k in ["notification", "notify", "incident", "breach"]):
            rows = [e for e in rows if re.match(r"\s*(notify|inform|report|provide notice)", e.get("action", ""), re.I)]
        if rows:
            answer = "I found the following time limits in the indexed source text:\n\n"
            for e in rows[:6]: answer += f"- **{e['deadline'] or 'Time limit in source'}** — {e['document']} ({e['section']}): “{e['excerpt'][:360]}”\n"
            return answer + "\nThese are source-stated time limits. Whether they apply to a particular event depends on the trigger, scope, exceptions and document precedence."
    answer = "Based on the most relevant passages retrieved from your documents:\n\n"
    for i, e in enumerate(evidence[:5], 1):
        answer += f"**{i}. {e['document']} — {e['section']}**\n> {e['excerpt'][:520]}\n\n"
    answer += "**Assessment limits:** This offline response is an evidence summary. It does not establish legal applicability, statutory penalties or a definitive interpretation where the source material is incomplete or ambiguous."
    return answer

@router.post("/copilot/message")
async def copilot(body: ChatBody, db: Session = Depends(get_db), user: User = Depends(current_user)):
    evidence, _ = retrieve(db, body.message, body.document_id)
    answer = await _llm_answer(body.message, evidence) if evidence else None
    provider = "configured-llm" if answer else "local-evidence-engine"
    if not answer: answer = _offline_answer(body.message, evidence)
    citations = [{"source_id": e["id"], "document": e["document"], "filename": e["filename"], "section": e["section"], "page": e.get("page"), "excerpt": e["excerpt"], "kind": e["kind"]} for e in evidence]
    db.add(ChatMessage(role="user", content=body.message, citations=[])); db.add(ChatMessage(role="assistant", content=answer, citations=citations)); db.commit()
    return {"response": answer, "citations": citations, "provider": provider, "evidence_count": len(citations), "graph_context_used": any(e.get("kind") == "graph_relationship" for e in evidence), "limitations": [] if provider == "configured-llm" else ["Offline evidence synthesis is not unrestricted natural-language reasoning.", "Legal applicability and consequences require source verification and qualified review."]}

@router.get("/copilot/history")
def chat_history(limit: int = 50, db: Session = Depends(get_db), user: User = Depends(current_user)):
    rows = db.query(ChatMessage).order_by(ChatMessage.created_at.desc()).limit(min(limit, 100)).all()
    return {"items": [{"id": m.id, "role": m.role, "content": m.content, "citations": m.citations, "created_at": m.created_at.isoformat()} for m in reversed(rows)]}

@router.get("/health")
def health(): return {"status": "ok", "service": "TRACE API"}
