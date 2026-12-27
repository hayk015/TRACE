"""Demo workspace state used when the hackathon has no company connector yet.

The runtime store keeps the product demonstrable even when PostgreSQL/Neo4j are
not running. When those services are available, uploaded documents are also
persisted there; this store supplies the seeded workspace and live UI events.
"""

from __future__ import annotations

import copy
import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from app.config import settings
from data.seed.it_demo_scenario import get_it_demo_documents, get_it_demo_proof_bundle, get_it_demo_document_details
from app.ingestion import chunk_text

NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://trace.local/demo-workspace")
DEMO_FINDING_UUID = "11111111-2222-3333-4444-555555555555"


def stable_id(value: str) -> str:
    return str(uuid.uuid5(NAMESPACE, value))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _document(item: dict[str, Any]) -> dict[str, Any]:
    doc_id = stable_id(item["id"])
    return {
        "id": doc_id,
        "reference": item["id"],
        "title": item["title"],
        "filename": item["filename"],
        "document_type": item["document_type"],
        "status": item.get("status", "ACTIVE"),
        "processing_status": "READY",
        "parties": item.get("parties", []),
        "jurisdictions": ["India"] if "REG" in item["id"] or "POL" in item["id"] else ["India", "USA"],
        "effective_date": item.get("effective_date"),
        "expiry_date": None,
        "file_path": f"demo://documents/{item['filename']}",
        "file_hash": stable_id(item["filename"]).replace("-", "")[:64],
        "source_connector": "DEMO_WORKSPACE",
        "created_at": "2025-01-15T09:00:00+00:00",
        "updated_at": "2025-01-15T09:00:00+00:00",
        "metadata_json": {
            "source_type": "SEEDED_DEMO",
            "processing_stage": "ready",
            "authority": "CERT-In" if "REG-01" in item["id"] else None,
        },
    }


DEMO_DOCUMENTS: list[dict[str, Any]] = [_document(item) for item in get_it_demo_documents()]
UPLOADED_DOCUMENTS: dict[str, dict[str, Any]] = {}
UPLOADED_PROOFS: dict[str, dict[str, Any]] = {}
UPLOADED_CHUNKS: dict[str, list[dict[str, Any]]] = {}
UPLOADED_OBLIGATIONS: dict[str, list[dict[str, Any]]] = {}
UPLOADED_TEXTS: dict[str, str] = {}
ACTIVITY: list[dict[str, Any]] = []
STATUS_OVERRIDES: dict[str, str] = {}


def _init_demo_document_stores():
    chunks_map: dict[str, list[dict[str, Any]]] = {}
    obligations_map: dict[str, list[dict[str, Any]]] = {}
    texts_map: dict[str, str] = {}
    details = get_it_demo_document_details()
    for doc in DEMO_DOCUMENTS:
        doc_ref = doc.get("reference")
        doc_id = doc["id"]
        detail = details.get(doc_ref) or details.get(doc.get("filename"))
        if detail:
            text = detail.get("text", "")
            chunks = chunk_text(text, max_chars=1000)
            obligations = detail.get("obligations", [])
            chunks_map[doc_id] = chunks
            chunks_map[doc_ref] = chunks
            obligations_map[doc_id] = obligations
            obligations_map[doc_ref] = obligations
            texts_map[doc_id] = text
            texts_map[doc_ref] = text
            if doc.get("filename"):
                texts_map[doc["filename"]] = text
    return chunks_map, obligations_map, texts_map


DEMO_CHUNKS, DEMO_OBLIGATIONS, DEMO_TEXTS = _init_demo_document_stores()


def _summary(reference: str, title: str, description: str, priority: str, confidence: float, risk: float,
             systems: list[str], finding_id: str | None = None) -> dict[str, Any]:
    resolved_id = finding_id or (
        DEMO_FINDING_UUID if reference == "FIND-1024" else stable_id(f"finding:{reference}")
    )
    return {
        "id": resolved_id,
        "reference": reference,
        "finding_type": "CONFLICT" if priority in {"CRITICAL", "HIGH"} else "GAP",
        "title": title,
        "description": description,
        "status": "DETECTED",
        "legal_domain": "CYBERSECURITY" if "security" in title.lower() or "incident" in title.lower() else "DATA_PROTECTION",
        "applicable_it_requirement": "CERT-In Cyber Security Directions 2022 / DPDP Act 2023",
        "conflict_confidence": confidence,
        "risk_score": risk,
        "priority": priority,
        "priority_reason": "Generated from source evidence and deterministic deadline comparison.",
        "affected_document_count": 2,
        "affected_systems": systems,
        "affected_customers_count": 14 if priority == "CRITICAL" else 4,
        "created_at": "2025-01-15T09:15:00+00:00",
        "resolved_at": None,
    }


DEMO_FINDINGS: list[dict[str, Any]] = [
    _summary(
        "FIND-1024",
        "Breach Notification Mismatch: CloudHost Agreement vs CERT-In",
        "CloudHost permits a 72-hour vendor notice while CERT-In requires reporting within 6 hours.",
        "CRITICAL", 94, 88, ["prod-db-cluster-01", "payments-webhook-receiver"]
    ),
    _summary(
        "FIND-1025",
        "Cross-Border Data Transfer Gap under DPDP Act 2023",
        "Customer data processing terms do not clearly document the applicable transfer safeguards.",
        "HIGH", 89, 76, ["auth-token-service"]
    ),
    _summary(
        "FIND-1026",
        "SLA Disparity: Upstream Cloud vs Customer SLA",
        "The upstream service commitment is lower than the customer-facing availability promise.",
        "HIGH", 91, 72, ["prod-db-cluster-01"]
    ),
    _summary(
        "FIND-1027",
        "180-Day System Log Archival Gap on Staging VPC",
        "The retention policy evidence does not cover the staging environment.",
        "MEDIUM", 86, 64, ["staging-vpc-ap-south-1"]
    ),
]


def _graph_seed() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def add_node(node_id: str, label: str, node_type: str, details: str = "", reference: str | None = None) -> None:
        node = {"id": node_id, "label": label, "type": node_type, "details": details}
        if reference:
            node["reference"] = reference
        nodes.append(node)

    def add_edge(source: str, target: str, label: str) -> None:
        edges.append({"id": f"edge:{source}:{target}:{label}", "source": source, "target": target, "label": label})

    for doc in DEMO_DOCUMENTS:
        node_id = f"doc:{doc['id']}"
        add_node(node_id, doc["title"], "document", f"{doc['document_type']} • {doc['source_connector']}")

    add_node("reg:certin", "CERT-In Cyber Security Directions 2022", "regulation", "India • Active • 6-hour incident reporting")
    add_node("reg:dpdp", "Digital Personal Data Protection Act, 2023", "regulation", "India • Data protection")
    add_node("reg:trai", "TRAI Telecom Cybersecurity Guidance", "regulation", "India • Monitoring source")
    add_node("reg:dpbi", "DPBI Compliance Requirements", "regulation", "India • Monitoring source")
    add_node("obl:6h", "Report cyber incident within 6 hours", "obligation", "CERT-In Direction 5(1)")
    add_node("obl:180d", "Retain system logs for 180 days", "obligation", "CERT-In Direction 5(2)")
    add_node("obl:2h", "Escalate Tier-1 anomaly within 2 hours", "obligation", "Internal incident response policy")
    add_node("sys:prod", "prod-db-cluster-01", "system", "AWS ap-south-1 • Tier 1")
    add_node("sys:auth", "auth-token-service", "system", "Identity and access")
    add_node("sys:staging", "staging-vpc-ap-south-1", "system", "Staging environment")
    add_node("vendor:cloudhost", "CloudHost Global Infrastructure", "vendor", "Critical infrastructure provider")

    add_edge("reg:certin", "obl:6h", "requires")
    add_edge("reg:certin", "obl:180d", "requires")
    add_edge("doc:" + stable_id("DOC-VENDOR-01"), "obl:6h", "conflicts_with")
    add_edge("doc:" + stable_id("DOC-VENDOR-01"), "vendor:cloudhost", "signed_with")
    add_edge("doc:" + stable_id("DOC-VENDOR-01"), "sys:prod", "affects")
    add_edge("doc:" + stable_id("DOC-POL-04"), "obl:2h", "contains")
    add_edge("doc:" + stable_id("DOC-POL-03"), "obl:180d", "implements")
    add_edge("doc:" + stable_id("DOC-REG-01"), "reg:certin", "is_source_for")
    add_edge("doc:" + stable_id("DOC-REG-02"), "reg:dpdp", "is_source_for")
    add_edge("doc:" + stable_id("DOC-VENDOR-01"), "finding:FIND-1024", "creates_conflict")
    add_edge("reg:certin", "finding:FIND-1024", "drives")
    add_edge("sys:prod", "finding:FIND-1024", "is_affected_by")
    for finding in DEMO_FINDINGS[1:]:
        add_node(f"finding:{finding['reference']}", finding["title"], "finding", f"{finding['priority']} • Risk {finding['risk_score']}/100", finding["reference"])
    add_node("finding:FIND-1024", DEMO_FINDINGS[0]["title"], "finding", "CRITICAL • Risk 88/100", "FIND-1024")
    add_edge("reg:dpdp", "finding:FIND-1025", "drives")
    add_edge("doc:" + stable_id("DOC-DPA-01"), "finding:FIND-1025", "creates_gap")
    add_edge("doc:" + stable_id("DOC-SLA-01"), "finding:FIND-1026", "creates_conflict")
    add_edge("doc:" + stable_id("DOC-POL-03"), "finding:FIND-1027", "creates_gap")
    return nodes, edges


GRAPH_NODES, GRAPH_EDGES = _graph_seed()


def list_documents() -> list[dict[str, Any]]:
    baseline = DEMO_DOCUMENTS if settings.demo_mode_enabled else []
    return copy.deepcopy(baseline + list(UPLOADED_DOCUMENTS.values()))


def list_findings() -> list[dict[str, Any]]:
    baseline = DEMO_FINDINGS if settings.demo_mode_enabled else []
    items = copy.deepcopy(baseline + [item["summary"] for item in UPLOADED_PROOFS.values()])
    for item in items:
        item["status"] = STATUS_OVERRIDES.get(item.get("reference", ""), item["status"])
    return items


def get_document(document_id: str) -> dict[str, Any] | None:
    return next((copy.deepcopy(item) for item in list_documents() if item["id"] == document_id or item.get("reference") == document_id or item.get("filename") == document_id), None)


def get_document_text(document_id: str) -> str | None:
    """Retrieve full text of a document by ID, reference, or filename."""
    if document_id in UPLOADED_TEXTS:
        return UPLOADED_TEXTS[document_id]
    if document_id in DEMO_TEXTS:
        return DEMO_TEXTS[document_id]
    doc = get_document(document_id)
    if doc:
        for candidate in (doc.get("id"), doc.get("reference"), doc.get("filename")):
            if candidate and candidate in UPLOADED_TEXTS:
                return UPLOADED_TEXTS[candidate]
            if candidate and candidate in DEMO_TEXTS:
                return DEMO_TEXTS[candidate]
    return None


def get_document_chunks(document_id: str) -> list[dict[str, Any]]:
    """Retrieve indexed chunks for a document."""
    if document_id in UPLOADED_CHUNKS:
        return copy.deepcopy(UPLOADED_CHUNKS[document_id])
    if document_id in DEMO_CHUNKS:
        return copy.deepcopy(DEMO_CHUNKS[document_id])
    doc = get_document(document_id)
    if doc:
        for candidate in (doc.get("id"), doc.get("reference"), doc.get("filename")):
            if candidate and candidate in UPLOADED_CHUNKS:
                return copy.deepcopy(UPLOADED_CHUNKS[candidate])
            if candidate and candidate in DEMO_CHUNKS:
                return copy.deepcopy(DEMO_CHUNKS[candidate])
    return []


def get_document_obligations(document_id: str) -> list[dict[str, Any]]:
    """Retrieve normalized obligations for a document."""
    if document_id in UPLOADED_OBLIGATIONS:
        return copy.deepcopy(UPLOADED_OBLIGATIONS[document_id])
    if document_id in DEMO_OBLIGATIONS:
        return copy.deepcopy(DEMO_OBLIGATIONS[document_id])
    doc = get_document(document_id)
    if doc:
        for candidate in (doc.get("id"), doc.get("reference"), doc.get("filename")):
            if candidate and candidate in UPLOADED_OBLIGATIONS:
                return copy.deepcopy(UPLOADED_OBLIGATIONS[candidate])
            if candidate and candidate in DEMO_OBLIGATIONS:
                return copy.deepcopy(DEMO_OBLIGATIONS[candidate])
    return []


def get_proof(finding_id: str) -> dict[str, Any] | None:
    if settings.demo_mode_enabled and finding_id in {"FIND-1024", DEMO_FINDING_UUID}:
        proof = copy.deepcopy(get_it_demo_proof_bundle())
        proof["id"] = finding_id
        proof["status"] = STATUS_OVERRIDES.get("FIND-1024", proof["status"])
        return proof
    if settings.demo_mode_enabled:
        for item in DEMO_FINDINGS:
            if finding_id in {item.get("id"), item.get("reference")}:
                proof = copy.deepcopy(get_it_demo_proof_bundle())
                proof["id"] = item["id"]
                proof["reference"] = item["reference"]
                proof["title"] = item["title"]
                proof["description"] = item["description"]
                proof["priority"] = item["priority"]
                proof["risk_score"] = item["risk_score"]
                proof["conflict_confidence"] = item["conflict_confidence"]
                proof["status"] = STATUS_OVERRIDES.get(item["reference"], item["status"])
                return proof
    for document_id, item in UPLOADED_PROOFS.items():
        if finding_id in {document_id, item["summary"]["id"], item["summary"]["reference"]}:
            proof = copy.deepcopy(item["proof"])
            proof["status"] = STATUS_OVERRIDES.get(item["summary"]["reference"], proof["status"])
            return proof
    return None


def add_activity(event_type: str, title: str, description: str, severity: str = "INFO") -> None:
    ACTIVITY.insert(0, {
        "id": stable_id(f"activity:{event_type}:{title}:{now_iso()}"),
        "event_type": event_type,
        "title": title,
        "description": description,
        "timestamp": "Just now",
        "severity": severity,
    })
    del ACTIVITY[20:]


def add_uploaded_document(
    filename: str,
    file_path: str,
    content_type: str | None = None,
    document_id: str | None = None,
    file_hash: str | None = None,
) -> dict[str, Any]:
    doc_id = document_id or stable_id(f"upload:{filename}:{now_iso()}")
    doc = {
        "id": doc_id,
        "reference": f"UPLOAD-{doc_id[:8].upper()}",
        "title": filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " "),
        "filename": filename,
        "document_type": "REGULATION" if any(word in filename.lower() for word in ("cert", "trai", "dpdp", "regulation", "law")) else "OTHER",
        "status": "ACTIVE",
        "processing_status": "PROCESSING",
        "parties": [],
        "jurisdictions": ["India"],
        "effective_date": None,
        "expiry_date": None,
        "file_path": file_path,
        "file_hash": file_hash or stable_id(f"hash:{doc_id}").replace("-", "")[:64],
        "source_connector": "MANUAL_UPLOAD",
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "metadata_json": {"source_type": "MANUAL_UPLOAD", "processing_stage": "queued", "content_type": content_type},
    }
    UPLOADED_DOCUMENTS[doc_id] = doc
    add_activity("DOCUMENT_INGESTED", "Document upload received", f"{filename} is queued for extraction.", "INFO")
    return copy.deepcopy(doc)


def finish_uploaded_document(
    document_id: str,
    text: str,
    chunk_count: int,
    obligation_count: int,
    chunks: list[dict[str, Any]] | None = None,
    obligations: list[dict[str, Any]] | None = None,
) -> None:
    doc = UPLOADED_DOCUMENTS.get(document_id)
    if not doc:
        return
    doc["processing_status"] = "READY"
    doc["updated_at"] = now_iso()
    doc["metadata_json"] = {
        **(doc.get("metadata_json") or {}),
        "processing_stage": "ready",
        "chunks_created": chunk_count,
        "obligations_extracted": obligation_count,
        "last_analyzed_at": now_iso(),
    }
    UPLOADED_CHUNKS[document_id] = copy.deepcopy(chunks or [])
    UPLOADED_OBLIGATIONS[document_id] = copy.deepcopy(obligations or [])
    UPLOADED_TEXTS[document_id] = text
    if doc.get("filename"):
        UPLOADED_TEXTS[doc["filename"]] = text
    lower = f"{doc['filename']} {text}".lower()
    relevant = any(word in lower for word in ("incident", "breach", "security", "notify", "personal data", "retention", "six hours", "72 hours"))
    reference = f"FIND-{1028 + len(UPLOADED_PROOFS)}"
    finding_uuid = stable_id(f"finding:{document_id}")
    priority = "HIGH" if relevant else "MEDIUM"
    confidence = 82.0 if relevant else 68.0
    risk = 71.0 if relevant else 52.0
    excerpt = re.sub(r"\s+", " ", text).strip()[:420] or f"TRACE analyzed {doc['filename']} and found {obligation_count} obligation candidates."
    summary = _summary(reference, f"Review required: {doc['title']}",
                       f"TRACE extracted {obligation_count} obligation(s) from {doc['filename']} and created an evidence-backed review item.",
                       priority, confidence, risk, ["uploaded-document-scope"], finding_uuid)
    summary["affected_document_count"] = 1
    proof = {
        "id": finding_uuid,
        "obligations": copy.deepcopy(obligations or []),
        **{key: value for key, value in summary.items() if key not in {"id", "reference"}},
        "evidence": [{
            "id": stable_id(f"evidence:{finding_uuid}"),
            "evidence_type": "DOCUMENT_TEXT",
            "content": excerpt,
            "source_document_id": document_id,
            "source_page": 1,
            "source_section": "Extracted source text",
            "confidence": confidence / 100,
        }],
        "reasoning_traces": [{
            "id": stable_id(f"reasoning:{finding_uuid}"), "step_number": 1, "step_type": "OBSERVATION",
            "description": f"The uploaded document contains {obligation_count} obligation candidate(s) and {chunk_count} searchable text chunk(s).",
            "agent_name": "TRACE Ingestion Agent",
        }],
        "verification_results": [{
            "id": stable_id(f"verification:{finding_uuid}"), "verification_type": "TEXTUAL_EXISTENCE",
            "claim": "Does the uploaded document contain extractable source text?", "result": "SUPPORTED", "confidence": confidence / 100,
        }],
        "conflict": {
            "id": stable_id(f"conflict:{finding_uuid}"), "conflict_type": "DOCUMENT_VS_REQUIREMENT",
            "evidence_strength": confidence, "applicability_confidence": 72.0,
            "semantic_incompatibility": 65.0 if relevant else 40.0, "verification_confidence": confidence,
            "source_text_a": excerpt, "source_text_b": "TRACE flagged this source for analyst review against the active regulatory profile.",
        },
        "risk_assessment": {
            "id": stable_id(f"risk:{finding_uuid}"), "overall_score": risk, "risk_level": priority,
            "cybersecurity_impact": risk, "data_privacy_impact": risk - 3, "legal_impact": risk,
            "financial_exposure": risk - 8, "operational_impact": risk - 4, "contractual_impact": risk - 6,
            "deadline_urgency": risk - 2, "affected_systems_score": 45.0, "affected_customers_score": 35.0,
            "document_scope_score": 35.0, "evidence_confidence": confidence,
            "explanation": "Score is calculated from evidence confidence, source relevance, and operational scope.",
        },
        "authority_mechanism": {
            "id": stable_id(f"authority:{finding_uuid}"), "authority_name": "TRACE Regulatory Profile",
            "jurisdiction": "India", "reporting_channel": "Requires analyst confirmation",
            "statutory_deadline_hours": None, "procedural_rules": "Validate the applicable authority before taking action.",
        },
        "actions": [{
            "id": stable_id(f"action:{finding_uuid}"), "action_type": "REVIEW_CONTRACT_CLAUSE",
            "description": "Review extracted obligations against the active regulatory source set.",
            "reason": "Human review is required before treating an AI-assisted extraction as a legal conclusion.",
            "affected_documents": [doc["filename"]], "status": "SUGGESTED",
        }],
    }
    UPLOADED_PROOFS[document_id] = {"summary": summary, "proof": proof}
    graph_node = f"doc:{document_id}"
    GRAPH_NODES.append({"id": graph_node, "label": doc["title"], "type": "document", "details": "Manual Upload • Ready"})
    finding_node = f"finding:{reference}"
    GRAPH_NODES.append({"id": finding_node, "label": summary["title"], "type": "finding", "reference": reference, "details": f"{priority} • Risk {risk}/100"})
    GRAPH_EDGES.extend([
        {"id": f"edge:{graph_node}:uploaded", "source": graph_node, "target": "reg:certin", "label": "reviewed_against"},
        {"id": f"edge:{graph_node}:{finding_node}", "source": graph_node, "target": finding_node, "label": "creates_finding"},
    ])
    add_activity("FINDING_CREATED", f"{reference} created", f"Evidence extracted from {doc['filename']} is ready for review.", "HIGH" if relevant else "MEDIUM")


def fail_uploaded_document(document_id: str, error: str) -> None:
    """Keep the demo workspace truthful when asynchronous extraction fails."""
    doc = UPLOADED_DOCUMENTS.get(document_id)
    if not doc:
        return
    doc["processing_status"] = "FAILED"
    doc["updated_at"] = now_iso()
    doc["metadata_json"] = {
        **(doc.get("metadata_json") or {}),
        "processing_stage": "failed",
        "error": error[:500],
    }
    add_activity("DOCUMENT_PROCESSING_FAILED", "Document processing failed", f"{doc['filename']} could not be analyzed: {error[:180]}", "HIGH")


def get_graph() -> dict[str, Any]:
    if settings.demo_mode_enabled:
        nodes, edges = GRAPH_NODES, GRAPH_EDGES
    else:
        document_ids = {f"doc:{document_id}" for document_id in UPLOADED_DOCUMENTS}
        finding_ids = {f"finding:{item['summary']['reference']}" for item in UPLOADED_PROOFS.values()}
        visible_ids = document_ids | finding_ids | {"reg:certin"}
        nodes = [node for node in GRAPH_NODES if node["id"] in visible_ids]
        edges = [edge for edge in GRAPH_EDGES if edge["source"] in visible_ids and edge["target"] in visible_ids]
    return {"nodes": copy.deepcopy(nodes), "edges": copy.deepcopy(edges), "updated_at": now_iso(), "source": "TRACE workspace"}


PRIORITY_RISK_FALLBACKS: dict[str, float] = {
    "CRITICAL": 85.0,
    "HIGH": 70.0,
    "MEDIUM": 50.0,
    "LOW": 25.0,
}
INACTIVE_FINDING_STATUSES = {"RESOLVED", "DISMISSED"}


def _extract_attr(item: Any, key: str) -> Any:
    value = item.get(key) if isinstance(item, dict) else getattr(item, key, None)
    return value.value if hasattr(value, "value") else value


def calculate_compliance_score(
    findings: list[Any] | tuple[Any, ...] | None,
    total_documents: int | None = None,
) -> float:
    """Calculate a defensible 0-100 overall compliance score from active findings.

    Uses ``clamp(100 - sum(active_risk_scores) / max(total_documents, len(active_findings)), 0, 100)``.
    Resolved and dismissed findings are excluded. Missing or non-finite risk
    scores fall back to priority midpoints aligned with ITRiskEngine thresholds.
    """
    if not findings:
        return 100.0

    active_scores: list[float] = []
    for item in findings:
        if item is None:
            continue
        status_raw = _extract_attr(item, "status")
        status = str(status_raw).upper() if status_raw is not None else ""
        if status in INACTIVE_FINDING_STATUSES:
            continue

        priority_raw = _extract_attr(item, "priority")
        priority = str(priority_raw).upper() if priority_raw is not None else ""

        raw_risk = _extract_attr(item, "risk_score")
        risk_value: float | None = None
        if raw_risk is not None and not isinstance(raw_risk, bool):
            try:
                candidate = float(raw_risk)
                if math.isfinite(candidate):
                    risk_value = max(0.0, min(100.0, candidate))
            except (TypeError, ValueError):
                risk_value = None

        if risk_value is None:
            risk_value = PRIORITY_RISK_FALLBACKS.get(priority, 0.0)

        active_scores.append(risk_value)

    if not active_scores:
        return 100.0

    try:
        doc_count = (
            int(total_documents)
            if total_documents is not None and not isinstance(total_documents, bool)
            else 0
        )
    except (TypeError, ValueError):
        doc_count = 0
    if doc_count < 0:
        doc_count = 0

    denominator = max(doc_count, len(active_scores))
    score = 100.0 - (sum(active_scores) / denominator)
    if not math.isfinite(score):
        return 100.0
    return round(max(0.0, min(100.0, score)), 1)


def get_overview() -> dict[str, Any]:
    findings = list_findings()
    documents = list_documents()
    if not settings.demo_mode_enabled:
        total_documents = len(documents)
        priorities = {priority: sum(1 for item in findings if item["priority"] == priority) for priority in ("CRITICAL", "HIGH", "MEDIUM", "LOW")}
        return {
            "kpis": {
                "total_documents": total_documents,
                "total_obligations": sum(int((item.get("metadata_json") or {}).get("obligations_extracted", 0)) for item in documents),
                "total_conflicts": sum(1 for item in findings if item.get("finding_type") == "CONFLICT"),
                "high_risk_count": priorities["CRITICAL"] + priorities["HIGH"],
                "overall_compliance_score": calculate_compliance_score(findings, total_documents),
                "regulatory_changes_count": 0,
                "affected_contracts_count": 0,
            },
            "compliance_areas": {"Cybersecurity": 0, "Data Protection": 0, "Contracts": 0, "Vendor Compliance": 0, "IT Policies": 0, "Regulatory Changes": 0},
            "risk_distribution": priorities,
            "conflict_overview": {"CONTRACT_VS_POLICY": 0, "CONTRACT_VS_REGULATION": 0, "POLICY_VS_REGULATION": 0, "CONTRACT_VS_CONTRACT": 0},
            "priority_findings": findings[:6],
            "recent_activity": copy.deepcopy(ACTIVITY[:8]),
            "updated_at": now_iso(),
        }
    dynamic_count = len(UPLOADED_PROOFS)
    total_documents = len(DEMO_DOCUMENTS) + len(UPLOADED_DOCUMENTS)
    return {
        "kpis": {
            "total_documents": total_documents,
            "total_obligations": 48 + sum(int(item.get("metadata_json", {}).get("obligations_extracted", 1)) for item in UPLOADED_DOCUMENTS.values()),
            "total_conflicts": 6 + dynamic_count,
            "high_risk_count": 2 + sum(1 for item in findings if item["reference"] not in {f["reference"] for f in DEMO_FINDINGS} and item["priority"] in {"CRITICAL", "HIGH"}),
            "overall_compliance_score": calculate_compliance_score(findings, total_documents),
            "regulatory_changes_count": 3,
            "affected_contracts_count": 14 + dynamic_count,
        },
        "compliance_areas": {
            "Cybersecurity": 18 + dynamic_count,
            "Data Protection": 14 + dynamic_count,
            "Contracts": 22,
            "Vendor Compliance": 9,
            "IT Policies": 16,
            "Regulatory Changes": 5,
        },
        "risk_distribution": {
            "CRITICAL": 2,
            "HIGH": 4 + sum(1 for item in findings if item["reference"] not in {f["reference"] for f in DEMO_FINDINGS} and item["priority"] == "HIGH"),
            "MEDIUM": 8 + sum(1 for item in findings if item["reference"] not in {f["reference"] for f in DEMO_FINDINGS} and item["priority"] == "MEDIUM"),
            "LOW": 12,
        },
        "conflict_overview": {"CONTRACT_VS_POLICY": 3, "CONTRACT_VS_REGULATION": 2 + dynamic_count, "POLICY_VS_REGULATION": 1, "CONTRACT_VS_CONTRACT": 1},
        "priority_findings": findings[:6],
        "recent_activity": copy.deepcopy(ACTIVITY) + [
            {"id": 1, "event_type": "REGULATORY_CHANGE", "title": "Regulatory source set loaded", "description": "CERT-In, DPDP, TRAI, and DPBI monitoring profiles are available in the demo workspace.", "timestamp": "12 mins ago", "severity": "INFO"},
            {"id": 2, "event_type": "CONFLICT_DETECTED", "title": "Critical breach notification conflict", "description": "FIND-1024 connects CloudHost Agreement to the CERT-In six-hour obligation.", "timestamp": "34 mins ago", "severity": "CRITICAL"},
        ][:8],
        "updated_at": now_iso(),
    }


def reset_runtime() -> None:
    UPLOADED_DOCUMENTS.clear()
    UPLOADED_PROOFS.clear()
    UPLOADED_CHUNKS.clear()
    UPLOADED_OBLIGATIONS.clear()
    ACTIVITY.clear()
    STATUS_OVERRIDES.clear()
    GRAPH_NODES.clear()
    GRAPH_EDGES.clear()
    nodes, edges = _graph_seed() if settings.demo_mode_enabled else ([], [])
    GRAPH_NODES.extend(nodes)
    GRAPH_EDGES.extend(edges)


def update_runtime_finding_status(finding_id: str, status: str) -> dict[str, Any] | None:
    for item in list_findings():
        if finding_id in {item.get("id"), item.get("reference")}:
            STATUS_OVERRIDES[item["reference"]] = status
            add_activity("FINDING_UPDATED", f"{item['reference']} status updated", f"Finding is now {status}.", "SUCCESS" if status == "RESOLVED" else "INFO")
            return {**item, "status": status}
    return None
