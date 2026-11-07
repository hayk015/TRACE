"""Small, dependency-free keyword retrieval for the hackathon workspace.

The retriever deliberately keeps provenance fields intact. Copilot citations
are built from these records on the server, never from model-generated text.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable

from app.demo_runtime import get_it_demo_proof_bundle, list_documents, list_findings
from app.legal.sources.india_it import INDIA_IT_LEGAL_SOURCES

TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "do",
    "for", "from", "how", "i", "in", "is", "it", "me", "of", "on", "or", "our",
    "show", "that", "the", "this", "to", "what", "which", "with", "you", "your",
}

SYNONYMS: dict[str, list[str]] = {
    "policy": ["policies", "plan", "playbook", "guideline", "standard"],
    "policies": ["policy", "plan", "playbook", "guideline", "standard"],
    "obligation": ["obligations", "requirement", "requirements", "duty", "clause"],
    "obligations": ["obligation", "requirement", "requirements", "duty", "clause"],
    "retention": ["retain", "retained", "archival", "disposal", "purge", "storage", "logs"],
    "retain": ["retention", "retained", "archival", "disposal", "purge", "storage", "logs"],
    "breach": ["incident", "security incident", "compromise", "anomaly", "leak"],
    "incident": ["breach", "security incident", "compromise", "anomaly", "outage"],
    "notification": ["notify", "notified", "report", "reporting", "intimate", "escalate"],
    "notify": ["notification", "notified", "report", "reporting", "intimate", "escalate"],
    "sla": ["availability", "uptime", "downtime", "target", "service level"],
    "availability": ["sla", "uptime", "downtime", "target"],
    "cert": ["cert-in", "certin", "directions", "70b"],
    "certin": ["cert-in", "cert", "directions", "70b"],
    "dpdp": ["privacy", "personal data", "dpbi", "fiduciary"],
    "privacy": ["dpdp", "personal data", "spdi", "gdpr"],
    "cloudhost": ["vendor", "infrastructure", "hosting", "cloudhost"],
}


def _tokens(value: str) -> set[str]:
    raw_tokens = {token for token in TOKEN_RE.findall(value.lower()) if token not in STOP_WORDS}
    expanded = set(raw_tokens)
    for token in raw_tokens:
        # Simple stemming
        if token.endswith("ies") and len(token) > 4:
            expanded.add(token[:-3] + "y")
        elif token.endswith("s") and len(token) > 3:
            expanded.add(token[:-1])
        elif token.endswith("ing") and len(token) > 5:
            expanded.add(token[:-3])
        elif token.endswith("ed") and len(token) > 4:
            expanded.add(token[:-2])
        # Synonyms
        if token in SYNONYMS:
            expanded.update(SYNONYMS[token])
    return expanded


def keyword_retrieve(query: str, records: Iterable[dict[str, Any]], limit: int = 6) -> list[dict[str, Any]]:
    """Rank records by lexical overlap and return copied records with a score."""
    query_tokens = _tokens(query)
    if not query_tokens or limit <= 0:
        return []

    ranked: list[dict[str, Any]] = []
    normalized_query = " ".join(query.lower().split())
    for record in records:
        candidate = str(record.get("search_text") or record.get("excerpt") or "")
        candidate_tokens = _tokens(candidate)
        overlap = query_tokens & candidate_tokens
        if not overlap:
            continue
        score = len(overlap) / len(query_tokens)
        if normalized_query and normalized_query in candidate.lower():
            score += 0.35
        # Boost specific document match if document name is in query
        doc_name = str(record.get("doc", "")).lower()
        if doc_name and any(part in doc_name for part in query.lower().split() if len(part) > 4):
            score += 0.25
        result = copy.deepcopy(record)
        result["score"] = round(min(score, 1.0), 4)
        ranked.append(result)

    ranked.sort(key=lambda item: (-float(item["score"]), str(item.get("id", ""))))
    return ranked[:limit]


def _evidence_filename(content: str) -> str:
    lower = content.lower()
    if "cloudhost" in lower:
        return "CloudHost_Infrastructure_Vendor_Agreement.pdf"
    if "incident response" in lower:
        return "Cyber_Security_Incident_Response_Plan.pdf"
    if "cert-in" in lower or "certin" in lower:
        return "CERT-In_Directions_2022.pdf"
    return "TRACE seeded evidence"


def workspace_evidence_records() -> list[dict[str, Any]]:
    """Build searchable, provenance-preserving records from the live workspace."""
    records: list[dict[str, Any]] = []
    documents = list_documents()
    documents_by_id = {str(document.get("id")): document for document in documents}
    documents_by_ref = {str(document.get("reference")): document for document in documents if document.get("reference")}
    documents_by_filename = {str(document.get("filename")): document for document in documents if document.get("filename")}

    for document in documents:
        title = document.get("filename") or document.get("title") or "Workspace document"
        records.append({
            "id": f"document:{document['id']}",
            "document_id": document["id"],
            "doc": title,
            "section": "Document metadata",
            "page": None,
            "excerpt": f"{document.get('title', title)} ({document.get('document_type', 'SOURCE')})",
            "search_text": f"{title} {document.get('title', '')} {document.get('document_type', '')}",
            "kind": "document",
        })

    # Import lazily to avoid making the runtime depend on retrieval during startup.
    from app.demo_runtime import UPLOADED_CHUNKS, UPLOADED_OBLIGATIONS, DEMO_CHUNKS, DEMO_OBLIGATIONS

    seen_chunk_ids: set[str] = set()
    combined_chunks: dict[str, list[dict[str, Any]]] = {}
    combined_chunks.update(DEMO_CHUNKS)
    combined_chunks.update(UPLOADED_CHUNKS)

    for doc_key, chunks in combined_chunks.items():
        doc_obj = documents_by_id.get(str(doc_key)) or documents_by_ref.get(str(doc_key)) or documents_by_filename.get(str(doc_key)) or {}
        doc_id = doc_obj.get("id", str(doc_key))
        filename = doc_obj.get("filename") or doc_obj.get("title") or "Workspace document"
        for index, chunk in enumerate(chunks):
            content = str(chunk.get("content") or chunk.get("text") or "").strip()
            if not content:
                continue
            chunk_unique_id = f"{doc_id}:chunk:{chunk.get('chunk_index', index)}"
            if chunk_unique_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_unique_id)
            records.append({
                "id": chunk_unique_id,
                "document_id": doc_id,
                "doc": filename,
                "section": chunk.get("section_id") or f"Extracted chunk {index + 1}",
                "page": chunk.get("page_number"),
                "excerpt": content,
                "search_text": f"{filename} {doc_obj.get('title', '')} {chunk.get('section_id', '')} {content}",
                "kind": "document_text",
            })

    seen_obligation_ids: set[str] = set()
    combined_obligations: dict[str, list[dict[str, Any]]] = {}
    combined_obligations.update(DEMO_OBLIGATIONS)
    combined_obligations.update(UPLOADED_OBLIGATIONS)

    for doc_key, obligations in combined_obligations.items():
        doc_obj = documents_by_id.get(str(doc_key)) or documents_by_ref.get(str(doc_key)) or documents_by_filename.get(str(doc_key)) or {}
        doc_id = doc_obj.get("id", str(doc_key))
        filename = doc_obj.get("filename") or doc_obj.get("title") or "Workspace document"
        for index, obligation in enumerate(obligations):
            excerpt = str(
                obligation.get("source_text")
                or f"{obligation.get('actor', 'The responsible party')} must {obligation.get('action', 'complete the required action')}."
            ).strip()
            obl_unique_id = f"{doc_id}:obligation:{index}"
            if obl_unique_id in seen_obligation_ids:
                continue
            seen_obligation_ids.add(obl_unique_id)
            deadline_keywords = " deadline deadlines timeline timeframe schedule upcoming " if obligation.get("deadline_text") else " obligation obligations "
            records.append({
                "id": obl_unique_id,
                "document_id": doc_id,
                "doc": filename,
                "section": obligation.get("source_section") or "Extracted obligation",
                "page": obligation.get("source_page"),
                "excerpt": excerpt,
                "search_text": f"{filename} {doc_obj.get('title', '')} {obligation.get('actor', '')} {obligation.get('action', '')} {obligation.get('object_description', '')} {obligation.get('deadline_text', '')}{deadline_keywords}{excerpt}",
                "kind": "obligation",
            })

    for evidence in get_it_demo_proof_bundle().get("evidence", []):
        content = str(evidence.get("content", "")).strip()
        if not content:
            continue
        filename = _evidence_filename(content)
        records.append({
            "id": f"seeded-evidence:{evidence.get('id')}",
            "document_id": next((d_id for d_id, document in documents_by_id.items() if document.get("filename") == filename), None),
            "doc": filename,
            "section": evidence.get("source_section") or "Source evidence",
            "page": evidence.get("source_page"),
            "excerpt": content,
            "search_text": f"{filename} {evidence.get('source_section', '')} {content}",
            "kind": "seeded_evidence",
        })
    return records


def legal_rule_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for source in INDIA_IT_LEGAL_SOURCES:
        for requirement in source.requirements:
            records.append({
                "id": f"rule:{source.source_id}:{requirement.section}",
                "doc": source.title,
                "section": requirement.section,
                "page": None,
                "excerpt": requirement.requirement_text,
                "search_text": f"{source.title} {source.authority} {requirement.title} {requirement.requirement_text} {' '.join(requirement.applicability_conditions)}",
                "kind": "legal_rule",
                "authority": requirement.authority_name,
            })
    return records


def finding_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for finding in list_findings():
        reference = finding.get("reference") or finding.get("id")
        description = finding.get("description", "")
        records.append({
            "id": f"finding:{reference}",
            "doc": reference,
            "section": "Finding",
            "page": None,
            "excerpt": description,
            "search_text": f"{reference} {finding.get('title', '')} {description} {finding.get('applicable_it_requirement', '')} {finding.get('priority', '')} risk {finding.get('risk_score', '')} confidence {finding.get('conflict_confidence', '')} {' '.join(finding.get('affected_systems', []))}",
            "kind": "finding",
            "finding": finding,
        })
    return records
