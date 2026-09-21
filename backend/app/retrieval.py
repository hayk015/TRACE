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


def _tokens(value: str) -> set[str]:
    return {token for token in TOKEN_RE.findall(value.lower()) if token not in STOP_WORDS}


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
    from app.demo_runtime import UPLOADED_CHUNKS, UPLOADED_OBLIGATIONS

    for document_id, chunks in UPLOADED_CHUNKS.items():
        document = documents_by_id.get(str(document_id), {})
        filename = document.get("filename", "Uploaded document")
        for index, chunk in enumerate(chunks):
            content = str(chunk.get("content") or chunk.get("text") or "").strip()
            if not content:
                continue
            records.append({
                "id": f"{document_id}:chunk:{chunk.get('chunk_index', index)}",
                "document_id": document_id,
                "doc": filename,
                "section": chunk.get("section_id") or f"Extracted chunk {index + 1}",
                "page": chunk.get("page_number"),
                "excerpt": content,
                "search_text": f"{filename} {chunk.get('section_id', '')} {content}",
                "kind": "document_text",
            })

    for document_id, obligations in UPLOADED_OBLIGATIONS.items():
        document = documents_by_id.get(str(document_id), {})
        filename = document.get("filename", "Uploaded document")
        for index, obligation in enumerate(obligations):
            excerpt = str(
                obligation.get("source_text")
                or f"{obligation.get('actor', 'The responsible party')} must {obligation.get('action', 'complete the required action')}."
            ).strip()
            records.append({
                "id": f"{document_id}:obligation:{index}",
                "document_id": document_id,
                "doc": filename,
                "section": obligation.get("source_section") or "Extracted obligation",
                "page": obligation.get("source_page"),
                "excerpt": excerpt,
                "search_text": f"{filename} {obligation.get('action', '')} {obligation.get('object_description', '')} {excerpt}",
                "kind": "obligation",
            })

    for evidence in get_it_demo_proof_bundle().get("evidence", []):
        content = str(evidence.get("content", "")).strip()
        if not content:
            continue
        filename = _evidence_filename(content)
        records.append({
            "id": f"seeded-evidence:{evidence.get('id')}",
            "document_id": next((doc_id for doc_id, document in documents_by_id.items() if document.get("filename") == filename), None),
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
