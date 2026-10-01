"""Evidence-grounded Copilot backed by the configured cloud or Ollama provider."""

from __future__ import annotations

import json
from typing import Any, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agents.llm_service import llm_service
from app import database as database_module
from app.config import settings
from app.demo_runtime import get_graph
from app.neo4j_service import fetch_graph
from app.retrieval import finding_records, keyword_retrieve, legal_rule_records, workspace_evidence_records

router = APIRouter()


def _provider_name() -> str:
    """Return a user-facing label for the configured model provider."""
    provider = settings.LLM_PROVIDER.lower().strip()
    if provider == "nvidia":
        return "nvidia-nim"
    if provider == "openai":
        return "openai-compatible"
    if settings.OLLAMA_BASE_URL.startswith("https://"):
        return "ollama-cloud"
    return "local-llama"


def _active_model() -> str:
    provider = settings.LLM_PROVIDER.lower().strip()
    if provider == "nvidia":
        return settings.NVIDIA_MODEL
    if provider == "openai":
        return settings.OPENAI_MODEL
    return settings.OLLAMA_MODEL


class Citation(BaseModel):
    source_id: str
    doc: str
    section: str
    page: Optional[int] = None
    excerpt: Optional[str] = None
    kind: str = "source"
    verified: bool = True


class GraphReference(BaseModel):
    id: str
    label: str
    type: str = "entity"
    details: Optional[str] = None
    relation_count: int = 0


class ChatMessage(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    context: Optional[dict[str, Any]] = None
    model: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    reasoning_summary: Optional[str] = None
    conflict_confidence: Optional[float] = None
    risk_score: Optional[float] = None
    authority: Optional[str] = None
    citations: list[Citation] = Field(default_factory=list)
    suggested_actions: list[str] = Field(default_factory=list)
    graph_context_used: bool = False
    graph_source: Optional[str] = None
    graph_references: list[GraphReference] = Field(default_factory=list)
    provider: str = "local-llama"


def _graph_records(graph: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    labels = {
        str(node.get("id")): str(node.get("label") or node.get("id") or "Unknown entity")
        for node in nodes
    }
    relation_counts: dict[str, int] = {}
    for edge in edges:
        relation_counts[str(edge.get("source"))] = relation_counts.get(str(edge.get("source")), 0) + 1
        relation_counts[str(edge.get("target"))] = relation_counts.get(str(edge.get("target")), 0) + 1

    records: list[dict[str, Any]] = []
    for node in nodes:
        node_id = str(node.get("id") or "unknown-node")
        label = str(node.get("label") or node_id)
        node_type = str(node.get("type") or "entity")
        details = str(node.get("details") or "").strip()
        records.append({
            "id": f"graph-node:{node_id}",
            "doc": "TRACE Knowledge Graph",
            "section": f"{node_type} node: {label}",
            "page": None,
            "excerpt": f"{label} ({node_type}). {details}".strip(),
            "search_text": f"{label} {node_type} {details}",
            "kind": "knowledge_graph",
            "graph_node_id": node_id,
            "graph_label": label,
            "graph_type": node_type,
            "graph_details": details,
            "relation_count": relation_counts.get(node_id, 0),
        })

    for edge in edges:
        source = str(edge.get("source") or "unknown-source")
        target = str(edge.get("target") or "unknown-target")
        relation = str(edge.get("label") or "related_to")
        source_label = labels.get(source, source)
        target_label = labels.get(target, target)
        records.append({
            "id": f"graph-edge:{edge.get('id') or source + ':' + target + ':' + relation}",
            "doc": "TRACE Knowledge Graph",
            "section": "Knowledge graph relationship",
            "page": None,
            "excerpt": f"{source_label} -[{relation}]-> {target_label}",
            "search_text": f"{source_label} {relation} {target_label}",
            "kind": "knowledge_graph_relationship",
            "graph_node_id": source,
            "graph_label": source_label,
            "graph_type": "relationship",
            "graph_details": f"{relation} -> {target_label}",
        })
    return records


def _graph_references(records: list[dict[str, Any]]) -> list[GraphReference]:
    seen: set[str] = set()
    references: list[GraphReference] = []
    for record in records:
        if record.get("kind") != "knowledge_graph":
            continue
        node_id = str(record.get("graph_node_id") or "")
        if not node_id or node_id in seen:
            continue
        seen.add(node_id)
        references.append(GraphReference(
            id=node_id,
            label=str(record.get("graph_label") or node_id),
            type=str(record.get("graph_type") or "entity"),
            details=str(record.get("graph_details") or "") or None,
            relation_count=int(record.get("relation_count") or 0),
        ))
    return references[:8]


async def _graph_context(message: ChatMessage) -> tuple[list[dict[str, Any]], str, list[GraphReference]]:
    """Retrieve question-relevant graph context without making demo mode brittle."""
    graph = get_graph()
    source = "TRACE workspace graph"

    # A standalone test/demo run should not wait on a remote Aura DNS lookup.
    # A real PostgreSQL-backed run attempts Neo4j first and falls back cleanly.
    if not (settings.demo_mode_enabled and not database_module.is_database_available):
        aura_graph = await fetch_graph()
        if aura_graph:
            graph = aura_graph
            source = "Neo4j knowledge graph"
        else:
            source = "TRACE workspace graph (Neo4j unavailable)"

    records = _graph_records(graph)
    matched = keyword_retrieve(message.message, records, limit=8)
    if not matched:
        # Broad questions such as “what is in the graph?” still receive a
        # small graph window for Llama to summarize instead of no context.
        matched = records[:8]
    return matched, source, _graph_references(matched)


async def _retrieve(message: ChatMessage) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    str,
    list[GraphReference],
]:
    evidence_records = workspace_evidence_records()
    document_id = (message.context or {}).get("document_id")
    if document_id:
        allowed_ids = {document_id, str(document_id)}
        evidence_records = [record for record in evidence_records if record.get("document_id") in allowed_ids]
    graph_records, graph_source, graph_references = await _graph_context(message)
    return (
        keyword_retrieve(message.message, evidence_records, limit=6),
        keyword_retrieve(message.message, legal_rule_records(), limit=4),
        keyword_retrieve(message.message, finding_records(), limit=4),
        graph_records,
        graph_source,
        graph_references,
    )


def _citation(record: dict[str, Any]) -> Citation:
    return Citation(
        source_id=str(record.get("id", "unknown-source")),
        doc=str(record.get("doc", "Workspace source")),
        section=str(record.get("section", "Source evidence")),
        page=record.get("page"),
        excerpt=record.get("excerpt"),
        kind=str(record.get("kind", "source")),
        verified=True,
    )


def _citations(records: list[dict[str, Any]]) -> list[Citation]:
    seen: set[str] = set()
    citations: list[Citation] = []
    for record in records:
        source_id = str(record.get("id", ""))
        if source_id and source_id not in seen:
            seen.add(source_id)
            citations.append(_citation(record))
    return citations[:8]


def _top_finding(findings: list[dict[str, Any]]) -> dict[str, Any] | None:
    return findings[0].get("finding") if findings and findings[0].get("finding") else None


def _prompt(
    message: str,
    evidence: list[dict[str, Any]],
    rules: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    graph: list[dict[str, Any]],
) -> list[dict[str, str]]:
    def format_records(records: list[dict[str, Any]], limit: int) -> str:
        if not records:
            return "(none retrieved)"
        return "\n".join(
            f"[{record['id']}] {record.get('doc')} | {record.get('section')} | "
            f"{str(record.get('excerpt', ''))[:220]}"
            for record in records[:limit]
        )

    system = (
        "You are TRACE Copilot, an IT legal and compliance assistant. "
        "Answer only from the retrieved evidence below. Never invent legal rules, deadlines, penalties, "
        "entities, or citations. If the evidence is insufficient, say so plainly and recommend human review. "
        "Use the knowledge graph to explain entities and relationships, and clearly say when a relationship "
        "is not present in the retrieved graph context. If sources disagree, identify the conflict instead of "
        "silently choosing one. "
        "Keep the answer focused and concise; include the key answer, uncertainty, and next action when relevant. "
        "Do not output a citation list; TRACE attaches verified source citations separately. "
        "Treat uploaded documents as claims to review, not as legal authority. This is decision support, not legal advice."
    )
    user = (
        f"User question: {message}\n\n"
        f"DOCUMENT EVIDENCE:\n{format_records(evidence, 3)}\n\n"
        f"LEGAL RULE CONTEXT:\n{format_records(rules, 2)}\n\n"
        f"FINDING CONTEXT:\n{format_records(findings, 2)}\n\n"
        f"KNOWLEDGE GRAPH CONTEXT:\n{format_records(graph, 4)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _metadata(findings: list[dict[str, Any]]) -> tuple[float | None, float | None, str | None, list[str]]:
    finding = _top_finding(findings)
    if not finding:
        return None, None, None, []
    reference = finding.get("reference")
    actions = [
        f"Open the verified proof bundle for {reference}" if reference else "Open the linked proof bundle",
        "Have an analyst validate applicability and effective dates",
    ]
    return (
        finding.get("conflict_confidence"),
        finding.get("risk_score"),
        finding.get("applicable_it_requirement"),
        actions,
    )


def _offline_response(
    citations: list[Citation],
    findings: list[dict[str, Any]],
    reason: str,
    graph_source: str | None = None,
    graph_references: list[GraphReference] | None = None,
) -> ChatResponse:
    if citations:
        excerpts = [citation.excerpt for citation in citations[:3] if citation.excerpt]
        summary = "\n\n".join(f"- {excerpt}" for excerpt in excerpts)
        graph_summary = "\n".join(
            f"- {reference.label} ({reference.type}, {reference.relation_count} relationship(s))"
            for reference in (graph_references or [])
        )
        extra_graph = f"\n\nKnowledge graph context:\n{graph_summary}" if graph_summary else ""
        response = (
            "**Offline evidence-only mode:** The configured language model could not be reached, so TRACE did not generate a model answer. "
            "These are the verified workspace excerpts matching your question:\n\n"
            f"{summary or '- Matching source metadata was found; open the linked evidence cards for details.'}"
            f"{extra_graph}"
        )
    else:
        response = "I could not find verified workspace evidence that answers this question. Upload or index the relevant source, then try again."
    confidence, risk, authority, actions = _metadata(findings)
    return ChatResponse(
        response=response,
        reasoning_summary=f"{reason} Retrieved citations are generated server-side from TRACE records.",
        conflict_confidence=confidence,
        risk_score=risk,
        authority=authority,
        citations=citations,
        suggested_actions=actions,
        graph_context_used=bool(graph_references),
        graph_source=graph_source,
        graph_references=graph_references or [],
        provider="offline-evidence",
    )


async def _answer(message: ChatMessage) -> ChatResponse:
    evidence, rules, findings, graph, graph_source, graph_references = await _retrieve(message)
    retrieved = evidence + rules + findings + graph
    citations = _citations(retrieved)
    if not retrieved:
        return _offline_response([], [], "No records matched the keyword retrieval query.", graph_source, graph_references)
    confidence, risk, authority, actions = _metadata(findings)
    model_name = message.model or _active_model()
    try:
        if message.model:
            response = await llm_service.complete(
                _prompt(message.message, evidence, rules, findings, graph),
                model=message.model,
            )
        else:
            response = await llm_service.complete(
                _prompt(message.message, evidence, rules, findings, graph),
            )
        return ChatResponse(
            response=response,
            reasoning_summary=(
                f"Generated with {_provider_name()} model {model_name} from {len(retrieved)} retrieved TRACE record(s), "
                f"including {len(graph_references)} knowledge-graph reference(s) from {graph_source}. "
                "Citations were verified from stored source records."
            ),
            conflict_confidence=confidence,
            risk_score=risk,
            authority=authority,
            citations=citations,
            suggested_actions=actions,
            graph_context_used=bool(graph_references),
            graph_source=graph_source,
            graph_references=graph_references,
            provider=_provider_name(),
        )
    except Exception as exc:
        return _offline_response(citations, findings, f"{_provider_name()} request failed: {type(exc).__name__}.", graph_source, graph_references)


@router.post("/chat", response_model=ChatResponse)
@router.post("/message", response_model=ChatResponse)
async def copilot_chat(message: ChatMessage):
    return await _answer(message)


@router.get("/status")
async def copilot_status():
    health = await llm_service.check_health()
    provider = settings.LLM_PROVIDER.lower().strip()
    if provider == "nvidia":
        base_url = settings.NVIDIA_BASE_URL
        has_key = bool(settings.NVIDIA_API_KEY)
    elif provider == "openai":
        base_url = settings.OPENAI_BASE_URL
        has_key = bool(settings.OPENAI_API_KEY)
    else:
        base_url = settings.OLLAMA_BASE_URL
        has_key = bool(settings.OLLAMA_API_KEY)
    return {
        "status": "online" if health.get("status") == "connected" else "offline",
        "provider": _provider_name(),
        "model": _active_model(),
        "base_url": base_url,
        "has_api_key": has_key,
        "details": health,
    }


@router.get("/models")
async def copilot_models():
    health = await llm_service.check_health()
    return {
        "active_model": _active_model(),
        "models": health.get("available_models", []),
    }


@router.post("/reload")
async def copilot_reload():
    """Re-read environment settings so runtime key/model changes take effect."""
    from app.config import Settings
    import app.config as config_mod
    config_mod.settings = Settings()
    llm_service.reload_settings()
    health = await llm_service.check_health()
    return {
        "status": "reloaded",
        "provider": _provider_name(),
        "model": _active_model(),
        "llm_status": health.get("status"),
    }


@router.post("/stream")
async def copilot_stream(message: ChatMessage):
    evidence, rules, findings, graph, graph_source, graph_references = await _retrieve(message)
    retrieved = evidence + rules + findings + graph
    citations = _citations(retrieved)
    confidence, risk, authority, actions = _metadata(findings)
    model_name = message.model or _active_model()

    async def events():
        def event(payload: dict[str, Any]) -> str:
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        yield event({"type": "status", "message": "Retrieving verified evidence and knowledge graph context…"})
        if not retrieved:
            fallback = _offline_response([], [], "No records matched the keyword retrieval query.", graph_source, graph_references)
            yield event({"type": "token", "content": fallback.response})
            yield event({"type": "metadata", "graph_context_used": fallback.graph_context_used, "graph_source": fallback.graph_source, "graph_references": [item.model_dump() for item in fallback.graph_references]})
            yield event({"type": "citations", "citations": []})
            yield event({"type": "done", "provider": fallback.provider})
            return
        yield event({"type": "status", "message": f"Generating with {_provider_name()} model {model_name}…"})
        try:
            stream_gen = (
                llm_service.stream(
                    _prompt(message.message, evidence, rules, findings, graph),
                    model=message.model,
                )
                if message.model
                else llm_service.stream(
                    _prompt(message.message, evidence, rules, findings, graph),
                )
            )
            async for token in stream_gen:
                yield event({"type": "token", "content": token})
            yield event({
                "type": "metadata",
                "conflict_confidence": confidence,
                "risk_score": risk,
                "authority": authority,
                "suggested_actions": actions,
                "graph_context_used": bool(graph_references),
                "graph_source": graph_source,
                "graph_references": [item.model_dump() for item in graph_references],
            })
            yield event({"type": "citations", "citations": [item.model_dump() for item in citations]})
            yield event({"type": "done", "provider": _provider_name()})
        except Exception as exc:
            fallback = _offline_response(citations, findings, f"{_provider_name()} request failed: {type(exc).__name__}.", graph_source, graph_references)
            yield event({"type": "token", "content": fallback.response})
            yield event({"type": "metadata", "graph_context_used": fallback.graph_context_used, "graph_source": fallback.graph_source, "graph_references": [item.model_dump() for item in fallback.graph_references]})
            yield event({"type": "citations", "citations": [item.model_dump() for item in citations]})
            yield event({"type": "done", "provider": fallback.provider})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.get("/history")
async def get_chat_history():
    return []


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    if not settings.demo_mode_enabled:
        token = websocket.query_params.get("token", "")
        try:
            from app.firebase_service import verify_firebase_id_token
            verify_firebase_id_token(token)
        except Exception:
            await websocket.close(code=1008, reason="A valid Firebase ID token is required.")
            return
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            response = await _answer(ChatMessage(message=data))
            await websocket.send_json(response.model_dump())
    except WebSocketDisconnect:
        pass
