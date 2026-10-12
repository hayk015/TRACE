"""Small Neo4j Aura adapter used by the graph API and upload pipeline.

The demo runtime remains the fallback when Aura credentials are not configured.
The MCP URL is intentionally not used here: MCP is an AI-tool endpoint, while
the backend uses the Neo4j Bolt driver for application data access.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from neo4j import AsyncGraphDatabase

from app.config import settings
from app.demo_runtime import stable_id

logger = logging.getLogger(__name__)
_driver = None
_graph_unavailable_until = 0.0


def neo4j_is_configured() -> bool:
    username = (settings.NEO4J_USER or settings.NEO4J_USERNAME or "").strip()
    return bool(
        settings.NEO4J_URI
        and username
        and settings.NEO4J_PASSWORD
        and settings.NEO4J_PASSWORD not in {"password", "replace-with-your-aura-password"}
    )


def _get_driver():
    global _driver
    if not neo4j_is_configured():
        return None
    if _driver is None:
        username = (settings.NEO4J_USER or settings.NEO4J_USERNAME or "").strip()
        _driver = AsyncGraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(username, settings.NEO4J_PASSWORD),
            connection_timeout=5.0,
            connection_acquisition_timeout=5.0,
        )
    return _driver


async def neo4j_connection_status() -> dict[str, Any]:
    """Return a safe, user-facing connection state without exposing credentials."""
    if not neo4j_is_configured():
        return {
            "status": "not_configured",
            "connected": False,
            "message": "Neo4j credentials are not configured on the backend.",
        }

    driver = _get_driver()
    if driver is None:
        return {
            "status": "not_configured",
            "connected": False,
            "message": "Neo4j credentials are not configured on the backend.",
        }

    try:
        await driver.verify_connectivity()
        return {
            "status": "connected",
            "connected": True,
            "message": "Neo4j database connected.",
        }
    except Exception as exc:
        logger.warning("Neo4j Aura connectivity check failed", exc_info=True)
        return {
            "status": "disconnected",
            "connected": False,
            "message": "Neo4j is unreachable. Check Aura availability and backend credentials.",
            "error_type": type(exc).__name__,
        }


def _node_type(labels: list[str]) -> str:
    value = next((label.lower() for label in labels if label), "entity")
    return {
        "legalrequirement": "obligation",
        "legalsource": "regulation",
        "law": "regulation",
        "party": "vendor",
    }.get(value, value)


async def fetch_graph() -> dict[str, list[dict[str, Any]]] | None:
    """Read the connected Aura graph in the frontend graph shape."""
    global _graph_unavailable_until
    driver = _get_driver()
    if driver is None:
        return None
    if time.monotonic() < _graph_unavailable_until:
        return None

    query = """
    MATCH (n)-[r]->(m)
    RETURN
        collect(DISTINCT {
        id: coalesce(toString(n.id), elementId(n)),
        label: coalesce(n.title, n.name, n.action, n.id, elementId(n)),
        labels: labels(n),
        trace_type: n.trace_type,
        details: coalesce(n.details, n.description, n.source_text, '')
      }) +
      collect(DISTINCT {
        id: coalesce(toString(m.id), elementId(m)),
        label: coalesce(m.title, m.name, m.action, m.id, elementId(m)),
        labels: labels(m),
        trace_type: m.trace_type,
        details: coalesce(m.details, m.description, m.source_text, '')
      }) AS raw_nodes,
      collect(DISTINCT {
        id: elementId(r),
        source: coalesce(toString(startNode(r).id), elementId(startNode(r))),
        target: coalesce(toString(endNode(r).id), elementId(endNode(r))),
        label: coalesce(r.relation_type, type(r))
      }) AS raw_edges
    """

    try:
        async with driver.session(database=settings.NEO4J_DATABASE) as session:
            record = await (await session.run(query)).single()
        if not record:
            return None

        nodes: list[dict[str, Any]] = []
        seen_nodes: set[str] = set()
        for raw in record.get("raw_nodes", []):
            node_id = str(raw["id"])
            if node_id in seen_nodes:
                continue
            seen_nodes.add(node_id)
            labels = raw.get("labels") or []
            nodes.append({
                "id": node_id,
                "label": raw.get("label") or node_id,
                "type": raw.get("trace_type") or _node_type(labels),
                "details": raw.get("details") or "",
            })

        edges = [
            {
                "id": str(raw["id"]),
                "source": str(raw["source"]),
                "target": str(raw["target"]),
                "label": str(raw["label"]).lower(),
            }
            for raw in record.get("raw_edges", [])
        ]
        _graph_unavailable_until = 0.0
        return {"nodes": nodes, "edges": edges}
    except Exception:
        _graph_unavailable_until = time.monotonic() + 30.0
        logger.warning("Neo4j Aura graph read failed; using TRACE workspace graph", exc_info=True)
        return None


async def sync_uploaded_document(document: dict[str, Any], proof: dict[str, Any] | None) -> bool:
    """Upsert an uploaded document, its obligations, and finding into Aura."""
    driver = _get_driver()
    if driver is None:
        return False

    summary = (proof or {}).get("summary") or {}
    if not summary:
        summary = proof or {}
    obligations = [
        {
            **item,
            "id": item.get("id") or stable_id(f"neo4j-obligation:{document['id']}:{index}"),
        }
        for index, item in enumerate((proof or {}).get("obligations") or [])
    ]
    finding = {
        "id": summary.get("reference") or summary.get("id"),
        "title": summary.get("title"),
        "priority": summary.get("priority"),
        "risk_score": summary.get("risk_score"),
    } if summary.get("reference") or summary.get("id") else None

    query = """
    MERGE (d:Document {id: $document_id})
    SET d.title = $title,
        d.filename = $filename,
        d.file_hash = $file_hash,
        d.processing_status = $processing_status,
        d.source_connector = $source_connector
    MERGE (reg:Regulation {id: 'reg:certin'})
    SET reg.title = 'CERT-In Cyber Security Directions 2022',
        reg.authority = 'CERT-In'
    MERGE (d)-[:REVIEWED_AGAINST]->(reg)
    WITH d, reg
    FOREACH (item IN $obligations |
      MERGE (o:Obligation {id: item.id})
      SET o.action = item.action,
          o.deadline_text = item.deadline_text,
          o.source_text = item.source_text
      MERGE (d)-[:CONTAINS]->(o)
      MERGE (reg)-[:REQUIRES]->(o)
    )
    FOREACH (item IN CASE WHEN $finding IS NULL THEN [] ELSE [$finding] END |
      MERGE (f:Finding {id: item.id})
      SET f.title = item.title,
          f.priority = item.priority,
          f.risk_score = item.risk_score
      MERGE (d)-[:CREATES_FINDING]->(f)
    )
    """

    try:
        async with driver.session(database=settings.NEO4J_DATABASE) as session:
            await session.run(
                query,
                document_id=str(document["id"]),
                title=document["title"],
                filename=document["filename"],
                file_hash=document["file_hash"],
                processing_status=document.get("processing_status", "READY"),
                source_connector=document.get("source_connector", "MANUAL_UPLOAD"),
                obligations=obligations,
                finding=finding,
            )
        return True
    except Exception:
        logger.exception("Neo4j Aura document sync failed")
        return False


async def seed_demo_graph(graph: dict[str, Any]) -> bool:
    """Load the current TRACE demo graph into Aura using idempotent MERGEs."""
    driver = _get_driver()
    if driver is None:
        return False

    query = """
    UNWIND $nodes AS item
    MERGE (n:TraceNode {id: item.id})
    SET n.title = item.label,
        n.trace_type = item.type,
        n.details = item.details
    WITH collect(n) AS seeded
    UNWIND $edges AS item
    MATCH (source:TraceNode {id: item.source})
    MATCH (target:TraceNode {id: item.target})
    MERGE (source)-[r:TRACE_RELATION {id: item.id}]->(target)
    SET r.relation_type = item.label
    RETURN count(r) AS relationships
    """

    try:
        async with driver.session(database=settings.NEO4J_DATABASE) as session:
            await session.run(query, nodes=graph.get("nodes", []), edges=graph.get("edges", []))
        return True
    except Exception:
        logger.exception("Neo4j Aura demo graph seed failed")
        return False


async def close_driver() -> None:
    global _driver, _graph_unavailable_until
    if _driver is not None:
        await _driver.close()
        _driver = None
    _graph_unavailable_until = 0.0
