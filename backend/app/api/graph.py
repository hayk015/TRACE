from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.dependencies import get_current_user
from app.demo_runtime import get_graph
from app.models.document import Document
from app.models.user import User
from app.neo4j_service import fetch_graph, neo4j_connection_status, seed_demo_graph

router = APIRouter()


def _dedupe_graph(graph: dict) -> dict:
    seen_nodes: set[str] = set()
    unique_nodes = []
    for node in graph.get("nodes", []):
        node_id = str(node.get("id", ""))
        if not node_id or node_id in seen_nodes:
            continue
        seen_nodes.add(node_id)
        unique_nodes.append(node)

    seen_edges: set[tuple[str, str, str]] = set()
    unique_edges = []
    for edge in graph.get("edges", []):
        source = str(edge.get("source", ""))
        target = str(edge.get("target", ""))
        label = str(edge.get("label", ""))
        if source not in seen_nodes or target not in seen_nodes:
            continue
        key = (source, target, label)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        unique_edges.append(edge)

    graph["nodes"] = unique_nodes
    graph["edges"] = unique_edges
    return graph


@router.get("")
async def get_knowledge_graph(
    finding_id: str | None = Query(default=None),
    document_id: str | None = Query(default=None),
    db: Optional[AsyncSession] = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    graph = get_graph()
    neo4j_status = await neo4j_connection_status()
    if neo4j_status["connected"]:
        aura_graph = await fetch_graph()
        if aura_graph is None:
            neo4j_status = {
                "status": "error",
                "connected": False,
                "message": "Neo4j is reachable, but its graph could not be read. The local workspace graph is shown.",
            }
        else:
            if not aura_graph["nodes"] and not aura_graph["edges"] and settings.demo_mode_enabled:
                if await seed_demo_graph(graph):
                    seeded_graph = await fetch_graph()
                    if seeded_graph is None:
                        neo4j_status = {
                            "status": "error",
                            "connected": False,
                            "message": "Neo4j was initialized, but the TRACE graph could not be loaded. The local workspace graph is shown.",
                        }
                    else:
                        aura_graph = seeded_graph
                else:
                    neo4j_status = {
                        "status": "error",
                        "connected": False,
                        "message": "Neo4j is connected, but the TRACE starter graph could not be initialized.",
                    }
            if aura_graph is not None and neo4j_status["connected"]:
                graph["nodes"] = aura_graph["nodes"]
                graph["edges"] = aura_graph["edges"]
                graph["source"] = "TRACE workspace + Neo4j Aura"
    if not neo4j_status["connected"]:
        graph["source"] = "TRACE workspace (Neo4j unavailable)"
    graph["neo4j"] = neo4j_status
    if db is not None:
        try:
            documents = list((await db.execute(select(Document))).scalars().all())
            known = {node["id"] for node in graph["nodes"]}
            for document in documents:
                node_id = f"doc:{document.id}"
                if node_id not in known:
                    known.add(node_id)
                    graph["nodes"].append({
                        "id": node_id, "label": document.title, "type": "document",
                        "details": f"{document.document_type.value} • {document.processing_status.value}",
                    })
                    graph["edges"].append({
                        "id": f"edge:{node_id}:reg:certin", "source": node_id, "target": "reg:certin", "label": "reviewed_against",
                    })
        except Exception:
            pass
    _dedupe_graph(graph)
    if finding_id:
        related = {finding_id, f"finding:{finding_id}"}
        graph["edges"] = [edge for edge in graph["edges"] if edge["source"] in related or edge["target"] in related]
        ids = {edge["source"] for edge in graph["edges"]} | {edge["target"] for edge in graph["edges"]}
        graph["nodes"] = [node for node in graph["nodes"] if node["id"] in ids]
    if document_id:
        related = {document_id, f"doc:{document_id}"}
        graph["edges"] = [edge for edge in graph["edges"] if edge["source"] in related or edge["target"] in related]
        ids = {edge["source"] for edge in graph["edges"]} | {edge["target"] for edge in graph["edges"]}
        graph["nodes"] = [node for node in graph["nodes"] if node["id"] in ids]
    return graph
