from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.demo_runtime import get_graph
from app.models.document import Document
from app.neo4j_service import fetch_graph

router = APIRouter()


@router.get("")
async def get_knowledge_graph(
    finding_id: str | None = Query(default=None),
    document_id: str | None = Query(default=None),
    db: Optional[AsyncSession] = Depends(get_db),
):
    graph = get_graph()
    aura_graph = await fetch_graph()
    if aura_graph:
        graph["nodes"] = aura_graph["nodes"]
        graph["edges"] = aura_graph["edges"]
        graph["source"] = "TRACE workspace + Neo4j Aura"
    if db is not None:
        try:
            documents = list((await db.execute(select(Document))).scalars().all())
            known = {node["id"] for node in graph["nodes"]}
            for document in documents:
                node_id = f"doc:{document.id}"
                if node_id not in known:
                    graph["nodes"].append({
                        "id": node_id, "label": document.title, "type": "document",
                        "details": f"{document.document_type.value} • {document.processing_status.value}",
                    })
                    graph["edges"].append({
                        "id": f"edge:{node_id}:reg:certin", "source": node_id, "target": "reg:certin", "label": "reviewed_against",
                    })
        except Exception:
            pass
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
