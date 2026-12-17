from __future__ import annotations
import logging
import re
from app.core.config import settings

log = logging.getLogger(__name__)
_driver = None

def driver():
    global _driver
    if _driver is None:
        try:
            from neo4j import GraphDatabase
            _driver = GraphDatabase.driver(settings.NEO4J_URI, auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD), connection_timeout=3)
            _driver.verify_connectivity()
        except Exception as exc:
            log.warning("Neo4j unavailable; PostgreSQL graph mirror remains active: %s", exc)
            _driver = None
    return _driver

def sync_workspace(db):
    """Idempotently synchronize the persisted workspace graph to Neo4j."""
    d = driver()
    if not d: return False
    from app.core.models import Document, GraphEdge
    try:
        with d.session(database=settings.NEO4J_DATABASE) as session:
            for doc in db.query(Document).all():
                doc_key = f"doc:{doc.id}"
                session.run("MERGE (d:Document {id:$id}) SET d.title=$title, d.filename=$filename, d.type=$type, d.status=$status",
                    id=doc_key, title=doc.title, filename=doc.filename, type=doc.document_type, status=doc.status)
                for clause in doc.clauses:
                    clause_key = f"clause:{clause.id}"
                    session.run("MERGE (c:Clause {id:$id}) SET c.ref=$ref, c.heading=$heading, c.text=$text, c.page=$page WITH c MATCH (d:Document {id:$doc}) MERGE (d)-[:CONTAINS]->(c)",
                        id=clause_key, ref=clause.clause_ref, heading=clause.heading, text=clause.body[:5000], page=clause.page_number, doc=doc_key)
                    if clause.parent_clause_id:
                        session.run("MATCH (c:Clause {id:$child}), (p:Clause {id:$parent}) MERGE (c)-[:SUBCLAUSE_OF]->(p)", child=clause_key, parent=f"clause:{clause.parent_clause_id}")
                for provision in doc.obligations:
                    provision_key = f"provision:{provision.id}"
                    session.run("MERGE (o:Provision {id:$id}) SET o.modality=$modality, o.actor=$actor, o.action=$action, o.deadline=$deadline, o.text=$text WITH o MATCH (d:Document {id:$doc}) MERGE (d)-[:CONTAINS_PROVISION]->(o)",
                        id=provision_key, modality=provision.modality, actor=provision.actor, action=provision.action, deadline=provision.deadline_text, text=provision.source_text, doc=doc_key)
            for edge in db.query(GraphEdge).all():
                if edge.target_type == "Entity":
                    entity_name = (edge.metadata_json or {}).get("entity") or edge.target_id.removeprefix("entity:")
                    session.run("MERGE (e:Entity {id:$id}) SET e.name=$name", id=edge.target_id, name=entity_name)
                relation_type = edge.relation if re.fullmatch(r"[A-Z_]+", edge.relation or "") else "RELATED_TO"
                query = f"MATCH (s {{id:$source}}) MATCH (t {{id:$target}}) MERGE (s)-[r:{relation_type} {{id:$id}}]->(t) SET r.provenance=$provenance, r.confidence=$confidence, r.review_status=$review"
                session.run(query, source=edge.source_id, target=edge.target_id, id=edge.id, provenance=edge.provenance, confidence=edge.confidence, review=edge.review_status)
        return True
    except Exception as exc:
        log.exception("Neo4j synchronization failed: %s", exc)
        return False

def graph_snapshot(db):
    # PostgreSQL-backed graph mirror is authoritative for UI and survives Neo4j outages.
    from app.core.models import Document, GraphEdge
    docs = db.query(Document).order_by(Document.created_at.desc()).all()
    nodes, edges = [], []
    for doc in docs:
        nodes.append({"id": f"doc:{doc.id}", "label": doc.title, "type": "Document", "status": doc.status})
        for clause in doc.clauses:
            nodes.append({"id": f"clause:{clause.id}", "label": clause.clause_ref or clause.heading or f"Clause {clause.ordinal+1}", "type": "Clause"})
            edges.append({"source": f"doc:{doc.id}", "target": f"clause:{clause.id}", "label": "CONTAINS"})
            if clause.parent_clause_id:
                edges.append({"source": f"clause:{clause.id}", "target": f"clause:{clause.parent_clause_id}", "label": "SUBCLAUSE_OF"})
        for obligation in doc.obligations:
            nodes.append({"id": f"provision:{obligation.id}", "label": obligation.action[:80], "type": obligation.modality})
            edges.append({"source": f"doc:{doc.id}", "target": f"provision:{obligation.id}", "label": "CONTAINS_PROVISION"})
    known = {n["id"] for n in nodes}
    for edge in db.query(GraphEdge).all():
        if edge.target_type == "Entity" and edge.target_id not in known:
            entity_name = (edge.metadata_json or {}).get("entity") or edge.target_id.removeprefix("entity:")
            nodes.append({"id": edge.target_id, "label": entity_name, "type": "Entity"}); known.add(edge.target_id)
        edges.append({"source": edge.source_id, "target": edge.target_id, "label": edge.relation, "confidence": edge.confidence, "review_status": edge.review_status})
    return {"nodes": nodes, "edges": edges, "storage": "PostgreSQL graph mirror"}

def close_graph():
    global _driver
    if _driver:
        _driver.close(); _driver = None
