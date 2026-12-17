from __future__ import annotations
import re, math
from collections import Counter
from sqlalchemy.orm import Session
from app.core.models import Document, Chunk, Obligation, Finding, GraphEdge, Clause

STOP = set("the a an and or but if then when where while of to for in on by with from is are was were be been being shall must may will can should within into upon after before as at this that it its their they we you our your any such not no".split())

def terms(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9_-]{1,}", text.lower()) if w not in STOP]

def bm25(query: str, docs: list[tuple[dict, str]], limit: int = 8) -> list[dict]:
    q = set(terms(query))
    if not q or not docs: return []
    tokenized = [terms(text) for _, text in docs]
    n = len(tokenized); avgdl = sum(map(len, tokenized)) / max(n, 1)
    df = Counter(t for ts in tokenized for t in set(ts))
    scored = []
    for (record, _), ts in zip(docs, tokenized):
        tf = Counter(ts); score = 0.0
        for term in q:
            if term not in tf: continue
            idf = math.log(1 + (n - df[term] + .5) / (df[term] + .5))
            freq = tf[term]
            score += idf * (freq * 2.2) / (freq + 1.2 * (.25 + .75 * len(ts) / max(avgdl, 1)))
        if score > 0: scored.append((score, record))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{**r, "score": round(s, 4)} for s, r in scored[:limit]]

def retrieve(db: Session, query: str, document_id: str | None = None) -> tuple[list[dict], list[dict]]:
    chunks_q = db.query(Chunk, Document, Clause).join(Document, Chunk.document_id == Document.id).outerjoin(Clause, Chunk.clause_id == Clause.id)
    obl_q = db.query(Obligation, Document, Clause).join(Document, Obligation.document_id == Document.id).outerjoin(Clause, Obligation.clause_id == Clause.id)
    if document_id:
        chunks_q = chunks_q.filter(Chunk.document_id == document_id)
        obl_q = obl_q.filter(Obligation.document_id == document_id)
    candidates: list[tuple[dict, str]] = []
    provision_records: dict[str, dict] = {}
    for chunk, doc, clause in chunks_q.all():
        section = (clause.clause_ref or clause.heading) if clause else f"Chunk {chunk.ordinal + 1}"
        candidates.append(({"id": chunk.id, "document_id": doc.id, "document": doc.title, "filename": doc.filename,
            "section": section or f"Chunk {chunk.ordinal + 1}", "page": chunk.page_number, "excerpt": chunk.content[:2200], "kind": "document_text"}, chunk.content))
    all_deadline_records = []
    for obl, doc, clause in obl_q.all():
        section = (clause.clause_ref or clause.heading) if clause else "Extracted provision"
        content = f"{obl.modality}: {obl.actor or 'Unspecified actor'} {obl.action}. Deadline: {obl.deadline_text or 'Not specified'}. Condition: {obl.condition_text or 'Not specified'}. Exception: {obl.exception_text or 'Not specified'}. Source: {obl.source_text}"
        record = {"id": obl.id, "document_id": doc.id, "document": doc.title, "filename": doc.filename,
            "section": section or "Extracted provision", "page": clause.page_number if clause else None, "excerpt": obl.source_text, "kind": "provision",
            "modality": obl.modality, "deadline": obl.deadline_text, "deadline_date": obl.deadline_date, "actor": obl.actor, "action": obl.action}
        candidates.append((record, content)); provision_records[obl.id] = record
        if obl.deadline_text: all_deadline_records.append(record)

    ranked = bm25(query, candidates, 12)
    query_lower = query.lower()
    domain_pattern = None
    if any(k in query_lower for k in ["incident", "notification", "notify", "breach"]): domain_pattern = r"\b(incident|notify|notification|breach)\b"
    elif any(k in query_lower for k in ["retention", "retain", "logs"]): domain_pattern = r"\b(retain|retention|logs?)\b"
    elif any(k in query_lower for k in ["availability", "uptime", "service level"]): domain_pattern = r"\b(availability|uptime|service level)\b"
    is_deadline_query = any(k in query_lower for k in ["deadline", "deadlines", "time limit", "notification", "notify", "reporting window"])
    if is_deadline_query:
        deadline_records = all_deadline_records
        if any(k in query_lower for k in ["notification", "notify", "incident", "breach"]):
            deadline_records = [r for r in all_deadline_records if re.match(r"\s*(notify|inform|report|provide notice)", r.get("action", ""), re.I)]
        by_id = {r["id"]: r for r in ranked}
        for record in deadline_records: by_id.setdefault(record["id"], {**record, "score": 0.1})
        ranked = sorted(by_id.values(), key=lambda x: x.get("score", 0), reverse=True)[:50]
        if any(k in query_lower for k in ["notification", "notify", "incident", "breach"]):
            ranked = [r for r in ranked if r.get("kind") != "provision" or re.match(r"\s*(notify|inform|report|provide notice)", r.get("action", ""), re.I)]

    if domain_pattern:
        ranked = [r for r in ranked if r.get("kind") != "provision" or re.search(domain_pattern, r.get("excerpt", ""), re.I)]

    # Expand retrieval one hop through persisted graph edges. A document reached through
    # a graph relationship contributes its own provisions even when lexical rank is low.
    all_provisions = db.query(Obligation).all()
    provision_to_doc = {o.id: o.document_id for o in all_provisions}
    provision_by_id = {o.id: o for o in all_provisions}
    clause_to_doc = {c.id: c.document_id for c in db.query(Clause).all()}
    def owning_doc(node_id: str) -> str | None:
        if node_id.startswith("doc:"): return node_id.removeprefix("doc:")
        if node_id.startswith("provision:"): return provision_to_doc.get(node_id.removeprefix("provision:"))
        if node_id.startswith("clause:"): return clause_to_doc.get(node_id.removeprefix("clause:"))
        return None
    seed_records = [r for r in ranked if r.get("kind") == "provision"]
    selected_docs = {r["document_id"] for r in (seed_records or ranked) if r.get("document_id")}
    graph_edges = db.query(GraphEdge).all()
    related_docs = set(selected_docs)
    relevant_edges = []
    for edge in graph_edges:
        source_doc, target_doc = owning_doc(edge.source_id), owning_doc(edge.target_id)
        if (source_doc in selected_docs or target_doc in selected_docs) and (edge.relation in {"POTENTIALLY_INCONSISTENT_WITH", "SHARES_TOPIC_WITH"} or ("entity" in query_lower and edge.relation == "MENTIONS")):
            if domain_pattern and edge.relation == "POTENTIALLY_INCONSISTENT_WITH":
                left = provision_by_id.get(edge.source_id.removeprefix("provision:"))
                right = provision_by_id.get(edge.target_id.removeprefix("provision:"))
                combined = f"{left.source_text if left else ''} {right.source_text if right else ''}"
                if not re.search(domain_pattern, combined, re.I): continue
            elif domain_pattern and edge.relation == "SHARES_TOPIC_WITH":
                continue
            relevant_edges.append(edge)
            if source_doc: related_docs.add(source_doc)
            if target_doc: related_docs.add(target_doc)
    if related_docs - selected_docs:
        expanded = db.query(Obligation, Document, Clause).join(Document, Obligation.document_id == Document.id).outerjoin(Clause, Obligation.clause_id == Clause.id).filter(Obligation.document_id.in_(related_docs - selected_docs)).all()
        existing_ids = {r["id"] for r in ranked}
        for obl, doc, clause in expanded:
            if obl.id in existing_ids: continue
            if domain_pattern and not re.search(domain_pattern, obl.source_text, re.I): continue
            section = (clause.clause_ref or clause.heading) if clause else "Extracted provision"
            ranked.append({"id": obl.id, "document_id": doc.id, "document": doc.title, "filename": doc.filename,
                "section": section or "Extracted provision", "page": clause.page_number if clause else None,
                "excerpt": obl.source_text, "kind": "provision", "modality": obl.modality,
                "deadline": obl.deadline_text, "deadline_date": obl.deadline_date, "actor": obl.actor,
                "action": obl.action, "score": 0.05})

    # Add only query-relevant findings, not every finding in the workspace.
    finding_candidates = []
    for finding in db.query(Finding).all():
        if set(finding.document_ids or []) & related_docs:
            record = {"id": finding.id, "document_id": None, "document": "TRACE finding", "filename": "Finding record",
                "section": finding.finding_type, "page": None, "excerpt": finding.description,
                "kind": "finding", "title": finding.title, "severity": finding.severity,
                "confidence": finding.confidence, "evidence": finding.evidence}
            evidence_text = " ".join(str(item.get("text", "")) for item in (finding.evidence or []))
            if any(k in query_lower for k in ["incident", "notification", "breach"]) and not re.search(r"\b(incident|notification|notify|breach)\b", evidence_text, re.I): continue
            if any(k in query_lower for k in ["retention", "log retention", "logs"]) and not re.search(r"\b(retain|retention|logs?)\b", evidence_text, re.I): continue
            if any(k in query_lower for k in ["availability", "uptime", "service level"]) and not re.search(r"\b(availability|uptime|service level)\b", evidence_text, re.I): continue
            finding_candidates.append((record, finding.title + " " + finding.description + " " + evidence_text))
    matched_findings = bm25(query, finding_candidates, 5)
    if not matched_findings and any(k in query_lower for k in ["conflict", "inconsistency", "finding", "risk"]):
        matched_findings = [{**r, "score": 0.1} for r, _ in finding_candidates[:5]]
    ranked.extend(matched_findings)
    doc_titles = {d.id: d.title for d in db.query(Document).filter(Document.id.in_(related_docs or {""})).all()}
    for edge in relevant_edges[:8]:
        source_doc, target_doc = owning_doc(edge.source_id), owning_doc(edge.target_id)
        source_label = doc_titles.get(source_doc, edge.source_id)
        target_label = doc_titles.get(target_doc, edge.target_id)
        ranked.append({"id": edge.id, "document_id": source_doc, "document": "TRACE knowledge graph", "filename": "Graph relationship",
            "section": edge.relation, "page": None, "excerpt": f"{source_label} —[{edge.relation}]→ {target_label}",
            "kind": "graph_relationship", "provenance": edge.provenance, "confidence": edge.confidence,
            "review_status": edge.review_status, "score": 0.08})
    return ranked[:30], [r for r in ranked if r.get("kind") == "graph_relationship"]

def _tokens(s: str) -> set[str]:
    return set(terms(s))

def cross_document_analysis(db: Session, current_doc: Document):
    # Conservative candidate generation: report differing deadlines for semantically similar
    # provision text as a review item, never as a legal conclusion.
    all_obls = db.query(Obligation, Document).join(Document, Obligation.document_id == Document.id).filter(Obligation.document_id != current_doc.id).all()
    pending_edges: set[tuple[str, str, str]] = set()
    for new in current_doc.obligations:
        new_terms = _tokens(new.action + " " + new.source_text)
        for old, old_doc in all_obls:
            old_terms = _tokens(old.action + " " + old.source_text)
            if not new_terms or not old_terms: continue
            overlap = len(new_terms & old_terms) / max(1, len(new_terms | old_terms))
            same_topic = overlap >= 0.24
            new_action = (terms(new.action) or [""])[0]
            old_action = (terms(old.action) or [""])[0]
            same_action = new_action == old_action or {new_action, old_action} in ({"notify", "inform"}, {"retain", "preserve"})
            recipients_compatible = True
            if new.recipient and old.recipient:
                nr, or_ = _tokens(new.recipient), _tokens(old.recipient)
                recipients_compatible = bool(nr & or_) and len(nr & or_) / max(1, len(nr | or_)) >= 0.35
            elif new.recipient or old.recipient:
                recipients_compatible = False
            different_deadline = bool(new.deadline_text and old.deadline_text and (new.deadline_value != old.deadline_value or new.deadline_unit != old.deadline_unit or new.deadline_date != old.deadline_date) and same_action and recipients_compatible and overlap >= 0.28)
            new_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", new.source_text)
            old_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", old.source_text)
            different_metric = bool(new_pct and old_pct and new_pct.group(1) != old_pct.group(1) and overlap >= 0.22)
            mismatch_kind = "deadline" if different_deadline else "numeric commitment" if different_metric else None
            if mismatch_kind:
                new_value = new.deadline_text if different_deadline else new_pct.group(0)
                old_value = old.deadline_text if different_deadline else old_pct.group(0)
                evidence = [
                    {"document_id": current_doc.id, "document": current_doc.title, "text": new.source_text, "deadline": new_value},
                    {"document_id": old_doc.id, "document": old_doc.title, "text": old.source_text, "deadline": old_value},
                ]
                title = f"Potential {mismatch_kind} inconsistency: {new_value} vs {old_value}"
                exists = next((f for f in db.query(Finding).filter(Finding.title == title).all() if current_doc.id in (f.document_ids or [])), None)
                if not exists:
                    db.add(Finding(finding_type="POTENTIAL_INCONSISTENCY", severity="REVIEW", title=title,
                        description="Related provisions contain different time limits or numeric commitments. This is a candidate for human review; party roles, scope, trigger definitions, precedence and exceptions have not been resolved.",
                        document_ids=[current_doc.id, old_doc.id], evidence=evidence, confidence=round(overlap, 2)))
                edge_key = (f"provision:{new.id}", f"provision:{old.id}", "POTENTIALLY_INCONSISTENT_WITH")
                edge = db.query(GraphEdge).filter_by(source_id=edge_key[0], target_id=edge_key[1], relation=edge_key[2]).first()
                if not edge and edge_key not in pending_edges:
                    db.add(GraphEdge(source_id=edge_key[0], source_type="Provision", target_id=edge_key[1], target_type="Provision", relation=edge_key[2], provenance="DETERMINISTIC_CANDIDATE_MATCH", confidence=round(overlap, 2), review_status="REQUIRES_HUMAN_REVIEW"))
                    pending_edges.add(edge_key)
            # Link shared terms as possible conceptual dependencies.
            elif same_topic:
                edge_key = (f"doc:{current_doc.id}", f"doc:{old_doc.id}", "SHARES_TOPIC_WITH")
                edge = db.query(GraphEdge).filter_by(source_id=edge_key[0], target_id=edge_key[1], relation=edge_key[2]).first()
                if not edge and edge_key not in pending_edges:
                    db.add(GraphEdge(source_id=edge_key[0], source_type="Document", target_id=edge_key[1], target_type="Document", relation=edge_key[2], provenance="TERM_OVERLAP", confidence=round(overlap, 2), review_status="UNVERIFIED"))
                    pending_edges.add(edge_key)
