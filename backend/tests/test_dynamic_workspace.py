"""Integration tests for the standalone hackathon workspace.

These tests exercise the FastAPI routes together with the in-memory runtime,
without requiring PostgreSQL, Redis, Neo4j, or an external LLM.
"""

import asyncio
import hashlib
import importlib
import time
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app import database
from app.config import settings
from app.database import get_db
from app.demo_runtime import get_proof, reset_runtime
from app.main import app

documents_api = importlib.import_module("app.api.documents")
copilot_api = importlib.import_module("app.api.copilot")
graph_api = importlib.import_module("app.api.graph")


@pytest_asyncio.fixture
async def standalone_client(monkeypatch, tmp_path) -> AsyncGenerator[AsyncClient, None]:
    """Use the same no-Postgres mode that a judge gets during the demo."""

    monkeypatch.setattr(database, "is_database_available", False)
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "SECRET_KEY", "test-only-secret")
    monkeypatch.setattr(settings, "DEMO_LOGIN_PASSWORD", "password123")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "NEO4J_URI", "")
    monkeypatch.setattr(settings, "NEO4J_USER", "")
    monkeypatch.setattr(settings, "NEO4J_USERNAME", "")
    monkeypatch.setattr(settings, "NEO4J_PASSWORD", "")
    from app.api import auth as auth_api
    test_demo_user = auth_api.User(
        id=auth_api.UUID("00000000-0000-0000-0000-000000000001"),
        email="demo@trace.ai",
        hashed_password=auth_api.get_password_hash("password123"),
        full_name="John Doe",
        role=auth_api.UserRole.ANALYST,
        is_active=True,
        created_at=auth_api.datetime.now(auth_api.timezone.utc),
        updated_at=auth_api.datetime.now(auth_api.timezone.utc),
    )
    monkeypatch.setattr(auth_api, "DEMO_USERS", {test_demo_user.email: test_demo_user})
    token = auth_api.create_access_token(
        {"sub": test_demo_user.email, "user_id": str(test_demo_user.id), "role": test_demo_user.role.value}
    )
    reset_runtime()

    async def no_database() -> AsyncGenerator[None, None]:
        yield None

    app.dependency_overrides[get_db] = no_database
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        yield client
    app.dependency_overrides.pop(get_db, None)
    reset_runtime()


async def wait_for_document_status(client: AsyncClient, document_id: str, expected: str) -> dict:
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        response = await client.get(f"/api/v1/documents/{document_id}")
        assert response.status_code == 200
        document = response.json()
        if document["processing_status"] == expected:
            return document
        await asyncio.sleep(0.1)
    raise AssertionError(f"document {document_id} did not reach {expected}")


@pytest.mark.asyncio
async def test_upload_processes_document_and_updates_findings_graph_and_kpis(standalone_client):
    baseline = await standalone_client.get("/api/v1/dashboard/kpis")
    assert baseline.status_code == 200

    response = await standalone_client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "Vendor_Incident_Terms.txt",
                b"The vendor must notify TRACE within 6 hours of a security incident.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200
    uploaded = response.json()
    document = await wait_for_document_status(standalone_client, uploaded["id"], "READY")

    findings = (await standalone_client.get("/api/v1/findings")).json()
    uploaded_finding = next(item for item in findings["items"] if item["reference"].startswith("FIND-1028"))
    graph = (await standalone_client.get("/api/v1/graph")).json()
    node_ids = {node["id"] for node in graph["nodes"]}
    edge_pairs = {(edge["source"], edge["target"]) for edge in graph["edges"]}
    kpis = (await standalone_client.get("/api/v1/dashboard/kpis")).json()

    assert document["metadata_json"]["obligations_extracted"] == 1
    assert document["file_hash"] == hashlib.sha256(
        b"The vendor must notify TRACE within 6 hours of a security incident."
    ).hexdigest()
    assert f"doc:{uploaded['id']}" in node_ids
    assert f"finding:{uploaded_finding['reference']}" in node_ids
    assert any(source == f"doc:{uploaded['id']}" for source, _ in edge_pairs)
    assert kpis["total_documents"] == baseline.json()["total_documents"] + 1
    assert 0.0 <= baseline.json()["overall_compliance_score"] <= 100.0
    assert 0.0 <= kpis["overall_compliance_score"] <= 100.0
    assert kpis["overall_compliance_score"] < baseline.json()["overall_compliance_score"]


@pytest.mark.asyncio
async def test_upload_rejects_unsupported_extension(standalone_client):
    response = await standalone_client.post(
        "/api/v1/documents/upload",
        files={"file": ("payload.exe", b"not a document", "application/octet-stream")},
    )

    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


@pytest.mark.asyncio
async def test_uploaded_document_proof_is_available_by_document_id(standalone_client):
    response = await standalone_client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "proof_lookup.txt",
                b"The organization must notify the compliance officer within 6 hours.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200
    document = response.json()
    proof = get_proof(document["id"])
    assert proof is not None
    assert proof["obligations"]


@pytest.mark.asyncio
async def test_graph_reports_neo4j_disconnected_state(standalone_client):
    response = await standalone_client.get("/api/v1/graph")

    assert response.status_code == 200
    body = response.json()
    assert body["neo4j"]["status"] == "not_configured"
    assert body["neo4j"]["connected"] is False
    assert body["source"] == "TRACE workspace (Neo4j unavailable)"


@pytest.mark.asyncio
async def test_graph_handles_neo4j_connection_failure(standalone_client, monkeypatch):
    async def unavailable_status():
        return {
            "status": "disconnected",
            "connected": False,
            "message": "Neo4j is unreachable. Check Aura availability and backend credentials.",
            "error_type": "ServiceUnavailable",
        }

    monkeypatch.setattr(graph_api, "neo4j_connection_status", unavailable_status)
    response = await standalone_client.get("/api/v1/graph")

    assert response.status_code == 200
    body = response.json()
    assert body["neo4j"]["status"] == "disconnected"
    assert body["neo4j"]["connected"] is False
    assert "credentials" in body["neo4j"]["message"]
    assert body["source"] == "TRACE workspace (Neo4j unavailable)"


@pytest.mark.asyncio
async def test_upload_rejects_documents_over_size_limit(standalone_client):
    response = await standalone_client.post(
        "/api/v1/documents/upload",
        files={"file": ("large.txt", b"x" * (25 * 1024 * 1024 + 1), "text/plain")},
    )

    assert response.status_code == 413


@pytest.mark.asyncio
async def test_offline_upload_does_not_require_database(standalone_client):
    response = await standalone_client.post(
        "/api/v1/documents/upload",
        files={"file": ("offline.txt", b"The organization must retain logs.", "text/plain")},
    )

    assert response.status_code == 200
    assert response.json()["source_connector"] == "MANUAL_UPLOAD"


@pytest.mark.asyncio
async def test_processing_failure_is_visible_in_document_status(standalone_client, monkeypatch):
    def broken_extractor(file_path: str, filename: str | None = None) -> str:
        raise RuntimeError("parser unavailable")

    monkeypatch.setattr(documents_api, "extract_text", broken_extractor)
    response = await standalone_client.post(
        "/api/v1/documents/upload",
        files={"file": ("broken.txt", b"content", "text/plain")},
    )
    assert response.status_code == 200

    failed = await wait_for_document_status(standalone_client, response.json()["id"], "FAILED")
    assert failed["metadata_json"]["processing_stage"] == "failed"
    assert "parser unavailable" in failed["metadata_json"]["error"]


@pytest.mark.asyncio
async def test_auth_requires_credentials_and_rejects_wrong_demo_password(standalone_client):
    no_token = await standalone_client.get("/api/v1/auth/me", headers={"Authorization": ""})
    wrong_password = await standalone_client.post(
        "/api/v1/auth/login",
        data={"username": "demo@trace.ai", "password": "wrong-password"},
    )
    valid = await standalone_client.post(
        "/api/v1/auth/login",
        data={"username": "demo@trace.ai", "password": "password123"},
    )

    assert no_token.status_code == 401
    assert wrong_password.status_code == 401
    assert valid.status_code == 200
    assert valid.json()["token_type"] == "bearer"


@pytest.mark.asyncio
async def test_register_and_login_with_new_credentials(standalone_client):
    reg = await standalone_client.post(
        "/api/v1/auth/register",
        json={
            "email": "newuser@trace.ai",
            "password": "securepassword123",
            "full_name": "New Compliance User",
            "role": "ANALYST",
        },
    )
    assert reg.status_code == 201
    assert reg.json()["email"] == "newuser@trace.ai"
    assert reg.json()["full_name"] == "New Compliance User"

    # Login with the newly created credentials
    login_res = await standalone_client.post(
        "/api/v1/auth/login",
        data={"username": "newuser@trace.ai", "password": "securepassword123"},
    )
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]

    # Verify /me with token
    me = await standalone_client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}
    )
    assert me.status_code == 200
    assert me.json()["email"] == "newuser@trace.ai"
    assert me.json()["full_name"] == "New Compliance User"


@pytest.mark.asyncio
async def test_invalid_bearer_token_is_rejected(standalone_client):
    response = await standalone_client.get(
        "/api/v1/auth/me", headers={"Authorization": "Bearer definitely-invalid"}
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_database_read_failure_falls_back_to_runtime_workspace(standalone_client):
    class BrokenSession:
        async def execute(self, *_args, **_kwargs):
            raise RuntimeError("database unavailable")

    async def broken_database() -> AsyncGenerator[BrokenSession, None]:
        yield BrokenSession()

    app.dependency_overrides[get_db] = broken_database
    response = await standalone_client.get("/api/v1/documents")

    assert response.status_code == 200
    assert response.json()["total"] >= 1


@pytest.mark.asyncio
async def test_database_write_failure_still_keeps_upload_available(standalone_client):
    class BrokenSession:
        def add(self, _item):
            raise RuntimeError("database write failed")

        async def commit(self):
            raise AssertionError("commit should not be reached")

        async def refresh(self, _item):
            raise AssertionError("refresh should not be reached")

        async def rollback(self):
            return None

    async def broken_database() -> AsyncGenerator[BrokenSession, None]:
        yield BrokenSession()

    app.dependency_overrides[get_db] = broken_database
    response = await standalone_client.post(
        "/api/v1/documents/upload",
        files={"file": ("db-fallback.txt", b"The vendor must notify within 24 hours.", "text/plain")},
    )

    assert response.status_code == 200
    assert response.json()["source_connector"] == "MANUAL_UPLOAD"


@pytest.mark.asyncio
async def test_copilot_uses_uploaded_evidence_and_server_verified_citations(standalone_client, monkeypatch):
    async def fake_complete(messages, temperature=0.1):
        user_context = messages[-1]["content"]
        assert "Vendor_Incident_Terms.txt" in user_context
        assert "within 6 hours" in user_context
        return "The retrieved source states that the vendor must notify TRACE within 6 hours."

    monkeypatch.setattr(copilot_api.llm_service, "complete", fake_complete)
    uploaded = await standalone_client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "Vendor_Incident_Terms.txt",
                b"The vendor must notify TRACE within 6 hours of a security incident.",
                "text/plain",
            )
        },
    )
    await wait_for_document_status(standalone_client, uploaded.json()["id"], "READY")

    response = await standalone_client.post(
        "/api/v1/copilot/message",
        json={"message": "vendor notify 6 hours security incident"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "trace-grounded-engine"
    assert "6 hours" in body["response"]
    assert body["citations"]
    assert all(item["verified"] is True and item["source_id"] for item in body["citations"])
    assert any(item["doc"] == "Vendor_Incident_Terms.txt" for item in body["citations"])


@pytest.mark.asyncio
async def test_copilot_includes_neo4j_context_in_local_llama_prompt(standalone_client, monkeypatch):
    async def fake_graph():
        return {
            "nodes": [
                {"id": "vendor:cloudhost", "label": "CloudHost", "type": "vendor", "details": "Infrastructure provider"},
                {"id": "reg:certin", "label": "CERT-In", "type": "regulation", "details": "Incident reporting authority"},
            ],
            "edges": [
                {"id": "edge:cloudhost:certin", "source": "vendor:cloudhost", "target": "reg:certin", "label": "reviewed_against"},
            ],
        }

    async def fake_complete(messages, temperature=0.1):
        user_context = messages[-1]["content"]
        assert "KNOWLEDGE GRAPH CONTEXT" in user_context
        assert "CloudHost" in user_context
        assert "reviewed_against" in user_context
        return "CloudHost is connected to CERT-In through the reviewed_against relationship."

    monkeypatch.setattr(database, "is_database_available", True)
    monkeypatch.setattr(copilot_api, "fetch_graph", fake_graph)
    monkeypatch.setattr(copilot_api.llm_service, "complete", fake_complete)

    response = await standalone_client.post(
        "/api/v1/copilot/message",
        json={"message": "What is the CloudHost relationship with CERT-In?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "trace-grounded-engine"
    assert body["graph_context_used"] is True
    assert body["graph_source"] == "Neo4j knowledge graph"
    assert any(item["label"] == "CloudHost" for item in body["graph_references"])


@pytest.mark.asyncio
async def test_copilot_labels_local_model_failure_instead_of_fabricating(standalone_client, monkeypatch):
    async def unavailable(*_args, **_kwargs):
        raise RuntimeError("Ollama is not running")

    monkeypatch.setattr(copilot_api.llm_service, "complete", unavailable)
    response = await standalone_client.post(
        "/api/v1/copilot/message",
        json={"message": "CloudHost 72 hours CERT-In 6 hours"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "offline-evidence"
    assert "Offline evidence-only mode" in body["response"]
    assert body["citations"]


@pytest.mark.asyncio
async def test_copilot_status_reports_grounded_fallback_when_key_is_missing(standalone_client, monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "")

    response = await standalone_client.get("/api/v1/copilot/status")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "online"
    assert body["provider"] == "trace-grounded-engine"
    assert body["model"] == "TRACE grounded synthesis"


@pytest.mark.asyncio
async def test_copilot_rejects_empty_message(standalone_client):
    response = await standalone_client.post("/api/v1/copilot/message", json={"message": ""})

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_copilot_stream_emits_tokens_citations_and_done(standalone_client, monkeypatch):
    async def fake_stream(messages, temperature=0.1):
        assert "CERT-In" in messages[-1]["content"]
        yield "Grounded "
        yield "answer."

    monkeypatch.setattr(copilot_api.llm_service, "stream", fake_stream)
    response = await standalone_client.post(
        "/api/v1/copilot/stream",
        json={"message": "CloudHost 72 hours CERT-In 6 hours"},
    )

    assert response.status_code == 200
    assert '"type": "token"' in response.text
    assert '"content": "Grounded answer."' in response.text
    assert '"type": "citations"' in response.text
    assert '"verified": true' in response.text
    assert '"type": "done"' in response.text
