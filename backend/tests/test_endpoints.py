import math
from datetime import datetime, timezone
from uuid import UUID
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from app.api import auth as auth_api
from app.api.auth import create_access_token, get_password_hash
from app.config import settings
from app.main import app
from app.models.user import User, UserRole

@pytest_asyncio.fixture
async def api_client(monkeypatch):
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "SECRET_KEY", "endpoints-test-secret-key-32-chars")
    monkeypatch.setattr(settings, "DEMO_LOGIN_PASSWORD", "test-demo-password-2026")
    user = User(
        id=UUID("00000000-0000-0000-0000-000000000001"),
        email="demo@trace.ai",
        hashed_password=get_password_hash("test-demo-password-2026"),
        full_name="John Doe",
        role=UserRole.ANALYST,
        is_active=True,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    monkeypatch.setattr(auth_api, "DEMO_USERS", {user.email: user})
    token = create_access_token({"sub": user.email, "user_id": str(user.id), "role": user.role.value})
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": f"Bearer {token}"},
    ) as ac:
        yield ac

@pytest.mark.asyncio
async def test_health_check(api_client):
    response = await api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

@pytest.mark.asyncio
async def test_dashboard_kpis(api_client):
    response = await api_client.get("/api/v1/dashboard/kpis")
    assert response.status_code == 200
    data = response.json()
    assert "total_documents" in data
    assert "total_conflicts" in data
    assert "overall_compliance_score" in data
    score = data["overall_compliance_score"]
    assert isinstance(score, (int, float)) and not isinstance(score, bool)
    assert math.isfinite(score)
    assert 0.0 <= score <= 100.0

@pytest.mark.asyncio
async def test_dashboard_compliance_areas(api_client):
    response = await api_client.get("/api/v1/dashboard/compliance-areas")
    assert response.status_code == 200
    data = response.json()
    assert "Cybersecurity" in data

@pytest.mark.asyncio
async def test_finding_demo_proof_bundle(api_client):
    response = await api_client.get("/api/v1/findings/FIND-1024")
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == "FIND-1024"
    assert data["title"] is not None
    assert len(data.get("evidence", [])) > 0

@pytest.mark.asyncio
async def test_findings_list(api_client):
    response = await api_client.get("/api/v1/findings")
    assert response.status_code == 200
    data = response.json()
    assert "items" in data
    assert len(data["items"]) >= 1

@pytest.mark.asyncio
async def test_dashboard_overview(api_client):
    response = await api_client.get("/api/v1/dashboard/overview")
    assert response.status_code == 200
    data = response.json()
    assert "kpis" in data
    assert "compliance_areas" in data
    assert "risk_distribution" in data
    assert "overall_compliance_score" in data["kpis"]
    score = data["kpis"]["overall_compliance_score"]
    assert isinstance(score, (int, float)) and not isinstance(score, bool)
    assert math.isfinite(score)
    assert 0.0 <= score <= 100.0

@pytest.mark.asyncio
async def test_documents_list(api_client):
    response = await api_client.get("/api/v1/documents")
    assert response.status_code == 200
    data = response.json()
    assert "items" in data
    assert len(data["items"]) >= 1

@pytest.mark.asyncio
async def test_knowledge_graph(api_client):
    response = await api_client.get("/api/v1/graph")
    assert response.status_code == 200
    data = response.json()
    assert "nodes" in data
    assert "edges" in data
    assert len(data["nodes"]) >= 1

@pytest.mark.asyncio
async def test_copilot_message(api_client):
    response = await api_client.post("/api/v1/copilot/message", json={"message": "Why is CloudHost critical?"})
    assert response.status_code == 200
    data = response.json()
    assert "response" in data
    assert len(data.get("citations", [])) >= 1
