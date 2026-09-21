import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from app.main import app

@pytest_asyncio.fixture
async def api_client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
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
