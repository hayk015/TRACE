import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.firebase_service import is_firebase_available

pytestmark = pytest.mark.skipif(
    not is_firebase_available(),
    reason="Firebase credentials not configured in environment"
)

client = TestClient(app)

def test_firebase_status():
    response = client.get("/api/v1/firebase/status")
    assert response.status_code == 200
    data = response.json()
    assert "firebase_connected" in data
    assert data["firebase_connected"] is True
    assert data["features"]["firestore"] is True

def test_firebase_graph_sync_and_fetch():
    # Sync graph
    sync_resp = client.post("/api/v1/firebase/graph/sync", json={})
    assert sync_resp.status_code == 200
    sync_data = sync_resp.json()
    assert sync_data["status"] == "success"
    assert sync_data["node_count"] > 0

    # Retrieve latest graph from Firestore
    get_resp = client.get("/api/v1/firebase/graph/latest")
    assert get_resp.status_code == 200
    graph_data = get_resp.json()
    assert "nodes" in graph_data
    assert "edges" in graph_data
    assert len(graph_data["nodes"]) > 0

def test_firebase_policy_reports():
    payload = {
        "title": "Automated Unit Test Compliance Report",
        "description": "Verifying Firebase Firestore storage pipeline",
        "status": "CONFIRMED",
        "risk_score": 75.0,
        "conflict_confidence": 88.0,
        "priority": "HIGH",
        "findings": [{"id": "TEST-01", "name": "Test finding"}],
    }
    create_resp = client.post("/api/v1/firebase/reports", json=payload)
    assert create_resp.status_code == 200
    created_data = create_resp.json()
    assert created_data["status"] == "success"
    report_id = created_data["report"]["report_id"]

    # Retrieve single report
    single_resp = client.get(f"/api/v1/firebase/reports/{report_id}")
    assert single_resp.status_code == 200
    assert single_resp.json()["title"] == payload["title"]

    # List reports
    list_resp = client.get("/api/v1/firebase/reports")
    assert list_resp.status_code == 200
    assert list_resp.json()["count"] >= 1
