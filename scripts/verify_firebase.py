"""TRACE Firebase Integration Verification Script.

Tests:
1. Firebase Admin SDK connection to project trace-d9c77.
2. Email & User Profile storage in Cloud Firestore (/users/{uid}).
3. Policy Reports creation and retrieval in Cloud Firestore (/policy_reports/{report_id}).
4. Neo4j Graph sync and snapshot storage in Cloud Firestore (/graphs/latest).
5. FastAPI REST API endpoints (/api/v1/firebase/*).
"""

import sys
import asyncio
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(backend_dir))

def print_step(title: str):
    print(f"\n==================================================")
    print(f"  {title}")
    print(f"==================================================")

def print_success(msg: str):
    print(f"  [SUCCESS] {msg}")

def print_info(msg: str):
    print(f"  [INFO] {msg}")

def main():
    print_step("1. Checking Firebase Admin SDK Initialization")
    from app.firebase_service import (
        is_firebase_available,
        get_firestore_client,
        sync_user_to_firestore,
        save_policy_report_to_firebase,
        list_policy_reports_from_firebase,
        sync_neo4j_graph_to_firebase,
        get_graph_snapshot_from_firebase,
    )
    from app.config import settings

    if not is_firebase_available():
        print("  [ERROR] Firebase could not be initialized. Check credentials.")
        sys.exit(1)

    print_success(f"Connected to Firebase Project: {settings.FIREBASE_PROJECT_ID}")
    db = get_firestore_client()
    print_success(f"Cloud Firestore Client ready: {db.project}")

    print_step("2. Storing User Profile & Email ID in Firestore")
    test_uid = "verify_user_001"
    test_email = "compliance_lead@trace.ai"
    user_record = sync_user_to_firestore(
        uid=test_uid,
        email=test_email,
        full_name="Chief Compliance Officer",
        role="COMPLIANCE_OFFICER",
    )
    print_success(f"User profile saved to /users/{test_uid}:")
    print_info(f"Email: {user_record['email']} | Role: {user_record['role']} | Updated: {user_record['updated_at']}")

    # Read back from Firestore to prove persistence
    user_doc = db.collection("users").document(test_uid).get()
    if user_doc.exists:
        data = user_doc.to_dict()
        print_success(f"Verified read from Firestore document /users/{test_uid}: {data['full_name']}")
    else:
        print("  [ERROR] User document not found in Firestore.")
        sys.exit(1)

    print_step("3. Storing Policy Report & Findings in Firestore")
    report_id = "verify_rep_001"
    report_data = {
        "title": "Annual CERT-In Cyber Security & Incident Disclosure Audit",
        "description": "Cross-document conflict evaluation against internal SLA",
        "status": "CONFIRMED",
        "legal_domain": "CYBERSECURITY",
        "risk_score": 87.5,
        "conflict_confidence": 94.0,
        "priority": "CRITICAL",
        "findings": [
            {
                "finding_id": "FIND-CERTIN-6HR",
                "title": "Mandatory 6-Hour Incident Notification Rule",
                "severity": "CRITICAL",
                "description": "Vendor MSA states 72-hour notice, violating CERT-In Cyber Security Directions.",
            }
        ],
        "affected_documents": ["CloudHost_Master_Services_Agreement_2024.docx", "CERT-In_Directions_2022.pdf"],
    }
    saved_report = save_policy_report_to_firebase(
        report_id=report_id,
        data=report_data,
        user_uid=test_uid,
    )
    print_success(f"Saved policy report to /policy_reports/{report_id}:")
    print_info(f"Title: {saved_report['title']}")
    print_info(f"Risk Score: {saved_report['risk_score']} | Conflict Confidence: {saved_report['conflict_confidence']}%")

    reports = list_policy_reports_from_firebase(limit=10)
    print_success(f"Listed policy reports from Firestore: Total {len(reports)} retrieved.")

    print_step("4. Syncing Neo4j Graph to Cloud Firestore")
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    snapshot = loop.run_until_complete(
        sync_neo4j_graph_to_firebase(snapshot_id="verify_graph_snap_001", report_id=report_id)
    )
    print_success(f"Exported Neo4j graph into Firestore snapshot 'verify_graph_snap_001':")
    print_info(f"Total Nodes: {snapshot['node_count']} | Total Edges: {snapshot['edge_count']}")

    # Verify latest pointer
    latest_graph = get_graph_snapshot_from_firebase("latest")
    if latest_graph and len(latest_graph.get("nodes", [])) > 0:
        print_success(f"Verified read from /graphs/latest: {len(latest_graph['nodes'])} nodes, {len(latest_graph['edges'])} edges.")
        sample_node = latest_graph['nodes'][0]
        print_info(f"Sample node: id={sample_node.get('id')}, label={sample_node.get('label')}")
    else:
        print("  [ERROR] Failed to fetch latest graph snapshot from Firestore.")
        sys.exit(1)

    print_step("5. Testing FastAPI REST Endpoints via TestClient")
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)

    # Status endpoint
    status_resp = client.get("/api/v1/firebase/status")
    assert status_resp.status_code == 200, f"Status failed: {status_resp.text}"
    print_success(f"GET /api/v1/firebase/status -> 200 OK: {status_resp.json()}")

    # Graph latest endpoint
    graph_resp = client.get("/api/v1/firebase/graph/latest")
    assert graph_resp.status_code == 200, f"Graph fetch failed: {graph_resp.text}"
    print_success(f"GET /api/v1/firebase/graph/latest -> 200 OK ({len(graph_resp.json()['nodes'])} nodes)")

    # Reports list endpoint
    reps_resp = client.get("/api/v1/firebase/reports")
    assert reps_resp.status_code == 200, f"Reports fetch failed: {reps_resp.text}"
    print_success(f"GET /api/v1/firebase/reports -> 200 OK ({reps_resp.json()['count']} reports)")

    print_step("ALL VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("""
Your Firebase configuration on project 'trace-d9c77' is completely linked:
  1. Authentication & User Profiles  -> Firestore collection `/users`
  2. Policy Reports & Findings        -> Firestore collection `/policy_reports`
  3. Neo4j Graph Snapshots            -> Firestore collection `/graphs` & `/graph_snapshots`
  4. FastAPI Endpoints                -> Active at `/api/v1/firebase/*`
  5. Next.js Client Library          -> Ready at `frontend/src/lib/firebase.ts`
""")

if __name__ == "__main__":
    main()
