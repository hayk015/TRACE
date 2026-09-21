import io
import time
import httpx

FRONTEND_URL = "http://localhost:3000"
BACKEND_URL = "http://127.0.0.1:8000"

def test_frontend():
    print("--- Testing Frontend Pages ---")
    frontend_pages = [
        "/",
        "/dashboard",
        "/documents",
        "/findings",
        "/findings/FIND-1024",
        "/graph",
        "/copilot",
    ]
    with httpx.Client(base_url=FRONTEND_URL, timeout=30.0) as client:
        for page in frontend_pages:
            r = client.get(page)
            print(f"Frontend [{r.status_code}] {page} ({len(r.text)} bytes)")
            assert r.status_code == 200, f"Frontend page {page} failed with status {r.status_code}"

def test_auth():
    print("\n--- Testing Backend Auth ---")
    with httpx.Client(base_url=BACKEND_URL, timeout=10.0) as client:
        invalid = client.post("/api/v1/auth/login", data={
            "username": "demo@trace.ai",
            "password": "wrong-password",
        })
        assert invalid.status_code == 401

        r = client.post("/api/v1/auth/login", data={
            "username": "demo@trace.ai",
            "password": "password123"
        })
        assert r.status_code == 200, r.text
        print(f"Auth Login [{r.status_code}]: token received={bool(r.json().get('access_token'))}")
        token = r.json().get("access_token")
        assert token

        headers = {"Authorization": f"Bearer {token}"} if token else {}
        r = client.get("/api/v1/auth/me", headers=headers)
        assert r.status_code == 200, r.text
        assert r.json().get("email") == "demo@trace.ai"
        print(f"Auth Me [{r.status_code}]: user={r.json().get('email')}")

def test_pipeline():
    print("\n--- Testing Document Upload & Analysis Pipeline ---")
    sample_text = (
        "VENDOR AGREEMENT FOR CLOUD SERVICES\n"
        "Clause 5.1: The Vendor shall maintain all system audit logs for a minimum period of 90 days.\n"
        "Clause 8.2: In the event of a security incident or suspected breach, Vendor must report to Customer within 48 hours."
    )

    with httpx.Client(base_url=BACKEND_URL, timeout=15.0) as client:
        files = {
            "file": ("Vendor_Audit_Terms.txt", io.BytesIO(sample_text.encode("utf-8")), "text/plain")
        }
        r = client.post("/api/v1/documents/upload", files=files)
        assert r.status_code == 200, r.text
        uploaded_document = r.json()
        assert uploaded_document.get("id")
        print(f"Document Upload [{r.status_code}]: doc_id={r.json().get('id')}")

        time.sleep(2)

        r = client.get("/api/v1/documents")
        assert r.status_code == 200, r.text
        docs = r.json().get("items", [])
        uploaded = [d for d in docs if "Vendor_Audit_Terms" in d.get("filename", "")]
        assert uploaded, "uploaded document was not returned by the API"
        print(f"Document Ingestion: Found uploaded doc in list: {len(uploaded) > 0}")

        r = client.get("/api/v1/findings")
        assert r.status_code == 200, r.text
        findings = r.json().get("items", [])
        assert findings, "document processing did not create a finding"
        print(f"Findings Queue: total findings={len(findings)}")

        r = client.get("/api/v1/graph")
        assert r.status_code == 200, r.text
        graph = r.json()
        assert graph.get("nodes") and graph.get("edges")
        print(f"Knowledge Graph: {len(graph.get('nodes', []))} nodes, {len(graph.get('edges', []))} edges")

        r = client.post("/api/v1/copilot/message", json={"message": "What obligations were extracted from the uploaded vendor terms?"})
        assert r.status_code == 200, r.text
        copilot_resp = r.json()
        assert copilot_resp.get("response") and copilot_resp.get("citations")
        print(f"Copilot Response: {copilot_resp.get('response')[:120]}...")

if __name__ == "__main__":
    test_frontend()
    test_auth()
    test_pipeline()
    print("\nAll end-to-end tests completed!")
