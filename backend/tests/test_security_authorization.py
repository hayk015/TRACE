"""Authorization, middleware, security header, and hardening tests."""

from __future__ import annotations

from collections.abc import AsyncGenerator

from datetime import datetime, timezone
from uuid import UUID

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app import database
from app.api import auth as auth_api
from app.api import firebase as firebase_api
from app.api.auth import create_access_token, get_password_hash
from app.config import Settings, settings
from app.database import get_db
from app.demo_runtime import reset_runtime
from app.firebase_service import download_document_from_storage
from app.main import app
from app.models.user import User, UserRole


def _user(email: str, role: UserRole, uid: str) -> User:
    return User(
        id=UUID(uid),
        email=email,
        hashed_password=get_password_hash("RoleTestPass!2026"),
        full_name=role.value.title(),
        role=role,
        is_active=True,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )


@pytest_asyncio.fixture
async def role_tokens(monkeypatch):
    admin = _user("admin@trace.ai", UserRole.ADMIN, "00000000-0000-0000-0000-000000000010")
    analyst = _user("analyst@trace.ai", UserRole.ANALYST, "00000000-0000-0000-0000-000000000011")
    viewer = _user("viewer@trace.ai", UserRole.VIEWER, "00000000-0000-0000-0000-000000000012")
    monkeypatch.setattr(auth_api, "DEMO_USERS", {u.email: u for u in (admin, analyst, viewer)})
    return {
        "ADMIN": create_access_token({"sub": admin.email, "user_id": str(admin.id), "role": "ADMIN"}),
        "ANALYST": create_access_token({"sub": analyst.email, "user_id": str(analyst.id), "role": "ANALYST"}),
        "VIEWER": create_access_token({"sub": viewer.email, "user_id": str(viewer.id), "role": "VIEWER"}),
    }


@pytest_asyncio.fixture
async def sec_client(monkeypatch, tmp_path) -> AsyncGenerator[AsyncClient, None]:
    monkeypatch.setattr(database, "is_database_available", False)
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "SECRET_KEY", "round4-security-test-secret-32chars")
    monkeypatch.setattr(settings, "DEMO_LOGIN_PASSWORD", "test-demo-password-2026")
    monkeypatch.setattr(settings, "NEO4J_URI", "")
    monkeypatch.setattr(settings, "NEO4J_USER", "")
    monkeypatch.setattr(settings, "NEO4J_USERNAME", "")
    monkeypatch.setattr(settings, "NEO4J_PASSWORD", "")
    reset_runtime()

    async def no_database() -> AsyncGenerator[None, None]:
        yield None

    app.dependency_overrides[get_db] = no_database
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    app.dependency_overrides.pop(get_db, None)
    reset_runtime()


# ---------------------------------------------------------------------------
# Public health & status endpoints
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/health", "/api/v1/firebase/status", "/api/v1/copilot/status"])
async def test_public_status_endpoints_accessible_without_auth(sec_client, path):
    res = await sec_client.get(path)
    assert res.status_code == 200


# ---------------------------------------------------------------------------
# Authorization enforcement on sensitive endpoints (Demo Mode)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("GET", "/api/v1/dashboard/overview", {}),
        ("GET", "/api/v1/findings", {}),
        ("PATCH", "/api/v1/findings/FIND-1024/status?status=RESOLVED", {}),
        ("GET", "/api/v1/documents", {}),
        ("POST", "/api/v1/documents/upload", {"files": {"file": ("unauth.txt", b"hello", "text/plain")}}),
        ("GET", "/api/v1/graph", {}),
        ("POST", "/api/v1/copilot/reload", {}),
        ("POST", "/api/v1/dashboard/demo/reset", {}),
    ],
)
async def test_sensitive_endpoints_require_auth_in_demo_mode(sec_client, method, path, kwargs):
    """Security check: endpoints exposing workspace data or mutating state must require auth."""
    res = await sec_client.request(method, path, **kwargs)
    assert res.status_code == 401, f"{method} {path} returned {res.status_code} without authentication"


@pytest.mark.asyncio
async def test_firebase_report_and_graph_endpoints_require_auth(sec_client, monkeypatch):
    """Security check: Firebase report and graph sync routes must require authentication."""
    monkeypatch.setattr(firebase_api, "is_firebase_available", lambda: True)
    monkeypatch.setattr(
        firebase_api,
        "save_policy_report_to_firebase",
        lambda **_kwargs: {"report_id": "report_mock"},
    )
    monkeypatch.setattr(firebase_api, "list_policy_reports_from_firebase", lambda limit=50: [])
    monkeypatch.setattr(firebase_api, "get_graph_snapshot_from_firebase", lambda _id="latest": {"nodes": [], "edges": []})

    async def fake_sync(**_kwargs):
        return {"node_count": 0, "edge_count": 0}

    monkeypatch.setattr(firebase_api, "sync_neo4j_graph_to_firebase", fake_sync)

    checks = [
        ("POST", "/api/v1/firebase/reports", {"json": {"title": "Unauth Report"}}),
        ("GET", "/api/v1/firebase/reports", {}),
        ("POST", "/api/v1/firebase/reports/upload", {"data": {"title": "Unauth"}, "files": {"file": ("evil.exe", b"MZ", "application/octet-stream")}}),
        ("POST", "/api/v1/firebase/graph/sync", {"json": {}}),
        ("GET", "/api/v1/firebase/graph/latest", {}),
    ]
    failures = []
    for method, path, kwargs in checks:
        res = await sec_client.request(method, path, **kwargs)
        if res.status_code != 401:
            failures.append(f"{method} {path} -> {res.status_code}")
    assert not failures, f"Unauthenticated access allowed on Firebase routes: {failures}"


# ---------------------------------------------------------------------------
# Production mode middleware (DEMO_MODE=False)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_production_middleware_blocks_unauthenticated_and_allows_public(sec_client, monkeypatch):
    monkeypatch.setattr(settings, "DEMO_MODE", False)

    for public in ("/health", "/api/v1/firebase/status", "/api/v1/copilot/status", "/api/v1/copilot/models"):
        assert (await sec_client.get(public)).status_code == 200

    for protected in (
        "/api/v1/dashboard/overview",
        "/api/v1/documents",
        "/api/v1/findings",
        "/api/v1/graph",
        "/api/v1/firebase/reports",
    ):
        res = await sec_client.get(protected)
        assert res.status_code == 401, f"Expected 401 for {protected}, got {res.status_code}"

    # Invalid bearer token when Firebase Auth is unavailable -> 503; when available -> 401
    import app.main as main_mod
    monkeypatch.setattr(main_mod, "is_firebase_auth_available", lambda: False)
    assert (
        await sec_client.get("/api/v1/documents", headers={"Authorization": "Bearer fake"})
    ).status_code == 503

    monkeypatch.setattr(main_mod, "is_firebase_auth_available", lambda: True)

    def _reject(_token):
        raise ValueError("bad token")

    monkeypatch.setattr(main_mod, "verify_firebase_id_token", _reject)
    assert (
        await sec_client.get("/api/v1/documents", headers={"Authorization": "Bearer fake"})
    ).status_code == 401


@pytest.mark.asyncio
async def test_firebase_auth_sync_handles_unconfigured_and_invalid_token(sec_client, monkeypatch):
    monkeypatch.setattr(firebase_api, "is_firebase_auth_available", lambda: False)
    res_503 = await sec_client.post("/api/v1/firebase/auth/sync", json={"id_token": "abc"})
    assert res_503.status_code == 503

    monkeypatch.setattr(firebase_api, "is_firebase_auth_available", lambda: True)

    def _invalid(_token):
        raise ValueError("invalid")

    monkeypatch.setattr(firebase_api, "verify_firebase_id_token", _invalid)
    res_401 = await sec_client.post("/api/v1/firebase/auth/sync", json={"id_token": "bad"})
    assert res_401.status_code == 401


# ---------------------------------------------------------------------------
# Storage prefix isolation & upload validation
# ---------------------------------------------------------------------------


def test_firebase_storage_download_blocks_cross_user_and_traversal(monkeypatch):
    import app.firebase_service as fb_svc

    monkeypatch.setattr(fb_svc, "init_firebase", lambda: True)
    monkeypatch.setattr(fb_svc, "_bucket", object())

    with pytest.raises(ValueError):
        download_document_from_storage("documents/other-user/secret.pdf", uid="alice")

    with pytest.raises(ValueError):
        download_document_from_storage("documents/alice/../bob/secret.pdf", uid="alice")


@pytest.mark.asyncio
async def test_documents_upload_storage_requires_firebase_token(sec_client):
    res = await sec_client.post(
        "/api/v1/documents/upload/storage",
        json={"storage_path": "documents/u1/test.pdf", "filename": "test.pdf"},
    )
    assert res.status_code == 401


# ---------------------------------------------------------------------------
# Security headers & default configuration checks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_security_headers_present_on_api_and_health(sec_client):
    res = await sec_client.get("/api/v1/firebase/status")
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("x-frame-options") == "DENY"
    assert res.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert "no-store" in res.headers.get("cache-control", "")
    assert res.headers.get("pragma") == "no-cache"


@pytest.mark.asyncio
async def test_content_security_policy_header_present(sec_client):
    """Security check: responses should set a Content-Security-Policy header."""
    res = await sec_client.get("/api/v1/firebase/status")
    assert res.headers.get("content-security-policy"), "Missing Content-Security-Policy header"


def test_default_settings_do_not_enable_demo_mode_or_use_hardcoded_secret():
    """Security check: insecure defaults must not ship hardcoded SECRET_KEY or DEMO_MODE=True."""
    defaults = Settings(_env_file=None)
    assert defaults.DEMO_MODE is False, "DEMO_MODE defaults to True (bypasses production auth middleware)"
    assert defaults.SECRET_KEY != "trace-default-secret-key-32-chars-long", (
        "SECRET_KEY uses a hardcoded default value"
    )


@pytest.mark.asyncio
async def test_role_based_access_on_mutating_and_admin_endpoints(sec_client, role_tokens):
    viewer_headers = {"Authorization": f"Bearer {role_tokens['VIEWER']}"}
    analyst_headers = {"Authorization": f"Bearer {role_tokens['ANALYST']}"}
    admin_headers = {"Authorization": f"Bearer {role_tokens['ADMIN']}"}

    # VIEWER can read workspace data
    assert (await sec_client.get("/api/v1/dashboard/overview", headers=viewer_headers)).status_code == 200
    assert (await sec_client.get("/api/v1/documents", headers=viewer_headers)).status_code == 200
    assert (await sec_client.get("/api/v1/findings", headers=viewer_headers)).status_code == 200
    assert (await sec_client.get("/api/v1/graph", headers=viewer_headers)).status_code == 200

    # VIEWER is blocked from mutating/admin routes
    assert (
        await sec_client.patch(
            "/api/v1/findings/FIND-1024/status?status=RESOLVED", headers=viewer_headers
        )
    ).status_code == 403
    assert (
        await sec_client.post(
            "/api/v1/documents/upload",
            headers=viewer_headers,
            files={"file": ("v.txt", b"hello", "text/plain")},
        )
    ).status_code == 403
    assert (await sec_client.post("/api/v1/dashboard/demo/reset", headers=viewer_headers)).status_code == 403
    assert (await sec_client.post("/api/v1/copilot/reload", headers=viewer_headers)).status_code == 403

    # ANALYST can mutate findings/documents but is blocked from ADMIN-only endpoints
    assert (
        await sec_client.patch(
            "/api/v1/findings/FIND-1024/status?status=UNDER_REVIEW", headers=analyst_headers
        )
    ).status_code == 200
    assert (await sec_client.post("/api/v1/dashboard/demo/reset", headers=analyst_headers)).status_code == 403
    assert (await sec_client.post("/api/v1/copilot/reload", headers=analyst_headers)).status_code == 403

    # ADMIN can perform demo reset
    assert (await sec_client.post("/api/v1/dashboard/demo/reset", headers=admin_headers)).status_code == 200


@pytest.mark.asyncio
async def test_firebase_report_upload_validates_extension_size_and_auth(sec_client, role_tokens, monkeypatch):
    monkeypatch.setattr(firebase_api, "is_firebase_available", lambda: True)
    saved_calls = []

    def _fake_save(**kwargs):
        saved_calls.append(kwargs)
        return {"report_id": kwargs["report_id"], "file_url": f"gs://bucket/policy_reports/{kwargs['report_id']}/{kwargs['file_name']}"}

    monkeypatch.setattr(firebase_api, "save_policy_report_to_firebase", _fake_save)
    analyst_headers = {"Authorization": f"Bearer {role_tokens['ANALYST']}"}

    bad_ext = await sec_client.post(
        "/api/v1/firebase/reports/upload",
        headers=analyst_headers,
        data={"title": "Bad"},
        files={"file": ("evil.exe", b"MZ", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    too_big = await sec_client.post(
        "/api/v1/firebase/reports/upload",
        headers=analyst_headers,
        data={"title": "Huge"},
        files={"file": ("huge.pdf", b"x" * (25 * 1024 * 1024 + 1), "application/pdf")},
    )
    assert too_big.status_code == 413

    ok = await sec_client.post(
        "/api/v1/firebase/reports/upload",
        headers=analyst_headers,
        data={"title": "Valid", "user_uid": "spoofed-uid"},
        files={"file": ("../../report.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert ok.status_code == 200
    assert saved_calls[0]["file_name"] == "report.pdf"
    assert saved_calls[0]["user_uid"] == "00000000-0000-0000-0000-000000000011"
    assert saved_calls[0]["file_name"] not in {"../../report.pdf"}
