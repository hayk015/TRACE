"""API tests for /api/v1/auth/register, /api/v1/auth/login, and /api/v1/auth/me."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from jose import jwt

from app import database
from app.api import auth as auth_api
from app.api.auth import create_access_token, get_password_hash
from app.config import settings
from app.database import get_db
from app.main import app
from app.models.user import User, UserRole

TEST_SECRET = "round4-test-secret-key-32-chars-minimum"
DEMO_PASSWORD = "test-demo-password-2026"


@pytest_asyncio.fixture
async def auth_client(monkeypatch) -> AsyncGenerator[AsyncClient, None]:
    monkeypatch.setattr(database, "is_database_available", False)
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "SECRET_KEY", TEST_SECRET)
    monkeypatch.setattr(settings, "DEMO_LOGIN_EMAIL", "demo@trace.ai")
    monkeypatch.setattr(settings, "DEMO_LOGIN_PASSWORD", DEMO_PASSWORD)

    seeded = User(
        id=UUID("00000000-0000-0000-0000-000000000001"),
        email="demo@trace.ai",
        hashed_password=get_password_hash(DEMO_PASSWORD),
        full_name="John Doe",
        role=UserRole.ANALYST,
        is_active=True,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    inactive = User(
        id=UUID("00000000-0000-0000-0000-000000000002"),
        email="inactive@trace.ai",
        hashed_password=get_password_hash("InactivePass!2026"),
        full_name="Inactive User",
        role=UserRole.ANALYST,
        is_active=False,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    monkeypatch.setattr(auth_api, "DEMO_USERS", {seeded.email: seeded, inactive.email: inactive})

    async def no_database() -> AsyncGenerator[None, None]:
        yield None

    app.dependency_overrides[get_db] = no_database
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    app.dependency_overrides.pop(get_db, None)


# ---------------------------------------------------------------------------
# Registration API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_register_valid_analyst_and_viewer_hide_password_fields(auth_client):
    res = await auth_client.post(
        "/api/v1/auth/register",
        json={
            "email": "analyst@trace.ai",
            "password": "StrongPassword!2026",
            "full_name": "Test Analyst",
            "role": "ANALYST",
        },
    )
    assert res.status_code == 201
    body = res.json()
    assert body["email"] == "analyst@trace.ai"
    assert body["role"] == "ANALYST"
    assert body["is_active"] is True
    assert "password" not in body
    assert "hashed_password" not in body

    viewer = await auth_client.post(
        "/api/v1/auth/register",
        json={"email": "viewer@trace.ai", "password": "StrongPassword!2026", "role": "VIEWER"},
    )
    assert viewer.status_code == 201
    assert viewer.json()["role"] == "VIEWER"


@pytest.mark.asyncio
async def test_register_missing_fields_and_invalid_email_return_422(auth_client):
    missing = await auth_client.post("/api/v1/auth/register", json={"email": "x@trace.ai"})
    assert missing.status_code == 422

    bad_email = await auth_client.post(
        "/api/v1/auth/register",
        json={"email": "not-an-email", "password": "StrongPassword!2026"},
    )
    assert bad_email.status_code == 422


@pytest.mark.asyncio
async def test_register_duplicate_email_returns_400(auth_client):
    res = await auth_client.post(
        "/api/v1/auth/register",
        json={"email": "demo@trace.ai", "password": "StrongPassword!2026", "role": "ANALYST"},
    )
    assert res.status_code == 400
    assert "already registered" in res.json()["detail"].lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["SUPERUSER", "COMPLIANCE_OFFICER", "LEGAL_COUNSEL"])
async def test_register_rejects_invalid_and_mismatched_frontend_roles(auth_client, role):
    res = await auth_client.post(
        "/api/v1/auth/register",
        json={"email": f"{role.lower()}@trace.ai", "password": "StrongPassword!2026", "role": role},
    )
    assert res.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("weak_password", ["", "a", "12345"])
async def test_register_rejects_weak_passwords(auth_client, weak_password):
    """Security check: registration should enforce a minimum password policy."""
    res = await auth_client.post(
        "/api/v1/auth/register",
        json={"email": f"weak_{len(weak_password)}@trace.ai", "password": weak_password, "role": "ANALYST"},
    )
    assert res.status_code in {400, 422}, f"Weak password {weak_password!r} was accepted ({res.status_code})"


@pytest.mark.asyncio
async def test_register_blocks_admin_self_registration(auth_client):
    """Security check: public self-registration must never grant ADMIN privileges."""
    res = await auth_client.post(
        "/api/v1/auth/register",
        json={"email": "attacker@trace.ai", "password": "StrongPassword!2026", "role": "ADMIN"},
    )
    assert res.status_code == 403 or res.json().get("role") != "ADMIN", (
        f"Privilege escalation allowed: {res.status_code} {res.json()}"
    )


@pytest.mark.asyncio
async def test_register_disabled_when_demo_mode_off(auth_client, monkeypatch):
    monkeypatch.setattr(settings, "DEMO_MODE", False)
    res = await auth_client.post(
        "/api/v1/auth/register",
        json={"email": "prod@trace.ai", "password": "StrongPassword!2026"},
    )
    assert res.status_code == 403


# ---------------------------------------------------------------------------
# Login API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_login_valid_credentials_returns_signed_jwt(auth_client):
    res = await auth_client.post(
        "/api/v1/auth/login",
        data={"username": "demo@trace.ai", "password": DEMO_PASSWORD},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["token_type"] == "bearer"
    payload = jwt.decode(body["access_token"], TEST_SECRET, algorithms=["HS256"])
    assert payload["sub"] == "demo@trace.ai"
    assert payload["role"] == "ANALYST"
    assert "exp" in payload


@pytest.mark.asyncio
async def test_login_rejects_wrong_password_and_unknown_user(auth_client):
    wrong = await auth_client.post(
        "/api/v1/auth/login",
        data={"username": "demo@trace.ai", "password": "wrong-password"},
    )
    assert wrong.status_code == 401
    assert wrong.headers.get("www-authenticate") == "Bearer"

    unknown = await auth_client.post(
        "/api/v1/auth/login",
        data={"username": "nobody@trace.ai", "password": DEMO_PASSWORD},
    )
    assert unknown.status_code == 401


@pytest.mark.asyncio
async def test_login_rejects_missing_or_malformed_request(auth_client):
    empty = await auth_client.post("/api/v1/auth/login", data={})
    assert empty.status_code == 422

    wrong_content_type = await auth_client.post(
        "/api/v1/auth/login",
        json={"username": "demo@trace.ai", "password": DEMO_PASSWORD},
    )
    assert wrong_content_type.status_code == 422


@pytest.mark.asyncio
async def test_login_rejects_inactive_account(auth_client):
    """Security check: deactivated accounts must not receive access tokens."""
    res = await auth_client.post(
        "/api/v1/auth/login",
        data={"username": "inactive@trace.ai", "password": "InactivePass!2026"},
    )
    assert res.status_code in {401, 403}, f"Inactive account logged in: {res.status_code} {res.json()}"


@pytest.mark.asyncio
async def test_login_disabled_when_demo_mode_off(auth_client, monkeypatch):
    monkeypatch.setattr(settings, "DEMO_MODE", False)
    res = await auth_client.post(
        "/api/v1/auth/login",
        data={"username": "demo@trace.ai", "password": DEMO_PASSWORD},
    )
    assert res.status_code == 403


# ---------------------------------------------------------------------------
# /api/v1/auth/me API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_me_with_valid_token_returns_profile_without_secret(auth_client):
    login = await auth_client.post(
        "/api/v1/auth/login",
        data={"username": "demo@trace.ai", "password": DEMO_PASSWORD},
    )
    token = login.json()["access_token"]
    res = await auth_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 200
    body = res.json()
    assert body["email"] == "demo@trace.ai"
    assert body["role"] == "ANALYST"
    assert "hashed_password" not in body


@pytest.mark.asyncio
async def test_me_rejects_missing_invalid_expired_tampered_and_wrong_secret_tokens(auth_client):
    missing = await auth_client.get("/api/v1/auth/me")
    assert missing.status_code == 401

    invalid = await auth_client.get("/api/v1/auth/me", headers={"Authorization": "Bearer not-a-token"})
    assert invalid.status_code == 401

    expired = create_access_token({"sub": "demo@trace.ai"}, expires_delta=timedelta(seconds=-10))
    exp_res = await auth_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"})
    assert exp_res.status_code == 401

    valid = create_access_token({"sub": "demo@trace.ai"}, expires_delta=timedelta(minutes=5))
    header, payload, _sig = valid.split(".")
    tampered = f"{header}.{payload}.AAAA"
    tamp_res = await auth_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tampered}"})
    assert tamp_res.status_code == 401

    wrong_secret = jwt.encode(
        {"sub": "demo@trace.ai", "exp": datetime.now(timezone.utc) + timedelta(minutes=5)},
        "wrong-secret-key",
        algorithm="HS256",
    )
    ws_res = await auth_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {wrong_secret}"})
    assert ws_res.status_code == 401

    no_sub = create_access_token({"role": "ADMIN"}, expires_delta=timedelta(minutes=5))
    ns_res = await auth_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {no_sub}"})
    assert ns_res.status_code == 401


@pytest.mark.asyncio
async def test_me_rejects_inactive_user_with_valid_jwt(auth_client):
    """Security check: /auth/me must reject tokens belonging to inactive users."""
    token = create_access_token({"sub": "inactive@trace.ai", "role": "ANALYST"})
    res = await auth_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 401, f"Inactive user accessed /auth/me: {res.status_code} {res.json()}"
