"""Unit tests for password hashing, JWT handling, auth dependencies, and RBAC."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from fastapi import HTTPException
from jose import JWTError, jwt

from app.api import auth as auth_api
from app.api.auth import create_access_token, get_password_hash, verify_password
from app.config import settings
from app.dependencies import get_current_user, get_optional_current_user, require_role
from app.models.user import User, UserRole


def _make_user(
    email: str = "unit@trace.ai",
    role: UserRole = UserRole.ANALYST,
    is_active: bool = True,
    user_id: str = "00000000-0000-0000-0000-000000000099",
) -> User:
    return User(
        id=UUID(user_id),
        email=email,
        hashed_password=get_password_hash("StrongPass!2026"),
        full_name="Unit Test User",
        role=role,
        is_active=is_active,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )


# ---------------------------------------------------------------------------
# Password hashing
# ---------------------------------------------------------------------------


def test_password_hash_is_salted_and_verifies_correct_and_wrong_passwords():
    h1 = get_password_hash("TraceSecure!2026")
    h2 = get_password_hash("TraceSecure!2026")

    assert h1 != "TraceSecure!2026"
    assert h1.startswith("$2")
    assert h1 != h2
    assert verify_password("TraceSecure!2026", h1) is True
    assert verify_password("WrongPassword", h1) is False


def test_password_hash_handles_empty_and_malformed_hashes():
    empty_hash = get_password_hash("")
    assert verify_password("", empty_hash) is True
    assert verify_password("non-empty", empty_hash) is False
    assert verify_password("anything", "not-a-valid-bcrypt-hash") is False
    assert verify_password("anything", "") is False


def test_password_hash_rejects_passwords_exceeding_72_bytes():
    """Passwords exceeding bcrypt's 72-byte limit must be rejected explicitly."""
    long_pw = "A" * 500
    with pytest.raises(ValueError, match="72 bytes"):
        get_password_hash(long_pw)

    base = "x" * 72
    hashed = get_password_hash(base)
    assert verify_password(base, hashed) is True
    assert verify_password(base + "_suffix", hashed) is False


# ---------------------------------------------------------------------------
# JWT creation and decoding
# ---------------------------------------------------------------------------


def test_create_access_token_encodes_expected_claims_and_default_expiry(monkeypatch):
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-at-least-32-chars")
    monkeypatch.setattr(settings, "JWT_ALGORITHM", "HS256")

    before = datetime.now(timezone.utc)
    token = create_access_token({"sub": "unit@trace.ai", "user_id": "u-1", "role": "ANALYST"})
    payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])

    assert payload["sub"] == "unit@trace.ai"
    assert payload["user_id"] == "u-1"
    assert payload["role"] == "ANALYST"
    exp = datetime.fromtimestamp(payload["exp"], tz=timezone.utc)
    assert timedelta(minutes=14) <= (exp - before) <= timedelta(minutes=16)


def test_create_access_token_respects_custom_expiry(monkeypatch):
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-at-least-32-chars")
    before = datetime.now(timezone.utc)
    token = create_access_token({"sub": "unit@trace.ai"}, expires_delta=timedelta(minutes=45))
    payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
    exp = datetime.fromtimestamp(payload["exp"], tz=timezone.utc)
    assert timedelta(minutes=44) <= (exp - before) <= timedelta(minutes=46)


def test_jwt_rejects_wrong_secret_tampering_expiry_and_none_alg(monkeypatch):
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-at-least-32-chars")
    monkeypatch.setattr(settings, "JWT_ALGORITHM", "HS256")

    valid = create_access_token({"sub": "unit@trace.ai"}, expires_delta=timedelta(minutes=5))
    with pytest.raises(JWTError):
        jwt.decode(valid, "completely-different-secret-key-1234", algorithms=["HS256"])

    parts = valid.split(".")
    tampered = f"{parts[0]}.{parts[1]}.invalidsignature"
    with pytest.raises(JWTError):
        jwt.decode(tampered, settings.SECRET_KEY, algorithms=["HS256"])

    expired = create_access_token({"sub": "unit@trace.ai"}, expires_delta=timedelta(seconds=-5))
    with pytest.raises(JWTError):
        jwt.decode(expired, settings.SECRET_KEY, algorithms=["HS256"])

    # Unsigned "none" algorithm token must be rejected
    header = "eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0"
    body = "eyJzdWIiOiJhZG1pbkB0cmFjZS5haSIsInJvbGUiOiJBRE1JTiJ9"
    with pytest.raises(JWTError):
        jwt.decode(f"{header}.{body}.", settings.SECRET_KEY, algorithms=["HS256"])


# ---------------------------------------------------------------------------
# Auth dependencies
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auth_dependencies_missing_invalid_and_expired_tokens(monkeypatch):
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-at-least-32-chars")
    monkeypatch.setattr(settings, "DEMO_LOGIN_PASSWORD", "unit-demo-password-2026")

    assert await get_optional_current_user(token=None, db=None) is None
    with pytest.raises(HTTPException) as exc:
        await get_current_user(user=None)
    assert exc.value.status_code == 401

    assert await get_optional_current_user(token="not-a-jwt", db=None) is None

    expired = create_access_token({"sub": "unit@trace.ai"}, expires_delta=timedelta(seconds=-10))
    assert await get_optional_current_user(token=expired, db=None) is None

    no_sub = create_access_token({"role": "ADMIN"}, expires_delta=timedelta(minutes=5))
    assert await get_optional_current_user(token=no_sub, db=None) is None


@pytest.mark.asyncio
async def test_auth_dependency_resolves_valid_active_user(monkeypatch):
    user = _make_user()
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-at-least-32-chars")
    monkeypatch.setattr(settings, "DEMO_LOGIN_PASSWORD", "unit-demo-password-2026")
    monkeypatch.setattr(auth_api, "DEMO_USERS", {user.email: user})

    token = create_access_token({"sub": user.email, "user_id": str(user.id), "role": user.role.value})
    resolved = await get_optional_current_user(token=token, db=None)
    assert resolved is not None
    assert resolved.email == user.email

    current = await get_current_user(user=resolved)
    assert current.id == user.id


@pytest.mark.asyncio
async def test_auth_dependency_rejects_unknown_user_email(monkeypatch):
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-at-least-32-chars")
    monkeypatch.setattr(settings, "DEMO_LOGIN_PASSWORD", "unit-demo-password-2026")
    monkeypatch.setattr(auth_api, "DEMO_USERS", {})


    token = create_access_token({"sub": "ghost@trace.ai", "role": "ANALYST"})
    assert await get_optional_current_user(token=token, db=None) is None


@pytest.mark.asyncio
async def test_auth_dependency_rejects_inactive_user(monkeypatch):
    """Security check: deactivated users must not authenticate via existing JWTs."""
    inactive = _make_user(email="disabled@trace.ai", is_active=False)
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-at-least-32-chars")
    monkeypatch.setattr(settings, "DEMO_LOGIN_PASSWORD", "unit-demo-password-2026")
    monkeypatch.setattr(auth_api, "DEMO_USERS", {inactive.email: inactive})

    token = create_access_token({"sub": inactive.email, "user_id": str(inactive.id), "role": "ANALYST"})
    resolved = await get_optional_current_user(token=token, db=None)
    assert resolved is None


# ---------------------------------------------------------------------------
# Role-based access control (require_role)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_role", "required_role", "allowed"),
    [
        (UserRole.ADMIN, UserRole.ADMIN, True),
        (UserRole.ADMIN, UserRole.ANALYST, True),
        (UserRole.ADMIN, UserRole.VIEWER, True),
        (UserRole.ANALYST, UserRole.ANALYST, True),
        (UserRole.ANALYST, UserRole.ADMIN, False),
        (UserRole.ANALYST, UserRole.VIEWER, False),
        (UserRole.VIEWER, UserRole.VIEWER, True),
        (UserRole.VIEWER, UserRole.ANALYST, False),
        (UserRole.VIEWER, UserRole.ADMIN, False),
    ],
)
async def test_require_role_enforces_exact_role_or_admin(user_role, required_role, allowed):
    checker = require_role(required_role)
    user = _make_user(role=user_role)
    if allowed:
        assert await checker(current_user=user) is user
    else:
        with pytest.raises(HTTPException) as exc:
            await checker(current_user=user)
        assert exc.value.status_code == 403
