"""Small local authentication implementation; no external identity service."""
import base64, hashlib, hmac, json, secrets, time
from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session
from app.core.config import settings
from app.core.db import get_db
from app.core.models import User

bearer = HTTPBearer(auto_error=False)

def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

def _unb64(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))

def hash_password(value: str) -> str:
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(value.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt$16384${_b64(salt)}${_b64(derived)}"

def verify_password(value: str, encoded: str) -> bool:
    try:
        scheme, n, salt, expected = encoded.split("$", 3)
        if scheme != "scrypt": return False
        actual = hashlib.scrypt(value.encode("utf-8"), salt=_unb64(salt), n=int(n), r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, _unb64(expected))
    except Exception:
        return False

def issue_token(user: User) -> str:
    header = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64(json.dumps({"sub": user.id, "email": user.email, "role": user.role, "exp": int(time.time()) + settings.ACCESS_TOKEN_MINUTES * 60}, separators=(",", ":")).encode())
    signing = f"{header}.{payload}".encode()
    signature = _b64(hmac.new(settings.SECRET_KEY.encode(), signing, hashlib.sha256).digest())
    return f"{header}.{payload}.{signature}"

def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db)) -> User:
    if not credentials: raise HTTPException(401, "Authentication required")
    try:
        header, payload, signature = credentials.credentials.split(".", 2)
        signing = f"{header}.{payload}".encode()
        expected = _b64(hmac.new(settings.SECRET_KEY.encode(), signing, hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected): raise ValueError("signature")
        claims = json.loads(_unb64(payload))
        if int(claims.get("exp", 0)) < int(time.time()): raise ValueError("expired")
        user = db.get(User, claims.get("sub"))
    except Exception:
        user = None
    if not user or not user.active: raise HTTPException(401, "Session is invalid or expired")
    return user
