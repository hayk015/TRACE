from uuid import UUID, uuid5, NAMESPACE_URL
from datetime import datetime, timezone
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import Callable, Any, Optional
from app.config import settings
from app.database import get_db
from app.models.user import User, UserRole
from app.schemas.user import TokenData

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="api/v1/auth/login", auto_error=False)

async def get_optional_current_user(
    token: Optional[str] = Depends(oauth2_scheme),
    db: Optional[AsyncSession] = Depends(get_db),
) -> Optional[User]:
    """Resolve an active user when a valid token is provided."""
    if not token:
        return None
    if settings.demo_mode_enabled and settings.SECRET_KEY:
        try:
            payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
            email = payload.get("sub")
            user: Optional[User] = None
            if email and db is None:
                from app.api.auth import DEMO_USERS
                user = DEMO_USERS.get(email)
            elif email and db is not None:
                try:
                    result = await db.execute(select(User).where(User.email == email))
                    user = result.scalar_one_or_none()
                except Exception:
                    from app.api.auth import DEMO_USERS
                    user = DEMO_USERS.get(email)
            if user is not None:
                return user if user.is_active else None
        except JWTError:
            pass

    try:
        from app.firebase_service import verify_firebase_id_token
        claims = verify_firebase_id_token(token)
        email = claims.get("email")
        if not email or not claims.get("uid"):
            return None
        return User(
            id=uuid5(NAMESPACE_URL, f"trace-firebase:{claims['uid']}"),
            email=email,
            full_name=claims.get("name") or email.split("@")[0],
            role=UserRole.ANALYST,
            is_active=True,
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
    except Exception:
        return None

async def get_current_user(user: Optional[User] = Depends(get_optional_current_user)) -> User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if user is None or not user.is_active:
        raise credentials_exception
    return user

def require_role(role: UserRole) -> Callable[..., Any]:
    async def role_checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role != role and current_user.role != UserRole.ADMIN:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Operation not permitted"
            )
        return current_user
    return role_checker
