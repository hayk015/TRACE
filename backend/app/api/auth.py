from typing import Optional
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from datetime import datetime, timedelta, timezone
from jose import jwt
import bcrypt
from app.database import get_db
from app.models.user import User, UserRole
from app.schemas.user import UserCreate, UserResponse, Token
from app.config import settings
from app.dependencies import get_current_user

router = APIRouter()

def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        encoded = plain_password.encode("utf-8")
        if len(encoded) > 72:
            return False
        return bcrypt.checkpw(encoded, hashed_password.encode("utf-8"))
    except Exception:
        return False

def get_password_hash(password: str) -> str:
    encoded = password.encode("utf-8")
    if len(encoded) > 72:
        raise ValueError("Password must not exceed 72 bytes.")
    return bcrypt.hashpw(encoded, bcrypt.gensalt()).decode("utf-8")

def create_access_token(data: dict, expires_delta: timedelta | None = None):
    if not settings.SECRET_KEY:
        raise RuntimeError("SECRET_KEY is not configured.")
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.JWT_ALGORITHM)
    return encoded_jwt

DEMO_USERS: dict[str, User] = {}
if settings.demo_mode_enabled:
    DEMO_USERS[settings.DEMO_LOGIN_EMAIL] = User(
        id=UUID("00000000-0000-0000-0000-000000000001"),
        email=settings.DEMO_LOGIN_EMAIL,
        hashed_password=get_password_hash(settings.DEMO_LOGIN_PASSWORD),
        full_name="John Doe",
        role=UserRole.ANALYST if hasattr(UserRole, "ANALYST") else "ANALYST",
        is_active=True,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register(user_in: UserCreate, db: Optional[AsyncSession] = Depends(get_db)):
    if not settings.demo_mode_enabled:
        raise HTTPException(status_code=403, detail="Create accounts through Firebase Authentication.")
    if user_in.role == UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator accounts cannot be self-registered.",
        )
    if db is None:
        if user_in.email in DEMO_USERS:
            raise HTTPException(status_code=400, detail="Email already registered")
        new_user = User(
            id=UUID(int=len(DEMO_USERS) + 1),
            email=user_in.email,
            hashed_password=get_password_hash(user_in.password),
            full_name=user_in.full_name,
            role=user_in.role,
            is_active=True,
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        DEMO_USERS[user_in.email] = new_user
        try:
            from app.firebase_service import is_firebase_available, sync_user_to_firestore
            if is_firebase_available():
                role_val = new_user.role.value if hasattr(new_user.role, "value") else str(new_user.role)
                sync_user_to_firestore(uid=str(new_user.id), email=new_user.email, full_name=new_user.full_name, role=role_val)
        except Exception:
            pass
        return new_user

    result = await db.execute(select(User).where(User.email == user_in.email))
    if result.scalar_one_or_none():
        raise HTTPException(status_code=400, detail="Email already registered")
    
    user = User(
        email=user_in.email,
        hashed_password=get_password_hash(user_in.password),
        full_name=user_in.full_name,
        role=user_in.role
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    DEMO_USERS[user.email] = user
    try:
        from app.firebase_service import is_firebase_available, sync_user_to_firestore
        if is_firebase_available():
            role_val = user.role.value if hasattr(user.role, "value") else str(user.role)
            sync_user_to_firestore(uid=str(user.id), email=user.email, full_name=user.full_name, role=role_val)
    except Exception:
        pass
    return user

@router.post("/login", response_model=Token)
async def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Optional[AsyncSession] = Depends(get_db)):
    if not settings.demo_mode_enabled:
        raise HTTPException(status_code=403, detail="Sign in through Firebase Authentication.")
    user = None
    if db is not None:
        result = await db.execute(select(User).where(User.email == form_data.username))
        user = result.scalar_one_or_none()
    
    if user is None and settings.demo_mode_enabled:
        user = DEMO_USERS.get(form_data.username)
        # Ensure default demo user exists
        if user is None and form_data.username == settings.DEMO_LOGIN_EMAIL:
            user = DEMO_USERS.get(settings.DEMO_LOGIN_EMAIL)
    
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        )
    
    access_token_expires = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    role_val = user.role.value if hasattr(user.role, "value") else str(user.role)
    access_token = create_access_token(
        data={"sub": user.email, "user_id": str(user.id), "role": role_val},
        expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}

@router.get("/me", response_model=UserResponse)
async def read_users_me(current_user: User = Depends(get_current_user)):
    return current_user
