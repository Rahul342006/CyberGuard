
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import delete, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from database import get_db
from models import User, UserSession
from dependencies import bearer_scheme, get_current_user
from schemas import UserRegister, UserLogin, UserResponse, TokenResponse
from security import (
    create_access_token,
    hash_access_token,
    hash_password,
    verify_password,
)
from rate_limiter import (
    check_login_rate_limit,
    record_login_failure,
    record_login_success,
)

# Constant pre-computed hash for constant-time comparison when email is not found
DUMMY_PASSWORD_HASH = hash_password("dummy_password_for_timing_safety_CYBERGUARD")


def prune_expired_sessions(db: Session, user_id: int | None = None) -> int:
    """Purge expired or explicitly revoked user sessions to prevent database bloat."""
    now = datetime.now(timezone.utc)
    stmt = (
        delete(UserSession)
        .where(
            or_(
                UserSession.expires_at < now,
                UserSession.revoked_at.is_not(None),
            )
        )
        .execution_options(synchronize_session=False)
    )
    if user_id is not None:
        stmt = stmt.where(UserSession.user_id == user_id)
    result = db.execute(stmt)
    return result.rowcount


router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.get("/me", response_model=UserResponse)
def get_current_user_profile(
    current_user: User = Depends(get_current_user),
):
    """Retrieve verified identity and role of currently authenticated session user."""
    return current_user


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_user(
    data: UserRegister,
    db: Session = Depends(get_db),
):
    email = str(data.email).strip().lower()

    existing_user = db.scalar(
        select(User).where(User.email == email)
    )

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = User(
        name=data.name.strip(),
        email=email,
        password_hash=hash_password(data.password),
        role="REPORTER",
    )

    db.add(user)

    try:
        db.commit()
        db.refresh(user)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    return user


@router.post("/login", response_model=TokenResponse)
def login_user(
    request: Request,
    data: UserLogin,
    db: Session = Depends(get_db),
):
    email = str(data.email).strip().lower()

    # SEC-03: Throttling / Rate limiting check
    check_login_rate_limit(request, email)

    user = db.scalar(
        select(User).where(User.email == email)
    )

    if user is None:
        # SEC-07: Timing attack mitigation with constant-time password check
        verify_password(data.password, DUMMY_PASSWORD_HASH)
        record_login_failure(request, email)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if (
        not user.is_active
        or not verify_password(data.password, user.password_hash)
    ):
        record_login_failure(request, email)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # SEC-03: Reset failure counter for this IP/email
    record_login_success(request, email)

    # SEC-06: Prune expired/revoked sessions for this user
    prune_expired_sessions(db, user_id=user.id)

    token = create_access_token()

    session = UserSession(
        user_id=user.id,
        token_hash=hash_access_token(token),
        expires_at=datetime.now(timezone.utc) + timedelta(hours=8),
    )

    db.add(session)
    db.commit()

    return TokenResponse(
        access_token=token,
        user=user,
    )

@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required or session is no longer valid.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token_hash = hash_access_token(credentials.credentials)

    session = db.scalar(
        select(UserSession).where(
            UserSession.token_hash == token_hash,
            UserSession.user_id == current_user.id,
        )
    )

    if session is None or session.revoked_at is not None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required or session is no longer valid.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    session.revoked_at = datetime.now(timezone.utc)
    db.commit()

    return None
