
from datetime import datetime, timezone

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from database import get_db
from models import User, UserSession
from security import hash_access_token


bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Authenticate a request using a database-backed session token."""

    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required or session is no longer valid.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise unauthorized

    token_hash = hash_access_token(credentials.credentials)

    session = db.scalar(
        select(UserSession).where(UserSession.token_hash == token_hash)
    )

    if session is None or session.revoked_at is not None:
        raise unauthorized

    now = datetime.now(timezone.utc)
    expires_at = session.expires_at

    # SQLite may return timezone-naive datetimes.
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)

    if expires_at <= now:
        raise unauthorized

    user = db.get(User, session.user_id)

    if user is None or not user.is_active:
        raise unauthorized

    return user
