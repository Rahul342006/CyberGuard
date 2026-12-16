
import hashlib
import secrets

from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError


password_hasher = PasswordHash.recommended()


def hash_password(password: str) -> str:
    """Convert a password into a secure password hash."""
    return password_hasher.hash(password)

def verify_password(password: str, password_hash: str) -> bool:
    """Check a password safely against its stored hash."""
    try:
        return password_hasher.verify(password, password_hash)
    except UnknownHashError:
        return False

def create_access_token() -> str:
    """Generate a cryptographically secure random session token."""
    return secrets.token_urlsafe(32)


def hash_access_token(token: str) -> str:
    """Hash a session token before storing it in the database."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
