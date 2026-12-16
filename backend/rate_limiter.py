"""
Standard-library in-memory sliding window rate limiter for CyberGuard.
Provides thread-safe request throttling for sensitive endpoints (e.g., login)
without external service dependencies (Redis) or third-party packages.
"""

from collections import defaultdict, deque
import threading
import time
from typing import Tuple

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """
    Thread-safe sliding window rate limiter tracking timestamps of events.

    Attributes:
        max_attempts: Maximum allowed events within the window.
        window_seconds: Window duration in seconds (e.g. 900 for 15 minutes).
    """

    def __init__(self, max_attempts: int = 5, window_seconds: int = 900):
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._history: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def _cleanup_old_records(self, key: str, now: float) -> deque:
        """Removes entries older than now - window_seconds for the given key."""
        cutoff = now - self.window_seconds
        queue = self._history[key]
        while queue and queue[0] <= cutoff:
            queue.popleft()
        return queue

    def is_rate_limited(self, key: str) -> Tuple[bool, int]:
        """
        Check if the key has exceeded max_attempts within the current window.

        Returns:
            (is_limited, retry_after_seconds)
            If limited, retry_after_seconds indicates how many seconds until the
            oldest attempt in the current window expires.
            If not limited, retry_after_seconds is 0.
        """
        with self._lock:
            now = time.monotonic()
            queue = self._cleanup_old_records(key, now)
            if len(queue) >= self.max_attempts:
                oldest = queue[0]
                retry_after = max(1, int(self.window_seconds - (now - oldest)))
                return True, retry_after
            return False, 0

    def record_failure(self, key: str) -> None:
        """Record a failed attempt for the key."""
        with self._lock:
            now = time.monotonic()
            queue = self._cleanup_old_records(key, now)
            queue.append(now)

    def record_success(self, key: str) -> None:
        """Reset failed attempts for the key upon successful authentication."""
        with self._lock:
            if key in self._history:
                del self._history[key]

    def reset(self) -> None:
        """Clear all rate limiting state (useful for tests)."""
        with self._lock:
            self._history.clear()


# Default singleton instance for authentication login rate limiting:
# 5 failed attempts per 15-minute window (900 seconds)
login_limiter = SlidingWindowRateLimiter(max_attempts=5, window_seconds=900)


def _get_client_ip(request: Request | None) -> str:
    """Extract client IP safely from request, defaulting to 127.0.0.1 if unavailable."""
    if request is not None and request.client is not None and request.client.host:
        return request.client.host
    return "127.0.0.1"


def get_rate_limit_key(request: Request | None, email: str) -> str:
    """Build compound rate limit key from client IP and normalized email."""
    client_ip = _get_client_ip(request)
    normalized_email = (email or "").strip().lower()
    return f"{client_ip}:{normalized_email}"


def check_login_rate_limit(request: Request | None, email: str) -> None:
    """
    Check if the login request should be throttled.
    Raises HTTPException(429) with Retry-After header if limit exceeded.
    """
    key = get_rate_limit_key(request, email)
    is_limited, retry_after = login_limiter.is_rate_limited(key)
    if is_limited:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


def record_login_failure(request: Request | None, email: str) -> None:
    """Record a failed login attempt for the client IP and email."""
    key = get_rate_limit_key(request, email)
    login_limiter.record_failure(key)


def record_login_success(request: Request | None, email: str) -> None:
    """Clear failed login history for the client IP and email upon successful login."""
    key = get_rate_limit_key(request, email)
    login_limiter.record_success(key)
