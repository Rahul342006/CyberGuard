#!/usr/bin/env python3
"""
CyberGuard Enterprise Operations — In-Memory Conversational Chat Session Manager
Phase 3: Strictly Session-Only Ephemeral Memory for Conversational AI Assistant.

CRITICAL ARCHITECTURAL CONSTRAINTS:
1. Chatbot conversations and messages must NEVER be permanently stored in SQLite
   (cyberguard.db or retrieval_index.db), localStorage, or persistent disk files.
2. In-memory temporary storage only: All sessions exist purely in RAM.
3. Completely exiting or restarting CyberGuard drops all active conversation state.
4. Bound by application launch instance ID: Any session created by a previous process
   instance is invalidated.
5. Strict user isolation: Sessions are bound to user_id. Cross-user access is denied.
6. Thread-safe operations with bounded capacity (max active sessions, TTL, sliding context window).
"""

import logging
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger("cyberguard.chat_session")

# Unique instance identifier generated at backend startup.
# Process termination / restart produces a new instance ID, invalidating previous sessions.
APP_INSTANCE_ID: str = str(uuid.uuid4())

MAX_ACTIVE_SESSIONS: int = 100
SESSION_TTL_SECONDS: int = 3600  # 1 hour inactivity expiration
MAX_MESSAGES_PER_SESSION: int = 30
SLIDING_WINDOW_TURNS: int = 6  # 6 pairs (user + assistant) = up to 12 messages


@dataclass
class ChatMessage:
    id: str
    role: str  # "user" or "assistant"
    content: str
    thinking: Optional[str] = None
    citations: List[Dict[str, Any]] = field(default_factory=list)
    incident_id: Optional[int] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "content": self.content,
            "thinking": self.thinking,
            "citations": self.citations,
            "incident_id": self.incident_id,
            "created_at": self.created_at.isoformat(),
        }


@dataclass
class ChatSession:
    session_id: str
    user_id: int
    instance_id: str
    title: str = "New Investigation Chat"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_active_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    messages: List[ChatMessage] = field(default_factory=list)

    def to_dict(self, include_messages: bool = True) -> Dict[str, Any]:
        res = {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "title": self.title,
            "created_at": self.created_at.isoformat(),
            "last_active_at": self.last_active_at.isoformat(),
            "message_count": len(self.messages),
        }
        if include_messages:
            res["messages"] = [m.to_dict() for m in self.messages]
        return res


class ChatSessionManager:
    """Thread-safe, bounded in-memory manager for ephemeral chat sessions."""

    def __init__(
        self,
        max_active_sessions: int = MAX_ACTIVE_SESSIONS,
        session_ttl_seconds: int = SESSION_TTL_SECONDS,
        max_messages_per_session: int = MAX_MESSAGES_PER_SESSION,
        sliding_window_turns: int = SLIDING_WINDOW_TURNS,
        instance_id: Optional[str] = None,
    ):
        self._lock = threading.RLock()
        self._sessions: Dict[str, ChatSession] = {}
        self.max_active_sessions = max_active_sessions
        self.session_ttl_seconds = session_ttl_seconds
        self.max_messages_per_session = max_messages_per_session
        self.sliding_window_turns = sliding_window_turns
        self.instance_id = instance_id or APP_INSTANCE_ID

    def _purge_expired_sessions_locked(self) -> None:
        """Purge sessions exceeding TTL or from a different application instance."""
        now = datetime.now(timezone.utc)
        expired_ids = []
        for sid, sess in self._sessions.items():
            if sess.instance_id != self.instance_id:
                expired_ids.append(sid)
                continue
            delta = (now - sess.last_active_at).total_seconds()
            if delta > self.session_ttl_seconds:
                expired_ids.append(sid)

        for sid in expired_ids:
            logger.debug(f"Purging expired or stale session: {sid}")
            del self._sessions[sid]

    def _enforce_capacity_locked(self) -> None:
        """Evict oldest (least recently active) sessions if at or exceeding max capacity."""
        while len(self._sessions) >= self.max_active_sessions and self._sessions:
            oldest_sess = min(self._sessions.values(), key=lambda s: s.last_active_at)
            logger.debug(f"Evicting session {oldest_sess.session_id} due to capacity limit")
            del self._sessions[oldest_sess.session_id]

    def create_session(self, user_id: int, title: Optional[str] = None) -> ChatSession:
        """Create a new ephemeral session bound to the specified user."""
        with self._lock:
            self._purge_expired_sessions_locked()
            self._enforce_capacity_locked()

            session_id = str(uuid.uuid4())
            session_title = title.strip() if title and title.strip() else "New Investigation Chat"
            now = datetime.now(timezone.utc)

            session = ChatSession(
                session_id=session_id,
                user_id=user_id,
                instance_id=self.instance_id,
                title=session_title,
                created_at=now,
                last_active_at=now,
                messages=[],
            )
            self._sessions[session_id] = session
            logger.info(f"Created ephemeral chat session {session_id} for user {user_id}")
            return session

    def get_session(self, session_id: str, user_id: int) -> Optional[ChatSession]:
        """
        Retrieve an active session verifying user ownership and runtime instance ID.
        Returns None if not found, owned by another user, expired, or from another instance.
        """
        with self._lock:
            self._purge_expired_sessions_locked()
            session = self._sessions.get(session_id)
            if not session:
                return None

            # Verify application instance validity
            if session.instance_id != self.instance_id:
                del self._sessions[session_id]
                return None

            # Enforce user isolation
            if session.user_id != user_id:
                logger.warning(
                    f"Unauthorized session access attempt: session {session_id} "
                    f"belongs to user {session.user_id}, but requested by user {user_id}"
                )
                return None

            # Enforce TTL
            now = datetime.now(timezone.utc)
            if (now - session.last_active_at).total_seconds() > self.session_ttl_seconds:
                del self._sessions[session_id]
                return None

            session.last_active_at = now
            return session

    def list_sessions(self, user_id: int) -> List[ChatSession]:
        """List active sessions owned by user_id, ordered by most recently active."""
        with self._lock:
            self._purge_expired_sessions_locked()
            user_sessions = [
                s for s in self._sessions.values()
                if s.user_id == user_id and s.instance_id == self.instance_id
            ]
            user_sessions.sort(key=lambda s: s.last_active_at, reverse=True)
            return user_sessions

    def delete_session(self, session_id: str, user_id: int) -> bool:
        """Delete an active session from memory. Returns True if deleted, False otherwise."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False
            if session.user_id != user_id or session.instance_id != self.instance_id:
                return False

            del self._sessions[session_id]
            logger.info(f"Deleted ephemeral chat session {session_id} by user {user_id}")
            return True

    def add_message(
        self,
        session_id: str,
        user_id: int,
        role: str,
        content: str,
        thinking: Optional[str] = None,
        citations: Optional[List[Dict[str, Any]]] = None,
        incident_id: Optional[int] = None,
    ) -> Optional[ChatMessage]:
        """
        Add a message to the active session.
        Strips raw <think> tags from content.
        Maintains message cap and updates session title if first turn.
        """
        with self._lock:
            session = self.get_session(session_id, user_id)
            if not session:
                return None

            # Sanitize content: completely strip complete or unterminated <think> blocks
            cleaned_content = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", content, flags=re.IGNORECASE)
            cleaned_content = re.sub(r"</think>", "", cleaned_content, flags=re.IGNORECASE).strip()
            if not cleaned_content and content.strip():
                if role == "assistant":
                    cleaned_content = (
                        "I evaluated the request, but was unable to formulate a complete response. "
                        "Please provide additional incident details or rephrase your question."
                    )
                else:
                    cleaned_content = content.strip()

            # Ensure thinking never contains raw <think> tags if someone passed raw text
            safe_thinking = thinking
            if safe_thinking and ("<think>" in safe_thinking.lower() or "</think>" in safe_thinking.lower()):
                safe_thinking = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", safe_thinking, flags=re.IGNORECASE).strip()
                if not safe_thinking:
                    safe_thinking = None

            msg_id = str(uuid.uuid4())
            now = datetime.now(timezone.utc)
            message = ChatMessage(
                id=msg_id,
                role=role,
                content=cleaned_content,
                thinking=safe_thinking,
                citations=citations or [],
                incident_id=incident_id,
                created_at=now,
            )

            session.messages.append(message)
            session.last_active_at = now

            # If title is default and this is the first user message, generate an informative title
            if session.title == "New Investigation Chat" and role == "user":
                words = cleaned_content.split()
                candidate_title = " ".join(words[:6])
                if len(candidate_title) > 40:
                    candidate_title = candidate_title[:37] + "..."
                if candidate_title:
                    session.title = candidate_title

            # Prune oldest messages if exceeding session limit
            if len(session.messages) > self.max_messages_per_session:
                excess = len(session.messages) - self.max_messages_per_session
                session.messages = session.messages[excess:]

            return message

    def get_context_window(
        self,
        session_id: str,
        user_id: int,
        max_turns: Optional[int] = None,
    ) -> List[ChatMessage]:
        """
        Get the most recent sliding window of messages for prompt construction.
        max_turns represents turn pairs (user + assistant).
        """
        turns = max_turns or self.sliding_window_turns
        max_messages = turns * 2

        with self._lock:
            session = self.get_session(session_id, user_id)
            if not session or not session.messages:
                return []

            if len(session.messages) <= max_messages:
                return list(session.messages)
            return list(session.messages[-max_messages:])

    def clear_all_for_testing(self) -> None:
        """Utility for test suite teardown/isolation."""
        with self._lock:
            self._sessions.clear()


# Global in-memory singleton
chat_session_manager = ChatSessionManager()
