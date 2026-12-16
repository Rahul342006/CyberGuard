#!/usr/bin/env python3
"""
CyberGuard Enterprise Operations — Chatbot Router
Phase 3: Ephemeral Conversational AI Assistant Endpoints.

Routes:
- POST   /chat/sessions                  Create a new ephemeral session
- GET    /chat/sessions                  List current user's active sessions
- GET    /chat/sessions/{session_id}     Retrieve session detail and messages
- GET    /chat/sessions/{session_id}/messages Retrieve message list
- DELETE /chat/sessions/{session_id}     Delete/clear session from memory
- POST   /chat/sessions/{session_id}/messages Send turn to chatbot and receive response
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from chat_service import (
    ChatGenerationError,
    ChatModelUnavailableError,
    chat_service,
)
from chat_session_manager import chat_session_manager
from database import get_db
from dependencies import get_current_user
from models import Incident, User

logger = logging.getLogger("cyberguard.chat_router")

router = APIRouter(prefix="/chat", tags=["chat"])


# --------------------------------------------------
# SCHEMAS
# --------------------------------------------------

class ChatSessionCreate(BaseModel):
    title: Optional[str] = Field(default=None, max_length=100)


class ChatMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    role: str
    content: str
    thinking: Optional[str] = None
    citations: List[Dict[str, Any]] = []
    incident_id: Optional[int] = None
    created_at: datetime


class ChatSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    session_id: str
    title: str
    created_at: datetime
    last_active_at: datetime
    message_count: int


class ChatSessionDetailResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    session_id: str
    title: str
    created_at: datetime
    last_active_at: datetime
    message_count: int
    messages: List[ChatMessageResponse]


class ChatMessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    incident_id: Optional[int] = None


class ChatTurnResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    session_id: str
    message_id: str
    role: str = "assistant"
    content: str
    thinking: Optional[str] = None
    citations: List[Dict[str, Any]] = []
    created_at: datetime
    incident_id: Optional[int] = None
    provider: str = "deepseek-r1:1.5b"
    has_rag_context: bool = False


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def check_chat_incident_access(
    incident_id: int,
    current_user: User,
    db: Session,
) -> Incident:
    """Validate incident existence and enforce RBAC rules for chat context."""
    incident = db.get(Incident, incident_id)
    if incident is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Incident not found.",
        )

    if current_user.role.upper() == "REPORTER":
        if incident.reporter_id != current_user.id or incident.is_archived:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Incident not found.",
            )

    return incident


# --------------------------------------------------
# ENDPOINTS
# --------------------------------------------------

@router.get(
    "/status",
)
def get_chat_status(
    current_user: User = Depends(get_current_user),
):
    """Check availability of the local Ollama deepseek-r1:1.5b engine."""
    st = chat_service.check_ai_status()
    is_avail = bool(st.get("running") and st.get("model_available"))
    return {
        "available": is_avail,
        "running": bool(st.get("running")),
        "model_available": bool(st.get("model_available")),
        "model": chat_service.model,
        "error": st.get("error"),
        "models": st.get("models", []),
    }


@router.post(
    "/sessions",
    response_model=ChatSessionResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_chat_session(
    payload: Optional[ChatSessionCreate] = None,
    current_user: User = Depends(get_current_user),
):
    """Create a new temporary in-memory chat session for the authenticated user."""
    title = payload.title if payload else None
    session = chat_session_manager.create_session(user_id=current_user.id, title=title)
    return ChatSessionResponse(
        session_id=session.session_id,
        title=session.title,
        created_at=session.created_at,
        last_active_at=session.last_active_at,
        message_count=len(session.messages),
    )


@router.get(
    "/sessions",
    response_model=List[ChatSessionResponse],
)
def list_chat_sessions(
    current_user: User = Depends(get_current_user),
):
    """List active ephemeral chat sessions belonging to the authenticated user."""
    sessions = chat_session_manager.list_sessions(user_id=current_user.id)
    return [
        ChatSessionResponse(
            session_id=s.session_id,
            title=s.title,
            created_at=s.created_at,
            last_active_at=s.last_active_at,
            message_count=len(s.messages),
        )
        for s in sessions
    ]


@router.get(
    "/sessions/{session_id}",
    response_model=ChatSessionDetailResponse,
)
def get_chat_session(
    session_id: str,
    current_user: User = Depends(get_current_user),
):
    """Retrieve details and all messages of an active ephemeral chat session."""
    session = chat_session_manager.get_session(session_id=session_id, user_id=current_user.id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found or expired.",
        )

    messages = [
        ChatMessageResponse(
            id=m.id,
            role=m.role,
            content=m.content,
            thinking=m.thinking,
            citations=m.citations,
            incident_id=m.incident_id,
            created_at=m.created_at,
        )
        for m in session.messages
    ]

    return ChatSessionDetailResponse(
        session_id=session.session_id,
        title=session.title,
        created_at=session.created_at,
        last_active_at=session.last_active_at,
        message_count=len(session.messages),
        messages=messages,
    )


@router.get(
    "/sessions/{session_id}/messages",
    response_model=List[ChatMessageResponse],
)
def get_chat_messages(
    session_id: str,
    current_user: User = Depends(get_current_user),
):
    """Retrieve message history of an active ephemeral chat session."""
    session = chat_session_manager.get_session(session_id=session_id, user_id=current_user.id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found or expired.",
        )

    return [
        ChatMessageResponse(
            id=m.id,
            role=m.role,
            content=m.content,
            thinking=m.thinking,
            citations=m.citations,
            incident_id=m.incident_id,
            created_at=m.created_at,
        )
        for m in session.messages
    ]


@router.delete(
    "/sessions/{session_id}",
)
def delete_chat_session(
    session_id: str,
    current_user: User = Depends(get_current_user),
):
    """Delete an active chat session from memory."""
    deleted = chat_session_manager.delete_session(session_id=session_id, user_id=current_user.id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found or expired.",
        )
    return {"status": "DELETED", "session_id": session_id}


@router.post(
    "/sessions/{session_id}/messages",
    response_model=ChatTurnResponse,
)
def send_chat_message(
    session_id: str,
    payload: ChatMessageRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Send a message to the conversational assistant.
    1. Validates session existence and user ownership.
    2. Validates incident access if incident_id is supplied.
    3. Appends user message to session memory.
    4. Retrieves sliding window history and executes DeepSeek-R1:1.5B turn.
    5. Strips raw reasoning tags, records assistant response, and returns result.
    """
    session = chat_session_manager.get_session(session_id=session_id, user_id=current_user.id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found or expired.",
        )

    incident_summary = None
    if payload.incident_id is not None:
        incident = check_chat_incident_access(payload.incident_id, current_user, db)
        incident_summary = (
            f"Incident Code: {incident.incident_code}\n"
            f"Title: {incident.title}\n"
            f"Type: {incident.incident_type}\n"
            f"Severity: {incident.severity_level} (Score: {incident.severity_score}/20)\n"
            f"Status: {incident.status}\n"
            f"Description: {incident.original_description[:1000]}"
        )

    # Add user message to session
    user_msg = chat_session_manager.add_message(
        session_id=session_id,
        user_id=current_user.id,
        role="user",
        content=payload.message,
        incident_id=payload.incident_id,
    )

    # Get conversation history window excluding the new message
    window_messages = chat_session_manager.get_context_window(
        session_id=session_id,
        user_id=current_user.id,
    )
    history_prior = [m for m in window_messages if m.id != user_msg.id]

    try:
        turn_result = chat_service.process_turn(
            user_message=payload.message,
            history=history_prior,
            incident_summary=incident_summary,
        )
    except ChatModelUnavailableError as e:
        logger.error(f"Chat model unavailable: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        )
    except ChatGenerationError as e:
        logger.error(f"Chat generation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
    except Exception as e:
        logger.error(f"Unexpected chat processing error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred during chat processing: {str(e)}",
        )

    # Record assistant message in session
    asst_msg = chat_session_manager.add_message(
        session_id=session_id,
        user_id=current_user.id,
        role="assistant",
        content=turn_result["answer"],
        thinking=turn_result.get("thinking"),
        citations=turn_result.get("citations", []),
        incident_id=payload.incident_id,
    )

    return ChatTurnResponse(
        session_id=session_id,
        message_id=asst_msg.id,
        role=asst_msg.role,
        content=asst_msg.content,
        thinking=asst_msg.thinking,
        citations=asst_msg.citations,
        created_at=asst_msg.created_at,
        incident_id=asst_msg.incident_id,
        provider=turn_result.get("provider_used", "deepseek-r1:1.5b"),
        has_rag_context=turn_result.get("has_rag_context", False),
    )
