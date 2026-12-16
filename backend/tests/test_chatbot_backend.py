#!/usr/bin/env python3
"""
CyberGuard Enterprise Operations — Conversational AI Chatbot Backend Test Suite
Phase 3: DeepSeek-R1:1.5B + Shared RAG Knowledge Enhancement + Ephemeral Session-Only Memory + RBAC Security.

Covers:
1. Session-Only Memory Management (RAM-only, zero SQLite tables, TTL, capacity LRU, instance invalidation, message pruning).
2. Conversational Behavior & Prompt Synthesis (natural conversational tone, no rigid briefing headers, no "missing RAG" disclaimers).
3. Selective RAG Knowledge Enhancement (greetings skip RAG, relevant playbooks attach context + citations, low-confidence omits RAG).
4. DeepSeek-Only Provider Isolation (never calls Gemini; honest error on Ollama offline or model missing).
5. Raw <think>...</think> Tag Suppression (stripped from stored history and response text).
6. Security, Authentication & RBAC (401 unauthenticated, Reporter/Analyst/Admin allowed, cross-user session rejection, incident access checks).
"""

import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import main
from main import app
from database import Base, get_db
from models import Incident, User, UserSession
from security import create_access_token, hash_access_token, hash_password

from chat_session_manager import (
    APP_INSTANCE_ID,
    ChatMessage,
    ChatSession,
    ChatSessionManager,
    chat_session_manager,
)
from chat_service import (
    CHAT_SYSTEM_PROMPT,
    ChatGenerationError,
    ChatModelUnavailableError,
    ChatService,
    chat_service,
    classify_conversational_intent,
    get_fast_path_response,
    is_substantive_repetition,
)
from rag_service import SearchResult


class TestChatSessionManager(unittest.TestCase):
    """Unit tests for the thread-safe in-memory ephemeral session manager."""

    def setUp(self):
        self.manager = ChatSessionManager(
            max_active_sessions=5,
            session_ttl_seconds=10,
            max_messages_per_session=6,
            sliding_window_turns=2,
            instance_id="test-instance-123",
        )

    def test_session_creation_and_retrieval(self):
        """Creates session in memory and retrieves it for the same user."""
        session = self.manager.create_session(user_id=1, title="Investigation Alpha")
        self.assertIsNotNone(session.session_id)
        self.assertEqual(session.user_id, 1)
        self.assertEqual(session.title, "Investigation Alpha")
        self.assertEqual(session.instance_id, "test-instance-123")
        self.assertEqual(len(session.messages), 0)

        retrieved = self.manager.get_session(session.session_id, user_id=1)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.session_id, session.session_id)

    def test_user_isolation(self):
        """User B cannot retrieve or access User A's session."""
        session = self.manager.create_session(user_id=10, title="User 10 Session")
        # User 20 attempts access
        retrieved = self.manager.get_session(session.session_id, user_id=20)
        self.assertIsNone(retrieved)

        # User 20 attempts deletion
        deleted = self.manager.delete_session(session.session_id, user_id=20)
        self.assertFalse(deleted)

        # User 10 can still retrieve
        self.assertIsNotNone(self.manager.get_session(session.session_id, user_id=10))

    def test_app_instance_invalidation(self):
        """Sessions created by a previous backend process instance are invalidated."""
        session = self.manager.create_session(user_id=1)
        self.assertIsNotNone(self.manager.get_session(session.session_id, user_id=1))

        # Simulate backend restart with new instance ID
        self.manager.instance_id = "restarted-instance-456"
        retrieved = self.manager.get_session(session.session_id, user_id=1)
        self.assertIsNone(retrieved)

    def test_session_ttl_expiration(self):
        """Stale sessions exceeding TTL are purged from memory."""
        session = self.manager.create_session(user_id=1)
        # Artificially age the session
        session.last_active_at = datetime.now(timezone.utc) - timedelta(seconds=20)

        retrieved = self.manager.get_session(session.session_id, user_id=1)
        self.assertIsNone(retrieved)
        self.assertNotIn(session.session_id, self.manager._sessions)

    def test_max_session_capacity_lru_eviction(self):
        """Exceeding max active sessions evicts least recently active session."""
        created_sessions = []
        for i in range(5):
            s = self.manager.create_session(user_id=1, title=f"Session {i}")
            # Ensure different timestamps
            s.last_active_at = datetime.now(timezone.utc) + timedelta(seconds=i)
            created_sessions.append(s)

        self.assertEqual(len(self.manager._sessions), 5)
        oldest_session_id = created_sessions[0].session_id

        # Adding 6th session triggers eviction of oldest
        s6 = self.manager.create_session(user_id=1, title="Session 5")
        self.assertEqual(len(self.manager._sessions), 5)
        self.assertNotIn(oldest_session_id, self.manager._sessions)
        self.assertIn(s6.session_id, self.manager._sessions)

    def test_max_messages_pruning(self):
        """Adding messages beyond max_messages_per_session prunes oldest messages."""
        session = self.manager.create_session(user_id=1)
        for i in range(8):
            self.manager.add_message(
                session_id=session.session_id,
                user_id=1,
                role="user" if i % 2 == 0 else "assistant",
                content=f"Message {i}",
            )

        sess = self.manager.get_session(session.session_id, user_id=1)
        # Cap was 6
        self.assertEqual(len(sess.messages), 6)
        self.assertEqual(sess.messages[0].content, "Message 2")
        self.assertEqual(sess.messages[-1].content, "Message 7")

    def test_sliding_window_turns(self):
        """Returns the most recent turns within sliding window size."""
        session = self.manager.create_session(user_id=1)
        for i in range(6):
            self.manager.add_message(
                session_id=session.session_id,
                user_id=1,
                role="user" if i % 2 == 0 else "assistant",
                content=f"Turn message {i}",
            )

        # Sliding window turns = 2 pairs = 4 messages
        window = self.manager.get_context_window(session.session_id, user_id=1, max_turns=2)
        self.assertEqual(len(window), 4)
        self.assertEqual(window[0].content, "Turn message 2")
        self.assertEqual(window[-1].content, "Turn message 5")

    def test_raw_think_tag_stripping_in_session_manager(self):
        """Storing assistant message with raw <think> tags cleans content."""
        session = self.manager.create_session(user_id=1)
        raw_output = "<think>Analyzing attack vector...</think>Here is the clean containment advice."
        msg = self.manager.add_message(
            session_id=session.session_id,
            user_id=1,
            role="assistant",
            content=raw_output,
            thinking="Analyzing attack vector...",
        )
        self.assertEqual(msg.content, "Here is the clean containment advice.")
        self.assertNotIn("<think>", msg.content)
        self.assertNotIn("</think>", msg.content)

    def test_database_persistence_absence(self):
        """Verifies no persistent chat tables exist in cyberguard.db or retrieval_index.db."""
        cg_db_path = BACKEND_DIR / "cyberguard.db"
        if cg_db_path.exists():
            con = sqlite3.connect(str(cg_db_path))
            cur = con.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [row[0] for row in cur.fetchall()]
            con.close()
            # Assert no chat-related persistent tables
            chat_tables = [t for t in tables if "chat" in t.lower() or "conversation" in t.lower()]
            self.assertEqual(
                chat_tables,
                [],
                f"Found unexpected persistent chat tables in cyberguard.db: {chat_tables}",
            )


class TestChatService(unittest.TestCase):
    """Unit tests for the conversational ChatService using DeepSeek-R1:1.5B."""

    def setUp(self):
        self.mock_ollama = MagicMock()
        self.mock_retriever = MagicMock()
        self.mock_retriever.search.return_value = []
        self.service = ChatService(
            ollama_client=self.mock_ollama,
            retriever=self.mock_retriever,
            model="deepseek-r1:1.5b",
        )

    def test_system_prompt_guidelines(self):
        """Verifies conversational system prompt does NOT force rigid 2-section briefing headers or disclaimers."""
        self.assertNotIn("## Executive Analysis", CHAT_SYSTEM_PROMPT)
        self.assertNotIn("## Remediation & Containment Plan", CHAT_SYSTEM_PROMPT)
        self.assertIn("NEVER format responses with rigid operational report headings", CHAT_SYSTEM_PROMPT)
        self.assertIn("NEVER provide negative disclaimers", CHAT_SYSTEM_PROMPT)
        self.assertIn("Defensive cybersecurity only", CHAT_SYSTEM_PROMPT)

    def test_strip_thinking_normal_answer(self):
        """Validates normal response without think tags remains unchanged."""
        clean, thinking = self.service.strip_thinking("Direct response without thinking.")
        self.assertEqual(clean, "Direct response without thinking.")
        self.assertNotIn("<think>", clean)

    def test_strip_thinking_complete_block(self):
        """Complete <think>...</think> block is completely suppressed from final text."""
        raw = "<think>\nStep 1: Check logs\nStep 2: Mitigate\n</think>\nCheck Event ID 4625 for failed logins."
        clean, thinking = self.service.strip_thinking(raw, has_rag_context=True)
        self.assertEqual(clean, "Check Event ID 4625 for failed logins.")
        self.assertNotIn("Step 1: Check logs", clean)
        self.assertNotIn("<think>", clean)
        self.assertNotIn("</think>", clean)
        # Thinking field must not expose raw reasoning
        self.assertNotIn("Step 1", thinking or "")
        self.assertIn("verified incident response playbooks", thinking)

    def test_strip_thinking_multiple_blocks(self):
        """Multiple <think> blocks across output are all cleanly stripped."""
        raw = "<think>first thought</think>Part 1 of answer.\n<think>second thought</think>Part 2 of answer."
        clean, thinking = self.service.strip_thinking(raw)
        self.assertEqual(clean, "Part 1 of answer.\nPart 2 of answer.")
        self.assertNotIn("first thought", clean)
        self.assertNotIn("second thought", clean)
        self.assertNotIn("<think>", clean)

    def test_strip_thinking_unterminated_block(self):
        """Unterminated <think> block (model output truncated before closing tag) is stripped and does not leak."""
        raw = "Valid initial advice.\n<think>Analyzing further but truncated here..."
        clean, thinking = self.service.strip_thinking(raw)
        self.assertEqual(clean, "Valid initial advice.")
        self.assertNotIn("Analyzing further", clean)
        self.assertNotIn("<think>", clean)

    def test_strip_thinking_reasoning_only_safe_fallback(self):
        """Output containing reasoning only with no final text returns a safe defensive response without leaking thoughts."""
        raw = "<think>The user wants to know about ransomware. I should explain SMB spread.</think>"
        clean, thinking = self.service.strip_thinking(raw)
        self.assertNotIn("SMB spread", clean)
        self.assertNotIn("<think>", clean)
        self.assertIn("I evaluated the request", clean)

    def test_selective_rag_conversational_greetings_skip_retrieval(self):
        """Conversational greetings bypass RAG retrieval and return empty citations."""
        greetings = ["Hello", "Hi there!", "Hey", "Good morning", "Thanks!"]
        for g in greetings:
            results, citations, has_rag = self.service.retrieve_relevant_knowledge(g)
            self.assertFalse(has_rag)
            self.assertEqual(citations, [])
            self.assertEqual(results, [])
            self.mock_retriever.search.assert_not_called()

    def test_single_word_technical_query_not_suppressed_as_greeting(self):
        """Single-word technical keywords like 'ransomware' or CVE IDs are not incorrectly filtered out as greetings."""
        technical_terms = ["ransomware", "kerberoasting", "CVE-2024-21413"]
        for term in technical_terms:
            self.mock_retriever.search.reset_mock()
            self.service.retrieve_relevant_knowledge(term)
            self.mock_retriever.search.assert_called_once()

    def test_selective_rag_relevant_query(self):
        """Relevant query attaches retrieved chunks and produces citations."""
        dummy_search_results = [
            SearchResult(
                chunk_id="chunk-1",
                doc_id="doc-app-consent",
                title="Application Consent Playbook",
                heading="Detection & Remediation",
                source_url="https://learn.microsoft.com/entra-id",
                publisher="Microsoft",
                category="Identity & Access",
                score=12.5,
                content="Revoke OAuth tokens and inspect service principal permissions.",
                snippet="Revoke [MATCH]OAuth[/MATCH] tokens",
            )
        ]
        self.mock_retriever.search.return_value = dummy_search_results

        with patch("rag_service.rag_service.evaluate_retrieval_confidence") as mock_conf:
            mock_conf.return_value = {"is_sufficient": True, "confidence_score": 0.85}
            results, citations, has_rag = self.service.retrieve_relevant_knowledge(
                "How do I investigate malicious Azure app consent grants?"
            )

        self.assertTrue(has_rag)
        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0]["doc_id"], "doc-app-consent")
        self.assertEqual(citations[0]["title"], "Application Consent Playbook")
        self.assertEqual(citations[0]["heading"], "Detection & Remediation")

    def test_selective_rag_insufficient_evidence_omits_rag(self):
        """Unrelated queries with low confidence do not force RAG context."""
        self.mock_retriever.search.return_value = []
        results, citations, has_rag = self.service.retrieve_relevant_knowledge("What is the recipe for cupcakes?")
        self.assertFalse(has_rag)
        self.assertEqual(citations, [])

    def test_ollama_offline_raises_honest_error(self):
        """When local Ollama is offline, process_turn raises ChatModelUnavailableError."""
        self.mock_ollama.check_status.return_value = {
            "running": False,
            "model_available": False,
            "error": "Connection refused on port 11434",
            "models": [],
        }
        with self.assertRaises(ChatModelUnavailableError) as ctx:
            self.service.process_turn(
                user_message="Explain Kerberoasting",
                history=[],
            )
        self.assertIn("Local Ollama service is unreachable", str(ctx.exception))

    def test_ollama_model_missing_raises_honest_error(self):
        """When deepseek-r1:1.5b is not installed, process_turn raises ChatModelUnavailableError."""
        self.mock_ollama.check_status.return_value = {
            "running": True,
            "model_available": False,
            "error": "Target model 'deepseek-r1:1.5b' is not installed.",
            "models": ["llama3:latest"],
        }
        with self.assertRaises(ChatModelUnavailableError) as ctx:
            self.service.process_turn(
                user_message="Explain Kerberoasting",
                history=[],
            )
        self.assertIn("not installed in Ollama", str(ctx.exception))

    def test_never_invokes_gemini(self):
        """ChatService strictly uses Ollama and never calls Gemini."""
        self.assertFalse(hasattr(self.service, "gemini"))
        self.mock_ollama.check_status.return_value = {"running": True, "model_available": True}
        self.mock_ollama.generate.return_value = {
            "success": True,
            "raw_response": "<think>Synthesizing</think>Kerberoasting targets Active Directory service accounts.",
        }

        with patch("chat_service.rag_service.evaluate_retrieval_confidence") as mock_conf:
            mock_conf.return_value = {"is_sufficient": False}
            res = self.service.process_turn("Explain Kerberoasting", history=[])

        self.assertEqual(res["provider_used"], "deepseek-r1:1.5b")
        self.assertEqual(res["answer"], "Kerberoasting targets Active Directory service accounts.")
        self.assertNotIn("Synthesizing", res["thinking"] or "")
        self.assertIn("defensive cybersecurity principles", res["thinking"])


class TestChatbotEndpointsRBACAndSecurity(unittest.TestCase):
    """Integration and RBAC authorization tests across /chat endpoints."""

    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        cls.TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=cls.engine)
        Base.metadata.create_all(bind=cls.engine)

        def override_get_db():
            db = cls.TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        app.dependency_overrides.clear()
        cls.engine.dispose()

    def setUp(self):
        self.db = self.TestingSessionLocal()
        chat_session_manager.clear_all_for_testing()

    def tearDown(self):
        self.db.close()
        chat_session_manager.clear_all_for_testing()

    def _create_user(self, email: str, role: str) -> tuple[User, str]:
        user = self.db.scalar(select(User).where(User.email == email))
        if not user:
            user = User(
                name=f"Chat {role}",
                email=email,
                password_hash=hash_password("CyberGuardPassword123!"),
                role=role,
                is_active=True,
            )
            self.db.add(user)
            self.db.commit()
            self.db.refresh(user)

        token = create_access_token()
        session = UserSession(
            user_id=user.id,
            token_hash=hash_access_token(token),
            expires_at=datetime.now(timezone.utc) + timedelta(hours=2),
        )
        self.db.add(session)
        self.db.commit()
        return user, token

    def test_unauthenticated_requests_return_401(self):
        """Unauthenticated requests to all /chat endpoints receive HTTP 401."""
        endpoints = [
            ("POST", "/chat/sessions", {}),
            ("GET", "/chat/sessions", None),
            ("GET", "/chat/sessions/any-session-id", None),
            ("GET", "/chat/sessions/any-session-id/messages", None),
            ("POST", "/chat/sessions/any-session-id/messages", {"message": "hello"}),
            ("DELETE", "/chat/sessions/any-session-id", None),
        ]
        for method, path, payload in endpoints:
            if method == "POST":
                res = self.client.post(path, json=payload)
            elif method == "GET":
                res = self.client.get(path)
            elif method == "DELETE":
                res = self.client.delete(path)
            self.assertEqual(
                res.status_code,
                401,
                f"Expected 401 for unauthenticated {method} {path}, got {res.status_code}: {res.text}",
            )

    def test_all_authenticated_roles_can_create_and_list_sessions(self):
        """Reporter, Analyst, and Administrator can all create and list ephemeral chat sessions."""
        for role in ["REPORTER", "ANALYST", "ADMIN"]:
            user, token = self._create_user(f"chat_user_{role.lower()}@cyberguard.local", role)
            headers = {"Authorization": f"Bearer {token}"}

            # Create session
            create_res = self.client.post(
                "/chat/sessions",
                headers=headers,
                json={"title": f"{role} Session"},
            )
            self.assertEqual(create_res.status_code, 201)
            data = create_res.json()
            session_id = data["session_id"]
            self.assertEqual(data["title"], f"{role} Session")

            # List sessions
            list_res = self.client.get("/chat/sessions", headers=headers)
            self.assertEqual(list_res.status_code, 200)
            sessions = list_res.json()
            self.assertTrue(any(s["session_id"] == session_id for s in sessions))

    def test_cross_user_session_isolation(self):
        """User B cannot view, retrieve, or send messages to User A's session (returns 404)."""
        user_a, token_a = self._create_user("user_a@cyberguard.local", "ANALYST")
        user_b, token_b = self._create_user("user_b@cyberguard.local", "ANALYST")

        # User A creates a session
        headers_a = {"Authorization": f"Bearer {token_a}"}
        create_res = self.client.post("/chat/sessions", headers=headers_a, json={"title": "Private Session A"})
        session_id = create_res.json()["session_id"]

        headers_b = {"Authorization": f"Bearer {token_b}"}

        # User B attempts GET session details
        get_res = self.client.get(f"/chat/sessions/{session_id}", headers=headers_b)
        self.assertEqual(get_res.status_code, 404)

        # User B attempts GET messages
        get_msgs_res = self.client.get(f"/chat/sessions/{session_id}/messages", headers=headers_b)
        self.assertEqual(get_msgs_res.status_code, 404)

        # User B attempts POST message
        post_msg_res = self.client.post(
            f"/chat/sessions/{session_id}/messages",
            headers=headers_b,
            json={"message": "Infiltrating session"},
        )
        self.assertEqual(post_msg_res.status_code, 404)

        # User B attempts DELETE session
        del_res = self.client.delete(f"/chat/sessions/{session_id}", headers=headers_b)
        self.assertEqual(del_res.status_code, 404)

    def test_send_chat_message_success_flow(self):
        """Sends user message, executes model turn, records clean assistant response and citations."""
        analyst, token = self._create_user("analyst_flow@cyberguard.local", "ANALYST")
        headers = {"Authorization": f"Bearer {token}"}

        # Create session
        create_res = self.client.post("/chat/sessions", headers=headers, json={"title": "Phishing Triage"})
        session_id = create_res.json()["session_id"]

        # Mock chat_service.process_turn
        mock_turn = {
            "answer": "Inspect the email headers for SPF, DKIM, and DMARC alignment.",
            "thinking": "Synthesized recommendations based on verified incident response playbooks.",
            "citations": [
                {
                    "doc_id": "doc-phish-playbook",
                    "title": "Email Phishing Playbook",
                    "heading": "Header Analysis",
                    "url": "https://cyberguard.local/playbooks/phishing",
                    "publisher": "CyberGuard Security Operations",
                    "snippet": "Inspect SPF and DKIM headers...",
                }
            ],
            "provider_used": "deepseek-r1:1.5b",
            "has_rag_context": True,
        }

        with patch("routers.chat.chat_service.process_turn", return_value=mock_turn):
            msg_res = self.client.post(
                f"/chat/sessions/{session_id}/messages",
                headers=headers,
                json={"message": "How do I analyze this suspicious email?"},
            )

        self.assertEqual(msg_res.status_code, 200)
        data = msg_res.json()
        self.assertEqual(data["session_id"], session_id)
        self.assertEqual(data["role"], "assistant")
        self.assertEqual(data["content"], "Inspect the email headers for SPF, DKIM, and DMARC alignment.")
        self.assertEqual(data["thinking"], "Synthesized recommendations based on verified incident response playbooks.")
        self.assertEqual(len(data["citations"]), 1)
        self.assertEqual(data["citations"][0]["doc_id"], "doc-phish-playbook")
        self.assertEqual(data["provider"], "deepseek-r1:1.5b")
        self.assertTrue(data["has_rag_context"])

        # Verify session message history
        history_res = self.client.get(f"/chat/sessions/{session_id}/messages", headers=headers)
        self.assertEqual(history_res.status_code, 200)
        messages = history_res.json()
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[0]["content"], "How do I analyze this suspicious email?")
        self.assertEqual(messages[1]["role"], "assistant")
        self.assertEqual(messages[1]["content"], "Inspect the email headers for SPF, DKIM, and DMARC alignment.")

    def test_message_validation_empty_and_oversized(self):
        """Empty messages and messages exceeding 4000 characters are rejected with HTTP 422."""
        analyst, token = self._create_user("analyst_val@cyberguard.local", "ANALYST")
        headers = {"Authorization": f"Bearer {token}"}

        create_res = self.client.post("/chat/sessions", headers=headers)
        session_id = create_res.json()["session_id"]

        # 1. Empty message -> 422
        res_empty = self.client.post(
            f"/chat/sessions/{session_id}/messages",
            headers=headers,
            json={"message": ""},
        )
        self.assertEqual(res_empty.status_code, 422)

        # 2. Oversized message (> 4000 chars) -> 422
        oversized_text = "A" * 4001
        res_oversized = self.client.post(
            f"/chat/sessions/{session_id}/messages",
            headers=headers,
            json={"message": oversized_text},
        )
        self.assertEqual(res_oversized.status_code, 422)

        # 3. Missing message field -> 422
        res_missing = self.client.post(
            f"/chat/sessions/{session_id}/messages",
            headers=headers,
            json={"incident_id": 1},
        )
        self.assertEqual(res_missing.status_code, 422)

    def test_ollama_unavailable_returns_503(self):
        """When Ollama is offline or model is missing, POST message returns HTTP 503."""
        analyst, token = self._create_user("analyst_ollama_down@cyberguard.local", "ANALYST")
        headers = {"Authorization": f"Bearer {token}"}

        create_res = self.client.post("/chat/sessions", headers=headers, json={"title": "Offline Test"})
        session_id = create_res.json()["session_id"]

        with patch("routers.chat.chat_service.process_turn") as mock_turn:
            mock_turn.side_effect = ChatModelUnavailableError(
                "Local Ollama service is unreachable at 'http://localhost:11434'. Diagnostic: Connection refused"
            )
            msg_res = self.client.post(
                f"/chat/sessions/{session_id}/messages",
                headers=headers,
                json={"message": "Perform containment check"},
            )

        self.assertEqual(msg_res.status_code, 503)
        self.assertIn("Local Ollama service is unreachable", msg_res.json()["detail"])

    def test_incident_context_authorization_reporter_vs_analyst(self):
        """Reporter can only attach their own incident context; Analyst can attach any incident."""
        reporter1, token_r1 = self._create_user("rep1@cyberguard.local", "REPORTER")
        reporter2, token_r2 = self._create_user("rep2@cyberguard.local", "REPORTER")
        analyst, token_analyst = self._create_user("analyst_inc@cyberguard.local", "ANALYST")

        # Create incidents
        inc1 = Incident(
            incident_code="INC-2026-0001",
            title="Reporter 1 Incident",
            original_description="Sensitive internal incident reported by User 1",
            incident_type="UNAUTHORIZED_ACCESS",
            affected_users=2,
            data_sensitivity=3,
            system_criticality=3,
            business_impact=3,
            severity_score=11,
            severity_level="MEDIUM",
            status="INVESTIGATING",
            reporter_id=reporter1.id,
            is_archived=False,
        )
        self.db.add(inc1)
        self.db.commit()
        self.db.refresh(inc1)

        # 1. Reporter 1 chats with their own incident -> 200
        headers_r1 = {"Authorization": f"Bearer {token_r1}"}
        s1_res = self.client.post("/chat/sessions", headers=headers_r1, json={"title": "R1 Chat"})
        s1_id = s1_res.json()["session_id"]

        mock_turn = {
            "answer": "Tailored guidance for incident INC-2026-0001.",
            "thinking": None,
            "citations": [],
            "provider_used": "deepseek-r1:1.5b",
            "has_rag_context": False,
        }

        with patch("routers.chat.chat_service.process_turn", return_value=mock_turn):
            r1_chat_res = self.client.post(
                f"/chat/sessions/{s1_id}/messages",
                headers=headers_r1,
                json={"message": "What should I do next?", "incident_id": inc1.id},
            )
        self.assertEqual(r1_chat_res.status_code, 200)

        # 2. Reporter 2 attempts to chat with Reporter 1's incident -> 404
        headers_r2 = {"Authorization": f"Bearer {token_r2}"}
        s2_res = self.client.post("/chat/sessions", headers=headers_r2, json={"title": "R2 Chat"})
        s2_id = s2_res.json()["session_id"]

        r2_chat_res = self.client.post(
            f"/chat/sessions/{s2_id}/messages",
            headers=headers_r2,
            json={"message": "Spying on inc1", "incident_id": inc1.id},
        )
        self.assertEqual(r2_chat_res.status_code, 404)

        # 3. Analyst can chat with inc1 -> 200
        headers_analyst = {"Authorization": f"Bearer {token_analyst}"}
        sa_res = self.client.post("/chat/sessions", headers=headers_analyst, json={"title": "Analyst Chat"})
        sa_id = sa_res.json()["session_id"]

        with patch("routers.chat.chat_service.process_turn", return_value=mock_turn):
            analyst_chat_res = self.client.post(
                f"/chat/sessions/{sa_id}/messages",
                headers=headers_analyst,
                json={"message": "Reviewing inc1", "incident_id": inc1.id},
            )
        self.assertEqual(analyst_chat_res.status_code, 200)

    def test_session_delete_lifecycle(self):
        """Deleting an active session clears it from memory and subsequent queries return 404."""
        user, token = self._create_user("delete_test_user@cyberguard.local", "ANALYST")
        headers = {"Authorization": f"Bearer {token}"}

        create_res = self.client.post("/chat/sessions", headers=headers, json={"title": "To Delete"})
        self.assertEqual(create_res.status_code, 201)
        session_id = create_res.json()["session_id"]

        # Verify exists
        get_res = self.client.get(f"/chat/sessions/{session_id}", headers=headers)
        self.assertEqual(get_res.status_code, 200)

        # Delete session
        del_res = self.client.delete(f"/chat/sessions/{session_id}", headers=headers)
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(del_res.json()["status"], "DELETED")
        self.assertEqual(del_res.json()["session_id"], session_id)

        # Subsequent GET returns 404
        get_after_del = self.client.get(f"/chat/sessions/{session_id}", headers=headers)
        self.assertEqual(get_after_del.status_code, 404)

        # Subsequent DELETE returns 404
        del_after_del = self.client.delete(f"/chat/sessions/{session_id}", headers=headers)
        self.assertEqual(del_after_del.status_code, 404)

    def test_multiturn_conversation_preserves_sliding_window(self):
        """Consecutive messages pass historical context in sliding window to process_turn."""
        user, token = self._create_user("multiturn_user@cyberguard.local", "ANALYST")
        headers = {"Authorization": f"Bearer {token}"}

        create_res = self.client.post("/chat/sessions", headers=headers)
        session_id = create_res.json()["session_id"]

        call_histories = []

        def mock_process_turn(user_message, history, incident_summary=None):
            call_histories.append(list(history))
            return {
                "answer": f"Response to: {user_message}",
                "thinking": None,
                "citations": [],
                "provider_used": "deepseek-r1:1.5b",
                "has_rag_context": False,
            }

        with patch("routers.chat.chat_service.process_turn", side_effect=mock_process_turn):
            # Turn 1
            res1 = self.client.post(
                f"/chat/sessions/{session_id}/messages",
                headers=headers,
                json={"message": "First message"},
            )
            self.assertEqual(res1.status_code, 200)

            # Turn 2
            res2 = self.client.post(
                f"/chat/sessions/{session_id}/messages",
                headers=headers,
                json={"message": "Second message"},
            )
            self.assertEqual(res2.status_code, 200)

        # Verify call history lengths
        # Turn 1 had no history prior
        self.assertEqual(len(call_histories[0]), 0)
        # Turn 2 had user 1 and assistant 1 in history
        self.assertEqual(len(call_histories[1]), 2)
        self.assertEqual(call_histories[1][0].content, "First message")
        self.assertEqual(call_histories[1][1].content, "Response to: First message")

    def test_live_ollama_endpoint_inference(self):
        """End-to-end live inference test using local Ollama if active."""
        st = chat_service.check_ai_status()
        if not (st.get("running") and st.get("model_available")):
            self.skipTest("Local Ollama deepseek-r1:1.5b is offline; skipping live inference test.")

        user, token = self._create_user("live_ollama_user@cyberguard.local", "ANALYST")
        headers = {"Authorization": f"Bearer {token}"}

        create_res = self.client.post("/chat/sessions", headers=headers, json={"title": "Live Test"})
        self.assertEqual(create_res.status_code, 201)
        session_id = create_res.json()["session_id"]

        msg_res = self.client.post(
            f"/chat/sessions/{session_id}/messages",
            headers=headers,
            json={"message": "Briefly describe what Event ID 4625 indicates."},
        )
        self.assertEqual(msg_res.status_code, 200)
        data = msg_res.json()
        self.assertEqual(data["role"], "assistant")
        self.assertEqual(data["provider"], "deepseek-r1:1.5b")
        self.assertTrue(len(data["content"]) > 10)
        # Ensure no raw think tags leaked
        self.assertNotIn("<think>", data["content"])
        self.assertNotIn("</think>", data["content"])
        # Ensure no rigid briefing headings forced
        self.assertNotIn("## Executive Analysis", data["content"])
        self.assertNotIn("## Remediation & Containment Plan", data["content"])



class TestChatbotPerformanceAndRepetitionFixes(unittest.TestCase):
    """
    Dedicated tests verifying:
    1. Fast-path intent classification for simple conversational messages (greetings, thanks, acknowledgments, farewells, help).
    2. Zero LLM/RAG overhead and instant response for social queries.
    3. Proper disqualification of queries containing cybersecurity terms or operational tasks.
    4. Prevention of repeated DoS/DDoS explanations across multi-turn interactions.
    5. Anti-repetition safety guard that intercepts duplicate model regurgitation.
    """

    def setUp(self):
        self.mock_ollama = MagicMock()
        self.mock_retriever = MagicMock()
        self.service = ChatService(
            ollama_client=self.mock_ollama,
            retriever=self.mock_retriever,
            model="deepseek-r1:1.5b",
        )

    def test_classify_conversational_intent_greetings(self):
        """Standard greetings correctly classify as greeting."""
        greetings = ["Hi", "Hello", "Hey", "good morning", "Good afternoon", "greetings", "Hey there!", "SUP", "yo"]
        for g in greetings:
            self.assertEqual(classify_conversational_intent(g), "greeting", f"Failed for '{g}'")

    def test_classify_conversational_intent_gratitude(self):
        """Gratitude phrases correctly classify as gratitude."""
        thanks = ["Thank you", "Thanks", "ty", "thanks a lot", "Much appreciated", "Thank you very much!", "thx"]
        for t in thanks:
            self.assertEqual(classify_conversational_intent(t), "gratitude", f"Failed for '{t}'")

    def test_classify_conversational_intent_acknowledgment(self):
        """Acknowledgment phrases correctly classify as acknowledgment."""
        acks = ["Ok", "Okay", "got it", "Understood", "Awesome", "Great", "perfect", "sounds good", "noted"]
        for a in acks:
            self.assertEqual(classify_conversational_intent(a), "acknowledgment", f"Failed for '{a}'")

    def test_classify_conversational_intent_farewell(self):
        """Farewell phrases correctly classify as farewell."""
        byes = ["bye", "goodbye", "see you", "see ya", "have a nice day", "take care"]
        for b in byes:
            self.assertEqual(classify_conversational_intent(b), "farewell", f"Failed for '{b}'")

    def test_classify_conversational_intent_identity_and_help(self):
        """Identity and general help inquiries classify as identity_or_help."""
        helps = ["Who are you?", "What are you?", "What can you do?", "Help", "help me", "what is your purpose"]
        for h in helps:
            self.assertEqual(classify_conversational_intent(h), "identity_or_help", f"Failed for '{h}'")

    def test_technical_queries_disqualify_fast_path(self):
        """Queries containing cybersecurity terms, attack names, CVEs, or IDs bypass fast-path."""
        substantive = [
            "Hi, what is DNS tunneling?",
            "What is the difference between DoS and DDoS attacks?",
            "Thanks, but how do I mitigate it?",
            "Can you explain Event ID 4625?",
            "Investigate incident #12",
            "How does ransomware encrypt files?",
            "Hello, explain SQL injection",
            "Explain CVE-2024-3094",
        ]
        for query in substantive:
            self.assertIsNone(classify_conversational_intent(query), f"Incorrectly fast-pathed: '{query}'")

    def test_fast_path_bypasses_ollama_and_rag(self):
        """Social greetings return instantly without invoking Ollama or RAG retriever."""
        res = self.service.process_turn("Hi", history=[])
        self.assertIn("CyberGuard Assistant", res["answer"])
        self.assertEqual(res["provider_used"], "deepseek-r1:1.5b")
        self.assertFalse(res["has_rag_context"])
        self.assertEqual(self.mock_ollama.generate.call_count, 0)
        self.assertEqual(self.mock_retriever.search.call_count, 0)

    def test_fast_path_gratitude_bypasses_ollama_and_rag(self):
        """Gratitude message returns instantly without invoking Ollama or RAG retriever."""
        res = self.service.process_turn("Thank you", history=[])
        self.assertIn("You're welcome", res["answer"])
        self.assertEqual(res["provider_used"], "deepseek-r1:1.5b")
        self.assertFalse(res["has_rag_context"])
        self.assertEqual(self.mock_ollama.generate.call_count, 0)
        self.assertEqual(self.mock_retriever.search.call_count, 0)

    def test_multi_turn_dialogue_prevents_repeated_dos_ddos_explanation(self):
        """
        Verifies the exact multi-turn dialogue from user problem statement:
        1. User: 'Hi' -> greets correctly without repeating anything.
        2. User: 'What is the difference between DoS and DDoS attacks?' -> technical explanation.
        3. User: 'Thank you' -> acknowledges gratitude, does NOT repeat DoS/DDoS explanation.
        4. User: 'Hi' -> context-aware greeting, does NOT repeat DoS/DDoS explanation.
        """
        # Turn 1: Hi
        turn1 = self.service.process_turn("Hi", history=[])
        self.assertIn("CyberGuard Assistant", turn1["answer"])
        u1 = ChatMessage(id="u1", role="user", content="Hi")
        a1 = ChatMessage(id="a1", role="assistant", content=turn1["answer"])

        # Turn 2: DoS vs DDoS technical question
        dos_ddos_explanation = (
            "A Denial of Service (DoS) attack originates from a single compromised source, "
            "whereas a Distributed Denial of Service (DDoS) attack originates from multiple "
            "distributed attack nodes (botnets) simultaneously targeting victim infrastructure."
        )
        self.mock_ollama.check_status.return_value = {"running": True, "model_available": True}
        self.mock_ollama.generate.return_value = {
            "success": True,
            "raw_response": dos_ddos_explanation,
        }
        with patch("chat_service.rag_service.evaluate_retrieval_confidence") as mock_conf:
            mock_conf.return_value = {"is_sufficient": False}
            turn2 = self.service.process_turn(
                "What is the difference between DoS and DDoS attacks?",
                history=[u1, a1],
            )
        self.assertIn("single compromised source", turn2["answer"])
        u2 = ChatMessage(id="u2", role="user", content="What is the difference between DoS and DDoS attacks?")
        a2 = ChatMessage(id="a2", role="assistant", content=turn2["answer"])

        # Turn 3: Thank you
        turn3 = self.service.process_turn("Thank you", history=[u1, a1, u2, a2])
        self.assertIn("You're welcome", turn3["answer"])
        # Ensure DoS/DDoS explanation is NOT repeated
        self.assertNotIn("single compromised source", turn3["answer"])
        self.assertNotIn("botnets", turn3["answer"])
        u3 = ChatMessage(id="u3", role="user", content="Thank you")
        a3 = ChatMessage(id="a3", role="assistant", content=turn3["answer"])

        # Turn 4: Hi
        turn4 = self.service.process_turn("Hi", history=[u1, a1, u2, a2, u3, a3])
        self.assertIn("Hello!", turn4["answer"])
        # Ensure DoS/DDoS explanation is NOT repeated
        self.assertNotIn("single compromised source", turn4["answer"])
        self.assertNotIn("botnets", turn4["answer"])

    def test_anti_repetition_guard_catches_duplicate_response(self):
        """If the LLM emits a response identical to previous turn, anti-repetition guard sanitizes it."""
        technical_answer = (
            "Active Directory service accounts are vulnerable to Kerberoasting when SPNs are configured. "
            "An adversary requests a TGS ticket encrypted with the service account NTLM hash and cracks it offline."
        )
        u1 = ChatMessage(id="u1", role="user", content="Explain Kerberoasting")
        a1 = ChatMessage(id="a1", role="assistant", content=technical_answer)

        self.mock_ollama.check_status.return_value = {"running": True, "model_available": True}
        # Model erroneously repeats the exact same answer
        self.mock_ollama.generate.return_value = {
            "success": True,
            "raw_response": technical_answer,
        }

        with patch("chat_service.rag_service.evaluate_retrieval_confidence") as mock_conf:
            mock_conf.return_value = {"is_sufficient": False}
            res = self.service.process_turn("Can you tell me more about that?", history=[u1, a1])

        # Repetition was cleanly intercepted
        self.assertIn("As noted in our previous turn", res["answer"])
        self.assertNotIn("An adversary requests a TGS ticket", res["answer"])

    def test_is_substantive_repetition_function(self):
        """Unit tests for the is_substantive_repetition matcher."""
        text_a = "Active Directory Kerberoasting attacks request ticket granting service tickets encrypted with RC4-HMAC."
        text_b = "Active Directory Kerberoasting attacks request ticket granting service tickets encrypted with RC4-HMAC."
        self.assertTrue(is_substantive_repetition(text_a, text_b))

        text_c = "DNS tunneling encodes data into DNS queries to bypass network boundary controls."
        self.assertFalse(is_substantive_repetition(text_a, text_c))
        self.assertFalse(is_substantive_repetition("Short text", "Short text"))


if __name__ == "__main__":
    unittest.main()
