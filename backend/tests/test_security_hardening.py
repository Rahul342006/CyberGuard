"""
Automated regression and hardening test suite for Phase 4 Stage 2:
Security & Backend API Hardening.

Covers:
- SEC-01: AI diagnostic authorization & filesystem path disclosure removal
- SEC-02: Role-based access control on AI triage & AI_TRIAGE_DENIED audit logging
- SEC-03: In-memory sliding window rate limiting on POST /auth/login (429 & Retry-After)
- SEC-04: Archive vault isolation (Reporters cannot access archived incidents)
- SEC-05: Binary executable header detection (rejects PE b'MZ' and ELF b'\\x7fELF' disguised as text)
- SEC-06: Session pruning for expired and revoked session tokens
- SEC-07: Timing attack mitigation for non-existent users

SAFETY NOTICE:
All tests execute exclusively against an in-memory SQLite database and isolated
temporary storage. Never runs against production backend/cyberguard.db.
"""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

# Ensure backend directory is in sys.path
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
from models import AuditLog, Incident, User, UserSession
from rate_limiter import login_limiter
from auth import prune_expired_sessions
from security import create_access_token, hash_access_token, hash_password


class TestSecurityHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create an isolated in-memory SQLite database for test execution
        cls.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        cls.TestingSessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=cls.engine
        )
        Base.metadata.create_all(bind=cls.engine)

        # Temporary directory for evidence storage to isolate from production disk
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.orig_evidence_dir = main.EVIDENCE_DIR
        main.EVIDENCE_DIR = Path(cls.temp_dir.name)

        # Override FastAPI dependency for database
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
        main.EVIDENCE_DIR = cls.orig_evidence_dir
        cls.temp_dir.cleanup()
        cls.engine.dispose()

    def setUp(self):
        # Reset the login rate limiter state before every test
        login_limiter.reset()
        self.db = self.TestingSessionLocal()

    def tearDown(self):
        login_limiter.reset()
        self.db.close()

    def _create_user_with_token(self, email: str, role: str, password: str = "Password123!"):
        """Helper to create a test user and generate an active session token."""
        user = self.db.scalar(select(User).where(User.email == email))
        if not user:
            user = User(
                name=f"Test {role}",
                email=email,
                password_hash=hash_password(password),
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
            expires_at=datetime.now(timezone.utc) + timedelta(hours=8),
        )
        self.db.add(session)
        self.db.commit()
        return user, token

    # -------------------------------------------------------------------------
    # SEC-01: AI Diagnostic Authorization & Path Redaction
    # -------------------------------------------------------------------------

    def test_sec_01_diagnostic_unauthenticated_returns_401(self):
        """Unauthenticated access to /diagnostic/ai must be rejected with 401."""
        response = self.client.get("/diagnostic/ai")
        self.assertEqual(response.status_code, 401)

    def test_sec_01_diagnostic_reporter_forbidden_returns_403(self):
        """Reporter role access to /diagnostic/ai must be rejected with 403."""
        _, token = self._create_user_with_token("reporter1@example.com", "REPORTER")
        headers = {"Authorization": f"Bearer {token}"}
        response = self.client.get("/diagnostic/ai", headers=headers)
        self.assertEqual(response.status_code, 403)
        self.assertIn("Analyst or administrator access is required", response.json()["detail"])

    def test_sec_01_diagnostic_analyst_allowed_and_path_not_disclosed(self):
        """Analyst access succeeds and verifies resolved_env_path is NOT disclosed."""
        _, token = self._create_user_with_token("analyst1@example.com", "ANALYST")
        headers = {"Authorization": f"Bearer {token}"}
        response = self.client.get("/diagnostic/ai", headers=headers)
        self.assertEqual(response.status_code, 200)

        data = response.json()
        # Verify filesystem path is never disclosed
        self.assertNotIn("resolved_env_path", data)
        self.assertIn("env_file_present", data)
        self.assertIsInstance(data["env_file_present"], bool)
        self.assertIn("key_exists_and_non_empty", data)
        self.assertIn("client_initialized", data)

    # -------------------------------------------------------------------------
    # SEC-02: Role-Based Access Control on AI Triage & Audit Logging
    # -------------------------------------------------------------------------

    def test_sec_02_reporter_triage_allowed_for_all_authenticated_roles(self):
        """Reporter attempting AI triage on own incident succeeds (allowed for all authenticated roles)."""
        reporter, rep_token = self._create_user_with_token("reporter2@example.com", "REPORTER")
        rep_headers = {"Authorization": f"Bearer {rep_token}"}

        # Create incident as reporter
        inc_resp = self.client.post(
            "/incidents",
            headers=rep_headers,
            json={
                "description": "Suspicious unauthorized external connection observed on internal host.",
                "affected_users": 2,
                "data_sensitivity": 3,
                "system_criticality": 3,
                "business_impact": 2,
            },
        )
        self.assertEqual(inc_resp.status_code, 201)
        incident_id = inc_resp.json()["id"]

        # Attempt AI triage as Reporter - should succeed (200 OK)
        triage_resp = self.client.post(f"/incidents/{incident_id}/triage", headers=rep_headers)
        self.assertEqual(triage_resp.status_code, 200)
        triage_data = triage_resp.json()
        self.assertIn("suspected_threat", triage_data)
        self.assertIn("recommended_actions", triage_data)

        # Unauthenticated attempt should be rejected with 401
        unauth_resp = self.client.post(f"/incidents/{incident_id}/triage")
        self.assertEqual(unauth_resp.status_code, 401)

    def test_sec_02_analyst_can_run_triage(self):
        """Analyst attempting AI triage succeeds without 403 error."""
        _, rep_token = self._create_user_with_token("reporter3@example.com", "REPORTER")
        _, ana_token = self._create_user_with_token("analyst2@example.com", "ANALYST")

        # Create incident
        inc_resp = self.client.post(
            "/incidents",
            headers={"Authorization": f"Bearer {rep_token}"},
            json={
                "description": "Critical malware alert flagged by endpoint detection and response sensor.",
                "affected_users": 1,
                "data_sensitivity": 2,
                "system_criticality": 2,
                "business_impact": 2,
            },
        )
        self.assertEqual(inc_resp.status_code, 201)
        incident_id = inc_resp.json()["id"]

        # Run triage as Analyst
        triage_resp = self.client.post(
            f"/incidents/{incident_id}/triage",
            headers={"Authorization": f"Bearer {ana_token}"},
        )
        # Should succeed (either live or rule-based fallback, status 200)
        self.assertEqual(triage_resp.status_code, 200)
        triage_data = triage_resp.json()
        self.assertIn("suspected_threat", triage_data)
        self.assertIn("recommended_actions", triage_data)

    # -------------------------------------------------------------------------
    # SEC-03: In-Memory Sliding Window Rate Limiting on Login
    # -------------------------------------------------------------------------

    def test_sec_03_login_throttling_after_5_failed_attempts(self):
        """5 failed login attempts return 401; 6th attempt returns 429 with Retry-After header."""
        email = "throttle_test@example.com"

        for i in range(1, 6):
            resp = self.client.post("/auth/login", json={"email": email, "password": f"WrongPass{i}!"})
            self.assertEqual(resp.status_code, 401, f"Attempt {i} expected 401, got {resp.status_code}")

        # 6th attempt must be throttled with HTTP 429
        throttled_resp = self.client.post("/auth/login", json={"email": email, "password": "WrongPass6!"})
        self.assertEqual(throttled_resp.status_code, 429)
        self.assertIn("Retry-After", throttled_resp.headers)
        self.assertGreater(int(throttled_resp.headers["Retry-After"]), 0)
        self.assertIn("Too many failed login attempts", throttled_resp.json()["detail"])

    def test_sec_03_successful_login_resets_rate_limiter(self):
        """Successful login resets the failure history for the client IP and email."""
        email = "reset_test@example.com"
        password = "CorrectPassword123!"
        self._create_user_with_token(email, "REPORTER", password)

        # 3 failed attempts
        for _ in range(3):
            resp = self.client.post("/auth/login", json={"email": email, "password": "WrongPassword!"})
            self.assertEqual(resp.status_code, 401)

        # Successful login
        success_resp = self.client.post("/auth/login", json={"email": email, "password": password})
        self.assertEqual(success_resp.status_code, 200)

        # Next failed attempt should NOT be blocked by 429
        next_fail_resp = self.client.post("/auth/login", json={"email": email, "password": "WrongAgain!"})
        self.assertEqual(next_fail_resp.status_code, 401)

    # -------------------------------------------------------------------------
    # SEC-04: Archive Vault Isolation
    # -------------------------------------------------------------------------

    def test_sec_04_reporter_cannot_access_archived_incident(self):
        """Reporter cannot view, upload evidence to, or fetch events for archived incidents."""
        reporter, rep_token = self._create_user_with_token("reporter4@example.com", "REPORTER")
        _, ana_token = self._create_user_with_token("analyst3@example.com", "ANALYST")
        rep_headers = {"Authorization": f"Bearer {rep_token}"}
        ana_headers = {"Authorization": f"Bearer {ana_token}"}

        # Create incident as reporter
        inc_resp = self.client.post(
            "/incidents",
            headers=rep_headers,
            json={
                "description": "Phishing email with malicious attachment submitted for triage.",
                "affected_users": 1,
                "data_sensitivity": 1,
                "system_criticality": 1,
                "business_impact": 1,
            },
        )
        incident_id = inc_resp.json()["id"]

        # Analyst moves incident OPEN -> INVESTIGATING -> RESOLVED (prerequisite for archiving)
        inv_resp = self.client.patch(
            f"/incidents/{incident_id}/status",
            headers=ana_headers,
            json={"status": "INVESTIGATING"},
        )
        self.assertEqual(inv_resp.status_code, 200)

        resolve_resp = self.client.patch(
            f"/incidents/{incident_id}/status",
            headers=ana_headers,
            json={"status": "RESOLVED"},
        )
        self.assertEqual(resolve_resp.status_code, 200)

        # Analyst archives the incident
        archive_resp = self.client.post(f"/incidents/{incident_id}/archive", headers=ana_headers)
        self.assertEqual(archive_resp.status_code, 200)

        # Reporter attempts direct GET /incidents/{id} -> must be 404
        get_resp = self.client.get(f"/incidents/{incident_id}", headers=rep_headers)
        self.assertEqual(get_resp.status_code, 404)
        self.assertEqual(get_resp.json()["detail"], "Incident not found.")

        # Reporter attempts evidence upload -> must be 404
        evidence_resp = self.client.post(
            f"/incidents/{incident_id}/evidence",
            headers=rep_headers,
            files={"file": ("note.txt", b"Test note content", "text/plain")},
        )
        self.assertEqual(evidence_resp.status_code, 404)

        # Reporter attempts GET events -> must be 404
        events_resp = self.client.get(f"/incidents/{incident_id}/events", headers=rep_headers)
        self.assertEqual(events_resp.status_code, 404)

        # Analyst CAN still access the archived incident -> 200
        analyst_get_resp = self.client.get(f"/incidents/{incident_id}", headers=ana_headers)
        self.assertEqual(analyst_get_resp.status_code, 200)

    # -------------------------------------------------------------------------
    # SEC-05: Disguised Executable Binary Upload Rejection
    # -------------------------------------------------------------------------

    def test_sec_05_pe_executable_disguised_as_text_rejected(self):
        """Evidence upload with Windows PE executable header (b'MZ...') must return 415."""
        _, rep_token = self._create_user_with_token("reporter5@example.com", "REPORTER")
        rep_headers = {"Authorization": f"Bearer {rep_token}"}

        # Create active incident
        inc_resp = self.client.post(
            "/incidents",
            headers=rep_headers,
            json={
                "description": "Suspicious executable file discovered in staging environment.",
                "affected_users": 1,
                "data_sensitivity": 1,
                "system_criticality": 1,
                "business_impact": 1,
            },
        )
        incident_id = inc_resp.json()["id"]

        # Disguised Windows PE binary (starts with 'MZ')
        fake_pe = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00This is a fake PE binary"
        pe_resp = self.client.post(
            f"/incidents/{incident_id}/evidence",
            headers=rep_headers,
            files={"file": ("malicious_payload.txt", fake_pe, "text/plain")},
        )
        self.assertEqual(pe_resp.status_code, 415)
        self.assertIn("Executable binary files are strictly prohibited", pe_resp.json()["detail"])

    def test_sec_05_elf_executable_disguised_as_log_rejected(self):
        """Evidence upload with Linux ELF header (b'\\x7fELF...') must return 415."""
        _, rep_token = self._create_user_with_token("reporter6@example.com", "REPORTER")
        rep_headers = {"Authorization": f"Bearer {rep_token}"}

        inc_resp = self.client.post(
            "/incidents",
            headers=rep_headers,
            json={
                "description": "Investigating server crash with suspicious crash dump file.",
                "affected_users": 1,
                "data_sensitivity": 1,
                "system_criticality": 1,
                "business_impact": 1,
            },
        )
        incident_id = inc_resp.json()["id"]

        # Disguised Linux ELF binary (starts with '\x7fELF')
        fake_elf = b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00Fake Linux binary header"
        elf_resp = self.client.post(
            f"/incidents/{incident_id}/evidence",
            headers=rep_headers,
            files={"file": ("server_crash.log", fake_elf, "text/plain")},
        )
        self.assertEqual(elf_resp.status_code, 415)
        self.assertIn("Executable binary files are strictly prohibited", elf_resp.json()["detail"])

    def test_sec_05_legitimate_text_evidence_accepted(self):
        """Legitimate text evidence upload succeeds with 201 Created."""
        _, rep_token = self._create_user_with_token("reporter7@example.com", "REPORTER")
        rep_headers = {"Authorization": f"Bearer {rep_token}"}

        inc_resp = self.client.post(
            "/incidents",
            headers=rep_headers,
            json={
                "description": "Firewall logs containing multiple blocked port scanning attempts.",
                "affected_users": 1,
                "data_sensitivity": 1,
                "system_criticality": 1,
                "business_impact": 1,
            },
        )
        incident_id = inc_resp.json()["id"]

        legit_text = b"Oct 13 22:45:00 firewall BLOCK TCP 192.168.1.100:445 -> 10.0.0.1:445"
        upload_resp = self.client.post(
            f"/incidents/{incident_id}/evidence",
            headers=rep_headers,
            files={"file": ("firewall_log.txt", legit_text, "text/plain")},
        )
        self.assertEqual(upload_resp.status_code, 201)
        self.assertEqual(upload_resp.json()["original_filename"], "firewall_log.txt")

    # -------------------------------------------------------------------------
    # SEC-06: Session Pruning
    # -------------------------------------------------------------------------

    def test_sec_06_prune_expired_and_revoked_sessions(self):
        """prune_expired_sessions purges expired and revoked sessions while retaining active sessions."""
        user, _ = self._create_user_with_token("session_prune_test@example.com", "REPORTER")
        now = datetime.now(timezone.utc)

        # 1. Expired session
        s_expired = UserSession(
            user_id=user.id,
            token_hash=hash_access_token(create_access_token()),
            expires_at=now - timedelta(hours=2),
        )
        # 2. Explicitly revoked session
        s_revoked = UserSession(
            user_id=user.id,
            token_hash=hash_access_token(create_access_token()),
            expires_at=now + timedelta(hours=5),
            revoked_at=now - timedelta(minutes=10),
        )
        # 3. Active valid session
        s_active = UserSession(
            user_id=user.id,
            token_hash=hash_access_token(create_access_token()),
            expires_at=now + timedelta(hours=8),
        )
        self.db.add_all([s_expired, s_revoked, s_active])
        self.db.commit()

        expired_id = s_expired.id
        revoked_id = s_revoked.id
        active_id = s_active.id

        # Execute pruning for this user
        pruned_count = prune_expired_sessions(self.db, user_id=user.id)
        self.db.commit()

        self.assertGreaterEqual(pruned_count, 2)

        # Expire session cache to read fresh state
        self.db.expire_all()

        # Verify active session still exists
        active_remaining = self.db.scalar(
            select(UserSession).where(UserSession.id == active_id)
        )
        self.assertIsNotNone(active_remaining)

        # Verify expired session was removed
        expired_remaining = self.db.scalar(
            select(UserSession).where(UserSession.id == expired_id)
        )
        self.assertIsNone(expired_remaining)

        # Verify revoked session was removed
        revoked_remaining = self.db.scalar(
            select(UserSession).where(UserSession.id == revoked_id)
        )
        self.assertIsNone(revoked_remaining)

    # -------------------------------------------------------------------------
    # SEC-07: Timing Attack Protection on Missing User Login
    # -------------------------------------------------------------------------

    def test_sec_07_nonexistent_user_returns_401_and_increments_limiter(self):
        """Non-existent user receives standard 401 error and registers failed attempt in rate limiter."""
        email = "ghost_user_99999@example.com"
        resp = self.client.post("/auth/login", json={"email": email, "password": "AnyPassword123!"})
        self.assertEqual(resp.status_code, 401)
        self.assertEqual(resp.json()["detail"], "Invalid email or password.")

        # Check rate limiter history
        matching_keys = [k for k in login_limiter._history if k.endswith(f":{email}")]
        self.assertEqual(len(matching_keys), 1)
        # Should have recorded 1 failure
        with login_limiter._lock:
            self.assertEqual(len(login_limiter._history[matching_keys[0]]), 1)


if __name__ == "__main__":
    unittest.main()
