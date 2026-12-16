"""
Automated unit and regression tests for Phase 5 Blocker Resolution Endpoints:
- GET /auth/me (Session restoration & profile identity)
- GET /incidents/{incident_id}/triage (Retrieval of persisted AI triage)

All tests execute against an isolated in-memory SQLite database.
Never touches production cyberguard.db.
"""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import unittest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import main
from main import app
from database import Base, get_db
from models import Incident, User, UserSession, AIAnalysis, ResponseAction
from security import create_access_token, hash_access_token, hash_password


class TestBlockerEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        cls.TestingSessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=cls.engine
        )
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
        Base.metadata.drop_all(bind=cls.engine)

    def setUp(self):
        self.db = self.TestingSessionLocal()
        # Seed test users
        self.reporter = User(
            name="Reporter User",
            email="reporter@example.com",
            password_hash=hash_password("password123456"),
            role="REPORTER",
            is_active=True,
        )
        self.analyst = User(
            name="Analyst User",
            email="analyst@example.com",
            password_hash=hash_password("password123456"),
            role="ANALYST",
            is_active=True,
        )
        self.db.add_all([self.reporter, self.analyst])
        self.db.commit()
        self.db.refresh(self.reporter)
        self.db.refresh(self.analyst)

        # Create session tokens
        self.reporter_token = self._create_session(self.reporter.id)
        self.analyst_token = self._create_session(self.analyst.id)

    def tearDown(self):
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)
        Base.metadata.create_all(bind=self.engine)

    def _create_session(self, user_id: int, expires_in_hours: int = 8, revoked: bool = False) -> str:
        token = create_access_token()
        session = UserSession(
            user_id=user_id,
            token_hash=hash_access_token(token),
            expires_at=datetime.now(timezone.utc) + timedelta(hours=expires_in_hours),
            revoked_at=datetime.now(timezone.utc) if revoked else None,
        )
        self.db.add(session)
        self.db.commit()
        return token

    # --------------------------------------------------
    # TESTS: GET /auth/me (Blocker A)
    # --------------------------------------------------

    def test_get_auth_me_valid_session(self):
        """Valid session token returns correct user profile and verified role."""
        resp = self.client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {self.analyst_token}"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["email"], "analyst@example.com")
        self.assertEqual(data["role"], "ANALYST")
        self.assertEqual(data["name"], "Analyst User")
        self.assertEqual(data["id"], self.analyst.id)

    def test_get_auth_me_missing_token(self):
        """Missing authorization header returns 401 Unauthorized."""
        resp = self.client.get("/auth/me")
        self.assertEqual(resp.status_code, 401)

    def test_get_auth_me_expired_session(self):
        """Expired session token returns 401 Unauthorized."""
        expired_token = self._create_session(self.analyst.id, expires_in_hours=-1)
        resp = self.client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {expired_token}"},
        )
        self.assertEqual(resp.status_code, 401)

    def test_get_auth_me_revoked_session(self):
        """Revoked session token returns 401 Unauthorized."""
        revoked_token = self._create_session(self.analyst.id, expires_in_hours=8, revoked=True)
        resp = self.client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {revoked_token}"},
        )
        self.assertEqual(resp.status_code, 401)

    # --------------------------------------------------
    # TESTS: GET /incidents/{id}/triage (Blocker B)
    # --------------------------------------------------

    def test_get_incident_triage_existing_analysis(self):
        """Analyst can fetch existing persisted AI analysis and response actions."""
        # Create an incident
        incident = Incident(
            incident_code="CG-000099",
            title="Credential Leak",
            original_description="Telemetry detects brute force against SSH daemon.",
            affected_users=2,
            data_sensitivity=3,
            system_criticality=3,
            business_impact=3,
            severity_score=11,
            severity_level="MEDIUM",
            status="INVESTIGATING",
            reporter_id=self.reporter.id,
        )
        self.db.add(incident)
        self.db.commit()
        self.db.refresh(incident)

        # Create AI Analysis record
        analysis = AIAnalysis(
            incident_id=incident.id,
            model_name="gemini-2.5-flash",
            suspected_threat="PASSWORD_ATTACK",
            confidence=0.92,
            explanation="Multiple automated login attempts detected.",
            triage_outcome="ANALYST_REVIEW",
            missing_information=json.dumps(["Source IP subnet ownership"]),
            result_status="SUCCESS",
        )
        self.db.add(analysis)
        self.db.flush()

        # Create Response Action
        action = ResponseAction(
            incident_id=incident.id,
            ai_analysis_id=analysis.id,
            title="Block attacker IP on perimeter firewall",
            description="Add IP to drop table.",
            priority="HIGH",
            approval_status="PENDING",
            completion_status="NOT_STARTED",
        )
        self.db.add(action)
        self.db.commit()

        # Fetch triage via GET endpoint as Analyst
        resp = self.client.get(
            f"/incidents/{incident.id}/triage",
            headers={"Authorization": f"Bearer {self.analyst_token}"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["incident_code"], "CG-000099")
        self.assertEqual(data["suspected_threat"], "PASSWORD_ATTACK")
        self.assertAlmostEqual(data["confidence"], 0.92, places=2)
        self.assertEqual(len(data["recommended_actions"]), 1)
        self.assertEqual(data["recommended_actions"][0]["title"], "Block attacker IP on perimeter firewall")

    def test_get_incident_triage_reporter_allowed(self):
        """Reporter role is authorized to retrieve AI triage (all authenticated roles allowed)."""
        incident = Incident(
            incident_code="CG-000098",
            title="Phishing Attempt",
            original_description="Phishing email received by staff member.",
            affected_users=1,
            data_sensitivity=2,
            system_criticality=2,
            business_impact=2,
            severity_score=7,
            severity_level="LOW",
            status="OPEN",
            reporter_id=self.reporter.id,
        )
        self.db.add(incident)
        self.db.commit()
        self.db.refresh(incident)

        # Authenticated reporter gets 404 since no triage has been run yet (not 403)
        resp = self.client.get(
            f"/incidents/{incident.id}/triage",
            headers={"Authorization": f"Bearer {self.reporter_token}"},
        )
        self.assertEqual(resp.status_code, 404)

        # Unauthenticated request returns 401
        unauth_resp = self.client.get(f"/incidents/{incident.id}/triage")
        self.assertEqual(unauth_resp.status_code, 401)

    def test_get_incident_triage_not_found(self):
        """Returns 404 when incident has not been triaged yet."""
        incident = Incident(
            incident_code="CG-000097",
            title="Untriaged Incident",
            original_description="New untriaged incident description.",
            affected_users=1,
            data_sensitivity=1,
            system_criticality=1,
            business_impact=1,
            severity_score=4,
            severity_level="LOW",
            status="OPEN",
            reporter_id=self.reporter.id,
        )
        self.db.add(incident)
        self.db.commit()
        self.db.refresh(incident)

        resp = self.client.get(
            f"/incidents/{incident.id}/triage",
            headers={"Authorization": f"Bearer {self.analyst_token}"},
        )
        self.assertEqual(resp.status_code, 404)
        self.assertIn("No AI triage analysis found", resp.json()["detail"])


class TestRegistrationEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        cls.TestingSessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=cls.engine
        )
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
        Base.metadata.drop_all(bind=cls.engine)

    def setUp(self):
        self.db = self.TestingSessionLocal()

    def tearDown(self):
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)
        Base.metadata.create_all(bind=self.engine)

    def test_register_valid_user_success(self):
        """Valid registration creates account with REPORTER role, returns 201."""
        payload = {
            "name": "Cipher Specialist",
            "email": "cipher@example.com",
            "password": "CorrectHorseBatteryStaple123!",
        }
        resp = self.client.post("/auth/register", json=payload)
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertEqual(data["name"], "Cipher Specialist")
        self.assertEqual(data["email"], "cipher@example.com")
        self.assertEqual(data["role"], "REPORTER")
        self.assertNotIn("password", data)
        self.assertNotIn("password_hash", data)

    def test_register_local_domain_email_success(self):
        """Registration accepts enterprise .local email addresses."""
        payload = {
            "name": "Operator Zero",
            "email": "operator@cyberguard.local",
            "password": "SecurePassword123#",
        }
        resp = self.client.post("/auth/register", json=payload)
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertEqual(data["email"], "operator@cyberguard.local")
        self.assertEqual(data["role"], "REPORTER")

    def test_register_and_immediate_login(self):
        """Registered credentials can immediately authenticate and obtain session token."""
        payload = {
            "name": "Auto Login User",
            "email": "autologin@cyberguard.local",
            "password": "SuperSecretPassphrase123$",
        }
        reg_resp = self.client.post("/auth/register", json=payload)
        self.assertEqual(reg_resp.status_code, 201)

        # Login with newly registered credentials
        login_resp = self.client.post("/auth/login", json={
            "email": "autologin@cyberguard.local",
            "password": "SuperSecretPassphrase123$",
        })
        self.assertEqual(login_resp.status_code, 200)
        login_data = login_resp.json()
        self.assertIn("access_token", login_data)
        self.assertEqual(login_data["user"]["email"], "autologin@cyberguard.local")
        self.assertEqual(login_data["user"]["role"], "REPORTER")

    def test_register_password_too_short_rejected(self):
        """Passwords under 12 characters are rejected with HTTP 422 Unprocessable Entity."""
        payload = {
            "name": "Short Pass User",
            "email": "shortpass@example.com",
            "password": "short789",  # 8 chars < 12
        }
        resp = self.client.post("/auth/register", json=payload)
        self.assertEqual(resp.status_code, 422)

    def test_register_invalid_email_format_rejected(self):
        """Malformed email addresses are rejected with HTTP 422 Unprocessable Entity."""
        invalid_emails = [
            "plainaddress",
            "@missingusername.com",
            "missingdomain@",
            "spaces in@address.com",
        ]
        for bad_email in invalid_emails:
            payload = {
                "name": "Invalid Email User",
                "email": bad_email,
                "password": "ValidPassword123456!",
            }
            resp = self.client.post("/auth/register", json=payload)
            self.assertEqual(resp.status_code, 422, f"Failed for {bad_email}")

    def test_register_duplicate_email_conflict(self):
        """Attempting to register an already existing email returns HTTP 409 Conflict."""
        payload = {
            "name": "Original User",
            "email": "duplicate@example.com",
            "password": "OriginalPassword123!",
        }
        resp1 = self.client.post("/auth/register", json=payload)
        self.assertEqual(resp1.status_code, 201)

        # Second attempt with same email
        resp2 = self.client.post("/auth/register", json={
            "name": "Duplicate User",
            "email": "duplicate@example.com",
            "password": "AnotherPassword123!",
        })
        self.assertEqual(resp2.status_code, 409)
        self.assertIn("already exists", resp2.json()["detail"].lower())

    def test_register_name_too_short_rejected(self):
        """Name under 2 characters is rejected with HTTP 422."""
        payload = {
            "name": "X",
            "email": "x@example.com",
            "password": "ValidPassword123456!",
        }
        resp = self.client.post("/auth/register", json=payload)
        self.assertEqual(resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
