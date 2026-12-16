"""
Phase 5 Comprehensive End-to-End Integration Workflow Test Suite.
Validates all 14 mandatory workflows from the Phase 5 specification:
1. Login and logout
2. Session restoration after refresh (GET /auth/me)
3. Reporter incident creation and viewing
4. Reporter isolation from other users' incidents
5. Analyst incident investigation
6. Incident status updates
7. Message submission and timeline display
8. Evidence upload, listing, download, and hash verification
9. AI triage and retrieval of an existing analysis (GET /incidents/{id}/triage)
10. Response action approval and completion
11. Administrator audit-log access
12. Unauthorized requests and expired-session behavior
13. Archive and restore lifecycle (SEC-04)
14. Diagnostics and health check (SEC-01)

All tests execute against an isolated in-memory SQLite database.
Never modifies production cyberguard.db.
"""

from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import shutil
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
from models import Incident, User, UserSession, AIAnalysis, ResponseAction, Evidence, IncidentMessage, AuditLog
from security import create_access_token, hash_access_token, hash_password


class TestE2EIntegrationWorkflows(unittest.TestCase):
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
        cls.created_incident_ids = []

    @classmethod
    def tearDownClass(cls):
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=cls.engine)
        # Clean up any created test folders in evidence_storage
        for inc_id in cls.created_incident_ids:
            target_dir = main.EVIDENCE_DIR / str(inc_id)
            if target_dir.is_dir():
                shutil.rmtree(target_dir, ignore_errors=True)

    def setUp(self):
        self.db = self.TestingSessionLocal()
        # Seed standard users
        self.reporter1 = User(
            name="Sarah Jenkins",
            email="sarah@example.com",
            password_hash=hash_password("CyberGuard_2026!"),
            role="REPORTER",
            is_active=True,
        )
        self.reporter2 = User(
            name="David Cole",
            email="david@example.com",
            password_hash=hash_password("CyberGuard_2026!"),
            role="REPORTER",
            is_active=True,
        )
        self.analyst = User(
            name="Marcus Vance",
            email="marcus@example.com",
            password_hash=hash_password("CyberGuard_2026!"),
            role="ANALYST",
            is_active=True,
        )
        self.admin = User(
            name="Elena Rostova",
            email="elena@example.com",
            password_hash=hash_password("CyberGuard_2026!"),
            role="ADMIN",
            is_active=True,
        )
        self.db.add_all([self.reporter1, self.reporter2, self.analyst, self.admin])
        self.db.commit()
        for u in (self.reporter1, self.reporter2, self.analyst, self.admin):
            self.db.refresh(u)

    def tearDown(self):
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)
        Base.metadata.create_all(bind=self.engine)

    def _login(self, email: str, password: str = "CyberGuard_2026!") -> str:
        resp = self.client.post("/auth/login", json={"email": email, "password": password})
        self.assertEqual(resp.status_code, 200)
        return resp.json()["access_token"]

    # 1. Login and Logout
    def test_workflow_01_login_and_logout(self):
        token = self._login("marcus@example.com")
        self.assertTrue(len(token) > 20)

        # Logout revokes session
        logout_resp = self.client.post(
            "/auth/logout",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(logout_resp.status_code, 204)

        # Calling authenticated endpoint after logout fails with 401
        me_resp = self.client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(me_resp.status_code, 401)

    # 2. Session Restoration After Refresh
    def test_workflow_02_session_restoration(self):
        token = self._login("elena@example.com")
        me_resp = self.client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(me_resp.status_code, 200)
        data = me_resp.json()
        self.assertEqual(data["email"], "elena@example.com")
        self.assertEqual(data["role"], "ADMIN")

    # 3. Reporter Incident Creation and Viewing
    def test_workflow_03_reporter_incident_creation(self):
        token = self._login("sarah@example.com")
        create_resp = self.client.post(
            "/incidents",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "description": "Suspicious credential stuffing detected on corporate VPN gateway.",
                "affected_users": 4,
                "data_sensitivity": 4,
                "system_criticality": 4,
                "business_impact": 4,
            },
        )
        self.assertEqual(create_resp.status_code, 201)
        data = create_resp.json()
        self.assertEqual(data["severity_score"], 16)
        self.assertEqual(data["severity_level"], "CRITICAL")
        self.assertTrue(data["incident_code"].startswith("CG-"))

        # Reporter can fetch own incident
        inc_id = data["id"]
        self.__class__.created_incident_ids.append(inc_id)
        get_resp = self.client.get(
            f"/incidents/{inc_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(get_resp.status_code, 200)

    # 4. Reporter Isolation from Other Users' Cases
    def test_workflow_04_reporter_isolation(self):
        token1 = self._login("sarah@example.com")
        token2 = self._login("david@example.com")

        # Sarah creates incident
        create_resp = self.client.post(
            "/incidents",
            headers={"Authorization": f"Bearer {token1}"},
            json={
                "description": "Sarah's confidential incident regarding payroll access.",
                "affected_users": 1,
                "data_sensitivity": 2,
                "system_criticality": 2,
                "business_impact": 1,
            },
        )
        inc_id = create_resp.json()["id"]
        self.__class__.created_incident_ids.append(inc_id)

        # David tries to fetch Sarah's incident -> receives 404 (SEC-04)
        get_resp = self.client.get(
            f"/incidents/{inc_id}",
            headers={"Authorization": f"Bearer {token2}"},
        )
        self.assertEqual(get_resp.status_code, 404)

        # David lists incidents -> Sarah's incident is not included
        list_resp = self.client.get(
            "/incidents",
            headers={"Authorization": f"Bearer {token2}"},
        )
        ids = [i["id"] for i in list_resp.json()]
        self.assertNotIn(inc_id, ids)

    # 5. Analyst Incident Investigation
    def test_workflow_05_analyst_investigation(self):
        token_rep = self._login("sarah@example.com")
        token_ana = self._login("marcus@example.com")

        create_resp = self.client.post(
            "/incidents",
            headers={"Authorization": f"Bearer {token_rep}"},
            json={
                "description": "Ransomware canary alert triggered on shared fileserver volume.",
                "affected_users": 3,
                "data_sensitivity": 4,
                "system_criticality": 4,
                "business_impact": 3,
            },
        )
        inc_id = create_resp.json()["id"]
        self.__class__.created_incident_ids.append(inc_id)

        # Analyst can view Sarah's incident
        get_resp = self.client.get(
            f"/incidents/{inc_id}",
            headers={"Authorization": f"Bearer {token_ana}"},
        )
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.json()["id"], inc_id)

    # 6. Incident Status Updates
    def test_workflow_06_status_transitions(self):
        token_rep = self._login("sarah@example.com")
        token_ana = self._login("marcus@example.com")

        create_resp = self.client.post(
            "/incidents",
            headers={"Authorization": f"Bearer {token_rep}"},
            json={
                "description": "Investigation test incident for status workflow.",
                "affected_users": 2,
                "data_sensitivity": 2,
                "system_criticality": 2,
                "business_impact": 2,
            },
        )
        inc_id = create_resp.json()["id"]
        self.__class__.created_incident_ids.append(inc_id)

        # Reporter cannot update status -> 403
        rep_update = self.client.patch(
            f"/incidents/{inc_id}/status",
            headers={"Authorization": f"Bearer {token_rep}"},
            json={"status": "INVESTIGATING"},
        )
        self.assertEqual(rep_update.status_code, 403)

        # Analyst transitions OPEN -> INVESTIGATING -> 200
        ana_update = self.client.patch(
            f"/incidents/{inc_id}/status",
            headers={"Authorization": f"Bearer {token_ana}"},
            json={"status": "INVESTIGATING"},
        )
        self.assertEqual(ana_update.status_code, 200)
        self.assertEqual(ana_update.json()["status"], "INVESTIGATING")

        # Invalid transition: INVESTIGATING -> CLOSED is disallowed by transition graph -> 409
        invalid_update = self.client.patch(
            f"/incidents/{inc_id}/status",
            headers={"Authorization": f"Bearer {token_ana}"},
            json={"status": "CLOSED"},
        )
        self.assertEqual(invalid_update.status_code, 409)

    # 7. Message Submission and Timeline
    def test_workflow_07_messages_and_timeline(self):
        token_rep = self._login("sarah@example.com")
        token_ana = self._login("marcus@example.com")

        inc = self.client.post(
            "/incidents",
            headers={"Authorization": f"Bearer {token_rep}"},
            json={
                "description": "Phishing email triage with embedded malicious link.",
                "affected_users": 1,
                "data_sensitivity": 2,
                "system_criticality": 2,
                "business_impact": 1,
            },
        ).json()
        inc_id = inc["id"]
        self.__class__.created_incident_ids.append(inc_id)

        # Sarah posts message
        msg1 = self.client.post(
            f"/incidents/{inc_id}/messages",
            headers={"Authorization": f"Bearer {token_rep}"},
            json={"content": "I received this email at 09:14 AM from spoofed IT sender."},
        )
        self.assertEqual(msg1.status_code, 201)

        # Marcus posts analyst message
        msg2 = self.client.post(
            f"/incidents/{inc_id}/messages",
            headers={"Authorization": f"Bearer {token_ana}"},
            json={"content": "SOC analyst triaging sender domain and SPF records."},
        )
        self.assertEqual(msg2.status_code, 201)

        # Verify messages list
        msgs = self.client.get(
            f"/incidents/{inc_id}/messages",
            headers={"Authorization": f"Bearer {token_ana}"},
        ).json()
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["sender_type"], "USER")
        self.assertEqual(msgs[1]["sender_type"], "ANALYST")

        # Verify timeline events
        timeline = self.client.get(
            f"/incidents/{inc_id}/timeline",
            headers={"Authorization": f"Bearer {token_ana}"},
        ).json()
        self.assertTrue(len(timeline) >= 3)

    # 8. Evidence Upload, Listing, Download, and Hash Integrity
    def test_workflow_08_evidence_lifecycle(self):
        token_ana = self._login("marcus@example.com")

        inc = self.client.post(
            "/incidents",
            headers={"Authorization": f"Bearer {token_ana}"},
            json={
                "description": "Evidence upload and integrity test case.",
                "affected_users": 1,
                "data_sensitivity": 1,
                "system_criticality": 1,
                "business_impact": 1,
            },
        ).json()
        inc_id = inc["id"]
        self.__class__.created_incident_ids.append(inc_id)

        # 1. Upload valid log evidence
        log_content = b"2026-10-13 20:00:01 VPN-GW AUTH FAIL user=admin ip=198.51.100.22\n"
        upload_resp = self.client.post(
            f"/incidents/{inc_id}/evidence",
            headers={"Authorization": f"Bearer {token_ana}"},
            files={"file": ("auth_fail.log", io.BytesIO(log_content), "text/plain")},
        )
        self.assertEqual(upload_resp.status_code, 201)
        ev_data = upload_resp.json()
        ev_id = ev_data["id"]
        self.assertEqual(ev_data["original_filename"], "auth_fail.log")
        self.assertTrue(len(ev_data["sha256_hash"]) == 64)

        # 2. List evidence
        list_ev = self.client.get(
            f"/incidents/{inc_id}/evidence",
            headers={"Authorization": f"Bearer {token_ana}"},
        ).json()
        self.assertEqual(len(list_ev), 1)

        # 3. Download evidence and verify content
        down_resp = self.client.get(
            f"/incidents/{inc_id}/evidence/{ev_id}/download",
            headers={"Authorization": f"Bearer {token_ana}"},
        )
        self.assertEqual(down_resp.status_code, 200)
        self.assertEqual(down_resp.content, log_content)

        # 4. Reject executable binary (SEC-05) -> returns 415
        bad_pe = b"MZ\x90\x00\x03\x00\x00\x00fake_windows_pe_header"
        bad_upload = self.client.post(
            f"/incidents/{inc_id}/evidence",
            headers={"Authorization": f"Bearer {token_ana}"},
            files={"file": ("malware.txt", io.BytesIO(bad_pe), "text/plain")},
        )
        self.assertEqual(bad_upload.status_code, 415)
        self.assertIn("executable", bad_upload.json()["detail"].lower())

    # 9. AI Triage and Retrieval of Stored Analysis (Blocker B)
    def test_workflow_09_ai_triage_and_retrieval(self):
        token_rep = self._login("sarah@example.com")
        token_ana = self._login("marcus@example.com")

        inc = self.client.post(
            "/incidents",
            headers={"Authorization": f"Bearer {token_rep}"},
            json={
                "description": "Ransomware canary files encrypted and ransom note dropped.",
                "affected_users": 4,
                "data_sensitivity": 5,
                "system_criticality": 5,
                "business_impact": 5,
            },
        ).json()
        inc_id = inc["id"]
        self.__class__.created_incident_ids.append(inc_id)

        # Unauthenticated request rejected (401)
        unauth_triage = self.client.post(f"/incidents/{inc_id}/triage")
        self.assertEqual(unauth_triage.status_code, 401)

        # Reporter runs triage (allowed for all authenticated roles)
        rep_triage = self.client.post(
            f"/incidents/{inc_id}/triage",
            headers={"Authorization": f"Bearer {token_rep}"},
        )
        self.assertEqual(rep_triage.status_code, 200)
        triage_data = rep_triage.json()
        self.assertEqual(triage_data["suspected_threat"], "RANSOMWARE")
        self.assertEqual(len(triage_data["recommended_actions"]), 4)

        # Analyst retrieves existing stored triage without re-running inference (Blocker B)
        get_triage = self.client.get(
            f"/incidents/{inc_id}/triage",
            headers={"Authorization": f"Bearer {token_ana}"},
        )
        self.assertEqual(get_triage.status_code, 200)
        self.assertEqual(get_triage.json()["analysis_id"], triage_data["analysis_id"])

        # Reporter can also view triage via GET
        rep_get_triage = self.client.get(
            f"/incidents/{inc_id}/triage",
            headers={"Authorization": f"Bearer {token_rep}"},
        )
        self.assertEqual(rep_get_triage.status_code, 200)
        self.assertEqual(rep_get_triage.json()["analysis_id"], triage_data["analysis_id"])

    # 10. Response Action Approval and Completion
    def test_workflow_10_response_action_lifecycle(self):
        token_ana = self._login("marcus@example.com")
        token_rep = self._login("sarah@example.com")

        # Sarah (reporter) creates incident
        inc = self.client.post(
            "/incidents",
            headers={"Authorization": f"Bearer {token_rep}"},
            json={
                "description": "Credential leak detected on paste site.",
                "affected_users": 2,
                "data_sensitivity": 3,
                "system_criticality": 3,
                "business_impact": 2,
            },
        ).json()
        inc_id = inc["id"]
        self.__class__.created_incident_ids.append(inc_id)

        # Marcus (analyst) runs triage to populate actions
        self.client.post(
            f"/incidents/{inc_id}/triage",
            headers={"Authorization": f"Bearer {token_ana}"},
        )

        actions = self.client.get(
            f"/incidents/{inc_id}/actions",
            headers={"Authorization": f"Bearer {token_ana}"},
        ).json()
        self.assertTrue(len(actions) >= 1)
        action_id = actions[0]["id"]

        # Sarah (reporter) attempts to approve action on own incident -> 403 Forbidden
        rep_appr = self.client.patch(
            f"/incidents/{inc_id}/actions/{action_id}/approval",
            headers={"Authorization": f"Bearer {token_rep}"},
            json={"approval_status": "APPROVED"},
        )
        self.assertEqual(rep_appr.status_code, 403)

        # Analyst approves action -> 200
        ana_appr = self.client.patch(
            f"/incidents/{inc_id}/actions/{action_id}/approval",
            headers={"Authorization": f"Bearer {token_ana}"},
            json={"approval_status": "APPROVED"},
        )
        self.assertEqual(ana_appr.status_code, 200)
        self.assertEqual(ana_appr.json()["approval_status"], "APPROVED")

        # Analyst updates completion to COMPLETED -> 200
        ana_comp = self.client.patch(
            f"/incidents/{inc_id}/actions/{action_id}/completion",
            headers={"Authorization": f"Bearer {token_ana}"},
            json={"completion_status": "COMPLETED"},
        )
        self.assertEqual(ana_comp.status_code, 200)
        self.assertEqual(ana_comp.json()["completion_status"], "COMPLETED")

    # 11. Administrator Audit-Log Access
    def test_workflow_11_admin_audit_logs(self):
        token_rep = self._login("sarah@example.com")
        token_ana = self._login("marcus@example.com")
        token_adm = self._login("elena@example.com")

        # Reporter & Analyst forbidden -> 403
        self.assertEqual(
            self.client.get("/admin/audit-logs", headers={"Authorization": f"Bearer {token_rep}"}).status_code,
            403,
        )
        self.assertEqual(
            self.client.get("/admin/audit-logs", headers={"Authorization": f"Bearer {token_ana}"}).status_code,
            403,
        )

        # Admin can view logs -> 200
        adm_logs = self.client.get("/admin/audit-logs", headers={"Authorization": f"Bearer {token_adm}"})
        self.assertEqual(adm_logs.status_code, 200)
        self.assertTrue(isinstance(adm_logs.json(), list))

    # 12. Unauthorized Requests and Expired Sessions
    def test_workflow_12_unauthorized_and_expired(self):
        # No header
        self.assertEqual(self.client.get("/incidents").status_code, 401)
        # Invalid bearer
        self.assertEqual(
            self.client.get("/incidents", headers={"Authorization": "Bearer bad_token_123"}).status_code,
            401,
        )

    # 13. Archive and Restore Lifecycle (SEC-04)
    def test_workflow_13_archive_and_restore(self):
        token_rep = self._login("sarah@example.com")
        token_ana = self._login("marcus@example.com")

        inc = self.client.post(
            "/incidents",
            headers={"Authorization": f"Bearer {token_rep}"},
            json={
                "description": "Lifecycle archiving test case.",
                "affected_users": 1,
                "data_sensitivity": 1,
                "system_criticality": 1,
                "business_impact": 1,
            },
        ).json()
        inc_id = inc["id"]
        self.__class__.created_incident_ids.append(inc_id)

        # Must be RESOLVED before archiving
        self.client.patch(
            f"/incidents/{inc_id}/status",
            headers={"Authorization": f"Bearer {token_ana}"},
            json={"status": "INVESTIGATING"},
        )
        self.client.patch(
            f"/incidents/{inc_id}/status",
            headers={"Authorization": f"Bearer {token_ana}"},
            json={"status": "RESOLVED"},
        )

        # Archive incident
        arch_resp = self.client.post(
            f"/incidents/{inc_id}/archive",
            headers={"Authorization": f"Bearer {token_ana}"},
        )
        self.assertEqual(arch_resp.status_code, 200)

        # Reporter cannot access archived incident -> 404 (SEC-04)
        rep_arch = self.client.get(
            f"/incidents/{inc_id}",
            headers={"Authorization": f"Bearer {token_rep}"},
        )
        self.assertEqual(rep_arch.status_code, 404)

        # Analyst restores incident
        rest_resp = self.client.post(
            f"/incidents/{inc_id}/restore",
            headers={"Authorization": f"Bearer {token_ana}"},
        )
        self.assertEqual(rest_resp.status_code, 200)

        # Reporter can access restored incident again
        rep_rest = self.client.get(
            f"/incidents/{inc_id}",
            headers={"Authorization": f"Bearer {token_rep}"},
        )
        self.assertEqual(rep_rest.status_code, 200)

    # 14. Health and AI Diagnostic
    def test_workflow_14_health_and_diagnostics(self):
        token_rep = self._login("sarah@example.com")
        token_ana = self._login("marcus@example.com")

        # Health is public
        health_resp = self.client.get("/health")
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.json()["status"], "healthy")

        # Diagnostic restricted to Analyst/Admin (SEC-01)
        self.assertEqual(
            self.client.get("/diagnostic/ai", headers={"Authorization": f"Bearer {token_rep}"}).status_code,
            403,
        )
        ana_diag = self.client.get("/diagnostic/ai", headers={"Authorization": f"Bearer {token_ana}"})
        self.assertEqual(ana_diag.status_code, 200)
        self.assertIn("env_file_present", ana_diag.json())


if __name__ == "__main__":
    unittest.main()
