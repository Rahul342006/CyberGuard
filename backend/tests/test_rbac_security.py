#!/usr/bin/env python3
"""
CyberGuard Enterprise Operations — Focused RBAC Authorization Test Suite
Validates:
1. Permitted Roles on AI Triage (Reporter, Analyst, Administrator).
2. Permitted Roles on Knowledge Base Queries (Reporter, Analyst, Administrator).
3. Unauthenticated Rejection (HTTP 401 Unauthorized across all endpoints).
4. Preserved Operational Boundaries (Reporter strictly forbidden 403 from status transitions,
   archiving, restoring, action approvals, and diagnostic endpoints).
5. Preserved Administrative Boundaries (Reporter and Analyst strictly forbidden 403 from audit logs).
6. Cross-Tenant Incident Isolation (Reporter accessing another user's incident returns 404 Not Found).
"""

import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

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
from models import Incident, User, UserSession, ResponseAction, AIAnalysis
from security import create_access_token, hash_access_token, hash_password


class TestRBACSecurity(unittest.TestCase):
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

        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.orig_evidence_dir = main.EVIDENCE_DIR
        main.EVIDENCE_DIR = Path(cls.temp_dir.name)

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
        self.db = self.TestingSessionLocal()

    def tearDown(self):
        self.db.close()

    def _create_user_with_token(self, email: str, role: str) -> tuple[User, str]:
        user = self.db.scalar(select(User).where(User.email == email))
        if not user:
            user = User(
                name=f"Test {role}",
                email=email,
                password_hash=hash_password("SecurePass123!"),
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

    def _create_test_incident(self, reporter_id: int, code_suffix: str = "001") -> Incident:
        inc = Incident(
            incident_code=f"INC-2026-RBAC-{code_suffix}",
            title="Suspicious lateral movement activity",
            original_description="Unusual PowerShell script execution detected under privileged context.",
            incident_type="UNAUTHORIZED_ACCESS",
            affected_users=2,
            data_sensitivity=3,
            system_criticality=3,
            business_impact=2,
            severity_score=10,
            severity_level="MEDIUM",
            status="OPEN",
            reporter_id=reporter_id,
        )
        self.db.add(inc)
        self.db.commit()
        self.db.refresh(inc)
        return inc

    # -------------------------------------------------------------------------
    # 1. AI TRIAGE AUTHORIZATION
    # -------------------------------------------------------------------------

    def test_01_ai_triage_permitted_for_all_authenticated_roles(self):
        """Verify Reporter, Analyst, and Admin are all authorized to execute AI triage."""
        rep_user, rep_token = self._create_user_with_token("rep_triage@example.com", "REPORTER")
        _, ana_token = self._create_user_with_token("ana_triage@example.com", "ANALYST")
        _, adm_token = self._create_user_with_token("adm_triage@example.com", "ADMIN")

        incident = self._create_test_incident(rep_user.id, "TRIAGE-1")

        # 1. Reporter can triage own incident
        resp_rep = self.client.post(
            f"/incidents/{incident.id}/triage",
            headers={"Authorization": f"Bearer {rep_token}"},
        )
        self.assertEqual(resp_rep.status_code, 200, "Reporter must be allowed to execute AI triage on own incident")

        # 2. Analyst can triage incident
        resp_ana = self.client.post(
            f"/incidents/{incident.id}/triage",
            headers={"Authorization": f"Bearer {ana_token}"},
        )
        self.assertEqual(resp_ana.status_code, 200, "Analyst must be allowed to execute AI triage")

        # 3. Admin can triage incident
        resp_adm = self.client.post(
            f"/incidents/{incident.id}/triage",
            headers={"Authorization": f"Bearer {adm_token}"},
        )
        self.assertEqual(resp_adm.status_code, 200, "Admin must be allowed to execute AI triage")

        # 4. All roles can view AI triage
        for token, role_name in [(rep_token, "REPORTER"), (ana_token, "ANALYST"), (adm_token, "ADMIN")]:
            resp_view = self.client.get(
                f"/incidents/{incident.id}/triage",
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(resp_view.status_code, 200, f"{role_name} must be allowed to view AI triage")

    def test_02_ai_triage_unauthenticated_rejected_401(self):
        """Unauthenticated requests to AI triage endpoints must return 401 Unauthorized."""
        rep_user, _ = self._create_user_with_token("rep_unauth@example.com", "REPORTER")
        incident = self._create_test_incident(rep_user.id, "UNAUTH-1")

        resp_post = self.client.post(f"/incidents/{incident.id}/triage")
        self.assertEqual(resp_post.status_code, 401)

        resp_get = self.client.get(f"/incidents/{incident.id}/triage")
        self.assertEqual(resp_get.status_code, 401)

    # -------------------------------------------------------------------------
    # 2. KNOWLEDGE BASE QUERY AUTHORIZATION
    # -------------------------------------------------------------------------

    def test_03_knowledge_base_queries_permitted_for_all_authenticated_roles(self):
        """Verify Reporter, Analyst, and Admin can query the global and incident knowledge base."""
        rep_user, rep_token = self._create_user_with_token("rep_rag@example.com", "REPORTER")
        _, ana_token = self._create_user_with_token("ana_rag@example.com", "ANALYST")
        _, adm_token = self._create_user_with_token("adm_rag@example.com", "ADMIN")

        incident = self._create_test_incident(rep_user.id, "RAG-1")
        payload = {"question": "How do I mitigate phishing attacks?", "top_k": 3, "provider": "offline"}

        for token, role_name in [(rep_token, "REPORTER"), (ana_token, "ANALYST"), (adm_token, "ADMIN")]:
            headers = {"Authorization": f"Bearer {token}"}

            # Global knowledge query: POST /rag/query
            resp_global = self.client.post("/rag/query", json=payload, headers=headers)
            self.assertEqual(resp_global.status_code, 200, f"{role_name} must be allowed on POST /rag/query")

            # Incident knowledge query: POST /incidents/{id}/rag/query
            resp_inc = self.client.post(f"/incidents/{incident.id}/rag/query", json=payload, headers=headers)
            self.assertEqual(resp_inc.status_code, 200, f"{role_name} must be allowed on POST /incidents/{incident.id}/rag/query")

            # List documents: GET /rag/documents
            resp_docs = self.client.get("/rag/documents", headers=headers)
            self.assertEqual(resp_docs.status_code, 200, f"{role_name} must be allowed on GET /rag/documents")

            # Update history: GET /rag/updates
            resp_updates = self.client.get("/rag/updates", headers=headers)
            self.assertEqual(resp_updates.status_code, 200, f"{role_name} must be allowed on GET /rag/updates")

    def test_04_knowledge_base_queries_unauthenticated_rejected_401(self):
        """Unauthenticated requests to knowledge base endpoints must return 401 Unauthorized."""
        payload = {"question": "What is lateral movement?", "top_k": 3}

        self.assertEqual(self.client.post("/rag/query", json=payload).status_code, 401)
        self.assertEqual(self.client.post("/incidents/1/rag/query", json=payload).status_code, 401)
        self.assertEqual(self.client.get("/rag/documents").status_code, 401)
        self.assertEqual(self.client.get("/rag/updates").status_code, 401)

    # -------------------------------------------------------------------------
    # 3. PRESERVED RESTRICTIONS ON UNRELATED OPERATIONS
    # -------------------------------------------------------------------------

    def test_05_unrelated_operations_reporter_strictly_forbidden_403(self):
        """Reporters must remain strictly forbidden (HTTP 403) from status, archive, actions, and diagnostics."""
        rep_user, rep_token = self._create_user_with_token("rep_restricted@example.com", "REPORTER")
        _, ana_token = self._create_user_with_token("ana_allowed@example.com", "ANALYST")

        incident = self._create_test_incident(rep_user.id, "RESTRICT-1")

        # Create a response action for this incident
        action = ResponseAction(
            incident_id=incident.id,
            title="Isolate host from subnet",
            description="Execute network quarantine on endpoint adapter.",
            priority="HIGH",
            approval_status="PENDING",
            completion_status="NOT_STARTED",
        )
        self.db.add(action)
        self.db.commit()
        self.db.refresh(action)

        rep_headers = {"Authorization": f"Bearer {rep_token}"}
        ana_headers = {"Authorization": f"Bearer {ana_token}"}

        # 1. Status Transition: PATCH /incidents/{id}/status
        self.assertEqual(
            self.client.patch(f"/incidents/{incident.id}/status", json={"status": "INVESTIGATING"}, headers=rep_headers).status_code,
            403,
            "Reporter must be forbidden from updating incident status",
        )
        self.assertEqual(
            self.client.patch(f"/incidents/{incident.id}/status", json={"status": "INVESTIGATING"}, headers=ana_headers).status_code,
            200,
            "Analyst must be permitted to update incident status",
        )

        # 2. Action Approval: PATCH /incidents/{id}/actions/{action_id}/approval
        self.assertEqual(
            self.client.patch(f"/incidents/{incident.id}/actions/{action.id}/approval", json={"approval_status": "APPROVED"}, headers=rep_headers).status_code,
            403,
            "Reporter must be forbidden from reviewing response actions",
        )
        self.assertEqual(
            self.client.patch(f"/incidents/{incident.id}/actions/{action.id}/approval", json={"approval_status": "APPROVED"}, headers=ana_headers).status_code,
            200,
            "Analyst must be permitted to review response actions",
        )

        # 3. Action Completion: PATCH /incidents/{id}/actions/{action_id}/completion
        self.assertEqual(
            self.client.patch(f"/incidents/{incident.id}/actions/{action.id}/completion", json={"completion_status": "COMPLETED"}, headers=rep_headers).status_code,
            403,
            "Reporter must be forbidden from marking action completion",
        )
        self.assertEqual(
            self.client.patch(f"/incidents/{incident.id}/actions/{action.id}/completion", json={"completion_status": "COMPLETED"}, headers=ana_headers).status_code,
            200,
            "Analyst must be permitted to mark action completion",
        )

        # 4. Resolve incident as analyst so it is eligible for archival
        self.client.patch(f"/incidents/{incident.id}/status", json={"status": "RESOLVED"}, headers=ana_headers)

        # 5. Incident Archival: POST /incidents/{id}/archive
        self.assertEqual(
            self.client.post(f"/incidents/{incident.id}/archive", headers=rep_headers).status_code,
            403,
            "Reporter must be forbidden from archiving incidents",
        )
        self.assertEqual(
            self.client.post(f"/incidents/{incident.id}/archive", headers=ana_headers).status_code,
            200,
            "Analyst must be permitted to archive resolved incidents",
        )

        # 6. Incident Restoration: POST /incidents/{id}/restore
        self.assertEqual(
            self.client.post(f"/incidents/{incident.id}/restore", headers=rep_headers).status_code,
            403,
            "Reporter must be forbidden from restoring archived incidents",
        )
        self.assertEqual(
            self.client.post(f"/incidents/{incident.id}/restore", headers=ana_headers).status_code,
            200,
            "Analyst must be permitted to restore archived incidents",
        )

        # 7. List Archived Incidents: GET /incidents/archived
        self.assertEqual(
            self.client.get("/incidents/archived", headers=rep_headers).status_code,
            403,
            "Reporter must be forbidden from listing cold-storage archived vault",
        )
        self.assertEqual(
            self.client.get("/incidents/archived", headers=ana_headers).status_code,
            200,
            "Analyst must be permitted to view cold-storage archive vault",
        )

        # 8. Diagnostics: GET /diagnostic/rag & GET /diagnostic/ai
        self.assertEqual(
            self.client.get("/diagnostic/rag", headers=rep_headers).status_code,
            403,
            "Reporter must be forbidden from /diagnostic/rag",
        )
        self.assertEqual(
            self.client.get("/diagnostic/rag", headers=ana_headers).status_code,
            200,
            "Analyst must be permitted on /diagnostic/rag",
        )
        self.assertEqual(
            self.client.get("/diagnostic/ai", headers=rep_headers).status_code,
            403,
            "Reporter must be forbidden from /diagnostic/ai",
        )
        self.assertEqual(
            self.client.get("/diagnostic/ai", headers=ana_headers).status_code,
            200,
            "Analyst must be permitted on /diagnostic/ai",
        )

    def test_06_audit_logs_analyst_and_reporter_forbidden_403(self):
        """Administrative audit log endpoint must be restricted to ADMIN only."""
        _, rep_token = self._create_user_with_token("rep_audit@example.com", "REPORTER")
        _, ana_token = self._create_user_with_token("ana_audit@example.com", "ANALYST")
        _, adm_token = self._create_user_with_token("adm_audit@example.com", "ADMIN")

        self.assertEqual(
            self.client.get("/admin/audit-logs", headers={"Authorization": f"Bearer {rep_token}"}).status_code,
            403,
            "Reporter must be forbidden from /admin/audit-logs",
        )
        self.assertEqual(
            self.client.get("/admin/audit-logs", headers={"Authorization": f"Bearer {ana_token}"}).status_code,
            403,
            "Analyst must be forbidden from /admin/audit-logs",
        )
        self.assertEqual(
            self.client.get("/admin/audit-logs", headers={"Authorization": f"Bearer {adm_token}"}).status_code,
            200,
            "Administrator must be allowed on /admin/audit-logs",
        )

    # -------------------------------------------------------------------------
    # 4. CROSS-TENANT INCIDENT ISOLATION
    # -------------------------------------------------------------------------

    def test_07_reporter_cross_tenant_isolation_returns_404(self):
        """Reporter cannot view, triage, or query RAG on another user's incident (returns 404)."""
        user_a, token_a = self._create_user_with_token("tenant_a@example.com", "REPORTER")
        _, token_b = self._create_user_with_token("tenant_b@example.com", "REPORTER")
        _, ana_token = self._create_user_with_token("ana_iso@example.com", "ANALYST")

        inc_a = self._create_test_incident(user_a.id, "ISO-A")

        headers_b = {"Authorization": f"Bearer {token_b}"}
        headers_ana = {"Authorization": f"Bearer {ana_token}"}

        # 1. Reporter B attempting to view Incident A
        self.assertEqual(
            self.client.get(f"/incidents/{inc_a.id}", headers=headers_b).status_code,
            404,
            "Cross-tenant view must return 404 without leaking incident existence",
        )

        # 2. Reporter B attempting to triage Incident A
        self.assertEqual(
            self.client.post(f"/incidents/{inc_a.id}/triage", headers=headers_b).status_code,
            404,
            "Cross-tenant triage must return 404",
        )

        # 3. Reporter B attempting to query RAG on Incident A
        self.assertEqual(
            self.client.post(
                f"/incidents/{inc_a.id}/rag/query",
                json={"question": "What happened?", "top_k": 2},
                headers=headers_b,
            ).status_code,
            404,
            "Cross-tenant incident RAG must return 404",
        )

        # 4. Analyst CAN view and triage Incident A (operational visibility across workspace)
        self.assertEqual(
            self.client.get(f"/incidents/{inc_a.id}", headers=headers_ana).status_code,
            200,
            "Analyst must have access to all incidents in operational workspace",
        )


if __name__ == "__main__":
    unittest.main()
