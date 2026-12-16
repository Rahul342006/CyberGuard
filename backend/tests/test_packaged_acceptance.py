r"""
CyberGuard Enterprise Operations — Packaged Release Acceptance Test Suite
Comprehensive post-packaging verification executed against the portable bundle.
"""

import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = PACKAGE_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import main
from main import app
from database import Base, get_db
from models import Incident, User, UserSession, AuditLog
from security import hash_password
from rag_service import rag_service, OllamaClient, GeminiRAGClient


class TestPackagedCyberGuardAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Use isolated in-memory DB for test interactions to keep production DB pristine
        from sqlalchemy.pool import StaticPool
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

        # Seed test users
        db = cls.TestingSessionLocal()
        cls.admin_user = User(
            name="Admin Operator",
            email="admin.acc@example.com",
            password_hash=hash_password("AdminPass123!"),
            role="ADMIN",
        )
        cls.analyst_user = User(
            name="Analyst Agent",
            email="analyst.acc@example.com",
            password_hash=hash_password("AnalystPass123!"),
            role="ANALYST",
        )
        cls.reporter_user = User(
            name="Reporter User",
            email="reporter.acc@example.com",
            password_hash=hash_password("ReporterPass123!"),
            role="REPORTER",
        )
        db.add_all([cls.admin_user, cls.analyst_user, cls.reporter_user])
        db.commit()

        # Generate session tokens
        login_res = cls.client.post("/auth/login", json={"email": "admin.acc@example.com", "password": "AdminPass123!"})
        cls.admin_token = login_res.json()["access_token"]

        login_res = cls.client.post("/auth/login", json={"email": "analyst.acc@example.com", "password": "AnalystPass123!"})
        cls.analyst_token = login_res.json()["access_token"]

        login_res = cls.client.post("/auth/login", json={"email": "reporter.acc@example.com", "password": "ReporterPass123!"})
        cls.reporter_token = login_res.json()["access_token"]

    # TC-01: Health & System Diagnostics
    def test_tc01_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "healthy")

    # TC-02: Single Production Frontend Verification
    def test_tc02_single_frontend_bundle_verified(self):
        dist_dir = PACKAGE_DIR / "frontend" / "dist"
        self.assertTrue(dist_dir.is_dir(), "frontend/dist directory must exist")
        self.assertTrue((dist_dir / "index.html").is_file(), "index.html must exist")
        assets = list((dist_dir / "assets").glob("*.js"))
        self.assertGreater(len(assets), 0, "Production JS bundle must exist")
        node_modules = PACKAGE_DIR / "frontend" / "node_modules"
        self.assertFalse(node_modules.exists(), "No node_modules should exist in distributed bundle")

    # TC-03: User Authentication & Role Validation
    def test_tc03_authentication_and_session_tokens(self):
        headers = {"Authorization": f"Bearer {self.admin_token}"}
        resp = self.client.get("/auth/me", headers=headers)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["role"], "ADMIN")

        headers_reporter = {"Authorization": f"Bearer {self.reporter_token}"}
        resp = self.client.get("/auth/me", headers=headers_reporter)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["role"], "REPORTER")

    # TC-04: Role-Based Access Control Enforcement (Reporter blocked)
    def test_tc04_rbac_enforcement(self):
        headers_reporter = {"Authorization": f"Bearer {self.reporter_token}"}
        resp = self.client.get("/diagnostic/rag", headers=headers_reporter)
        self.assertEqual(resp.status_code, 403, "Reporter must be forbidden from /diagnostic/rag")

        headers_analyst = {"Authorization": f"Bearer {self.analyst_token}"}
        resp = self.client.get("/diagnostic/rag", headers=headers_analyst)
        self.assertEqual(resp.status_code, 200, "Analyst must be allowed on /diagnostic/rag")

    # TC-05: Incident Creation & Lifecycle
    def test_tc05_incident_creation_and_lifecycle(self):
        headers = {"Authorization": f"Bearer {self.reporter_token}"}
        payload = {
            "description": "Phishing email with credential harvesting form reported by staff.",
            "affected_users": 3,
            "data_sensitivity": 3,
            "system_criticality": 2,
            "business_impact": 2,
        }
        resp = self.client.post("/incidents", json=payload, headers=headers)
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertIn("incident_code", data)
        self.assertGreater(data["severity_score"], 0)

        # Verify AI triage execution is authorized for Reporter
        triage_resp = self.client.post(f"/incidents/{data['id']}/triage", headers=headers)
        self.assertEqual(triage_resp.status_code, 200, "Reporter must be allowed to execute AI triage")

    # TC-06: Forensic Evidence Handling & Rejection of Malicious Executables
    def test_tc06_evidence_security_pe_elf_rejected(self):
        # Create an incident to attach evidence
        headers_analyst = {"Authorization": f"Bearer {self.analyst_token}"}
        inc_res = self.client.post(
            "/incidents",
            json={
                "description": "Suspicious payload received.",
                "affected_users": 1,
                "data_sensitivity": 1,
                "system_criticality": 1,
                "business_impact": 1,
            },
            headers=headers_analyst,
        )
        inc_id = inc_res.json()["id"]

        # 1. Valid log file accepted
        valid_files = {"file": ("syslog.log", b"Oct 14 01:00:00 server sshd: Failed password", "text/plain")}
        resp = self.client.post(f"/incidents/{inc_id}/evidence", files=valid_files, headers=headers_analyst)
        self.assertEqual(resp.status_code, 201)
        self.assertIn("sha256_hash", resp.json())

        # 2. PE Executable disguised as log rejected (SEC-05)
        pe_files = {"file": ("exploit.log", b"MZ\x90\x00\x03\x00\x00\x00\x04\x00", "text/plain")}
        resp = self.client.post(f"/incidents/{inc_id}/evidence", files=pe_files, headers=headers_analyst)
        self.assertEqual(resp.status_code, 415)
        self.assertIn("executable", resp.json()["detail"].lower())

    # TC-07: Incident Archive & Vault Protection
    def test_tc07_incident_archive_and_reporter_forbidden(self):
        headers_analyst = {"Authorization": f"Bearer {self.analyst_token}"}
        inc_res = self.client.post(
            "/incidents",
            json={
                "description": "Volumetric attack mitigated.",
                "affected_users": 1,
                "data_sensitivity": 1,
                "system_criticality": 1,
                "business_impact": 1,
            },
            headers=headers_analyst,
        )
        inc_id = inc_res.json()["id"]

        # Progress status to INVESTIGATING then RESOLVED
        self.client.patch(
            f"/incidents/{inc_id}/status",
            headers=headers_analyst,
            json={"status": "INVESTIGATING"},
        )
        self.client.patch(
            f"/incidents/{inc_id}/status",
            headers=headers_analyst,
            json={"status": "RESOLVED"},
        )

        # Archive incident
        resp = self.client.post(
            f"/incidents/{inc_id}/archive",
            headers=headers_analyst,
        )
        self.assertEqual(resp.status_code, 200)

        # Reporter cannot access archived incident (SEC-04)
        headers_reporter = {"Authorization": f"Bearer {self.reporter_token}"}
        resp = self.client.get(f"/incidents/{inc_id}", headers=headers_reporter)
        self.assertEqual(resp.status_code, 404)

    # TC-08: Local RAG Knowledge Retrieval (SQLite FTS5 BM25)
    def test_tc08_local_rag_knowledge_retrieval(self):
        headers = {"Authorization": f"Bearer {self.analyst_token}"}
        query_payload = {
            "question": "How do I investigate phishing emails?",
            "top_k": 3,
            "provider": "offline",
        }
        resp = self.client.post("/rag/query", json=query_payload, headers=headers)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["has_evidence"])
        self.assertEqual(data["provider_used"], "offline")
        self.assertIn("Microsoft Incident Response Playbook", data["sources"][0]["title"])
        self.assertIn("content", data["sources"][0])

        # Verify that Reporter can also query knowledge base
        resp_rep = self.client.post("/rag/query", json=query_payload, headers={"Authorization": f"Bearer {self.reporter_token}"})
        self.assertEqual(resp_rep.status_code, 200)
        self.assertTrue(resp_rep.json()["has_evidence"])

    # TC-09: Live Bundled DeepSeek-R1 Inference via Staged Ollama
    def test_tc09_staged_deepseek_r1_live_inference(self):
        """Execute real inference against the staged DeepSeek model."""
        ollama_client = OllamaClient(host="http://127.0.0.1:11434", model="deepseek-r1:1.5b")
        status = ollama_client.check_status()
        if not status["running"] or not status["model_available"]:
            self.skipTest(f"Ollama server not active: {status.get('error')}")

        gen = ollama_client.generate(prompt="What is phishing? Answer in one short sentence.", temperature=0.1)
        self.assertTrue(gen["success"], f"Generation failed: {gen.get('error')}")
        self.assertGreater(len(gen["raw_response"]), 10)
        print(f"\n[ACCEPTANCE TEST TC-09] Live DeepSeek-R1 output: {gen['raw_response'][:150]}...")

    # TC-10: Dual-Provider Fallback and Attribution Integrity
    def test_tc10_provider_routing_and_honest_offline_summary(self):
        # 1. Unrelated query returns honest no evidence
        headers = {"Authorization": f"Bearer {self.analyst_token}"}
        res = self.client.post("/rag/query", json={"question": "How do I bake chocolate cupcakes?", "provider": "auto"}, headers=headers)
        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.json()["has_evidence"])

        # 2. Honest outage when provider offline
        from unittest.mock import patch
        with patch.object(rag_service.gemini, "is_available", return_value=False), \
             patch.object(rag_service.ollama, "check_status") as mock_st:
            mock_st.return_value = {"running": False, "model_available": False, "error": "Offline", "models": []}
            res = self.client.post("/rag/query", json={"question": "How do I investigate ransomware?", "provider": "auto"}, headers=headers)
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertTrue(data["has_evidence"])
            self.assertEqual(data["provider_used"], "none")
            self.assertIn("neither configured AI provider", data["answer"])

    # TC-11: Database File Integrity and Schema Determinism
    def test_tc11_production_database_hash_integrity(self):
        import sqlite3
        db_path = PACKAGE_DIR / "backend" / "cyberguard.db"
        self.assertTrue(db_path.is_file(), f"Database file must exist at {db_path}")

        # 1. Verify SQLite Format 3 binary signature
        with open(db_path, "rb") as f:
            header = f.read(16)
        self.assertEqual(header, b"SQLite format 3\x00", "Database must start with standard SQLite format 3 header")

        # 2. Verify SQLite structural integrity
        conn = sqlite3.connect(str(db_path))
        try:
            cursor = conn.cursor()
            cursor.execute("PRAGMA integrity_check;")
            integrity_result = cursor.fetchone()
            self.assertIsNotNone(integrity_result)
            self.assertEqual(integrity_result[0], "ok", "Database integrity check must return 'ok'")

            # 3. Verify all required core production tables exist
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = {row[0] for row in cursor.fetchall()}
            expected_tables = {
                "users",
                "user_sessions",
                "incidents",
                "incident_messages",
                "incident_events",
                "ai_analyses",
                "response_actions",
                "evidence",
                "audit_logs",
            }
            missing_tables = expected_tables - tables
            self.assertFalse(missing_tables, f"Database missing required production tables: {missing_tables}")
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
