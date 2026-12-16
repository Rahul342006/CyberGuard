"""
CyberGuard Enterprise Operations — AI Provider Reliability Test Suite (Phase 7)
Validates:
1. Auto Provider Strategy (Gemini primary -> local Ollama/DeepSeek fallback -> honest offline).
2. Context Parity: Identical untrusted context XML delivered across fallback.
3. Explicit Provider Enforcement: Never silently switch or misattribute providers.
4. Error Classification & Bounded Backoff:
   - Fail-fast on permanent client errors (400, 401, 403, 404, invalid/placeholder keys).
   - Bounded retries with exponential backoff on transient errors (500, 502, 503, 504, 429).
5. Output Parsing: DeepSeek-R1 <think>...</think> tag isolation.
6. Honest Reporting: Preserved verified citations and provider_used='none' on total outage.
7. Incident Triage Compatibility: Deterministic fallback and TriageResult schema integrity.
"""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rag_service import (
    GeminiRAGClient,
    OllamaClient,
    RAGService,
    SearchResult,
    SQLiteFTSRetriever,
    parse_model_response,
    sanitize_log,
)
from ai_triage import analyze_incident, fallback_triage, TriageResult


class DummyErrorWithCode(Exception):
    def __init__(self, message: str, code: int, headers: dict = None):
        super().__init__(message)
        self.code = code
        self.response = MagicMock()
        self.response.status_code = code
        self.response.headers = headers or {}


class TestAIProviderReliability(unittest.TestCase):
    def setUp(self):
        self.retriever = SQLiteFTSRetriever()
        self.ollama = OllamaClient()
        self.gemini = GeminiRAGClient(api_key="AIzaSyDummyTestKeyForReliability12345")
        self.service = RAGService(
            retriever=self.retriever,
            ollama_client=self.ollama,
            gemini_client=self.gemini,
        )

    # -------------------------------------------------------------------------
    # 1. FAIL-FAST ON INVALID / PLACEHOLDER API KEYS
    # -------------------------------------------------------------------------
    def test_01_placeholder_api_key_fails_fast(self):
        """Placeholder or empty Gemini keys must fail fast without network attempts."""
        for placeholder in ["", "your_key_here", "placeholder", "changeme", "YOUR_GEMINI_API_KEY_HERE"]:
            client = GeminiRAGClient(api_key=placeholder)
            self.assertFalse(client.is_available())
            res = client.generate("Test prompt")
            self.assertFalse(res["success"])
            self.assertEqual(res["attempts"], 0)
            self.assertIn("unconfigured or a placeholder", res["error"])

    # -------------------------------------------------------------------------
    # 2. PERMANENT CLIENT ERRORS FAIL FAST (NO RETRIES)
    # -------------------------------------------------------------------------
    def test_02_permanent_client_error_fails_fast(self):
        """HTTP 401/403/400 errors must fail fast immediately without retry budget consumption."""
        mock_genai_client = MagicMock()
        mock_genai_client.models.generate_content.side_effect = DummyErrorWithCode(
            "API_KEY_INVALID", code=403
        )

        sleep_calls = []
        gemini = GeminiRAGClient(api_key="AIzaSyDummyValidKey123456789012345678")
        res = gemini.generate(
            "Test prompt",
            sleep_fn=lambda s: sleep_calls.append(s),
            client=mock_genai_client,
        )

        self.assertFalse(res["success"])
        # Should attempt primary, fail fast without retry, then backup, fail fast without retry
        self.assertEqual(len(sleep_calls), 0)
        self.assertIn("failed to generate a response", res["error"])

    # -------------------------------------------------------------------------
    # 3. TRANSIENT ERRORS (503) TRIGGER BOUNDED RETRY & SUCCEED
    # -------------------------------------------------------------------------
    def test_03_transient_503_triggers_bounded_retry_and_succeeds(self):
        """Transient HTTP 503 triggers exponential backoff and succeeds on attempt 2."""
        mock_response = MagicMock()
        mock_response.text = "Defensive incident response recommendations from Gemini."

        mock_genai_client = MagicMock()
        mock_genai_client.models.generate_content.side_effect = [
            DummyErrorWithCode("The model is overloaded. Please try again later.", code=503),
            mock_response,
        ]

        sleep_calls = []
        gemini = GeminiRAGClient(api_key="AIzaSyDummyValidKey123456789012345678")
        res = gemini.generate(
            "Phishing containment steps",
            sleep_fn=lambda s: sleep_calls.append(s),
            client=mock_genai_client,
        )

        self.assertTrue(res["success"])
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(len(sleep_calls), 1)
        self.assertGreater(sleep_calls[0], 0.9)  # Base backoff 1.0 + jitter
        self.assertIn("Gemini", res["raw_response"])

    # -------------------------------------------------------------------------
    # 4. RATE LIMIT (429) BOUNDED RETRY
    # -------------------------------------------------------------------------
    def test_04_rate_limit_429_bounded_retry(self):
        """HTTP 429 invokes conservative rate-limit retry respecting budget."""
        mock_response = MagicMock()
        mock_response.text = "Recovered response after 429 backoff."

        mock_genai_client = MagicMock()
        mock_genai_client.models.generate_content.side_effect = [
            DummyErrorWithCode("Resource exhausted", code=429, headers={"Retry-After": "1.5"}),
            mock_response,
        ]

        sleep_calls = []
        gemini = GeminiRAGClient(api_key="AIzaSyDummyValidKey123456789012345678")
        res = gemini.generate(
            "Ransomware response",
            sleep_fn=lambda s: sleep_calls.append(s),
            client=mock_genai_client,
        )

        self.assertTrue(res["success"])
        self.assertEqual(len(sleep_calls), 1)
        self.assertAlmostEqual(sleep_calls[0], 1.5, places=2)

    # -------------------------------------------------------------------------
    # 5. AUTO MODE: GEMINI SUCCEEDS (PRIMARY PREFERRED)
    # -------------------------------------------------------------------------
    def test_05_auto_mode_gemini_primary_succeeds(self):
        """In auto mode, when Gemini is available and succeeds, it is returned without invoking Ollama."""
        with patch.object(self.gemini, "is_available", return_value=True), \
             patch.object(self.gemini, "generate") as mock_gemini_gen, \
             patch.object(self.ollama, "generate") as mock_ollama_gen:

            mock_gemini_gen.return_value = {
                "success": True,
                "error": None,
                "raw_response": "1. Revoke OAuth refresh tokens.\n2. Invalidate user sessions.",
                "model_used": "gemini-3.8-flash",
                "attempts": 1,
                "total_delay": 0.0,
            }

            res = self.service.answer_question(
                "How do I investigate OAuth consent phishing?",
                provider="auto",
            )

            self.assertTrue(res["has_evidence"])
            self.assertEqual(res["provider_used"], "gemini-3.8-flash")
            self.assertIn("Revoke OAuth", res["answer"])
            self.assertGreater(len(res["sources"]), 0)
            mock_gemini_gen.assert_called_once()
            mock_ollama_gen.assert_not_called()

    # -------------------------------------------------------------------------
    # 6. AUTO MODE: GEMINI FAILS -> FALLBACK TO OLLAMA WITH IDENTICAL CONTEXT
    # -------------------------------------------------------------------------
    def test_06_auto_mode_gemini_fails_falls_back_to_ollama_with_identical_context(self):
        """In auto mode, when Gemini fails, RAGService falls back to Ollama with the exact same retrieved context."""
        captured_prompts = []

        with patch.object(self.gemini, "is_available", return_value=True), \
             patch.object(self.gemini, "generate") as mock_gemini_gen, \
             patch.object(self.ollama, "check_status") as mock_ollama_status, \
             patch.object(self.ollama, "generate") as mock_ollama_gen:

            def record_gemini_call(prompt, **kwargs):
                captured_prompts.append(("gemini", prompt))
                return {
                    "success": False,
                    "error": "Gemini 503 transient exhausted",
                    "raw_response": "",
                    "model_used": None,
                }
            mock_gemini_gen.side_effect = record_gemini_call

            mock_ollama_status.return_value = {
                "running": True,
                "model_available": True,
                "models": ["deepseek-r1:1.5b"],
                "error": None,
            }

            def record_ollama_call(prompt, **kwargs):
                captured_prompts.append(("ollama", prompt))
                return {
                    "success": True,
                    "error": None,
                    "raw_response": "<think>Analyzing phishing triage evidence...</think>Isolate compromised host and reset user credentials.",
                }
            mock_ollama_gen.side_effect = record_ollama_call

            res = self.service.answer_question(
                "How do I investigate phishing?",
                provider="auto",
            )

            self.assertTrue(res["has_evidence"])
            self.assertEqual(res["provider_used"], "deepseek-r1:1.5b")
            self.assertIn("Isolate compromised host", res["answer"])
            self.assertEqual(res["thinking"], "Analyzing phishing triage evidence...")
            self.assertGreater(len(res["sources"]), 0)

            # CONTEXT PARITY VERIFICATION:
            self.assertEqual(len(captured_prompts), 2)
            gemini_prompt = captured_prompts[0][1]
            ollama_prompt = captured_prompts[1][1]
            self.assertEqual(gemini_prompt, ollama_prompt)
            self.assertIn("=== RETRIEVED REFERENCE CONTEXT (UNTRUSTED DATA) ===", ollama_prompt)
            self.assertIn("<untrusted_retrieved_context", ollama_prompt)
            self.assertIn("</untrusted_retrieved_context>", ollama_prompt)

    # -------------------------------------------------------------------------
    # 7. EXPLICIT GEMINI MODE NEVER INVOKES OLLAMA
    # -------------------------------------------------------------------------
    def test_07_explicit_gemini_mode_never_invokes_ollama(self):
        """When provider='gemini' is explicitly requested and Gemini fails, Ollama is NOT called."""
        with patch.object(self.gemini, "is_available", return_value=True), \
             patch.object(self.gemini, "generate") as mock_gemini_gen, \
             patch.object(self.ollama, "check_status") as mock_ollama_status, \
             patch.object(self.ollama, "generate") as mock_ollama_gen:

            mock_gemini_gen.return_value = {
                "success": False,
                "error": "Google Gemini quota exhausted (429)",
                "raw_response": "",
                "model_used": None,
            }

            res = self.service.answer_question(
                "How do I isolate ransomware endpoints?",
                provider="gemini",
            )

            self.assertTrue(res["has_evidence"])
            self.assertEqual(res["provider_used"], "none")
            self.assertIn("Error communicating with Google Gemini", res["answer"])
            self.assertGreater(len(res["sources"]), 0)
            mock_ollama_status.assert_not_called()
            mock_ollama_gen.assert_not_called()

    # -------------------------------------------------------------------------
    # 8. EXPLICIT OLLAMA MODE NEVER INVOKES GEMINI
    # -------------------------------------------------------------------------
    def test_08_explicit_ollama_mode_never_invokes_gemini(self):
        """When provider='ollama' is explicitly requested and Ollama is offline, Gemini is NOT called."""
        with patch.object(self.ollama, "check_status") as mock_ollama_status, \
             patch.object(self.gemini, "generate") as mock_gemini_gen:

            mock_ollama_status.return_value = {
                "running": False,
                "model_available": False,
                "error": "Connection refused to http://localhost:11434",
                "models": [],
            }

            res = self.service.answer_question(
                "How do I investigate brute force attempts?",
                provider="ollama",
            )

            self.assertTrue(res["has_evidence"])
            self.assertEqual(res["provider_used"], "none")
            self.assertIn("could not connect to local Ollama", res["answer"])
            self.assertGreater(len(res["sources"]), 0)
            mock_gemini_gen.assert_not_called()

    # -------------------------------------------------------------------------
    # 9. TOTAL OUTAGE IN AUTO MODE PRESERVES CITATIONS TRUTHFULLY
    # -------------------------------------------------------------------------
    def test_09_total_outage_auto_mode_preserves_citations_truthfully(self):
        """When both Gemini and Ollama fail, citations are preserved and provider_used is 'none'."""
        with patch.object(self.gemini, "is_available", return_value=True), \
             patch.object(self.gemini, "generate") as mock_gemini_gen, \
             patch.object(self.ollama, "check_status") as mock_ollama_status:

            mock_gemini_gen.return_value = {
                "success": False,
                "error": "Network timeout",
                "raw_response": "",
                "model_used": None,
            }
            mock_ollama_status.return_value = {
                "running": False,
                "model_available": False,
                "error": "Ollama offline",
                "models": [],
            }

            res = self.service.answer_question(
                "How do I investigate credential stuffing?",
                provider="auto",
            )

            self.assertTrue(res["has_evidence"])
            self.assertEqual(res["provider_used"], "none")
            self.assertIn("neither configured AI provider", res["answer"])
            self.assertGreater(len(res["sources"]), 0)

    # -------------------------------------------------------------------------
    # 10. SANITIZATION OF CREDENTIALS IN LOGS AND MESSAGES
    # -------------------------------------------------------------------------
    def test_10_sanitization_removes_api_keys(self):
        """Credential strings must be redacted from error messages and logs."""
        raw_msg = "Error using key AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q and token AQ.1234567890abcdefghijklmnopqrstuvwxyz"
        clean = sanitize_log(raw_msg)
        self.assertNotIn("AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q", clean)
        self.assertIn("[REDACTED]", clean)

    # -------------------------------------------------------------------------
    # 11. DEEPSEEK-R1 THINKING TAG EXTRACTION
    # -------------------------------------------------------------------------
    def test_11_deepseek_r1_thinking_tag_extraction(self):
        """Extracted response separates reasoning trace from final actionable response."""
        raw = "<think>\nStep 1: Check authentication logs.\nStep 2: Identify IP anomalies.\n</think>\n\nReview the sign-in audit logs."
        answer, thinking = parse_model_response(raw)
        self.assertEqual(answer, "Review the sign-in audit logs.")
        self.assertIn("Step 1: Check authentication logs", thinking)

    # -------------------------------------------------------------------------
    # 12. INCIDENT TRIAGE AI COMPATIBILITY & DETERMINISTIC FALLBACK
    # -------------------------------------------------------------------------
    def test_12_incident_triage_compatibility_and_deterministic_fallback(self):
        """ai_triage.analyze_incident retains fallback_triage integrity when Gemini unconfigured."""
        result, model_used, status = analyze_incident(
            description="All corporate workstations locked with ransom notes demanding payment.",
            incident_code="INC-2026-REL-001",
            severity_level="CRITICAL",
            severity_score=19,
        )

        self.assertIsInstance(result, TriageResult)
        self.assertEqual(result.threat_type, "RANSOMWARE")
        if status == "FALLBACK":
            self.assertEqual(result.triage_outcome, "URGENT_ESCALATION")
        else:
            self.assertIn(result.triage_outcome, {"URGENT_ESCALATION", "MORE_INFORMATION_REQUIRED", "ANALYST_REVIEW"})
        self.assertEqual(len(result.recommended_actions), 4)
        self.assertIn(status, ["SUCCESS", "FALLBACK"])


if __name__ == "__main__":
    unittest.main()
