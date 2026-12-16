"""
Automated mock tests for CyberGuard Gemini AI triage reliability.
Verifies bounded retries, transient backoff, permanent error fast-fail,
rate-limit bounds, and deterministic fallback without making live API calls.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# Ensure backend directory is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from google.genai import errors
import httpx
from pydantic import ValidationError

import ai_triage
from ai_triage import (
    RecommendedAction,
    TriageResult,
    _call_model_with_retry,
    _sanitize_log_message,
    analyze_incident,
    fallback_triage,
)


def _make_dummy_triage_result(threat_type="UNAUTHORIZED_ACCESS") -> TriageResult:
    return TriageResult(
        threat_type=threat_type,
        confidence=0.85,
        explanation="Test AI assessment explanation for mock testing.",
        triage_outcome="ANALYST_REVIEW",
        missing_information=["Time activity began"],
        recommended_actions=[
            RecommendedAction(
                title=f"Action {i}",
                description=f"Action description details for step {i}.",
                priority="HIGH" if i < 2 else "MEDIUM",
            )
            for i in range(1, 5)
        ],
    )


class TestAiTriageReliability(unittest.TestCase):
    def setUp(self):
        self.sleep_calls = []

        def mock_sleep(seconds):
            self.sleep_calls.append(seconds)

        self.mock_sleep = mock_sleep

    def test_gemini_succeeds_immediately(self):
        """Gemini succeeds on the very first attempt without any retries or delays."""
        mock_client = MagicMock()
        expected_result = _make_dummy_triage_result()
        mock_response = MagicMock()
        mock_response.parsed = expected_result
        mock_client.models.generate_content.return_value = mock_response

        result = _call_model_with_retry(
            client=mock_client,
            model="gemini-3.8-flash",
            prompt="Test prompt",
            sleep_fn=self.mock_sleep,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.threat_type, "UNAUTHORIZED_ACCESS")
        self.assertEqual(len(result.recommended_actions), 4)
        self.assertEqual(mock_client.models.generate_content.call_count, 1)
        self.assertEqual(len(self.sleep_calls), 0)

    def test_primary_returns_503_once_and_succeeds_on_retry(self):
        """Primary model returns HTTP 503 once, backs off with jitter, and succeeds on attempt 2."""
        mock_client = MagicMock()
        expected_result = _make_dummy_triage_result()
        success_response = MagicMock()
        success_response.parsed = expected_result

        resp_503 = httpx.Response(503, headers={"Retry-After": "1.5"})
        err_503 = errors.APIError(code=503, response_json={"error": {"code": 503, "message": "High demand"}}, response=resp_503)

        mock_client.models.generate_content.side_effect = [err_503, success_response]

        result = _call_model_with_retry(
            client=mock_client,
            model="gemini-3.8-flash",
            prompt="Test prompt",
            sleep_fn=self.mock_sleep,
        )

        self.assertIsNotNone(result)
        self.assertEqual(mock_client.models.generate_content.call_count, 2)
        self.assertEqual(len(self.sleep_calls), 1)
        self.assertEqual(self.sleep_calls[0], 1.5)  # Respected valid Retry-After

    def test_primary_exhausts_retries_and_backup_succeeds(self):
        """Primary model fails with 503 on all attempts; secondary model succeeds immediately."""
        resp_503 = httpx.Response(503)
        err_503 = errors.APIError(code=503, response_json={"error": {"code": 503, "message": "Overloaded"}}, response=resp_503)

        expected_backup_result = _make_dummy_triage_result(threat_type="MALWARE")
        backup_response = MagicMock()
        backup_response.parsed = expected_backup_result

        def mock_generate_content(model, contents, config):
            if model == "gemini-3.8-flash":
                raise err_503
            if model == "gemini-3.6-flash":
                return backup_response
            raise ValueError(f"Unexpected model: {model}")

        with patch("ai_triage.genai.Client") as mock_genai_cls, \
             patch("ai_triage.time.sleep", side_effect=self.mock_sleep), \
             patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaSyTestValidFakeKey123456789012", "GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_BACKUP_MODEL": "gemini-3.6-flash"}):

            mock_client_inst = MagicMock()
            mock_client_inst.models.generate_content.side_effect = mock_generate_content
            mock_genai_cls.return_value = mock_client_inst

            result, model_name, result_status = analyze_incident(
                description="Suspicious trojan executable detected",
                incident_code="CG-TEST-001",
                severity_level="HIGH",
                severity_score=14,
            )

            self.assertEqual(result_status, "SUCCESS")
            self.assertEqual(model_name, "gemini-3.6-flash")
            self.assertEqual(result.threat_type, "MALWARE")
            # Primary model attempted 1 initial + 2 retries = 3 calls
            # Secondary model attempted 1 call and succeeded
            self.assertEqual(mock_client_inst.models.generate_content.call_count, 4)
            self.assertEqual(len(self.sleep_calls), 2)  # 2 retries on primary

    def test_both_models_fail_and_fallback_returns_fallback(self):
        """Both primary and backup models fail with 503; system safely falls back to rule-based triage."""
        resp_503 = httpx.Response(503)
        err_503 = errors.APIError(code=503, response_json={"error": {"code": 503, "message": "High demand"}}, response=resp_503)

        with patch("ai_triage.genai.Client") as mock_genai_cls, \
             patch("ai_triage.time.sleep", side_effect=self.mock_sleep), \
             patch("ai_triage._call_ollama_triage", side_effect=ai_triage.OllamaUnavailableError("Ollama unavailable")), \
             patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaSyTestValidFakeKey123456789012", "GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_BACKUP_MODEL": "gemini-3.6-flash"}):

            mock_client_inst = MagicMock()
            mock_client_inst.models.generate_content.side_effect = err_503
            mock_genai_cls.return_value = mock_client_inst

            result, model_name, result_status = analyze_incident(
                description="Phishing email with fake login page",
                incident_code="CG-TEST-002",
                severity_level="MEDIUM",
                severity_score=8,
            )

            self.assertEqual(result_status, "FALLBACK")
            self.assertEqual(model_name, "rule-based-fallback")
            self.assertEqual(result.threat_type, "PHISHING")
            self.assertEqual(result.confidence, 0.25)
            self.assertEqual(len(result.recommended_actions), 4)

    def test_http_401_403_400_no_unnecessary_transient_retries(self):
        """Permanent client errors (400, 401, 403, 404) fail fast without looping or sleeping."""
        permanent_codes = [400, 401, 403, 404]

        for code in permanent_codes:
            with self.subTest(status_code=code):
                self.sleep_calls.clear()
                mock_client = MagicMock()
                resp = httpx.Response(code)
                err = errors.APIError(code=code, response_json={"error": {"code": code, "message": "Permanent error"}}, response=resp)
                mock_client.models.generate_content.side_effect = err

                result = _call_model_with_retry(
                    client=mock_client,
                    model="gemini-3.8-flash",
                    prompt="Test prompt",
                    sleep_fn=self.mock_sleep,
                )

                self.assertIsNone(result)
                # Exactly 1 attempt made, 0 retries, 0 sleeps
                self.assertEqual(mock_client.models.generate_content.call_count, 1)
                self.assertEqual(len(self.sleep_calls), 0)

    def test_http_429_handled_conservatively_bounded_retry(self):
        """HTTP 429 rate limit is retried at most once and respects Retry-After bounds."""
        # Case A: 429 fails twice -> strictly bounded to at most 1 retry (2 attempts total)
        self.sleep_calls.clear()
        mock_client = MagicMock()
        resp_429 = httpx.Response(429, headers={"Retry-After": "2.0"})
        err_429 = errors.APIError(code=429, response_json={"error": {"code": 429, "message": "Rate limited"}}, response=resp_429)
        mock_client.models.generate_content.side_effect = err_429

        result = _call_model_with_retry(
            client=mock_client,
            model="gemini-3.8-flash",
            prompt="Test prompt",
            sleep_fn=self.mock_sleep,
        )

        self.assertIsNone(result)
        self.assertEqual(mock_client.models.generate_content.call_count, 2)
        self.assertEqual(len(self.sleep_calls), 1)
        self.assertEqual(self.sleep_calls[0], 2.0)

        # Case B: 429 with excessive Retry-After (> 3.0s) -> fails fast immediately (0 retries)
        self.sleep_calls.clear()
        mock_client_excessive = MagicMock()
        resp_429_large = httpx.Response(429, headers={"Retry-After": "30.0"})
        err_429_large = errors.APIError(code=429, response_json={"error": {"code": 429, "message": "Rate limited"}}, response=resp_429_large)
        mock_client_excessive.models.generate_content.side_effect = err_429_large

        result_large = _call_model_with_retry(
            client=mock_client_excessive,
            model="gemini-3.8-flash",
            prompt="Test prompt",
            sleep_fn=self.mock_sleep,
        )

        self.assertIsNone(result_large)
        self.assertEqual(mock_client_excessive.models.generate_content.call_count, 1)
        self.assertEqual(len(self.sleep_calls), 0)

    def test_malformed_model_output_safe_error_handling(self):
        """Model output with invalid schema (e.g., fewer than 4 actions) fails fast without retrying."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        # Invalid: only 2 actions instead of exactly 4
        invalid_parsed = TriageResult.model_construct(
            threat_type="MALWARE",
            confidence=0.5,
            explanation="Invalid action count test",
            triage_outcome="ANALYST_REVIEW",
            missing_information=[],
            recommended_actions=[
                RecommendedAction(title="Act 1", description="Description 1", priority="LOW"),
                RecommendedAction(title="Act 2", description="Description 2", priority="LOW"),
            ],
        )
        mock_response.parsed = invalid_parsed
        mock_client.models.generate_content.return_value = mock_response

        result = _call_model_with_retry(
            client=mock_client,
            model="gemini-3.8-flash",
            prompt="Test prompt",
            sleep_fn=self.mock_sleep,
        )

        self.assertIsNone(result)
        # Does not retry schema/parsing errors
        self.assertEqual(mock_client.models.generate_content.call_count, 1)
        self.assertEqual(len(self.sleep_calls), 0)

    def test_output_structure_and_four_recommended_actions_preserved(self):
        """Verifies that fallback_triage returns valid TriageResult with 4 RecommendedActions."""
        fallback = fallback_triage(
            description="Employees reporting ransomware note and locked files",
            severity_level="CRITICAL",
        )

        self.assertIsInstance(fallback, TriageResult)
        self.assertEqual(fallback.threat_type, "RANSOMWARE")
        self.assertEqual(fallback.confidence, 0.25)
        self.assertEqual(fallback.triage_outcome, "URGENT_ESCALATION")
        self.assertEqual(len(fallback.recommended_actions), 4)

        for act in fallback.recommended_actions:
            self.assertIsInstance(act, RecommendedAction)
            self.assertIn(act.priority, ["LOW", "MEDIUM", "HIGH", "CRITICAL"])
            self.assertTrue(len(act.title) >= 3)
            self.assertTrue(len(act.description) >= 10)

    def test_sanitization_removes_api_keys_from_logs(self):
        """Log sanitization properly replaces Google API key patterns with [REDACTED]."""
        raw_msg = "Error accessing API with key AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q: connection failed"
        sanitized = _sanitize_log_message(raw_msg)

        self.assertNotIn("AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q", sanitized)
        self.assertIn("[REDACTED]", sanitized)

    def test_ollama_triage_success(self):
        """Ollama triage parses valid model response with <think> tags into TriageResult."""
        mock_ollama = MagicMock()
        mock_ollama.host = "http://localhost:11434"
        mock_ollama.model = "deepseek-r1:1.5b"
        mock_ollama.check_status.return_value = {"running": True, "model_available": True, "error": None}
        mock_ollama.generate.return_value = {
            "success": True,
            "raw_response": (
                "<think>\nAnalyzing ransomware telemetry.\n</think>\n"
                "{\n"
                '  "threat_type": "RANSOMWARE",\n'
                '  "confidence": 0.95,\n'
                '  "explanation": "Active encryption behavior observed.",\n'
                '  "triage_outcome": "URGENT_ESCALATION",\n'
                '  "missing_information": ["Affected host IPs"],\n'
                '  "recommended_actions": [\n'
                '    {"title": "Isolate hosts", "description": "Sever network links", "priority": "CRITICAL"},\n'
                '    {"title": "Preserve memory", "description": "Dump RAM for forensics", "priority": "HIGH"},\n'
                '    {"title": "Identify patient zero", "description": "Review SIEM logs", "priority": "HIGH"},\n'
                '    {"title": "Notify legal", "description": "Engage counsel", "priority": "MEDIUM"}\n'
                "  ]\n"
                "}"
            ),
        }

        result, model_name, status_code = analyze_incident(
            description="Servers displaying ransom note.",
            incident_code="CG-RANSOM-01",
            severity_level="CRITICAL",
            severity_score=20,
            provider="ollama",
            ollama_client=mock_ollama,
        )

        self.assertEqual(status_code, "SUCCESS")
        self.assertEqual(model_name, "deepseek-r1:1.5b")
        self.assertEqual(result.threat_type, "RANSOMWARE")
        self.assertEqual(result.confidence, 0.95)
        self.assertEqual(len(result.recommended_actions), 4)

    def test_ollama_triage_service_unavailable_raises_error(self):
        """Ollama triage raises OllamaUnavailableError when service is down."""
        mock_ollama = MagicMock()
        mock_ollama.host = "http://localhost:11434"
        mock_ollama.model = "deepseek-r1:1.5b"
        mock_ollama.check_status.return_value = {
            "running": False,
            "model_available": False,
            "error": "Connection refused",
        }

        with self.assertRaises(ai_triage.OllamaUnavailableError):
            analyze_incident(
                description="Test description",
                incident_code="CG-ERR-01",
                severity_level="LOW",
                severity_score=3,
                provider="ollama",
                ollama_client=mock_ollama,
            )

    def test_ollama_triage_model_missing_raises_error(self):
        """Ollama triage raises OllamaModelMissingError when model is missing."""
        mock_ollama = MagicMock()
        mock_ollama.host = "http://localhost:11434"
        mock_ollama.model = "deepseek-r1:1.5b"
        mock_ollama.check_status.return_value = {
            "running": True,
            "model_available": False,
            "error": "Model not found",
        }

        with self.assertRaises(ai_triage.OllamaModelMissingError):
            analyze_incident(
                description="Test description",
                incident_code="CG-ERR-02",
                severity_level="LOW",
                severity_score=3,
                provider="ollama",
                ollama_client=mock_ollama,
            )

    def test_ollama_triage_malformed_response_raises_error(self):
        """Ollama triage raises OllamaTriageError when response cannot be parsed into JSON."""
        mock_ollama = MagicMock()
        mock_ollama.host = "http://localhost:11434"
        mock_ollama.model = "deepseek-r1:1.5b"
        mock_ollama.check_status.return_value = {"running": True, "model_available": True, "error": None}
        mock_ollama.generate.return_value = {
            "success": True,
            "raw_response": "I cannot help you with that incident.",
        }

        with self.assertRaises(ai_triage.OllamaTriageError):
            analyze_incident(
                description="Test description",
                incident_code="CG-ERR-03",
                severity_level="LOW",
                severity_score=3,
                provider="ollama",
                ollama_client=mock_ollama,
            )


    def test_cg000012_regression_classification_and_tailored_playbook(self):
        """Regression test for CG-000012: file encryption, admin compromise, outbound transfer -> RANSOMWARE."""
        cg12_desc = (
            "The incident began when an administrative account was accessed from an unexpected IP address. "
            "Shortly after, multiple servers began exhibiting abnormal CPU spikes, and a script encrypted multiple files "
            "across the network share. Approximately 2.4 GB of compressed archives were observed in outbound network traffic "
            "before the connection was severed. An attempt was also made to access the backup server."
        )

        result = fallback_triage(
            description=cg12_desc,
            severity_level="CRITICAL",
        )

        self.assertEqual(result.threat_type, "RANSOMWARE")
        self.assertEqual(result.triage_outcome, "URGENT_ESCALATION")
        self.assertIn("ransomware", result.explanation.lower())
        self.assertIn("administrative", result.explanation.lower())
        self.assertIn("outbound", result.explanation.lower())
        self.assertEqual(len(result.recommended_actions), 4)

        # Action titles must address the actual multi-vector threats
        titles = [a.title.lower() for a in result.recommended_actions]
        self.assertTrue(any("contain" in t or "isolate" in t for t in titles))
        self.assertTrue(any("administrator" in t or "credential" in t or "account" in t for t in titles))
        self.assertTrue(any("backup" in t for t in titles))
        self.assertTrue(any("outbound" in t or "exfiltration" in t or "transfer" in t for t in titles))

        # Check priorities: containment and admin security must be CRITICAL
        priorities = [a.priority for a in result.recommended_actions]
        self.assertIn("CRITICAL", priorities)
        self.assertIn("HIGH", priorities)

        # No routine administrative action should have CRITICAL priority
        for act in result.recommended_actions:
            if "review" in act.title.lower() or "analyst" in act.title.lower():
                self.assertNotEqual(act.priority, "CRITICAL")


if __name__ == "__main__":
    unittest.main()
