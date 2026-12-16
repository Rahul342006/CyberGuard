#!/usr/bin/env python3
"""
Test Suite: Retrieval Evaluation, Exact Identifier Matching & Quality Benchmarks
Validates Section 10, 16.1, and 17:
- Evaluation dataset covering all major knowledge taxonomy categories.
- Retrieval metrics: Recall@k, Precision@k, Mean Reciprocal Rank (MRR).
- Exact technical identifier lookup accuracy (CVE, MITRE ATT&CK, Windows Event IDs).
- Query processing with punctuation, hyphens, and natural-language queries.
- Duplicate chunk suppression.
- Calibrated retrieval confidence and false online-trigger prevention.
"""

from pathlib import Path
import sys
import unittest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rag_service import rag_service, SQLiteFTSRetriever


BENCHMARK_EVALUATION_DATASET = [
    {
        "query": "How do I investigate and patch Log4Shell CVE-2021-44228 JNDI injection?",
        "expected_doc_id_substring": "log4shell",
        "category": "Vulnerability Management & Incident Response",
        "identifier": "CVE-2021-44228",
    },
    {
        "query": "Microsoft Exchange ProxyShell CVE-2021-34473 Autodiscover path confusion",
        "expected_doc_id_substring": "proxyshell",
        "category": "Vulnerability Management & Incident Response",
        "identifier": "CVE-2021-34473",
    },
    {
        "query": "Suspicious PowerShell execution Event ID 4104 script block logging",
        "expected_doc_id_substring": "powershell",
        "category": "Incident Response Playbooks",
        "identifier": "4104",
    },
    {
        "query": "How to detect scheduled task persistence Event ID 4698?",
        "expected_doc_id_substring": "persistence",
        "category": "Incident Response Playbooks",
        "identifier": "4698",
    },
    {
        "query": "Windows service installation Event ID 7045 detection",
        "expected_doc_id_substring": "persistence",
        "category": "Incident Response Playbooks",
        "identifier": "7045",
    },
    {
        "query": "Kerberoasting TGS request Event ID 4769 encryption type 0x17 RC4",
        "expected_doc_id_substring": "lateral-movement",
        "category": "Incident Response Playbooks",
        "identifier": "4769",
    },
    {
        "query": "Windows Security Event ID 4624 LogonType 10 remote desktop",
        "expected_doc_id_substring": "windows-event-log",
        "category": "Forensics & Endpoint Telemetry",
        "identifier": "4624",
    },
    {
        "query": "Ransomware outbreak vssadmin delete shadows recovery containment",
        "expected_doc_id_substring": "ransomware-containment",
        "category": "Incident Response Playbooks",
        "identifier": "vssadmin",
    },
    {
        "query": "Business Email Compromise BEC mailbox forwarding rule diversion",
        "expected_doc_id_substring": "bec",
        "category": "Incident Response Playbooks",
        "identifier": "ForwardingSmtpAddress",
    },
    {
        "query": "Web application SQL injection UNION SELECT containment",
        "expected_doc_id_substring": "sqli-xss",
        "category": "Incident Response Playbooks",
        "identifier": "UNION SELECT",
    },
    {
        "query": "DNS tunneling TXT query entropy covert C2 channel",
        "expected_doc_id_substring": "dns-tunneling",
        "category": "Incident Response Playbooks",
        "identifier": "DNS Tunneling",
    },
    {
        "query": "Adversary-in-the-Middle AiTM phishing malicious OAuth app consent",
        "expected_doc_id_substring": "cloud-identity",
        "category": "Incident Response Playbooks",
        "identifier": "OAuth",
    },
    {
        "query": "Linux ausearch auditd execve process execution tracking",
        "expected_doc_id_substring": "linux-forensics",
        "category": "Forensics & Endpoint Telemetry",
        "identifier": "auditd",
    },
    {
        "query": "Wireshark tshark network beaconing jitter statistical calculation",
        "expected_doc_id_substring": "network-pcap",
        "category": "Network Security",
        "identifier": "tshark",
    },
    {
        "query": "CISA Known Exploited Vulnerabilities KEV catalog CVSS scoring",
        "expected_doc_id_substring": "vulnerability-prioritization",
        "category": "Vulnerability Management",
        "identifier": "CISA KEV",
    },
    {
        "query": "Phishing investigation message trace unified audit log",
        "expected_doc_id_substring": "phishing",
        "category": "Incident Response Playbooks",
        "identifier": "message trace",
    },
]


class TestRetrievalEvaluationAndQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = rag_service.retriever

    def test_01_retrieval_benchmark_metrics(self):
        """
        Evaluate full corpus retrieval quality against 16 representative benchmark queries.
        Measures Top-1 Accuracy, Recall@3, and Mean Reciprocal Rank (MRR).
        """
        top1_hits = 0
        top3_hits = 0
        reciprocal_ranks = []
        exact_identifier_hits = 0

        for item in BENCHMARK_EVALUATION_DATASET:
            query = item["query"]
            target_sub = item["expected_doc_id_substring"]
            identifier = item["identifier"]

            results = self.retriever.search(query, limit=5)
            self.assertGreater(len(results), 0, f"No results retrieved for benchmark query: '{query}'")

            # Check Top-1 Hit
            top_doc = results[0].doc_id.lower()
            if target_sub in top_doc:
                top1_hits += 1

            # Check Rank for MRR
            found_rank = 0
            for rank, r in enumerate(results, 1):
                if target_sub in r.doc_id.lower():
                    found_rank = rank
                    break

            if found_rank > 0:
                reciprocal_ranks.append(1.0 / found_rank)
                if found_rank <= 3:
                    top3_hits += 1
            else:
                reciprocal_ranks.append(0.0)

            # Check exact identifier presence in retrieved text
            combined_text = " ".join(f"{r.title} {r.heading} {r.content}" for r in results).lower()
            if identifier.lower() in combined_text:
                exact_identifier_hits += 1

        total = len(BENCHMARK_EVALUATION_DATASET)
        top1_acc = top1_hits / total
        recall_at_3 = top3_hits / total
        mrr = sum(reciprocal_ranks) / total
        identifier_acc = exact_identifier_hits / total

        print(f"\n--- RETRIEVAL EVALUATION BENCHMARK METRICS (N={total}) ---")
        print(f"Top-1 Accuracy:           {top1_acc * 100:.1f}% ({top1_hits}/{total})")
        print(f"Recall@3:                 {recall_at_3 * 100:.1f}% ({top3_hits}/{total})")
        print(f"Mean Reciprocal Rank:     {mrr:.3f}")
        print(f"Exact Identifier Acc:     {identifier_acc * 100:.1f}% ({exact_identifier_hits}/{total})")

        # Rigorous quality thresholds
        self.assertGreaterEqual(top1_acc, 0.85, "Top-1 accuracy must meet or exceed 85%")
        self.assertGreaterEqual(recall_at_3, 0.95, "Recall@3 must meet or exceed 95%")
        self.assertGreaterEqual(mrr, 0.88, "Mean Reciprocal Rank must meet or exceed 0.88")
        self.assertEqual(identifier_acc, 1.0, "Exact technical identifier retrieval accuracy must be 100%")

    def test_02_false_online_trigger_rate_is_zero_for_known_queries(self):
        """Known in-corpus queries must not trigger false online discovery."""
        for item in BENCHMARK_EVALUATION_DATASET:
            results = self.retriever.search(item["query"], limit=4)
            conf = rag_service.evaluate_retrieval_confidence(item["query"], results)
            self.assertTrue(
                conf["is_sufficient"],
                f"Known query falsely marked insufficient: '{item['query']}'"
            )
            self.assertFalse(
                conf["knowledge_gap"],
                f"Known query falsely triggered knowledge gap: '{item['query']}'"
            )

    def test_03_duplicate_chunk_suppression(self):
        """Duplicate results across same document and heading are suppressed."""
        results = self.retriever.search("ransomware shadowcopy delete", limit=10)
        seen_keys = set()
        for r in results:
            key = (r.doc_id, r.heading)
            self.assertNotIn(key, seen_keys, f"Duplicate chunk found for {key}")
            seen_keys.add(key)

    def test_04_hyphenated_technical_identifiers_preserved(self):
        """Hyphenated identifiers like CVE-2021-44228 or SP-800-61 preserve token structure."""
        r1 = self.retriever.search("CVE-2021-44228")
        self.assertGreater(len(r1), 0)
        self.assertIn("Log4Shell", r1[0].title)

        r2 = self.retriever.search("CVE-2021-34473")
        self.assertGreater(len(r2), 0)
        self.assertIn("ProxyShell", r2[0].title)

    def test_05_windows_event_ids_exact_retrieval(self):
        """Windows Event IDs match their definitive forensic playbooks."""
        event_tests = [
            ("Event ID 4624", "windows-event-log"),
            ("Event ID 4698", "persistence"),
            ("Event ID 7045", "persistence"),
            ("Event ID 4769", "lateral-movement"),
        ]
        for query, expected_sub in event_tests:
            res = self.retriever.search(query, limit=3)
            self.assertGreater(len(res), 0)
            matching = any(expected_sub in r.doc_id.lower() for r in res)
            self.assertTrue(matching, f"Query '{query}' did not retrieve '{expected_sub}'")


if __name__ == "__main__":
    unittest.main()
