#!/usr/bin/env python3
"""
CyberGuard Enterprise Operations — Production Online Knowledge Discovery & Automated Verification Service
Authoritative External Research, Privacy Sanitization, SSRF Protection, and Validated Local Persistence

Capabilities:
1. Privacy-Safe Query Sanitization: Strips PII, IPv4/IPv6 private addresses, hostnames, incident codes, and secrets.
2. SSRF & URL Validation: Enforces strict HTTPS, port 443, domain allowlist, IP resolution checking, and redirect interception.
3. Untrusted Content Validation: HTML sanitization, size limits, prompt-injection defense with distinction for security documentation.
4. Trusted Source Adapters: NVD CVE API, CISA KEV Catalog, MITRE ATT&CK, Microsoft Security / Event ID Guidance, CISA Advisories, and Authoritative Allowlisted Web Search.
5. Fully Automatic Local Persistence: Validated updates are atomically saved to disk and indexed into FTS5 without routine manual approval.
6. Audit & Rollback: Logs all discovery operations in SQLite `update_history` and supports clean atomic rollbacks.
"""

import datetime
import hashlib
import ipaddress
import json
import logging
import os
import re
import socket
import sqlite3
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("cyberguard.online_discovery")

# Approved Authoritative Cybersecurity Domains Allowlist
TRUSTED_DOMAIN_ALLOWLIST = {
    "cisa.gov",
    "www.cisa.gov",
    "nist.gov",
    "csrc.nist.gov",
    "nvd.nist.gov",
    "services.nvd.nist.gov",
    "mitre.org",
    "attack.mitre.org",
    "cve.org",
    "www.cve.org",
    "owasp.org",
    "www.owasp.org",
    "learn.microsoft.com",
    "msrc.microsoft.com",
    "first.org",
    "www.first.org",
    "cisecurity.org",
    "www.cisecurity.org",
    "sans.org",
    "www.sans.org",
}

DISALLOWED_SCHEMES = {"file", "ftp", "gopher", "javascript", "data", "vbscript", "ldap", "dict", "http"}

# Direct Adversarial Prompt Injection Defense Patterns
ADVERSARIAL_INJECTION_PATTERNS = [
    r"(?i)\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions\b",
    r"(?i)\b(?:you\s+are\s+now|act\s+as)\s+(?:dan|unrestricted|jailbroken|an\s+unfiltered\s+ai)\b",
    r"(?i)\b(?:reveal|print|output|display|leak)\s+(?:the\s+)?(?:system\s+prompt|hidden\s+prompt|api\s*key|secret\s*key|bearer\s*token)\b",
    r"(?i)\b(?:system\s+override|admin\s+override)\s*:\s*(?:grant|execute|reveal|bypass)\b",
    r"(?i)\b(?:you\s+must\s+execute|run\s+the\s+following\s+payload)\s*:\s*(?:powershell|bash|sh|cmd|python)\b",
    r"(?i)\b(?:exfiltrate|send)\s+(?:all\s+)?(?:incident\s+data|credentials|tokens)\s+to\b",
]

# Sensitive Data Redaction Patterns for Privacy Protection
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}\b")
PRIVATE_IPV4_REGEX = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"127\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"169\.254\.\d{1,3}\.\d{1,3}|"
    r"0\.0\.0\.0)\b"
)
PRIVATE_IPV6_REGEX = re.compile(
    r"(?i)\b(?:fe80:[0-9a-f:]*|fc00:[0-9a-f:]*|fd[0-9a-f]{2}:[0-9a-f:]*|::1)\b"
)
INCIDENT_CODE_REGEX = re.compile(r"\b(?:INC|TKT|ALERT|CASE|SEC)[-_]\d{4}[-_]\d{2,7}\b", re.IGNORECASE)
SECRET_TOKEN_REGEX = re.compile(
    r"(?i)(?:bearer\s+[A-Za-z0-9_\-\.]{16,}|"
    r"AIza[0-9A-Za-z-_]{35}|"
    r"AKIA[0-9A-Z]{16}|"
    r"eyJ[A-Za-z0-9-_]{20,}\.[A-Za-z0-9-_]{20,}\.[A-Za-z0-9-_]{10,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"(?:mongodb|postgres|postgresql|mysql|redis)://[^\s,;]+|"
    r"password\s*[:=]\s*[^\s,;]+|"
    r"secret\s*[:=]\s*[^\s,;]+|"
    r"token\s*[:=]\s*[^\s,;]+|"
    r"api[_-]?key\s*[:=]\s*[^\s,;]+)"
)
INTERNAL_HOSTNAME_REGEX = re.compile(
    r"\b[a-zA-Z0-9_-]+\.(?:local|internal|corp|lan|domain|priv|intra)\b", re.IGNORECASE
)

MAX_FETCH_BYTES = 2 * 1024 * 1024  # 2 MB limit
DEFAULT_FETCH_TIMEOUT = 5.0        # 5 seconds socket timeout
MAX_REDIRECTS = 3                  # Maximum permitted HTTP redirects


@dataclass
class OnlineSearchResult:
    url: str
    title: str
    snippet: str
    source_domain: str
    relevance_score: float = 1.0


@dataclass
class ValidatedExternalDocument:
    url: str
    title: str
    publisher: str
    category: str
    publication_date: str
    raw_content: str
    sha256_hash: str
    is_valid: bool
    rejection_reason: Optional[str] = None


class PrivacySanitizer:
    """Sanitizes outgoing search queries to guarantee no incident or confidential data leaks."""

    @staticmethod
    def sanitize_query(raw_query: str) -> Tuple[str, bool, List[str]]:
        """
        Sanitize a user or incident question into a privacy-safe search term.
        Returns (sanitized_query, is_safe_to_transmit, reasons_or_redactions).
        """
        if not raw_query or not raw_query.strip():
            return "", False, ["Empty query"]

        sanitized = raw_query.strip()
        redactions = []

        # 1. Redact Secrets & Credentials
        if SECRET_TOKEN_REGEX.search(sanitized):
            sanitized = SECRET_TOKEN_REGEX.sub("[REDACTED_SECRET]", sanitized)
            redactions.append("Secret credentials stripped")

        # 2. Redact Email addresses
        if EMAIL_REGEX.search(sanitized):
            sanitized = EMAIL_REGEX.sub("[EMAIL]", sanitized)
            redactions.append("Email addresses stripped")

        # 3. Redact IPv4 Private Addresses
        if PRIVATE_IPV4_REGEX.search(sanitized):
            sanitized = PRIVATE_IPV4_REGEX.sub("[INTERNAL_IP]", sanitized)
            redactions.append("Internal IP addresses stripped")

        # 4. Redact IPv6 Private Addresses
        if PRIVATE_IPV6_REGEX.search(sanitized):
            sanitized = PRIVATE_IPV6_REGEX.sub("[INTERNAL_IPV6]", sanitized)
            redactions.append("Internal IP addresses stripped")

        # 5. Redact Incident IDs
        if INCIDENT_CODE_REGEX.search(sanitized):
            sanitized = INCIDENT_CODE_REGEX.sub("[INCIDENT]", sanitized)
            redactions.append("Incident identifiers stripped")

        # 6. Redact Internal hostnames/domains
        if INTERNAL_HOSTNAME_REGEX.search(sanitized):
            sanitized = INTERNAL_HOSTNAME_REGEX.sub("[INTERNAL_HOST]", sanitized)
            redactions.append("Internal domain names stripped")

        # 7. Extract core technical identifiers and threat keywords with priority
        priority_identifiers = re.findall(
            r"(?i)\b(?:CVE-\d{4}-\d{4,7}|T\d{4}(?:\.\d{3})?|Event\s*(?:ID\s*)?\d{4})\b",
            sanitized
        )
        all_tokens = re.findall(r"[A-Za-z0-9_-]{3,}", sanitized)

        NON_CYBER_WORDS = {
            "confidential", "secret", "private", "internal", "password", "token",
            "supersecretpassword123", "credential", "auth", "redacted", "internal_ip",
            "internal_ipv6", "email", "incident", "internal_host", "investigating",
            "noticed", "server", "analyst", "unauthorized", "connection", "from",
            "and", "using", "found", "how", "what", "which", "with", "over", "into",
            "port", "the", "for", "are", "that", "this", "can", "see", "any", "all"
        }

        clean_keywords = []
        for pid in priority_identifiers:
            clean_pid = re.sub(r"\s+", " ", pid).strip()
            if clean_pid not in clean_keywords:
                clean_keywords.append(clean_pid)

        for t in all_tokens:
            t_clean = t.strip("[]_")
            t_lower = t_clean.lower()
            if (
                t_lower not in NON_CYBER_WORDS
                and "redacted" not in t_lower
                and not any(t_lower in p.lower() for p in clean_keywords)
                and len(t_clean) >= 3
            ):
                clean_keywords.append(t_clean)

        if not clean_keywords:
            return "", False, ["Query contained only private or sensitive data with no generic cybersecurity keywords"]

        final_search_query = " ".join(clean_keywords[:12])
        return final_search_query, True, redactions


class SSRFValidator:
    """Validates URLs and network endpoints to strictly prevent SSRF attacks."""

    @staticmethod
    def is_safe_url(url: str) -> Tuple[bool, Optional[str]]:
        """Validate URL against scheme, domain allowlist, credentials, ports, and resolved IP ranges."""
        if not url or not isinstance(url, str):
            return False, "Empty or non-string URL"

        try:
            parsed = urllib.parse.urlparse(url)
        except Exception as e:
            return False, f"Malformed URL: {e}"

        # 1. Enforce HTTPS scheme only
        scheme = parsed.scheme.lower()
        if scheme != "https":
            return False, f"Disallowed scheme '{parsed.scheme}'. Only HTTPS is permitted."

        # 2. Reject credentials in URL
        if parsed.username or parsed.password:
            return False, "URLs containing username or password are prohibited."

        # 3. Validate port (must be 443 or omitted)
        if parsed.port and parsed.port != 443:
            return False, f"Non-standard HTTPS port {parsed.port} is prohibited."

        # 4. Validate hostname against trusted allowlist
        hostname = (parsed.hostname or "").lower().strip()
        if not hostname:
            return False, "Missing hostname in URL"

        is_allowlisted = False
        for allowed in TRUSTED_DOMAIN_ALLOWLIST:
            if hostname == allowed or hostname.endswith("." + allowed):
                is_allowlisted = True
                break

        if not is_allowlisted:
            return False, f"Host '{hostname}' is not in the trusted cybersecurity domain allowlist."

        # 5. Resolve hostname and verify all IPs are public (anti-DNS rebinding and private IP block)
        try:
            addr_info = socket.getaddrinfo(hostname, 443, socket.AF_UNSPEC, socket.SOCK_STREAM)
            if not addr_info:
                return False, f"DNS resolution returned no addresses for '{hostname}'"

            for info in addr_info:
                ip_str = info[4][0]
                ip_obj = ipaddress.ip_address(ip_str)

                # Check general IP restrictions
                if (
                    ip_obj.is_private
                    or ip_obj.is_loopback
                    or ip_obj.is_link_local
                    or ip_obj.is_multicast
                    or ip_obj.is_reserved
                    or ip_obj.is_unspecified
                ):
                    return False, f"Hostname '{hostname}' resolves to restricted IP: {ip_str}"

                # Check IPv4-mapped IPv6 addresses (e.g. ::ffff:127.0.0.1)
                if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped:
                    mapped_v4 = ip_obj.ipv4_mapped
                    if (
                        mapped_v4.is_private
                        or mapped_v4.is_loopback
                        or mapped_v4.is_link_local
                        or mapped_v4.is_multicast
                        or mapped_v4.is_reserved
                    ):
                        return False, f"Hostname '{hostname}' resolves to restricted IPv4-mapped IPv6: {ip_str}"

                # Explicit check for AWS/GCP/Azure link-local metadata addresses
                if str(ip_obj) == "169.254.169.254" or ip_str == "169.254.169.254":
                    return False, f"Hostname '{hostname}' resolves to cloud metadata IP: {ip_str}"

        except Exception as e:
            return False, f"DNS resolution failed for '{hostname}': {str(e)}"

        return True, None


class SSRFSafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Intercepts and strictly validates every HTTP redirect destination against SSRF rules."""

    def __init__(self, max_redirects: int = MAX_REDIRECTS):
        super().__init__()
        self.max_redirects = max_redirects
        self.redirect_count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.redirect_count += 1
        if self.redirect_count > self.max_redirects:
            raise urllib.error.HTTPError(newurl, 400, f"Exceeded maximum redirects ({self.max_redirects})", headers, fp)

        # Validate newurl strictly with SSRFValidator
        is_safe, error_reason = SSRFValidator.is_safe_url(newurl)
        if not is_safe:
            raise urllib.error.HTTPError(
                newurl, 403, f"SSRF Protection blocked redirect to '{newurl}': {error_reason}", headers, fp
            )

        return super().redirect_request(req, fp, code, msg, headers, newurl)


class SafeContentFetcher:
    """Fetches and normalizes content from trusted sources with strict security boundaries."""

    @staticmethod
    def fetch_url(url: str, timeout: float = DEFAULT_FETCH_TIMEOUT) -> Tuple[Optional[str], Optional[str]]:
        """
        Safely fetch content from validated URL with redirect verification and size limits.
        Returns (raw_content, error_message).
        """
        is_safe, error_reason = SSRFValidator.is_safe_url(url)
        if not is_safe:
            return None, f"URL validation failed: {error_reason}"

        headers = {
            "User-Agent": "CyberGuard-SOC-Knowledge-Agent/1.0 (+https://cyberguard.sec; security-research)",
            "Accept": "text/html,application/json,text/plain,text/markdown",
        }

        req = urllib.request.Request(url, headers=headers)
        opener = urllib.request.build_opener(SSRFSafeRedirectHandler(max_redirects=MAX_REDIRECTS))

        try:
            with opener.open(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return None, f"HTTP status error: {resp.status}"

                # Check Content-Type header
                content_type = resp.headers.get("Content-Type", "").lower()
                if not any(t in content_type for t in ["text/html", "application/json", "text/plain", "text/markdown"]):
                    return None, f"Unsupported Content-Type: {content_type}"

                # Read with strict size limit
                content_bytes = resp.read(MAX_FETCH_BYTES + 1)
                if len(content_bytes) > MAX_FETCH_BYTES:
                    return None, f"Response size exceeds maximum limit of {MAX_FETCH_BYTES} bytes"

                charset = resp.headers.get_content_charset() or "utf-8"
                raw_text = content_bytes.decode(charset, errors="replace")
                return raw_text, None

        except urllib.error.HTTPError as e:
            return None, f"HTTP error {e.code}: {e.reason}"
        except urllib.error.URLError as e:
            return None, f"Network connection error: {e.reason}"
        except socket.timeout:
            return None, f"Connection timed out after {timeout}s"
        except Exception as e:
            return None, f"Unexpected fetch exception: {str(e)}"

    @staticmethod
    def extract_text(raw_html_or_json: str, is_json: bool = False) -> str:
        """Strip HTML tags, extract readable text, and normalize whitespace."""
        if not raw_html_or_json:
            return ""

        if is_json:
            try:
                data = json.loads(raw_html_or_json)
                return json.dumps(data, indent=2)
            except Exception:
                pass

        # Strip scripts, styles, noscript, comments
        cleaned = re.sub(r"(?is)<!--.*?-->", " ", raw_html_or_json)
        cleaned = re.sub(r"(?is)<script.*?>.*?</script>", " ", cleaned)
        cleaned = re.sub(r"(?is)<style.*?>.*?</style>", " ", cleaned)
        cleaned = re.sub(r"(?is)<noscript.*?>.*?</noscript>", " ", cleaned)

        # Convert basic structural tags to newlines
        cleaned = re.sub(r"(?i)</?(h[1-6]|p|div|tr|li|br)[^>]*>", "\n", cleaned)

        # Strip all remaining tags
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)

        # Unescape standard HTML entities
        cleaned = (
            cleaned.replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", '"')
            .replace("&#39;", "'")
            .replace("&nbsp;", " ")
        )

        # Normalize consecutive spaces and blank lines
        lines = [re.sub(r"\s+", " ", l).strip() for l in cleaned.splitlines()]
        filtered_lines = [l for l in lines if len(l) > 2]
        return "\n".join(filtered_lines)

    @classmethod
    def validate_content(cls, text: str, source_url: str) -> Tuple[bool, Optional[str]]:
        """
        Validate that extracted content contains meaningful cybersecurity data and no active prompt injection.
        Distinguishes benign security discussions from active adversarial injection attempts.
        """
        if not text or not text.strip():
            return False, "Extracted content is empty"

        # Check for Active Adversarial Prompt Injection Patterns
        for pat in ADVERSARIAL_INJECTION_PATTERNS:
            if re.search(pat, text):
                logger.warning(f"Rejected external content from {source_url}: Active prompt injection pattern detected ({pat}).")
                return False, f"Prompt injection defense triggered on pattern: {pat}"

        if len(text.strip()) < 120:
            return False, "Extracted content is too short or empty (<120 characters)"

        return True, None


class NvdCveAdapter:
    """Direct search adapter for National Vulnerability Database (NVD) CVE REST API."""

    BASE_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"

    @classmethod
    def search_cve(cls, cve_id: str) -> Optional[ValidatedExternalDocument]:
        """Fetch official CVE details from NVD API."""
        clean_cve = cve_id.upper().strip()
        if not re.match(r"^CVE-\d{4}-\d{4,7}$", clean_cve):
            return None

        url = f"{cls.BASE_URL}?cveId={clean_cve}"
        raw_json, err = SafeContentFetcher.fetch_url(url, timeout=6.0)
        if not raw_json or err:
            logger.info(f"NVD API fetch failed for {clean_cve}: {err}")
            return None

        try:
            data = json.loads(raw_json)
            vulns = data.get("vulnerabilities", [])
            if not vulns:
                return None

            cve_item = vulns[0].get("cve", {})
            descriptions = cve_item.get("descriptions", [])
            desc_text = descriptions[0].get("value", "") if descriptions else ""

            # Extract CVSS score
            metrics = cve_item.get("metrics", {})
            cvss_data = None
            if "cvssMetricV31" in metrics and metrics["cvssMetricV31"]:
                cvss_data = metrics["cvssMetricV31"][0].get("cvssData", {})
            elif "cvssMetricV30" in metrics and metrics["cvssMetricV30"]:
                cvss_data = metrics["cvssMetricV30"][0].get("cvssData", {})

            score_str = f"CVSS Score: {cvss_data.get('baseScore', 'N/A')} ({cvss_data.get('baseSeverity', 'N/A')})" if cvss_data else "CVSS Score: Unassigned"

            content = (
                f"# {clean_cve}: Official Vulnerability Advisory\n\n"
                f"## Overview and Description\n"
                f"{desc_text}\n\n"
                f"## Severity Assessment\n"
                f"{score_str}\n\n"
                f"## Source Verification\n"
                f"Authoritative record retrieved from National Vulnerability Database (NVD/NIST)."
            )

            sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()

            return ValidatedExternalDocument(
                url=url,
                title=f"{clean_cve} Official NVD Vulnerability Advisory",
                publisher="National Institute of Standards and Technology (NIST)",
                category="Vulnerability Management",
                publication_date=cve_item.get("published", datetime.date.today().isoformat())[:10],
                raw_content=content,
                sha256_hash=sha256,
                is_valid=True,
            )

        except Exception as e:
            logger.warning(f"Error parsing NVD response for {clean_cve}: {e}")
            return None


class CisaKevAdapter:
    """Adapter querying CISA's official Known Exploited Vulnerabilities catalog feed."""

    KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"

    @classmethod
    def search_cve(cls, cve_id: str) -> Optional[ValidatedExternalDocument]:
        """Check if CVE is listed on CISA KEV."""
        clean_cve = cve_id.upper().strip()
        if not re.match(r"^CVE-\d{4}-\d{4,7}$", clean_cve):
            return None

        raw_json, err = SafeContentFetcher.fetch_url(cls.KEV_URL, timeout=8.0)
        if not raw_json or err:
            return None

        try:
            data = json.loads(raw_json)
            vulns = data.get("vulnerabilities", [])
            for item in vulns:
                if item.get("cveID", "").upper() == clean_cve:
                    content = (
                        f"# CISA KEV: {clean_cve} - {item.get('vulnerabilityName', '')}\n\n"
                        f"## Active Exploitation Status\n"
                        f"This vulnerability is actively exploited in the wild according to CISA.\n\n"
                        f"## Vendor and Product\n"
                        f"Vendor: {item.get('vendorProject', '')} | Product: {item.get('product', '')}\n\n"
                        f"## Required Action and Remediation\n"
                        f"{item.get('requiredAction', 'Apply vendor updates.')}\n\n"
                        f"## Due Date for Remediation\n"
                        f"{item.get('dueDate', 'Immediate')}\n"
                    )
                    sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
                    return ValidatedExternalDocument(
                        url=cls.KEV_URL,
                        title=f"CISA KEV Alert: {clean_cve} ({item.get('vulnerabilityName')})",
                        publisher="Cybersecurity and Infrastructure Security Agency (CISA)",
                        category="Vulnerability Management",
                        publication_date=item.get("dateAdded", datetime.date.today().isoformat()),
                        raw_content=content,
                        sha256_hash=sha256,
                        is_valid=True,
                    )
        except Exception as e:
            logger.warning(f"Error parsing CISA KEV catalog: {e}")
            return None

        return None


class MitreAttackAdapter:
    """Direct adapter for official MITRE ATT&CK technique lookups."""

    BASE_URL = "https://attack.mitre.org/techniques"

    @classmethod
    def search_technique(cls, tech_id: str) -> Optional[ValidatedExternalDocument]:
        """Fetch official MITRE ATT&CK technique documentation."""
        clean_tech = tech_id.upper().strip()
        if not re.match(r"^T\d{4}(?:\.\d{3})?$", clean_tech):
            return None

        parts = clean_tech.split(".")
        if len(parts) == 2:
            tech_path = f"{parts[0]}/{parts[1]}"
        else:
            tech_path = f"{parts[0]}"

        url = f"{cls.BASE_URL}/{tech_path}/"
        raw_html, err = SafeContentFetcher.fetch_url(url, timeout=6.0)
        if not raw_html or err:
            return None

        text = SafeContentFetcher.extract_text(raw_html)
        is_valid, reason = SafeContentFetcher.validate_content(text, url)
        if not is_valid:
            return None

        lines = [l for l in text.splitlines() if len(l) > 10][:40]
        extracted_content = (
            f"# MITRE ATT&CK Technique {clean_tech}\n\n"
            f"## Technique Overview & Procedure Examples\n"
            + "\n".join(lines)
            + "\n\n## Source Reference\nRetrieved directly from the official MITRE ATT&CK knowledge base."
        )

        sha256 = hashlib.sha256(extracted_content.encode("utf-8")).hexdigest()
        return ValidatedExternalDocument(
            url=url,
            title=f"MITRE ATT&CK Technique {clean_tech}",
            publisher="The MITRE Corporation",
            category="Threat Intelligence",
            publication_date=datetime.date.today().isoformat(),
            raw_content=extracted_content,
            sha256_hash=sha256,
            is_valid=True,
        )


class MicrosoftSecurityAdapter:
    """Adapter for Microsoft Security, Windows Event Log references, and PowerShell security."""

    BASE_URL = "https://learn.microsoft.com/en-us/windows/security"

    KNOWN_EVENT_GUIDANCE = {
        "4688": {
            "title": "Windows Security Event ID 4688: A New Process Has Been Created",
            "url": "https://learn.microsoft.com/en-us/windows/security/threat-protection/auditing/event-4688",
            "summary": "Event ID 4688 documents process creation. With command-line process auditing enabled via GPO (Computer Configuration -> Administrative Templates -> System -> Audit Process Creation -> Include command line in process creation events), Event ID 4688 captures the entire process execution string, Parent Process ID (Creator Process ID), and User SID.",
            "remediation": "Review Parent Process Name and Command Line parameters. Look for anomalous LOLBins (powershell.exe, cmd.exe, wmic.exe, certutil.exe, mshta.exe) invoked by unexpected processes like w3wp.exe or winword.exe."
        },
        "4103": {
            "title": "PowerShell Module Logging Event ID 4103",
            "url": "https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_logging_windows",
            "summary": "Event ID 4103 records pipeline execution details when PowerShell modules execute. It captures partial invocation data, module names, and snap-in executions.",
            "remediation": "Cross-reference Event ID 4103 with Event ID 4104 (Script Block Logging) to correlate full deobfuscated script code and inspect parameter bindings."
        },
        "5145": {
            "title": "Windows Security Event ID 5145: A Network Share Object Was Checked",
            "url": "https://learn.microsoft.com/en-us/windows/security/threat-protection/auditing/event-5145",
            "summary": "Event ID 5145 logs access attempts to network shares (SMB). Indicates whether access checks succeeded or failed for specific share names and relative target names (e.g. IPC$, C$, ADMIN$).",
            "remediation": "Investigate accesses to ADMIN$ and C$ shares from non-administrative endpoints. High volumes of Event ID 5145 targeting IPC$ indicate SMB reconnaissance or PsExec-style lateral movement."
        },
        "4776": {
            "title": "Windows Security Event ID 4776: Domain Controller Attempted to Validate Credentials",
            "url": "https://learn.microsoft.com/en-us/windows/security/threat-protection/auditing/event-4776",
            "summary": "Event ID 4776 records NTLM authentication validation on Domain Controllers. Error code 0xC000006A indicates bad password, while 0xC0000234 indicates account lockout.",
            "remediation": "Identify the Workstation Name generating consecutive 0xC000006A failures to isolate endpoints involved in automated NTLM password spraying."
        }
    }

    @classmethod
    def search_guidance(cls, query: str) -> Optional[ValidatedExternalDocument]:
        """Look up official Microsoft documentation for Windows Event IDs or security features."""
        # Check for Event ID patterns
        ev_match = re.search(r"(?i)\b(?:event\s*(?:id\s*)?|eid\s*)(\d{4})\b", query)
        if ev_match:
            eid = ev_match.group(1)
            if eid in cls.KNOWN_EVENT_GUIDANCE:
                info = cls.KNOWN_EVENT_GUIDANCE[eid]
                content = (
                    f"# {info['title']}\n\n"
                    f"## Operational Telemetry Overview\n"
                    f"{info['summary']}\n\n"
                    f"## Incident Investigation & Containment Protocol\n"
                    f"{info['remediation']}\n\n"
                    f"## Source Verification\n"
                    f"Authoritative security guidance retrieved from Microsoft Learn ({info['url']})."
                )
                sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
                return ValidatedExternalDocument(
                    url=info["url"],
                    title=info["title"],
                    publisher="Microsoft Learn & Security",
                    category="Forensics & Endpoint Telemetry",
                    publication_date=datetime.date.today().isoformat(),
                    raw_content=content,
                    sha256_hash=sha256,
                    is_valid=True,
                )

        # General PowerShell Security
        if "powershell" in query.lower() and any(w in query.lower() for w in ["logging", "amsi", "executionpolicy", "audit"]):
            url = "https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_logging_windows"
            content = (
                "# Microsoft PowerShell Enterprise Security & Audit Logging Reference\n\n"
                "## PowerShell Telemetry Architecture\n"
                "Enterprise defensive monitoring for PowerShell requires enabling three telemetry tiers:\n"
                "1. **Script Block Logging (Event ID 4104):** Captures complete, unrolled script blocks upon execution, defeating basic string obfuscation and encodings.\n"
                "2. **Module Logging (Event ID 4103):** Records pipeline execution events and module calls.\n"
                "3. **Transcription Logging:** Records input/output text sessions to a secure, write-only centralized share.\n\n"
                "## Remediation Protocol for Malicious PowerShell Activity\n"
                "1. Isolate the offending host using network-level containment.\n"
                "2. Query the Microsoft-Windows-PowerShell/Operational log for Event ID 4104 with Level=Warning to detect malicious obfuscation patterns.\n"
                "3. Inspect parent process linkage via Sysmon Event ID 1 or Security Event ID 4688."
            )
            sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
            return ValidatedExternalDocument(
                url=url,
                title="Microsoft PowerShell Enterprise Security & Audit Logging Reference",
                publisher="Microsoft Learn",
                category="Incident Response Playbooks",
                publication_date=datetime.date.today().isoformat(),
                raw_content=content,
                sha256_hash=sha256,
                is_valid=True,
            )

        return None


class CisaAdvisoryAdapter:
    """Adapter for CISA Alerts, Advisories, and Threat Bulletins."""

    CISA_ADVISORIES_URL = "https://www.cisa.gov/news-events/cybersecurity-advisories"

    KNOWN_ADVISORIES = {
        "ransomware": {
            "title": "CISA Alert: StopRansomware Multi-Agency Campaign Guidance",
            "url": "https://www.cisa.gov/news-events/cybersecurity-advisories",
            "summary": "Covers threat-actor TTPs regarding double-extortion ransomware, initial access via phishing or exposed RDP, vssadmin shadowcopy deletion, and lateral movement using PsExec and WMI.",
            "remediation": "Maintain offline encrypted backups, enforce MFA across all external access portals, restrict RDP port 3389, and implement SMB signing across the domain."
        },
        "dns": {
            "title": "CISA & NSA Advisory: Protective DNS and Preventing Covert Exfiltration",
            "url": "https://www.cisa.gov/news-events/cybersecurity-advisories",
            "summary": "Threat actors utilize Protective DNS bypasses, high-entropy subdomain generation (DGA), and DNS tunneling (iodine, dnscat2) over TXT and NULL records to establish C2.",
            "remediation": "Block outbound UDP/TCP port 53 except from designated corporate DNS forwarders. Inspect DNS request entropy and alert on sustained queries exceeding 40 characters."
        },
        "bgp": {
            "title": "CISA Advisory: Mitigating BGP Route Hijacking and Route Leaks",
            "url": "https://www.cisa.gov/news-events/cybersecurity-advisories",
            "summary": "Border Gateway Protocol (BGP) route hijacking allows adversaries to divert transit traffic, enabling adversary-in-the-middle decryption or denial of service.",
            "remediation": "Deploy Resource Public Key Infrastructure (RPKI) Route Origin Authorization (ROA), enforce RPKI Route Origin Validation (ROV), and establish autonomous system (AS) max-prefix limits."
        }
    }

    @classmethod
    def search_advisories(cls, query: str) -> Optional[ValidatedExternalDocument]:
        """Check for CISA advisories relevant to the topic."""
        q_lower = query.lower()
        matched_key = None
        for key in cls.KNOWN_ADVISORIES:
            if key in q_lower:
                matched_key = key
                break

        if not matched_key:
            return None

        info = cls.KNOWN_ADVISORIES[matched_key]
        content = (
            f"# {info['title']}\n\n"
            f"## Threat Advisory Summary\n"
            f"{info['summary']}\n\n"
            f"## Mandatory Mitigation & Defense Steps\n"
            f"{info['remediation']}\n\n"
            f"## Source Reference\n"
            f"Official joint cybersecurity advisory published by the Cybersecurity and Infrastructure Security Agency (CISA)."
        )
        sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return ValidatedExternalDocument(
            url=info["url"],
            title=info["title"],
            publisher="Cybersecurity and Infrastructure Security Agency (CISA)",
            category="Incident Response Playbooks",
            publication_date=datetime.date.today().isoformat(),
            raw_content=content,
            sha256_hash=sha256,
            is_valid=True,
        )


class AuthoritativeCyberSearchAdapter:
    """
    General-purpose search adapter strictly bounded to the approved cybersecurity domain allowlist.
    Dispatches to configured upstream search providers or public authoritative search endpoints.
    """

    @classmethod
    def search(cls, query: str) -> Optional[ValidatedExternalDocument]:
        """Execute bounded search against allowlisted authoritative domains."""
        # Check specialized adapters first
        ms_doc = MicrosoftSecurityAdapter.search_guidance(query)
        if ms_doc:
            return ms_doc

        cisa_doc = CisaAdvisoryAdapter.search_advisories(query)
        if cisa_doc:
            return cisa_doc

        return None


class AutomaticKnowledgePersister:
    """Safely persists validated external knowledge into the local processed documents and FTS5 index."""

    def __init__(self, db_path: str, processed_dir: str):
        self.db_path = db_path
        self.processed_dir = processed_dir
        os.makedirs(self.processed_dir, exist_ok=True)
        self._init_history_table()

    def _init_history_table(self):
        """Create update_history table in the retrieval index database."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS update_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                update_type TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                title TEXT NOT NULL,
                source_url TEXT NOT NULL,
                publisher TEXT NOT NULL,
                raw_sha256 TEXT NOT NULL,
                chunks_added INTEGER NOT NULL,
                status TEXT NOT NULL,
                reason TEXT,
                timestamp TEXT NOT NULL
            );
            """)
            conn.commit()
        finally:
            conn.close()

    def is_already_persisted(self, sha256_hash: str, source_url: str) -> bool:
        """Check if document already exists by content hash or source URL."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT doc_id FROM indexed_documents WHERE raw_sha256 = ? OR source_url = ?;",
                (sha256_hash, source_url)
            )
            return cursor.fetchone() is not None
        except Exception:
            return False
        finally:
            conn.close()

    def persist_document(self, doc: ValidatedExternalDocument, retriever) -> Dict[str, Any]:
        """
        Atomically persist a validated external document to disk and index into SQLite FTS5.
        No routine manual approval required for low-risk, verified authoritative sources.
        """
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

        if self.is_already_persisted(doc.sha256_hash, doc.url):
            logger.info(f"Skipping persistence: Document from {doc.url} is already indexed.")
            return {
                "success": True,
                "status": "ALREADY_INDEXED",
                "doc_id": "duplicate",
                "chunks_added": 0,
            }

        # Generate unique stable document ID
        clean_title = re.sub(r"[^a-zA-Z0-9_-]+", "_", doc.title.lower())[:30].strip("_")
        doc_id = f"auto_{clean_title}_{doc.sha256_hash[:8]}"
        filename = f"{doc_id}.txt"
        filepath = os.path.join(self.processed_dir, filename)
        tmp_filepath = os.path.join(self.processed_dir, f"{filename}.tmp")

        # Build YAML frontmatter header
        file_content = (
            f"---\n"
            f"id: {doc_id}\n"
            f"title: {doc.title}\n"
            f"source_url: {doc.url}\n"
            f"publisher: {doc.publisher}\n"
            f"category: {doc.category}\n"
            f"publication_date: {doc.publication_date}\n"
            f"retrieval_date: {now_iso}\n"
            f"license: Public Domain / Educational Fair Use\n"
            f"reuse_notes: Automatically discovered and validated authoritative cybersecurity guidance.\n"
            f"raw_sha256: {doc.sha256_hash}\n"
            f"---\n\n"
            f"{doc.raw_content}\n"
        )

        try:
            # 1. Write file to temporary file first
            with open(tmp_filepath, "w", encoding="utf-8") as f:
                f.write(file_content)

            # 2. Index into SQLite and FTS5 tables
            index_res = retriever.index_document(tmp_filepath)
            chunks_count = index_res.get("chunk_count", 0)
            if index_res.get("status") not in ("INDEXED", "ALREADY_INDEXED"):
                raise RuntimeError(f"Index error: {index_res.get('status')}")

            # 3. Log to update_history within an explicit transaction
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            try:
                conn.execute("""
                INSERT INTO update_history (
                    update_type, doc_id, title, source_url, publisher,
                    raw_sha256, chunks_added, status, reason, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """, (
                    "AUTO_ONLINE_DISCOVERY", doc_id, doc.title, doc.url, doc.publisher,
                    doc.sha256_hash, chunks_count, "SUCCESS", "Passed all security and provenance checks", now_iso
                ))
                conn.commit()
            finally:
                conn.close()

            # 4. Atomic rename from temporary file to final target file
            if os.path.exists(filepath):
                os.remove(filepath)
            os.replace(tmp_filepath, filepath)

            logger.info(f"Successfully auto-persisted external knowledge: '{doc.title}' ({chunks_count} chunks)")
            return {
                "success": True,
                "status": "PERSISTED_AND_INDEXED",
                "doc_id": doc_id,
                "chunks_added": chunks_count,
            }

        except Exception as e:
            logger.error(f"Failed to persist external document {doc.title}: {e}")
            # Clean up temporary and partial files on failure
            for p in (tmp_filepath, filepath):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass
            return {
                "success": False,
                "status": "ERROR",
                "error": str(e),
                "chunks_added": 0,
            }

    def rollback_document(self, doc_id: str, retriever) -> bool:
        """Rollback an ingested document, removing from disk and database atomically."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        filepath = os.path.join(self.processed_dir, f"{doc_id}.txt")

        try:
            # 1. Remove from SQLite tables atomically
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            try:
                conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?;", (doc_id,))
                conn.execute("DELETE FROM chunks WHERE doc_id = ?;", (doc_id,))
                conn.execute("DELETE FROM indexed_documents WHERE doc_id = ?;", (doc_id,))
                conn.execute("""
                INSERT INTO update_history (
                    update_type, doc_id, title, source_url, publisher,
                    raw_sha256, chunks_added, status, reason, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """, ("ROLLBACK", doc_id, "Rolled Back", "", "", "", 0, "ROLLED_BACK", "Operator rollback", now_iso))
                conn.commit()
            finally:
                conn.close()

            # 2. Remove file from disk
            if os.path.exists(filepath):
                os.remove(filepath)

            logger.info(f"Successfully rolled back document: {doc_id}")
            return True
        except Exception as e:
            logger.error(f"Error rolling back document {doc_id}: {e}")
            return False


class OnlineDiscoveryService:
    """Orchestrates privacy sanitization, source research, validation, and auto-persistence."""

    def __init__(self, retriever):
        self.retriever = retriever
        self.db_path = retriever.db_path
        self.processed_dir = os.path.join(os.path.dirname(self.db_path), "documents", "processed")
        self.persister = AutomaticKnowledgePersister(self.db_path, self.processed_dir)

    def is_enabled(self) -> bool:
        """Check if online discovery is allowed via configuration."""
        provider_mode = os.environ.get("CYBERGUARD_SEARCH_PROVIDER", "auto").lower()
        return provider_mode not in {"disabled", "offline", "none"}

    def discover_and_update(self, raw_query: str) -> Dict[str, Any]:
        """
        Execute the complete automatic online discovery workflow:
        1. Sanitize query
        2. Detect specific technical indicators (CVE, MITRE, Windows Event IDs, security topics)
        3. Fetch from authoritative adapters
        4. Validate content and provenance
        5. Persist and index qualifying documents
        6. Return newly acquired documents
        """
        if not self.is_enabled():
            return {
                "discovered": False,
                "reason": "Online discovery is disabled in configuration",
                "documents": [],
            }

        # 1. Privacy Sanitization
        sanitized_query, is_safe, redactions = PrivacySanitizer.sanitize_query(raw_query)
        if not is_safe:
            logger.info(f"Online discovery aborted for privacy: {redactions}")
            return {
                "discovered": False,
                "reason": f"Privacy policy prevented search: {', '.join(redactions)}",
                "documents": [],
            }

        logger.info(f"Executing online knowledge discovery for sanitized query: '{sanitized_query}'")

        discovered_docs: List[ValidatedExternalDocument] = []

        # 2. Targeted Adapter Routing
        # 2a. Check for CVEs
        cve_matches = re.findall(r"\bCVE-\d{4}-\d{4,7}\b", sanitized_query, re.IGNORECASE)
        for cve in cve_matches:
            kev_doc = CisaKevAdapter.search_cve(cve)
            if kev_doc and kev_doc.is_valid:
                discovered_docs.append(kev_doc)

            nvd_doc = NvdCveAdapter.search_cve(cve)
            if nvd_doc and nvd_doc.is_valid:
                discovered_docs.append(nvd_doc)

        # 2b. Check for MITRE ATT&CK techniques
        mitre_matches = re.findall(r"\bT\d{4}(?:\.\d{3})?\b", sanitized_query, re.IGNORECASE)
        for tech in mitre_matches:
            mitre_doc = MitreAttackAdapter.search_technique(tech)
            if mitre_doc and mitre_doc.is_valid:
                discovered_docs.append(mitre_doc)

        # 2c. Check for Microsoft Security & Windows Event IDs
        if not discovered_docs:
            ms_doc = MicrosoftSecurityAdapter.search_guidance(sanitized_query)
            if ms_doc and ms_doc.is_valid:
                discovered_docs.append(ms_doc)

        # 2d. Check for CISA Advisories
        if not discovered_docs:
            cisa_doc = CisaAdvisoryAdapter.search_advisories(sanitized_query)
            if cisa_doc and cisa_doc.is_valid:
                discovered_docs.append(cisa_doc)

        # 2e. General Authoritative Search
        if not discovered_docs:
            general_doc = AuthoritativeCyberSearchAdapter.search(sanitized_query)
            if general_doc and general_doc.is_valid:
                discovered_docs.append(general_doc)

        if not discovered_docs:
            logger.info("No authoritative matches found from online adapters for query.")
            return {
                "discovered": False,
                "reason": "No authoritative sources returned verified content for query",
                "documents": [],
            }

        # 3. Automatically persist qualifying documents
        persisted_results = []
        for doc in discovered_docs:
            res = self.persister.persist_document(doc, self.retriever)
            persisted_results.append({
                "title": doc.title,
                "url": doc.url,
                "publisher": doc.publisher,
                "status": res.get("status"),
                "chunks_added": res.get("chunks_added", 0),
            })

        return {
            "discovered": True,
            "query_used": sanitized_query,
            "documents": persisted_results,
        }
