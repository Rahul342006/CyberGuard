#!/usr/bin/env python3
"""
CyberGuard Portable - System Prerequisite & Diagnostic Checker
Zero-dependency: Uses only Python standard library.
Never prints or leaks secrets, API keys, or credentials.
"""

import os
import socket
import sys


def is_port_in_use(host: str, port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
            return False
    except OSError:
        return True


def check_prerequisites(base_dir: str) -> bool:
    all_ok = True
    print("======================================================================")
    print("  CYBERGUARD ENTERPRISE OPERATIONS // SYSTEM PREREQUISITE CHECK")
    print("======================================================================")

    # 1. Python version check
    py_ver = sys.version_info
    py_ver_str = f"{py_ver.major}.{py_ver.minor}.{py_ver.micro}"
    if py_ver >= (3, 10):
        print(f"  [PASS] Python Runtime: {py_ver_str} (Compatible)")
    else:
        print(f"  [FAIL] Python Runtime: {py_ver_str} (Requires Python 3.10 or higher)")
        all_ok = False

    # 2. Key Directories & Files
    backend_dir = os.path.join(base_dir, "backend")
    dist_dir = os.path.join(base_dir, "frontend", "dist")
    db_file = os.path.join(backend_dir, "cyberguard.db")
    main_py = os.path.join(backend_dir, "main.py")
    env_file = os.path.join(backend_dir, ".env")
    evidence_dir = os.path.join(backend_dir, "evidence_storage")

    if os.path.isfile(main_py):
        print("  [PASS] Backend Entry: backend/main.py verified")
    else:
        print("  [FAIL] Backend Entry: backend/main.py missing")
        all_ok = False

    if os.path.isfile(db_file):
        db_size = os.path.getsize(db_file)
        print(f"  [PASS] Application Database: backend/cyberguard.db verified ({db_size} bytes)")
    else:
        print("  [FAIL] Application Database: backend/cyberguard.db missing")
        all_ok = False

    if os.path.isdir(dist_dir) and os.path.isfile(os.path.join(dist_dir, "index.html")):
        print("  [PASS] Production Frontend: frontend/dist verified")
    else:
        print("  [FAIL] Production Frontend: frontend/dist missing or incomplete")
        all_ok = False

    if os.path.isdir(evidence_dir):
        print("  [PASS] Forensic Evidence Vault: backend/evidence_storage directory verified")
    else:
        print("  [WARN] Forensic Evidence Vault: backend/evidence_storage not found (will be created)")

    # 3. Bundled Local AI check
    local_ai_exe = os.path.join(base_dir, "local-ai", "ollama.exe")
    local_ai_models = os.path.join(base_dir, "local-ai", "models")
    if os.path.isfile(local_ai_exe) and os.path.isdir(local_ai_models):
        print("  [PASS] Bundled Local AI: local-ai/ollama.exe & models directory verified")
    else:
        print("  [INFO] Bundled Local AI: Not bundled (Gemini & rule-based fallback active)")

    # 4. Environment configuration check (redacted)
    if os.path.isfile(env_file):
        try:
            with open(env_file, "r", encoding="utf-8") as f:
                content = f.read()
            has_gemini = "GEMINI_API_KEY=" in content
            if has_gemini:
                print("  [PASS] AI Configuration: GEMINI_API_KEY detected in backend/.env [SECURE/REDACTED]")
            else:
                print("  [INFO] AI Configuration: GEMINI_API_KEY not set (Rule-based fallback active)")
        except Exception:
            print("  [INFO] AI Configuration: Unable to read .env (Fallback active)")
    else:
        print("  [INFO] AI Configuration: backend/.env not present (Rule-based fallback active)")

    # 5. Bundled Desktop Runtime check
    desktop_shell_exe = os.path.join(base_dir, "desktop-shell", "electron.exe")
    if os.path.isfile(desktop_shell_exe):
        print("  [PASS] Bundled Desktop Runtime: desktop-shell/electron.exe verified (Self-Contained)")
    else:
        print("  [INFO] Bundled Desktop Runtime: Native Windows App Shell fallback active")

    # 4. Port availability checks
    port_8000_busy = is_port_in_use("127.0.0.1", 8000)
    port_5173_busy = is_port_in_use("127.0.0.1", 5173)

    if not port_8000_busy:
        print("  [PASS] Port 8000 (Backend Gateway): Available")
    else:
        print("  [WARN] Port 8000 (Backend Gateway): Currently occupied")

    if not port_5173_busy:
        print("  [PASS] Port 5173 (SOC Interface): Available")
    else:
        print("  [WARN] Port 5173 (SOC Interface): Currently occupied")

    print("======================================================================")
    return all_ok


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    success = check_prerequisites(base)
    sys.exit(0 if success else 1)
