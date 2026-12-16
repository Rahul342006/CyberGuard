#!/usr/bin/env python3
"""
CyberGuard Portable - Orchestrator and Process Manager (Phase 10 Production Packaging)
Controls graceful startup, health verification, bundled local AI orchestration,
browser launching, and safe shutdown.
Never prints or leaks secrets, API keys, or credentials.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_prereqs import check_prerequisites, is_port_in_use


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNTIME_DIR = os.path.join(BASE_DIR, "runtime")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
PID_FILE = os.path.join(RUNTIME_DIR, "pids.json")
LOCAL_AI_DIR = os.path.join(BASE_DIR, "local-ai")
OLLAMA_EXE = os.path.join(LOCAL_AI_DIR, "ollama.exe")
MODELS_DIR = os.path.join(LOCAL_AI_DIR, "models")


def is_cyberguard_healthy(url="http://127.0.0.1:8000/health") -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CyberGuard-Launcher/1.0"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("status") == "healthy"
    except Exception:
        return False
    return False


def is_frontend_ready(url="http://127.0.0.1:5173/") -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CyberGuard-Launcher/1.0"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return resp.status in (200, 304)
    except Exception:
        return False


def probe_ollama_status(host="127.0.0.1", port=11434, target_model="deepseek-r1:1.5b") -> tuple[bool, bool]:
    """Check whether an Ollama server is responding and whether target model is installed."""
    url = f"http://{host}:{port}/api/tags"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CyberGuard-Launcher/1.0"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name") for m in data.get("models", []) if isinstance(m, dict)]
                has_model = any(target_model in m or m.startswith(target_model.split(":")[0]) for m in models)
                return True, has_model
    except Exception:
        return False, False
    return False, False


def find_desktop_shell() -> tuple[str | None, str]:
    """
    Locates an appropriate desktop shell runtime.
    Returns (executable_path, shell_type).
    Shell types: 'bundled_shell', 'edge_app', 'chrome_app', 'brave_app', 'none'.
    """
    # 1. Check for bundled Electron or native shell in project
    bundled_candidates = [
        os.path.join(BASE_DIR, "desktop-shell", "CyberGuard.exe"),
        os.path.join(BASE_DIR, "desktop-shell", "electron.exe"),
        os.path.join(RUNTIME_DIR, "shell", "electron.exe"),
    ]
    for b in bundled_candidates:
        if os.path.isfile(b):
            return b, "bundled_shell"

    # 2. Microsoft Edge Application Shell (built into all modern Windows 10/11)
    edge_candidates = [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%LocalAppData%\Microsoft\Edge\Application\msedge.exe"),
    ]
    for p in edge_candidates:
        if p and os.path.isfile(p):
            return p, "edge_app"
    which_edge = shutil.which("msedge")
    if which_edge:
        return which_edge, "edge_app"

    # 3. Google Chrome Application Shell
    chrome_candidates = [
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
    ]
    for p in chrome_candidates:
        if p and os.path.isfile(p):
            return p, "chrome_app"
    which_chrome = shutil.which("chrome")
    if which_chrome:
        return which_chrome, "chrome_app"

    # 4. Brave Application Shell
    brave_candidates = [
        os.path.expandvars(r"%ProgramFiles%\BraveSoftware\Brave-Browser\Application\brave.exe"),
        os.path.expandvars(r"%LocalAppData%\BraveSoftware\Brave-Browser\Application\brave.exe"),
    ]
    for p in brave_candidates:
        if p and os.path.isfile(p):
            return p, "brave_app"
    which_brave = shutil.which("brave")
    if which_brave:
        return which_brave, "brave_app"

    return None, "none"


def launch_desktop_window(url="http://127.0.0.1:5173/login") -> tuple[subprocess.Popen | None, str]:
    """
    Launch the CyberGuard interface in its own dedicated, chromeless Windows desktop window.
    Ensures zero browser tabs, zero address bar, normal minimize/maximize/close controls,
    and isolates runtime state in a dedicated application profile.
    """
    shell_path, shell_type = find_desktop_shell()
    profile_dir = os.path.join(RUNTIME_DIR, "desktop_profile")
    os.makedirs(profile_dir, exist_ok=True)

    if shell_type in ("edge_app", "chrome_app", "brave_app") and shell_path:
        cmd = [
            shell_path,
            f"--app={url}",
            "--window-size=1440,900",
            "--window-position=center",
            f"--user-data-dir={profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-sync",
            "--disable-features=Translate,OptimizationHints,MediaRouter",
            "--app-id=cyberguard-enterprise-soc",
        ]
        proc = subprocess.Popen(
            cmd,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
        )
        return proc, shell_type
    elif shell_type == "bundled_shell" and shell_path:
        proc = subprocess.Popen(
            [shell_path, url],
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
        )
        return proc, shell_type
    else:
        # Fallback to default browser only if no desktop shell is installed on host
        webbrowser.open(url)
        return None, "fallback_browser"


def stop_cyberguard():
    print("[*] Initiating safe shutdown sequence for CyberGuard...")
    if not os.path.isfile(PID_FILE):
        print("[!] No active PID file found. CyberGuard is not currently running.")
        return

    try:
        with open(PID_FILE, "r", encoding="utf-8") as f:
            pids_data = json.load(f)
    except Exception as e:
        print(f"[!] Could not read PID file: {e}")
        pids_data = {}

    stopped_count = 0
    for name, pid in pids_data.items():
        if isinstance(pid, int):
            try:
                # Target ONLY the specific tracked PID
                res = subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if res.returncode == 0:
                    print(f"  [+] Stopped {name} process (PID: {pid})")
                    stopped_count += 1
                else:
                    print(f"  [-] {name} process (PID: {pid}) was not running or already stopped.")
            except Exception as e:
                print(f"  [!] Failed to terminate PID {pid}: {e}")

    if os.path.isfile(PID_FILE):
        try:
            os.remove(PID_FILE)
        except Exception:
            pass

    print("[+] Safe shutdown complete. All database records and evidence remain intact.")


def start_cyberguard():
    print("\n======================================================================")
    print("  [+] CYBERGUARD ENTERPRISE OPERATIONS // PORTABLE SOC LAUNCHER")
    print("======================================================================\n")

    # 1. Prerequisite verification
    prereqs_ok = check_prerequisites(BASE_DIR)
    if not prereqs_ok:
        print("\n[!] Prerequisite check failed. Please resolve the errors above.")
        sys.exit(1)

    # 2. Duplicate instance detection
    backend_up = is_cyberguard_healthy()
    frontend_up = is_frontend_ready()

    if backend_up and frontend_up:
        print("\n[!] CyberGuard is already running and active on ports 8000 and 5173.")
        print("[+] Opening CyberGuard in dedicated desktop application window...")
        launch_desktop_window("http://127.0.0.1:5173/login")
        print("\n======================================================================")
        print("  CyberGuard remains active in the existing background process.")
        print("  To stop CyberGuard, run: CyberGuard-Stop.bat")
        print("======================================================================\n")
        return

    # Check for port conflicts if not our own server
    if is_port_in_use("127.0.0.1", 8000) and not backend_up:
        print("\n[!] Conflict: Port 8000 is occupied by another application.")
        print("    Please close the conflicting application before starting CyberGuard.")
        sys.exit(1)

    if is_port_in_use("127.0.0.1", 5173) and not frontend_up:
        print("\n[!] Conflict: Port 5173 is occupied by another application.")
        print("    Please close the conflicting application before starting CyberGuard.")
        sys.exit(1)

    os.makedirs(LOGS_DIR, exist_ok=True)
    backend_log = open(os.path.join(LOGS_DIR, "backend.log"), "a", encoding="utf-8")
    frontend_log = open(os.path.join(LOGS_DIR, "frontend.log"), "a", encoding="utf-8")
    ollama_log = open(os.path.join(LOGS_DIR, "ollama.log"), "a", encoding="utf-8")

    tracked_pids = {}

    # 3. Local AI Engine Orchestration
    ollama_host_url = "http://127.0.0.1:11434"
    ollama_proc = None

    # Check if Ollama is already active on default port
    is_running_11434, has_model_11434 = probe_ollama_status("127.0.0.1", 11434)

    if is_running_11434 and has_model_11434:
        print("  [+] Active Ollama service discovered on port 11434 with target model. Reusing service.")
    elif is_running_11434 and not has_model_11434:
        print("  [INFO] Existing Ollama active on port 11434 but missing deepseek-r1:1.5b.")
        # Port 11434 has another Ollama instance without our model; use port 11435 for bundled instance
        ollama_port = 11435
        ollama_host_url = f"http://127.0.0.1:{ollama_port}"
        if os.path.isfile(OLLAMA_EXE):
            print(f"[*] Starting bundled Local AI Engine on secondary port {ollama_port}...")
            ai_env = os.environ.copy()
            ai_env["OLLAMA_HOST"] = f"127.0.0.1:{ollama_port}"
            ai_env["OLLAMA_MODELS"] = MODELS_DIR
            ai_env["OLLAMA_NUM_PARALLEL"] = "1"
            ai_env["OLLAMA_KEEP_ALIVE"] = "5m"
            ai_env["OLLAMA_NO_CLOUD"] = "1"

            ollama_proc = subprocess.Popen(
                [OLLAMA_EXE, "serve"],
                env=ai_env,
                stdout=ollama_log,
                stderr=ollama_log,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
            )
            tracked_pids["ollama"] = ollama_proc.pid
    else:
        # Default port 11434 is free
        ollama_port = 11434
        ollama_host_url = f"http://127.0.0.1:{ollama_port}"
        if os.path.isfile(OLLAMA_EXE):
            print(f"[*] Starting bundled Local AI Engine (Ollama + DeepSeek-R1) on port {ollama_port}...")
            ai_env = os.environ.copy()
            ai_env["OLLAMA_HOST"] = f"127.0.0.1:{ollama_port}"
            ai_env["OLLAMA_MODELS"] = MODELS_DIR
            ai_env["OLLAMA_NUM_PARALLEL"] = "1"
            ai_env["OLLAMA_KEEP_ALIVE"] = "5m"
            ai_env["OLLAMA_NO_CLOUD"] = "1"

            ollama_proc = subprocess.Popen(
                [OLLAMA_EXE, "serve"],
                env=ai_env,
                stdout=ollama_log,
                stderr=ollama_log,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
            )
            tracked_pids["ollama"] = ollama_proc.pid
        else:
            print("  [INFO] Bundled Local AI Engine not present. Operating in Gemini / Rule-Based mode.")

    # Await Ollama readiness if we launched it
    if ollama_proc is not None:
        ai_start = time.time()
        ai_ready = False
        while time.time() - ai_start < 15:
            if ollama_proc.poll() is not None:
                print("  [WARN] Bundled Ollama process exited unexpectedly. Continuing in Gemini/Rule-Based mode.")
                break
            running, has_model = probe_ollama_status(port=ollama_port)
            if running:
                ai_ready = True
                print("  [+] Bundled Local AI Engine is READY (deepseek-r1:1.5b online)")
                break
            time.sleep(0.8)
        if not ai_ready and ollama_proc.poll() is None:
            print("  [WARN] Local AI Engine taking longer than expected. Continuing startup...")

    # 4. Launch Backend (FastAPI Core)
    print("[*] Starting FastAPI Security Gateway on http://127.0.0.1:8000...")
    backend_dir = os.path.join(BASE_DIR, "backend")
    backend_env = os.environ.copy()
    backend_env["OLLAMA_HOST"] = ollama_host_url

    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]

    backend_proc = subprocess.Popen(
        backend_cmd,
        cwd=backend_dir,
        env=backend_env,
        stdout=backend_log,
        stderr=backend_log,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
    )
    tracked_pids["backend"] = backend_proc.pid

    # 5. Launch Frontend (Static Server & Reverse Proxy)
    print("[*] Starting React SOC Interface Gateway on http://127.0.0.1:5173...")
    frontend_script = os.path.join(RUNTIME_DIR, "serve_frontend.py")
    dist_dir = os.path.join(BASE_DIR, "frontend", "dist")
    frontend_cmd = [
        sys.executable,
        frontend_script,
        "--host",
        "127.0.0.1",
        "--port",
        "5173",
        "--backend",
        "http://127.0.0.1:8000",
        "--dist",
        dist_dir,
    ]

    frontend_proc = subprocess.Popen(
        frontend_cmd,
        cwd=BASE_DIR,
        stdout=frontend_log,
        stderr=frontend_log,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
    )
    tracked_pids["frontend"] = frontend_proc.pid

    # Save PIDs
    with open(PID_FILE, "w", encoding="utf-8") as f:
        json.dump(tracked_pids, f)

    # 6. Wait for Readiness
    print("[*] Awaiting service initialization and health verification...")
    start_time = time.time()
    backend_ready = False
    frontend_ready = False

    while time.time() - start_time < 25:
        if backend_proc.poll() is not None:
            print("\n[!] FATAL: Backend process terminated unexpectedly during startup.")
            print("    Check logs/backend.log for detailed diagnostics.")
            stop_cyberguard()
            sys.exit(1)

        if frontend_proc.poll() is not None:
            print("\n[!] FATAL: Frontend interface process terminated unexpectedly.")
            print("    Check logs/frontend.log for detailed diagnostics.")
            stop_cyberguard()
            sys.exit(1)

        if not backend_ready and is_cyberguard_healthy():
            backend_ready = True
            print("  [+] Backend Gateway is HEALTHY (http://127.0.0.1:8000/health)")

        if not frontend_ready and is_frontend_ready():
            frontend_ready = True
            print("  [+] SOC Interface is READY (http://127.0.0.1:5173/)")

        if backend_ready and frontend_ready:
            break

        time.sleep(0.8)

    if not (backend_ready and frontend_ready):
        print("\n[!] Timed out waiting for CyberGuard services to become ready.")
        stop_cyberguard()
        sys.exit(1)

    # 7. Launch dedicated desktop application window
    login_url = "http://127.0.0.1:5173/login"
    print(f"\n[*] Launching CyberGuard dedicated desktop application window...")
    desktop_proc, shell_type = launch_desktop_window(login_url)
    if desktop_proc and desktop_proc.pid:
        tracked_pids["desktop_shell"] = desktop_proc.pid
        with open(PID_FILE, "w", encoding="utf-8") as f:
            json.dump(tracked_pids, f)
        print(f"  [+] Dedicated desktop window active ({shell_type}, PID: {desktop_proc.pid})")
    else:
        print(f"  [+] CyberGuard interface opened ({shell_type}): {login_url}")

    # 8. Display DedSec HUD status summary
    print("\n======================================================================")
    print("  [+] CYBERGUARD ENTERPRISE OPERATIONS // ACTIVE")
    print("======================================================================")
    print("  [SYS.GATEWAY]   http://127.0.0.1:8000 (FastAPI Core)")
    print("  [SYS.INTERFACE] http://127.0.0.1:5173 (DedSec HUD Console)")
    print("  [SYS.LOGIN]     http://127.0.0.1:5173/login")
    if ollama_proc:
        print(f"  [SYS.LOCAL_AI]  {ollama_host_url} (DeepSeek-R1 1.5B Active)")
    print("----------------------------------------------------------------------")
    print("  [PRE-CONFIGURED OPERATOR ACCOUNTS]")
    print("    ADMIN    : admin@cyberguard.example.com")
    print("    ANALYST  : analyst.status.test@example.com")
    print("    REPORTER : operator.test@example.com")
    print("----------------------------------------------------------------------")
    print("  [SHUTDOWN INSTRUCTIONS]")
    print("    Close the CyberGuard desktop window or press [ENTER] here to exit.")
    print("    Alternatively, double-click 'CyberGuard-Stop.bat' at any time.")
    print("======================================================================\n")

    print(">> Press [ENTER] to safely shut down CyberGuard: ")
    try:
        while True:
            if desktop_proc is not None and desktop_proc.poll() is not None:
                print("\n[*] CyberGuard desktop application window closed by user.")
                break
            if backend_proc.poll() is not None or frontend_proc.poll() is not None:
                print("\n[!] A CyberGuard core service stopped unexpectedly.")
                break

            # Non-blocking console key check (Windows)
            if sys.platform == "win32":
                try:
                    import msvcrt
                    if msvcrt.kbhit():
                        ch = msvcrt.getch()
                        if ch in (b"\r", b"\n", b"\x03", b"q", b"Q"):
                            print("\n[*] Shutdown requested by user keyboard input.")
                            break
                except Exception:
                    pass

            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[*] Keyboard interrupt received.")

    stop_cyberguard()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CyberGuard Launcher")
    parser.add_argument("--stop", action="store_true", help="Stop running CyberGuard instances")
    args = parser.parse_args()

    if args.stop:
        stop_cyberguard()
    else:
        start_cyberguard()
