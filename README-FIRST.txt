======================================================================
CYBERGUARD ENTERPRISE OPERATIONS (SOC) // PORTABLE EDITION
OPERATOR MANUAL & QUICKSTART GUIDE
======================================================================

Welcome to CyberGuard Enterprise Operations, an enterprise-grade Security
Operations Center (SOC) incident response and triage platform.

This distribution is 100% self-contained and pre-configured. You can run
it immediately on any modern 64-bit Windows 10 or Windows 11 PC.
No technical setup, no command prompt, and no manual package installations
are required.

----------------------------------------------------------------------
1. HOW TO GET STARTED (ONE-CLICK LAUNCH)
----------------------------------------------------------------------
1. Extract the downloaded "CyberGuard-Portable.zip" archive into any normal
   writable folder on your PC, such as your Desktop or Documents folder.
   (e.g., C:\Users\<YourName>\Desktop\CyberGuard-Portable)
   Paths containing spaces are fully supported.

2. Double-click the primary application launcher:
      CyberGuard.bat

3. The SOC launcher will automatically initialize:
   - Starts bundled Local AI engine (Ollama + DeepSeek-R1 1.5B).
   - Starts FastAPI backend gateway (port 8000).
   - Starts React SOC interface gateway (port 5173).

4. Once services pass health verification (typically 4 to 8 seconds),
   CyberGuard will automatically open in its dedicated Windows desktop
   application window (with zero browser tabs, zero address bar, and
   full desktop window controls).

5. To open CyberGuard:
   Always double-click "CyberGuard.bat". This is the single, supported launcher.

----------------------------------------------------------------------
2. ZERO DEPENDENCY REQUIREMENTS
----------------------------------------------------------------------
- Operating System : Windows 10 or Windows 11 (64-bit).
- Web Browser      : NOT REQUIRED (Dedicated desktop runtime bundled in desktop-shell/).
- Python           : NOT REQUIRED (Relocatable runtime bundled in runtime/python).
- Node.js / npm    : NOT REQUIRED (Production bundle & desktop shell pre-compiled).
- Database Server  : NOT REQUIRED (SQLite engine embedded).
- Local AI / Ollama: NOT REQUIRED (Standalone Ollama runner & DeepSeek-R1 bundled in local-ai/).
- Administrator    : NOT REQUIRED (Runs entirely in user space).

----------------------------------------------------------------------
3. PRE-CONFIGURED OPERATOR ACCOUNTS
----------------------------------------------------------------------
The bundled portable database is pre-populated with operator accounts for
all three security tiers:

A. ADMINISTRATOR ROLE (Full System Authority & Audit Log Console)
   Email    : admin@cyberguard.example.com
   Password : SecureAdmin2026!
   Access   : System configuration, incident investigation, AI threat triage,
              remediation action approval, evidence vault, incident archive/restore,
              and immutable administrative audit log.

B. ANALYST ROLE (Incident Response & Forensic Investigation)
   Email    : analyst.status.test@example.com
   Password : SecureVerification2026!
   Access   : Active incident stream, workspace investigation, AI triage,
              response mitigation approval, evidence vault, status progression,
              and archive vault.

C. REPORTER ROLE (Incident Ingestion & Evidence Submission)
   Email    : operator.test@example.com
   Password : SecureVerification2026!
   Access   : Reporting new security incidents, tracking own submissions,
              and uploading forensic evidence to own cases.

----------------------------------------------------------------------
4. DUAL-PROVIDER AI TRIAGE & RAG ASSISTANT
----------------------------------------------------------------------
CyberGuard features a dual-provider AI pipeline:
- BUNDLED LOCAL DEEPSEEK-R1 (1.5B):
  Runs completely offline from the bundled `local-ai` directory.
  Provides technical cybersecurity playbooks and reasoning traces without
  sending data to the cloud.
- GOOGLE GEMINI (OPTIONAL CLOUD AI):
  To enable Google Gemini, edit `backend\.env` and set:
     GEMINI_API_KEY=your_gemini_api_key_here
- AUTOMATIC FALLBACK:
  If Gemini is unconfigured or offline, CyberGuard automatically queries
  the bundled DeepSeek-R1 model with identical context.
  If both AI engines are unavailable, CyberGuard uses its deterministic
  Rule-Based Fallback Engine and preserves verified citations.

----------------------------------------------------------------------
5. HARDWARE RECOMMENDATIONS (8 GB RAM PC)
----------------------------------------------------------------------
- CyberGuard is verified to run smoothly on an Intel Core i5 12th-Gen
  laptop with 8 GB RAM.
- DeepSeek-R1 (1.5B) executes on CPU threads using optimized AVX2 kernels.
- Memory Advice: Windows 10/11 uses ~3.5-4 GB RAM by default. CyberGuard and
  the bundled AI use ~1.8-2.2 GB RAM. For best response times, close heavy
  background applications (such as Microsoft Teams or dozens of browser tabs)
  while running intensive incident triage.

----------------------------------------------------------------------
6. HOW TO SHUT DOWN CYBERGUARD SAFELY
----------------------------------------------------------------------
To stop CyberGuard without leaving orphaned background processes:
- Method 1: Use the application window's close button (click [X] in the top right).
- Method 2: Double-click "CyberGuard-Stop.bat" in this application folder.
- Method 3: Press [ENTER] in the CyberGuard terminal launcher console.

All methods safely terminate ONLY the background processes started by
this application, keeping your database and forensic files intact.

----------------------------------------------------------------------
7. LOCAL DATA PERSISTENCE & STORAGE
----------------------------------------------------------------------
All application data is stored locally within this folder:
- Database        : backend\cyberguard.db (SQLite database)
- Evidence Vault  : backend\evidence_storage\ (Forensic file vault)
- Knowledge Index : backend\knowledge\retrieval_index.db (Playbook search)
- Configuration   : backend\.env (Backend settings)
- Diagnostic Logs : logs\launcher.log, logs\backend.log, logs\ollama.log
======================================================================
