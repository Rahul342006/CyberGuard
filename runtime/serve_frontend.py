#!/usr/bin/env python3
"""
CyberGuard Portable - Frontend Static Server & API Reverse Proxy
Zero-dependency: Uses only Python standard library.
Serves pre-built React/Vite production assets and proxies /api requests to FastAPI backend.
Never logs secrets, tokens, or user passwords.
"""

import argparse
import mimetypes
import os
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer


MIME_OVERRIDES = {
    ".js": "application/javascript",
    ".mjs": "application/javascript",
    ".css": "text/css",
    ".html": "text/html",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
}


class CyberGuardHandler(BaseHTTPRequestHandler):
    dist_dir: str = ""
    backend_url: str = "http://127.0.0.1:8000"
    server_version = "CyberGuard-Gateway/1.0"
    sys_version = ""

    def log_message(self, format, *args):
        # Redacted logging: record status codes without exposing headers or tokens
        if args and str(args[0]).startswith("5"):
            sys.stderr.write(f"[GATEWAY ERROR] {self.address_string()} - {format % args}\n")

    def do_proxy(self):
        """Proxy /api requests to backend, stripping /api prefix."""
        sub_path = self.path[4:] if self.path.startswith("/api") else self.path
        if not sub_path.startswith("/"):
            sub_path = "/" + sub_path
        target_url = f"{self.backend_url}{sub_path}"

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else None

        # For state-modifying requests without a body, send empty bytes so Content-Length: 0 is present
        if body is None and self.command in ("POST", "PUT", "PATCH"):
            body = b""

        req_headers = {}
        for key, val in self.headers.items():
            if key.lower() not in ("host", "connection", "transfer-encoding"):
                req_headers[key] = val

        req = urllib.request.Request(
            target_url,
            data=body,
            headers=req_headers,
            method=self.command,
        )

        try:
            with urllib.request.urlopen(req) as resp:
                resp_data = resp.read()
                self.send_response(resp.status)
                for h_key, h_val in resp.getheaders():
                    if h_key.lower() not in (
                        "transfer-encoding",
                        "connection",
                        "server",
                        "content-length",
                        "content-encoding",
                    ):
                        self.send_header(h_key, h_val)
                self.send_header("Content-Length", str(len(resp_data)))
                self.send_header("Server", self.server_version)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(resp_data)
        except urllib.error.HTTPError as e:
            err_data = e.read()
            self.send_response(e.code)
            for h_key, h_val in e.headers.items():
                if h_key.lower() not in (
                    "transfer-encoding",
                    "connection",
                    "server",
                    "content-length",
                    "content-encoding",
                ):
                    self.send_header(h_key, h_val)
            self.send_header("Content-Length", str(len(err_data)))
            self.send_header("Server", self.server_version)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(err_data)
        except Exception:
            err_msg = b'{"detail":"Security Gateway Error: Backend is initializing or unreachable."}'
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_msg)))
            self.send_header("Server", self.server_version)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(err_msg)

    def do_static(self):
        """Serve static files or fall back to index.html for SPA routes."""
        clean_path = self.path.split("?")[0].lstrip("/")
        file_path = os.path.join(self.dist_dir, clean_path)

        if os.path.isfile(file_path):
            target_file = file_path
        else:
            # SPA Fallback for client-side routing (/login, /archive, /incidents/:id, etc.)
            target_file = os.path.join(self.dist_dir, "index.html")

        if not os.path.isfile(target_file):
            self.send_response(404)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b"Frontend production build not found.")
            return

        _, ext = os.path.splitext(target_file)
        mime_type = MIME_OVERRIDES.get(ext.lower())
        if not mime_type:
            mime_type, _ = mimetypes.guess_type(target_file)
        if not mime_type:
            mime_type = "application/octet-stream"

        try:
            file_size = os.path.getsize(target_file)
            self.send_response(200)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", str(file_size))
            self.send_header("X-Content-Type-Options", "nosniff")
            if target_file.endswith(".html") or clean_path == "" or not os.path.isfile(file_path):
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Expires", "0")
            elif f"{os.sep}assets{os.sep}" in target_file or "/assets/" in target_file or "assets" in clean_path.split("/"):
                self.send_header("Cache-Control", "public, max-age=31536000, immutable")
            self.send_header("Server", self.server_version)
            self.end_headers()

            if self.command != "HEAD":
                with open(target_file, "rb") as f:
                    self.wfile.write(f.read())
        except Exception:
            self.send_response(500)
            self.end_headers()

    def do_GET(self):
        if self.path.startswith("/api"):
            self.do_proxy()
        else:
            self.do_static()

    def do_HEAD(self):
        if self.path.startswith("/api"):
            self.do_proxy()
        else:
            self.do_static()

    def do_POST(self):
        if self.path.startswith("/api"):
            self.do_proxy()
        else:
            self.send_response(405)
            self.end_headers()

    def do_PATCH(self):
        if self.path.startswith("/api"):
            self.do_proxy()
        else:
            self.send_response(405)
            self.end_headers()

    def do_PUT(self):
        if self.path.startswith("/api"):
            self.do_proxy()
        else:
            self.send_response(405)
            self.end_headers()

    def do_DELETE(self):
        if self.path.startswith("/api"):
            self.do_proxy()
        else:
            self.send_response(405)
            self.end_headers()

    def do_OPTIONS(self):
        if self.path.startswith("/api"):
            self.do_proxy()
        else:
            self.send_response(200)
            self.send_header("Allow", "GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS")
            self.end_headers()


def run():
    parser = argparse.ArgumentParser(description="CyberGuard Frontend Static & Proxy Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=5173, help="Port to listen on")
    parser.add_argument("--backend", default="http://127.0.0.1:8000", help="Backend base URL")
    parser.add_argument("--dist", default="", help="Path to frontend dist directory")
    args = parser.parse_args()

    dist_path = os.path.abspath(args.dist)
    CyberGuardHandler.dist_dir = dist_path
    CyberGuardHandler.backend_url = args.backend

    server_address = (args.host, args.port)
    httpd = HTTPServer(server_address, CyberGuardHandler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.server_close()


if __name__ == "__main__":
    run()
