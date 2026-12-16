"""
Test CyberGuard Portable Frontend Gateway Serving & Reverse Proxy
Verifies that runtime/serve_frontend.py correctly serves the promoted
production frontend dist and handles SPA routing and API proxying.
"""

import os
import sys
import threading
import time
import urllib.request
import urllib.error
import pytest
from http.server import HTTPServer

# Add runtime directory to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNTIME_DIR = os.path.join(BASE_DIR, "runtime")
FRONTEND_DIST = os.path.join(BASE_DIR, "frontend", "dist")

if RUNTIME_DIR not in sys.path:
    sys.path.insert(0, RUNTIME_DIR)

from serve_frontend import CyberGuardHandler


class MockBackendHandler(CyberGuardHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            resp = b'{"status":"healthy","database":"connected","version":"1.1.0"}'
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture(scope="module")
def gateway_server():
    # Start mock backend on 127.0.0.1:18000
    mock_backend = HTTPServer(("127.0.0.1", 18000), MockBackendHandler)
    mock_thread = threading.Thread(target=mock_backend.serve_forever, daemon=True)
    mock_thread.start()

    # Configure CyberGuardHandler
    class TestGatewayHandler(CyberGuardHandler):
        dist_dir = FRONTEND_DIST
        backend_url = "http://127.0.0.1:18000"

    gateway = HTTPServer(("127.0.0.1", 15173), TestGatewayHandler)
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()

    time.sleep(0.3)
    yield "http://127.0.0.1:15173"

    gateway.shutdown()
    mock_backend.shutdown()


def test_gateway_serves_index_html(gateway_server):
    req = urllib.request.Request(f"{gateway_server}/")
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        assert "text/html" in resp.headers.get("Content-Type")
        body = resp.read().decode("utf-8")
        assert "CyberGuard // Enterprise Security Operations" in body
        assert '<div id="root">' in body


def test_gateway_serves_js_asset_with_correct_mime(gateway_server):
    # Find js file in dist/assets
    assets_dir = os.path.join(FRONTEND_DIST, "assets")
    js_files = [f for f in os.listdir(assets_dir) if f.endswith(".js")]
    assert len(js_files) > 0, "No JS files found in production assets directory"
    js_filename = js_files[0]

    req = urllib.request.Request(f"{gateway_server}/assets/{js_filename}")
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        assert "application/javascript" in resp.headers.get("Content-Type")
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        content = resp.read()
        assert len(content) > 1000


def test_gateway_serves_css_asset_with_correct_mime(gateway_server):
    # Find css file in dist/assets
    assets_dir = os.path.join(FRONTEND_DIST, "assets")
    css_files = [f for f in os.listdir(assets_dir) if f.endswith(".css")]
    assert len(css_files) > 0, "No CSS files found in production assets directory"
    css_filename = css_files[0]

    req = urllib.request.Request(f"{gateway_server}/assets/{css_filename}")
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        assert "text/css" in resp.headers.get("Content-Type")
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"


def test_gateway_spa_fallback_routes(gateway_server):
    # Route that doesn't exist as static file should fall back to index.html with 200
    for spa_path in ["/incidents", "/archive", "/audit-logs", "/settings", "/login"]:
        req = urllib.request.Request(f"{gateway_server}{spa_path}")
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            assert "text/html" in resp.headers.get("Content-Type")
            body = resp.read().decode("utf-8")
            assert '<div id="root">' in body


def test_gateway_proxies_api_request(gateway_server):
    # /api/health should proxy to mock backend http://127.0.0.1:18000/health
    req = urllib.request.Request(f"{gateway_server}/api/health")
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        assert "application/json" in resp.headers.get("Content-Type")
        body = resp.read().decode("utf-8")
        assert '"status":"healthy"' in body
        assert '"version":"1.1.0"' in body
