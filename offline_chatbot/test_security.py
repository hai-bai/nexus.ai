"""Regression tests for the owner access boundary and credential handling."""
import base64
import http.client
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from offline_chatbot.app import create_server
from offline_chatbot.backends import _public_connection, _DenyRedirect
from offline_chatbot.storage import OfflineStore


class SecurityTests(unittest.TestCase):
    def test_owner_gate_precedes_route_and_sync(self):
        password = "synthetic-owner-password-at-least-32"
        auth = "Basic " + base64.b64encode(("owner:" + password).encode()).decode()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"NEXUS_OWNER_PASSWORD": password}):
            server, ctx = create_server(port=0, db_path=str(Path(tmp) / "test.db"))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            def status(method, path, **headers):
                conn = http.client.HTTPConnection("127.0.0.1", server.server_port)
                try:
                    conn.request(method, path, headers=headers)
                    return conn.getresponse().status
                finally:
                    conn.close()
            try:
                for method, path in (("GET", "/api/vault/export"), ("POST", "/api/vault/turso-sync"),
                                     ("PATCH", "/api/settings"), ("DELETE", "/api/projects/test")):
                    self.assertEqual(status(method, path, **{"X-Nexus-Workspace": "default"}), 401)
                self.assertEqual(status("GET", "/api/settings", Authorization=auth), 200)
                self.assertEqual(status("POST", "/api/conversations/clear", Authorization=auth), 403)
                self.assertEqual(status("POST", "/api/conversations/clear", Authorization=auth,
                                        Origin="null", **{"Content-Type": "application/json"}), 403)
                with patch.dict(os.environ, {"NEXUS_OWNER_PASSWORD": ""}):
                    self.assertEqual(status("GET", "/api/settings", Authorization=auth), 503)
                with patch("offline_chatbot.app.time.monotonic", return_value=100):
                    for _ in range(30):
                        self.assertEqual(status("GET", "/api/settings", Authorization="invalid"), 401)
                    self.assertEqual(status("GET", "/api/settings", Authorization=auth), 429)
                with patch("offline_chatbot.app.time.monotonic", return_value=161):
                    self.assertEqual(status("GET", "/api/settings", Authorization=auth), 200)
            finally:
                server.shutdown()
                thread.join()
                server.server_close()
                ctx.store.close()

    def test_provider_secrets_are_volatile(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "store.db"
            store = OfflineStore(path)
            provider = store.create_provider(name="example", provider_type="custom-api",
                                             base_url="https://example.org", api_key="synthetic")
            self.assertTrue(provider["has_api_key"])
            self.assertEqual(store._conn.execute("SELECT api_key FROM providers").fetchone()[0], "")
            store.close()
            store = OfflineStore(path)
            try:
                self.assertFalse(store.list_providers()[0]["has_api_key"])
            finally:
                store.close()

    def test_transport_blocks_private_resolution_and_redirects(self):
        import socket
        with patch("socket.getaddrinfo", return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ]), patch("socket.socket") as connect:
            with self.assertRaises(OSError):
                _public_connection(("example.org", 443), 2, None)
            connect.assert_not_called()
        with self.assertRaises(ValueError):
            _DenyRedirect().redirect_request(None, None, 302, "", {}, "https://example.org")

    def test_turso_only_contacts_the_configured_tls_endpoint(self):
        from offline_chatbot.turso_sync import _turso_pipeline, TursoSyncError
        with patch.dict(os.environ, {"TURSO_AUTH_TOKEN": "synthetic"}), patch(
            "offline_chatbot.turso_sync.HTTPSConnection"
        ) as connect:
            for url in ("http://example.org", "https://user@example.org", "https://example.org/?key=x"):
                with patch.dict(os.environ, {"TURSO_DATABASE_URL": url}), self.assertRaises(TursoSyncError):
                    _turso_pipeline([])
            connect.assert_not_called()
            for status in (301, 302, 303, 307, 308):
                connect.reset_mock()
                response = connect.return_value.getresponse.return_value.__enter__.return_value
                response.status = status
                with patch.dict(os.environ, {"TURSO_DATABASE_URL": "libsql://example.org"}), self.assertRaises(TursoSyncError):
                    _turso_pipeline([])
                connect.assert_called_once_with("example.org", None, timeout=6.0)
                self.assertEqual(connect.return_value.request.call_count, 1)
                response.read.assert_not_called()

    def test_cloud_run_saved_providers_cannot_select_loopback(self):
        from offline_chatbot.backends import create_provider_backend
        with patch.dict(os.environ, {"CLOUD_RUN": "1", "VERCEL": ""}), self.assertRaises(ValueError):
            create_provider_backend({"provider_type": "ollama", "base_url": "http://localhost:11434"})

    def test_connections_are_bounded_and_capacity_recovers(self):
        import socket
        from offline_chatbot.app import WorkspaceHTTPServer
        with patch.object(WorkspaceHTTPServer, "max_connections", 1):
            server, ctx = create_server(port=0, db_path=":memory:")
        server.read_deadline = 0.5
        accepted = threading.Event()
        original = server.process_request_thread
        def process(*args):
            accepted.set()
            original(*args)
        server.process_request_thread = process
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            addr = server.server_address
            with socket.create_connection(addr, timeout=3) as idle:
                self.assertTrue(accepted.wait(2))
                with socket.create_connection(addr, timeout=2) as extra:
                    self.assertEqual(extra.recv(1), b"")
                self.assertEqual(idle.recv(1), b"")
            # Worker slots are released after socket shutdown.
            self.assertTrue(server._slots.acquire(timeout=2))
            server._slots.release()
            conn = http.client.HTTPConnection(*addr, timeout=2)
            try:
                with patch.dict(os.environ, {"NEXUS_OWNER_PASSWORD": "s" * 32}):
                    conn.request("GET", "/api/settings")
                    self.assertEqual(conn.getresponse().status, 401)
            finally:
                conn.close()
        finally:
            server.shutdown()
            t.join()
            server.server_close()
            ctx.store.close()
