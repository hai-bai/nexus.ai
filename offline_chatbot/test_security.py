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
