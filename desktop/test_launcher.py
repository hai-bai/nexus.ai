"""Exercise passwordless desktop access without weakening the workspace boundary."""

import base64
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch

from offline_chatbot.app import create_server


class LauncherTests(unittest.TestCase):
    def test_automatic_access_rejects_remote_or_hosted_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for options in ({"host": "0.0.0.0"}, {"host": "localhost"}, {"strict_offline": False}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    create_server(db_path=":memory:", knowledge_folder=folder, desktop_passwordless=True, **options)
            with patch.dict(os.environ, {"CLOUD_RUN": "1"}), self.assertRaises(ValueError):
                create_server(db_path=":memory:", knowledge_folder=folder, desktop_passwordless=True)
            with self.assertRaises(ValueError):
                create_server(db_path=":memory:", desktop_passwordless=True)

    def test_local_workspace_access_and_folder_are_persistent(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            env = dict(os.environ)
            env.pop("VERCEL", None)
            env.pop("CLOUD_RUN", None)
            command = [sys.executable, "-B", str(root / "desktop/nexus_launcher.py"),
                       "--data-dir", str(data), "--no-browser"]
            previous_auth = None
            for run in range(2):
                proc = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
                try:
                    lines = [proc.stdout.readline().strip() for _ in range(4)]
                    url = urlsplit(lines[1].removeprefix("Open: "))
                    self.assertEqual(url.hostname, "127.0.0.1")
                    self.assertNotIn("Username:", " ".join(lines))
                    token = parse_qs(url.fragment)["nexus_token"][0]
                    self.assertGreaterEqual(len(token), 32)
                    auth = "Basic " + base64.b64encode(("owner:" + token).encode()).decode()
                    headers = {"Authorization": auth, "Content-Type": "application/json"}
                    def request(method, path, body=None, headers=None):
                        c = http.client.HTTPConnection("127.0.0.1", url.port, timeout=10)
                        try:
                            c.request(method, path, body, headers or {})
                            response = c.getresponse()
                            return response.status, dict(response.getheaders()), response.read()
                        finally:
                            c.close()
                    status, _, body = request("GET", "/")
                    self.assertEqual(status, 200)
                    self.assertIn(b"Nexus", body)
                    status, response_headers, _ = request("GET", "/api/knowledge-folder")
                    self.assertEqual(status, 401)
                    self.assertNotIn("WWW-Authenticate", response_headers)
                    self.assertEqual(request("GET", "/api/knowledge-folder", headers={"Host":"attacker.example"})[0], 403)
                    self.assertEqual(request("GET", "/api/knowledge-folder", headers={**headers, "Host":"attacker.example"})[0], 403)
                    self.assertEqual(request("GET", "/", headers={"Host":"attacker.example"})[0], 403)
                    self.assertEqual(request("POST", "/api/knowledge-folder/refresh", "{}",
                                             {**headers, "Origin": "https://attacker.example"})[0], 403)
                    if previous_auth:
                        self.assertEqual(request("GET", "/api/knowledge-folder", headers={"Authorization": previous_auth})[0], 401)
                    status, _, body = request("GET", "/api/knowledge-folder", headers=headers)
                    self.assertEqual(status, 200)
                    self.assertTrue(json.loads(body)["enabled"])
                    if run == 0:
                        (data / "Knowledge" / "example.txt").write_text("murmuration", encoding="utf-8")
                        status, _, body = request("POST", "/api/knowledge-folder/refresh", "{}", headers)
                        self.assertEqual(status, 200)
                        self.assertEqual(json.loads(body)["indexed"], 1)
                    else:
                        status, _, body = request("GET", "/api/documents?global_only=1", headers=headers)
                        self.assertEqual(status, 200)
                        self.assertEqual(json.loads(body)["documents"][0]["filename"], "example.txt")
                    previous_auth = auth
                finally:
                    proc.terminate()
                    proc.wait(timeout=10)
                    proc.stdout.close()
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
