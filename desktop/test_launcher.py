"""Exercise local launcher isolation and persistence without an AI provider."""

import base64
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class LauncherTests(unittest.TestCase):
    def test_local_workspace_login_and_folder_are_persistent(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            env = dict(os.environ)
            env.pop("VERCEL", None)
            env.pop("CLOUD_RUN", None)
            command = [sys.executable, "-B", str(root / "desktop/nexus_launcher.py"),
                       "--data-dir", str(data), "--no-browser"]
            for run in range(2):
                proc = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
                try:
                    lines = [proc.stdout.readline().strip() for _ in range(6)]
                    self.assertTrue(lines[1].startswith("Open: http://127.0.0.1:"))
                    self.assertEqual(lines[2], "Username: owner")
                    password = lines[3].split(": ", 1)[1]
                    port = int(lines[1].split(":")[-1].rstrip("/"))
                    auth = "Basic " + base64.b64encode(("owner:" + password).encode()).decode()
                    headers = {"Authorization": auth, "Content-Type": "application/json"}
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                    try:
                        c.request("GET", "/api/knowledge-folder", headers=headers)
                        response = c.getresponse()
                        self.assertEqual(response.status, 200)
                        self.assertTrue(json.loads(response.read())["enabled"])
                        if run == 0:
                            (data / "Knowledge" / "example.txt").write_text("murmuration", encoding="utf-8")
                            c.request("POST", "/api/knowledge-folder/refresh", "{}", headers)
                            response = c.getresponse()
                            self.assertEqual(response.status, 200)
                            self.assertEqual(json.loads(response.read())["indexed"], 1)
                        else:
                            c.request("GET", "/api/documents?global_only=1", headers=headers)
                            response = c.getresponse()
                            self.assertEqual(response.status, 200)
                            self.assertEqual(json.loads(response.read())["documents"][0]["filename"], "example.txt")
                    finally:
                        c.close()
                finally:
                    proc.terminate()
                    proc.wait(timeout=10)
                    proc.stdout.close()
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
