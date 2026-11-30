"""Cover the local Knowledge Folder, including the existing upload boundary."""

import base64
import http.client
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

from offline_chatbot.app import create_server
from offline_chatbot.backends import BackendError
from offline_chatbot.knowledge import KnowledgeFolder
from offline_chatbot.storage import OfflineStore


class KnowledgeFolderTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.library = self.root / "library"
        self.library.mkdir()
        self.db = self.root / "work.db"

    def test_refresh_persists_and_replaces_index_and_prunes_removed_files(self):
        source = self.library / "notes.md"
        source.write_text("Albatross launch notes", encoding="utf-8")
        (self.library / ".hidden.txt").write_text("Ignore me", encoding="utf-8")
        outside = self.root / "outside.txt"
        outside.write_text("Avocet private notes", encoding="utf-8")
        try:
            (self.library / "link.txt").symlink_to(outside)
        except (OSError, NotImplementedError):
            pass
        store = OfflineStore(self.db)
        try:
            folder = KnowledgeFolder(self.library, store)
            self.assertEqual(folder.refresh()["indexed"], 1)
            original = store.search_documents("Albatross")[0].document_id
            self.assertFalse(store.search_documents("Avocet"))
            self.assertEqual(store.clear_global_documents(), 0)
            self.assertEqual(store.export_vault()["conversations"], [])
        finally:
            store.close()

        store = OfflineStore(self.db)
        try:
            folder = KnowledgeFolder(self.library, store)
            self.assertEqual(folder.refresh()["unchanged"], 1)
            source.write_text("Cormorant updated launch notes", encoding="utf-8")
            self.assertEqual(folder.refresh()["indexed"], 1)
            self.assertFalse(store.search_documents("Albatross"))
            self.assertEqual(store.search_documents("Cormorant")[0].document_id, original)
            conv = store.create_conversation(title="Backup check")
            self.assertEqual(store.export_vault()["conversations"][0]["documents"], [])
            store.index_document("normal.txt", "Dunlin attachment", conversation_id=conv["id"])
            source.unlink()
            self.assertEqual(folder.refresh()["removed"], 1)
            self.assertFalse(store.search_documents("Cormorant"))
            self.assertTrue(store.search_documents("Dunlin", conversation_id=conv["id"]))
        finally:
            store.close()

    def test_http_import_preserves_original_and_owner_and_cloud_boundaries(self):
        password = "synthetic-knowledge-owner-password-32"
        self.enterContext(patch.dict(os.environ, {"NEXUS_OWNER_PASSWORD": password}, clear=True))
        server, ctx = create_server(port=0, db_path=str(self.db), knowledge_folder=self.library)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        auth = "Basic " + base64.b64encode(("owner:" + password).encode()).decode()

        def request(method, route, body=None, *, owner=True):
            c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            headers = {"Content-Type": "application/json"}
            if owner:
                headers["Authorization"] = auth
            try:
                c.request(method, route, json.dumps(body) if body is not None else None, headers)
                res = c.getresponse()
                raw = res.read()
                return res.status, json.loads(raw) if raw else None
            finally:
                c.close()

        try:
            self.assertEqual(request("POST", "/api/knowledge-folder/refresh", {}, owner=False)[0], 401)
            path = "/api/knowledge-folder/files"
            payload = {"filename": "guide.txt", "file_base64": base64.b64encode(b"Lapwing migrated").decode()}
            code, result = request("POST", path, payload)
            self.assertEqual(code, 201)
            self.assertEqual((self.library / "guide.txt").read_bytes(), b"Lapwing migrated")
            self.assertEqual(request("POST", path, {**payload, "file_base64": "Y2hhbmdlZA=="})[0], 400)
            self.assertEqual((self.library / "guide.txt").read_bytes(), b"Lapwing migrated")
            self.assertEqual(request("POST", path, {**payload, "filename": "../outside.txt"})[0], 400)
            self.assertFalse((self.root / "outside.txt").exists())
            doc_id = result["document"]["id"]
            self.assertEqual(request("DELETE", "/api/documents/" + doc_id)[0], 409)
            self.assertEqual(request("POST", "/api/vault/turso-sync", {})[0], 403)
            self.assertTrue(ctx.store.search_documents("Lapwing"))
            self.assertEqual(request("POST", "/api/documents", {"filename": "manual.txt", "content": "Kestrel note"})[0], 201)
            provider = ctx.store.create_provider(name="Cloud fixture", provider_type="openai",
                                                 base_url="https://example.com", models=["test"])
            with self.assertRaises(BackendError):
                ctx.engine.resolve_target(f"provider:{provider['id']}::test")
            self.assertTrue(ctx.engine.resolve_target("test-local")[3])
        finally:
            server.shutdown()
            worker.join()
            server.server_close()
            ctx.store.close()

    @unittest.skipUnless(shutil.which("pdftotext"), "Poppler is required for PDF ingestion")
    def test_direct_disk_pdf_can_exceed_the_http_request_limit(self):
        stream = b"BT /F1 12 Tf 30 200 Td (Oystercatcher in large PDF) Tj ET"
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        ]
        with (self.library / "large.pdf").open("wb") as pdf:
            pdf.write(b"%PDF-1.4\n")
            for _ in range(26 * 1024):
                pdf.write(b"%" + b"x" * 1022 + b"\n")
            offsets = []
            for i, obj in enumerate(objects, 1):
                offsets.append(pdf.tell())
                pdf.write(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
            xref = pdf.tell()
            pdf.write(b"xref\n0 6\n0000000000 65535 f \n")
            for offset in offsets:
                pdf.write(f"{offset:010d} 00000 n \n".encode())
            pdf.write(f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
        store = OfflineStore(self.db)
        try:
            self.assertEqual(KnowledgeFolder(self.library, store).refresh()["indexed"], 1)
            self.assertTrue(store.search_documents("Oystercatcher"))
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
