"""Comprehensive unit & local HTTP integration tests for offline_chatbot."""

from __future__ import annotations

import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from offline_chatbot.app import create_server, run_python_sandbox
from offline_chatbot.backends import (
    MODE_PRESETS,
    NEXUS_SYSTEM_PROMPT,
    OllamaBackend,
    OpenAICompatBackend,
    _is_safe_public_url,
    auto_route_model,
    build_anti_hallucination_block,
    classify_model_tier,
    ensure_loopback_url,
    parse_model_ref,
    render_nexus_prompt,
    sampling_profile_for,
)
from offline_chatbot.cli import handle_cli_command
from offline_chatbot.engine import ChatEngine, _should_attach_overview_docs
from offline_chatbot.storage import OfflineStore, _sanitize_fts_query, chunk_text, sanitize_filename


class _MockOllamaServer:
    """In-process loopback mock of Ollama's /api/tags and /api/chat endpoints."""

    def __init__(self) -> None:
        self.received_payloads: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/tags":
                    body = json.dumps({"models": [{"name": "gemma4:e4b"}]}).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if self.path == "/api/chat":
                    length = int(self.headers.get("Content-Length") or 0)
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    outer.received_payloads.append(payload)

                    lines = [
                        json.dumps({"message": {"thinking": "Checking context."}, "done": False}),
                        json.dumps({"message": {"content": "Hello "}, "done": False}),
                        json.dumps({"message": {"content": "from offline Ollama!"}, "done": False}),
                        json.dumps(
                            {
                                "message": {"content": ""},
                                "done": True,
                                "prompt_eval_count": 42,
                                "eval_count": 12,
                            }
                        ),
                    ]
                    body = ("\n".join(lines) + "\n").encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_MockOllamaServer":
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._server.shutdown()
        self._server.server_close()


class _MockOpenAIServer:
    """In-process loopback mock of an OpenAI-compatible / OpenRouter / HF server."""

    def __init__(self) -> None:
        self.auth_headers: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    outer.auth_headers.append(self.headers.get("Authorization") or "")
                    body = json.dumps({"data": [{"id": "qwen3-local"}]}).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                if self.path == "/v1/chat/completions":
                    outer.auth_headers.append(self.headers.get("Authorization") or "")
                    length = int(self.headers.get("Content-Length") or 0)
                    _ = self.rfile.read(length)
                    frames = [
                        f"data: {json.dumps({'choices': [{'delta': {'content': 'Local '}}]})}\n\n",
                        f"data: {json.dumps({'choices': [{'delta': {'content': 'SSE OK'}}]})}\n\n",
                        "data: [DONE]\n\n",
                    ]
                    body = "".join(frames).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_MockOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._server.shutdown()
        self._server.server_close()


class OfflineChatbotTests(unittest.TestCase):
    def test_nexus_is_default_preset_and_dynamic_modes(self) -> None:
        self.assertIn("nexus", MODE_PRESETS)
        self.assertIn("Security Rules", NEXUS_SYSTEM_PROMPT)
        self.assertIn("Localhost-PC", NEXUS_SYSTEM_PROMPT)
        self.assertIn("**Hardware:**", NEXUS_SYSTEM_PROMPT)
        self.assertIn("**bold text**", NEXUS_SYSTEM_PROMPT)
        self.assertNotIn("n8n", NEXUS_SYSTEM_PROMPT.lower())
        self.assertIn("VERIFICATION MODE: OFF (Casual)", NEXUS_SYSTEM_PROMPT)
        self.assertIn("SOURCE HANDLING: OFF", NEXUS_SYSTEM_PROMPT)
        strict_prompt = render_nexus_prompt(verification_mode=True, source_mode=True)
        self.assertIn("VERIFICATION MODE: ON (Strict)", strict_prompt)
        self.assertIn("SOURCE HANDLING: ON", strict_prompt)
        store = OfflineStore(":memory:")
        try:
            conv = store.create_conversation()
            self.assertEqual(conv["mode"], "nexus")
            self.assertEqual(conv["verification_mode"], 0)
            self.assertEqual(conv["source_mode"], 0)
        finally:
            store.close()

    def test_legacy_db_schema_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'nexus',
                    model TEXT NOT NULL DEFAULT '',
                    system_prompt TEXT NOT NULL DEFAULT '',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    thinking TEXT NOT NULL DEFAULT '',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.close()

            store = OfflineStore(db_path)
            try:
                conv = store.create_conversation(verification_mode=True, source_mode=True)
                self.assertEqual(conv["verification_mode"], 1)
                self.assertEqual(conv["source_mode"], 1)
                msg = store.add_message(
                    conv["id"],
                    "user",
                    "Look at this",
                    images=[{"mime_type": "image/png", "data": "AAAA"}],
                )
                self.assertEqual(len(msg["images"]), 1)
            finally:
                store.close()

    def test_strict_offline_guard_and_security_filters(self) -> None:
        self.assertEqual(ensure_loopback_url("http://127.0.0.1:11434/"), "http://127.0.0.1:11434")
        self.assertEqual(ensure_loopback_url("http://localhost:8080/v1"), "http://localhost:8080/v1")
        with self.assertRaises(ValueError):
            ensure_loopback_url("https://api.example.com/v1", strict_offline=True)
        self.assertEqual(
            ensure_loopback_url("https://api.example.com/v1", strict_offline=False),
            "https://api.example.com/v1",
        )
        # SSRF metadata endpoints blocked even when strict_offline=False
        with self.assertRaises(ValueError):
            ensure_loopback_url("http://169.254.169.254/latest/meta-data", strict_offline=False)
        with self.assertRaises(ValueError):
            ensure_loopback_url("http://metadata.google.internal/computeMetadata", strict_offline=False)

        # Path traversal & sensitive files rejected
        self.assertEqual(sanitize_filename("docs/report.pdf"), "report.pdf")
        for bad_name in ("../.env", "../../etc/passwd", ".env", "id_rsa", "server.key"):
            with self.assertRaises(ValueError):
                sanitize_filename(bad_name)

    def test_storage_conversations_fts5_and_export(self) -> None:
        store = OfflineStore(":memory:")
        try:
            c1 = store.create_conversation(title="Architecture Notes", mode="professional")
            c2 = store.create_conversation(title="Dinner Ideas", mode="casual")
            store.add_message(c1["id"], "user", "Compare SQLite WAL mode vs PostgreSQL")
            store.add_message(c1["id"], "assistant", "SQLite WAL excels for single-node offline apps.")
            store.add_message(c2["id"], "user", "Quick pasta recipe?")
            store.update_conversation(c2["id"], pinned=True)

            hits = store.list_conversations(query="PostgreSQL")
            self.assertEqual([h["id"] for h in hits], [c1["id"]])

            all_convs = store.list_conversations()
            self.assertEqual(all_convs[0]["id"], c2["id"])

            md = store.export_markdown(c1["id"])
            self.assertIn("# Architecture Notes", md)
            self.assertIn("SQLite WAL excels", md)

            exported_json = json.loads(store.export_json(c1["id"]))
            self.assertEqual(len(exported_json["messages"]), 2)
        finally:
            store.close()

    def test_chunking_and_rag_search(self) -> None:
        long_doc = "\n\n".join([f"Paragraph {i}: offline deployment checklist item {i}." for i in range(60)])
        chunks = chunk_text(long_doc, chunk_size=400, overlap=50)
        self.assertGreater(len(chunks), 2)

        store = OfflineStore(":memory:")
        try:
            conv = store.create_conversation(mode="coder")
            other = store.create_conversation(mode="casual")
            store.index_document(
                "runbook.md",
                "Rotate database encryption keys quarterly using offline_keytool.",
                conversation_id=conv["id"],
            )
            store.index_document(
                "other.md",
                "Unrelated vacation checklist.",
                conversation_id=other["id"],
            )

            hits = store.search_documents("How do I rotate encryption keys?", conversation_id=conv["id"])
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].filename, "runbook.md")
            self.assertEqual(
                store.search_documents("vacation", conversation_id=conv["id"]),
                [],
            )
        finally:
            store.close()

    def test_ollama_engine_streaming_rag_and_regenerate(self) -> None:
        with _MockOllamaServer() as mock_ollama:
            store = OfflineStore(":memory:")
            try:
                backend = OllamaBackend(f"http://127.0.0.1:{mock_ollama.port}")
                engine = ChatEngine(store, backend)
                conv = store.create_conversation(mode="nexus")
                store.index_document(
                    "spec.md",
                    "The local service listens on port 8765 in offline mode.",
                    conversation_id=conv["id"],
                )

                events = list(engine.stream_turn(conv["id"], "Which port does the local service use?"))
                event_types = [e.type for e in events]
                self.assertIn("sources", event_types)
                self.assertIn("thinking", event_types)
                self.assertIn("delta", event_types)
                self.assertEqual(event_types[-1], "done")

                done_ev = events[-1]
                assert done_ev.message is not None
                self.assertEqual(done_ev.message["content"], "Hello from offline Ollama!")
                self.assertEqual(done_ev.message["metadata"]["completion_tokens"], 12)

                sent = mock_ollama.received_payloads[0]
                self.assertIn("You are **Nexus**", sent["messages"][0]["content"])
                self.assertIn("spec.md", sent["messages"][0]["content"])
                self.assertEqual(sent["model"], "gemma4:e4b")

                updated = store.get_conversation(conv["id"])
                assert updated is not None
                self.assertIn("Which port", updated["title"])

                store.update_conversation(conv["id"], verification_mode=True, source_mode=True)
                img_events = list(
                    engine.stream_turn(
                        conv["id"],
                        "Read the whiteboard",
                        images=[{"mime_type": "image/png", "data": "AQID"}],
                    )
                )
                self.assertEqual(img_events[-1].type, "done")
                img_payload = mock_ollama.received_payloads[-1]
                self.assertIn("VERIFICATION MODE: ON (Strict)", img_payload["messages"][0]["content"])
                self.assertIn("SOURCE HANDLING: ON", img_payload["messages"][0]["content"])
                self.assertEqual(img_payload["messages"][-1]["images"], ["AQID"])

                regen_events = list(engine.regenerate_last(conv["id"]))
                self.assertEqual(regen_events[-1].type, "done")
                self.assertEqual(len(store.get_messages(conv["id"])), 4)
            finally:
                store.close()

    def test_openai_compat_backend_streaming(self) -> None:
        with _MockOpenAIServer() as mock_oai:
            backend = OpenAICompatBackend(f"http://127.0.0.1:{mock_oai.port}/v1")
            self.assertEqual(backend.list_models(), ["qwen3-local"])
            chunks = list(
                backend.stream_chat(
                    [
                        {
                            "role": "user",
                            "content": "ping",
                            "images": [{"mime_type": "image/png", "data": "AQID"}],
                        }
                    ],
                    model="qwen3-local",
                )
            )
            self.assertEqual("".join(c.text for c in chunks), "Local SSE OK")
            self.assertTrue(chunks[-1].done)

    def test_offline_diagnostic_fallback_when_no_daemon(self) -> None:
        store = OfflineStore(":memory:")
        try:
            backend = OllamaBackend("http://127.0.0.1:59999")
            engine = ChatEngine(store, backend)
            conv = store.create_conversation(mode="nexus")
            events = list(engine.stream_turn(conv["id"], "Hello"))
            self.assertEqual(events[-1].type, "done")
            assert events[-1].message is not None
            self.assertIn("Offline Diagnostic Mode", events[-1].message["content"])
        finally:
            store.close()

    def test_http_app_end_to_end_and_cli_commands(self) -> None:
        with _MockOllamaServer() as mock_ollama, tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "e2e.db")
            server, ctx = create_server(
                host="127.0.0.1",
                port=0,
                db_path=db_path,
                backend_type="ollama",
                base_url=f"http://127.0.0.1:{mock_ollama.port}",
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"

            try:
                html = urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("Nexus", html)
                self.assertNotRegex(html, r'(?:src|href)="https?://')

                health = json.loads(urlopen(f"{base}/api/health").read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertEqual(health["models"], ["gemma4:e4b"])

                req = Request(
                    f"{base}/api/conversations",
                    data=json.dumps({}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                conv = json.loads(urlopen(req).read().decode("utf-8"))["conversation"]
                conv_id = conv["id"]
                self.assertEqual(conv["mode"], "nexus")

                # PATCH verification_mode & source_mode
                patch_req = Request(
                    f"{base}/api/conversations/{conv_id}",
                    data=json.dumps({"verification_mode": True, "source_mode": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="PATCH",
                )
                patched = json.loads(urlopen(patch_req).read().decode("utf-8"))["conversation"]
                self.assertEqual(patched["verification_mode"], 1)
                self.assertEqual(patched["source_mode"], 1)

                # Attach document via base64 payload
                doc_req = Request(
                    f"{base}/api/documents",
                    data=json.dumps(
                        {
                            "filename": "notes.txt",
                            "file_base64": base64.b64encode(b"Project codename is Atlas.").decode("ascii"),
                            "conversation_id": conv_id,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                doc = json.loads(urlopen(doc_req).read().decode("utf-8"))["document"]
                self.assertEqual(doc["filename"], "notes.txt")

                # Stream chat SSE turn with photo attachment
                chat_req = Request(
                    f"{base}/api/conversations/{conv_id}/chat",
                    data=json.dumps(
                        {
                            "message": "What is the project codename?",
                            "images": [{"mime_type": "image/png", "data": "AQID"}],
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                sse_body = urlopen(chat_req).read().decode("utf-8")
                self.assertIn('"type": "sources"', sse_body)
                self.assertIn('"type": "done"', sse_body)

                exported = urlopen(f"{base}/api/conversations/{conv_id}/export?format=md").read().decode("utf-8")
                self.assertIn("Hello from offline Ollama!", exported)

                # Save/Bookmark & Export JSON -> Import Backup roundtrip
                save_req = Request(
                    f"{base}/api/conversations/{conv_id}",
                    data=json.dumps({"saved": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="PATCH",
                )
                saved_conv = json.loads(urlopen(save_req).read().decode("utf-8"))["conversation"]
                self.assertEqual(saved_conv["saved"], 1)

                json_backup = json.loads(
                    urlopen(f"{base}/api/conversations/{conv_id}/export?format=json").read().decode("utf-8")
                )
                import_req = Request(
                    f"{base}/api/conversations/import",
                    data=json.dumps(json_backup).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                imported_conv = json.loads(urlopen(import_req).read().decode("utf-8"))["conversation"]
                self.assertNotEqual(imported_conv["id"], conv_id)
                self.assertEqual(imported_conv["saved"], 1)
                self.assertEqual(len(ctx.store.get_messages(imported_conv["id"])), len(json_backup["messages"]))

                # Custom Provider (OpenRouter / Hugging Face / Custom API) CRUD, test & routing
                with _MockOpenAIServer() as mock_api:
                    self.assertEqual(parse_model_ref("provider:abc::qwen3-local"), ("abc", "qwen3-local"))
                    self.assertEqual(parse_model_ref("gemma4:e4b"), (None, "gemma4:e4b"))

                    prov_req = Request(
                        f"{base}/api/providers",
                        data=json.dumps(
                            {
                                "name": "My OpenRouter",
                                "provider_type": "openrouter",
                                "base_url": f"http://127.0.0.1:{mock_api.port}/v1",
                                "api_key": "sk-or-secret-9876",
                                "models": ["qwen3-local"],
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    prov = json.loads(urlopen(prov_req).read().decode("utf-8"))["provider"]
                    self.assertEqual(prov["api_key"], "••••9876")
                    self.assertTrue(prov["has_api_key"])

                    test_req = Request(
                        f"{base}/api/providers/test",
                        data=json.dumps({"provider_id": prov["id"]}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    test_res = json.loads(urlopen(test_req).read().decode("utf-8"))
                    self.assertTrue(test_res["ok"])
                    self.assertEqual(test_res["models"], ["qwen3-local"])

                    # Switch conversation model to custom provider and run a turn
                    model_ref = f"provider:{prov['id']}::qwen3-local"
                    ctx.store.update_conversation(conv_id, model=model_ref)
                    prov_chat_req = Request(
                        f"{base}/api/conversations/{conv_id}/chat",
                        data=json.dumps({"message": "Route to custom provider"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    prov_sse = urlopen(prov_chat_req).read().decode("utf-8")
                    self.assertIn("Local SSE OK", prov_sse)
                    self.assertIn("Bearer sk-or-secret-9876", mock_api.auth_headers)

                    del_prov_req = Request(f"{base}/api/providers/{prov['id']}", method="DELETE")
                    self.assertTrue(json.loads(urlopen(del_prov_req).read().decode("utf-8"))["deleted"])

                # Settings & Stats endpoints
                settings_res = json.loads(urlopen(f"{base}/api/settings").read().decode("utf-8"))
                self.assertEqual(settings_res["settings"]["theme"], "dark")

                patch_settings_req = Request(
                    f"{base}/api/settings",
                    data=json.dumps(
                        {
                            "theme": "light",
                            "accent": "emerald",
                            "font_size": "large",
                            "density": "compact",
                            "default_verification_mode": True,
                            "customization_enabled": True,
                            "user_name": "Kai",
                            "user_role": "CS student",
                            "answer_style": "Verify-first casual tone",
                            "memory_enabled": True,
                            "global_system_prompt": "Keep answers extra punchy.",
                            "max_output_tokens": 512,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="PATCH",
                )
                updated_settings = json.loads(urlopen(patch_settings_req).read().decode("utf-8"))["settings"]
                self.assertEqual(updated_settings["theme"], "light")
                self.assertEqual(updated_settings["accent"], "emerald")
                self.assertEqual(updated_settings["max_output_tokens"], 512)
                self.assertEqual(updated_settings["user_name"], "Kai")

                # Memories CRUD + search + engine prompt injection
                mem_add_req = Request(
                    f"{base}/api/memories",
                    data=json.dumps({"content": "Prefer concise Python examples with type hints."}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                added_mem = json.loads(urlopen(mem_add_req).read().decode("utf-8"))["memory"]
                self.assertIn("type hints", added_mem["content"])
                mems_list = json.loads(urlopen(f"{base}/api/memories?q=Python").read().decode("utf-8"))["memories"]
                self.assertEqual(len(mems_list), 1)
                patch_mem_req = Request(
                    f"{base}/api/memories/{added_mem['id']}",
                    data=json.dumps({"content": "Always cite primary sources cleanly."}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="PATCH",
                )
                self.assertIn("primary sources", json.loads(urlopen(patch_mem_req).read().decode("utf-8"))["memory"]["content"])

                # New conversation inherits defaults + customization + memories in prompt
                conv2_req = Request(
                    f"{base}/api/conversations",
                    data=json.dumps({}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                conv2 = json.loads(urlopen(conv2_req).read().decode("utf-8"))["conversation"]
                self.assertEqual(conv2["verification_mode"], 1)
                prompt_with_mem = ctx.engine._build_messages_payload(conv2, [])[0]["content"]
                self.assertIn("Kai", prompt_with_mem)
                self.assertIn("Always cite primary sources cleanly.", prompt_with_mem)

                # Knowledge Base file in Memory (unlimited-page large doc, global_only)
                large_manual = "\n\n".join(
                    f"Page {i}: Detailed Nexus knowledge base section covering protocol_{i}."
                    for i in range(1, 80)
                )
                kb_req = Request(
                    f"{base}/api/documents",
                    data=json.dumps(
                        {
                            "filename": "large_handbook.md",
                            "content": large_manual,
                            "conversation_id": None,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                kb_doc = json.loads(urlopen(kb_req).read().decode("utf-8"))["document"]
                self.assertGreater(kb_doc["chunk_count"], 3)
                global_docs = json.loads(urlopen(f"{base}/api/documents?global_only=1").read().decode("utf-8"))["documents"]
                self.assertEqual([d["id"] for d in global_docs], [kb_doc["id"]])
                hits_in_conv2 = ctx.store.search_documents("protocol_75", conversation_id=conv2["id"])
                self.assertTrue(hits_in_conv2)
                self.assertIn("large_handbook.md", ctx.engine._build_messages_payload(conv2, hits_in_conv2)[0]["content"])

                del_mem_req = Request(f"{base}/api/memories/{added_mem['id']}", method="DELETE")
                self.assertTrue(json.loads(urlopen(del_mem_req).read().decode("utf-8"))["deleted"])
                clear_kb_req = Request(f"{base}/api/documents/clear", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                self.assertEqual(json.loads(urlopen(clear_kb_req).read().decode("utf-8"))["cleared"], 1)

                # Projects & Sub-projects hierarchy + chat assignment + safe delete
                root_proj_req = Request(
                    f"{base}/api/projects",
                    data=json.dumps({"name": "Nexus Core"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                root_proj = json.loads(urlopen(root_proj_req).read().decode("utf-8"))["project"]
                sub_proj_req = Request(
                    f"{base}/api/projects",
                    data=json.dumps({"name": "UI Polish", "parent_id": root_proj["id"]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                sub_proj = json.loads(urlopen(sub_proj_req).read().decode("utf-8"))["project"]
                self.assertEqual(sub_proj["parent_id"], root_proj["id"])

                proj_chat_req = Request(
                    f"{base}/api/conversations",
                    data=json.dumps({"title": "Sidebar Layout", "project_id": sub_proj["id"]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                proj_chat = json.loads(urlopen(proj_chat_req).read().decode("utf-8"))["conversation"]
                self.assertEqual(proj_chat["project_id"], sub_proj["id"])
                proj_sys_prompt = ctx.engine._build_messages_payload(proj_chat, [])[0]["content"]
                self.assertIn("Nexus Core / UI Polish", proj_sys_prompt)

                # Deleting parent project preserves child chat as unassigned (project_id=None)
                del_proj_req = Request(f"{base}/api/projects/{root_proj['id']}", method="DELETE")
                self.assertTrue(json.loads(urlopen(del_proj_req).read().decode("utf-8"))["deleted"])
                preserved_chat = json.loads(urlopen(f"{base}/api/conversations/{proj_chat['id']}").read().decode("utf-8"))["conversation"]
                self.assertIsNone(preserved_chat["project_id"])

                stats_res = json.loads(urlopen(f"{base}/api/stats").read().decode("utf-8"))["stats"]
                self.assertGreaterEqual(stats_res["conversations"], 2)

                sample_file = Path(tmpdir) / "cli_doc.md"
                sample_file.write_text("CLI test document content", encoding="utf-8")
                sample_img = Path(tmpdir) / "cli_img.png"
                sample_img.write_bytes(b"\x89PNG\r\n\x1a\n")
                pending: list[dict[str, str]] = []
                keep, cid = handle_cli_command(f"/attach {sample_file}", ctx.store, ctx.engine, conv_id)
                self.assertTrue(keep)
                self.assertEqual(cid, conv_id)
                keep, _ = handle_cli_command(
                    f"/photo {sample_img}", ctx.store, ctx.engine, conv_id, pending_images=pending
                )
                self.assertTrue(keep)
                self.assertEqual(len(pending), 1)
                keep, _ = handle_cli_command("/verify on", ctx.store, ctx.engine, conv_id)
                self.assertTrue(keep)
                keep, _ = handle_cli_command("/sources on", ctx.store, ctx.engine, conv_id)
                self.assertTrue(keep)
                keep, _ = handle_cli_command("/mode analyst", ctx.store, ctx.engine, conv_id)
                self.assertTrue(keep)
                self.assertEqual(ctx.store.get_conversation(conv_id)["mode"], "analyst")  # type: ignore[index]
                keep, _ = handle_cli_command("/exit", ctx.store, ctx.engine, conv_id)
                self.assertFalse(keep)

                # Strict anti-hallucination prompt tuning per model tier
                self.assertEqual(classify_model_tier("qwen3.5:4b"), "small")
                self.assertEqual(classify_model_tier("gemma4:12b"), "medium")
                self.assertEqual(classify_model_tier("anthropic/claude-sonnet-4"), "large")
                self.assertLessEqual(sampling_profile_for("qwen3.5:4b", 0.7)["temperature"], 0.28)
                self.assertIn("Zero fabrication", build_anti_hallucination_block("small"))

                # Benchmark endpoint & persistence
                bench_sse_req = Request(
                    f"{base}/api/benchmarks/run",
                    data=json.dumps({}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                bench_sse = urlopen(bench_sse_req).read().decode("utf-8")
                self.assertIn('"type": "model_done"', bench_sse)
                bench_list = json.loads(urlopen(f"{base}/api/benchmarks").read().decode("utf-8"))["benchmarks"]
                self.assertEqual(len(bench_list), 1)
                self.assertEqual(bench_list[0]["model_ref"], "gemma4:e4b")

                # Clear all conversations endpoint
                clear_req = Request(
                    f"{base}/api/conversations/clear",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                cleared = json.loads(urlopen(clear_req).read().decode("utf-8"))
                self.assertGreaterEqual(cleared["cleared"], 2)
                self.assertEqual(ctx.store.get_stats()["conversations"], 0)
            finally:
                server.shutdown()
                server.server_close()
                ctx.store.close()

    def test_thinking_only_empty_response_is_recovered_and_think_400_falls_back(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        captured_think_flags: list[Any] = []
        call_count = 0

        class ThinkingEdgeHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/api/tags":
                    body = json.dumps({"models": [{"name": "qwen3.5:4b"}]}).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

            def do_POST(self) -> None:
                nonlocal call_count
                if self.path == "/api/chat":
                    call_count += 1
                    length = int(self.headers.get("Content-Length") or 0)
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    captured_think_flags.append(payload.get("think", "__ABSENT__"))
                    if call_count == 1:
                        # Primary turn hits token limit while only thinking (empty visible content)
                        lines = [
                            json.dumps({"message": {"thinking": "Analyzing greeting carefully..."}, "done": False}),
                            json.dumps({"message": {"content": ""}, "done": True, "eval_count": 64}),
                        ]
                        body = ("\n".join(lines) + "\n").encode("utf-8")
                        self.send_response(HTTPStatus.OK)
                    elif call_count == 2:
                        # Recovery pass gets `think: False` and returns direct final answer
                        lines = [
                            json.dumps({"message": {"content": "Yo! Ready to help."}, "done": True, "eval_count": 8}),
                        ]
                        body = ("\n".join(lines) + "\n").encode("utf-8")
                        self.send_response(HTTPStatus.OK)
                    elif payload.get("think") is not None:
                        # Direct stream_chat test: simulate HTTP 400 from model rejecting `think`
                        body = json.dumps({"error": '"phi4-mini" does not support thinking'}).encode("utf-8")
                        self.send_response(HTTPStatus.BAD_REQUEST)
                    else:
                        lines = [
                            json.dumps({"message": {"content": "Fallback ok."}, "done": True, "eval_count": 4}),
                        ]
                        body = ("\n".join(lines) + "\n").encode("utf-8")
                        self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), ThinkingEdgeHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        store = OfflineStore(":memory:")
        try:
            backend = OllamaBackend(f"http://127.0.0.1:{srv.server_port}")
            engine = ChatEngine(store, backend)
            conv = store.create_conversation(mode="nexus", model="qwen3.5:4b", verification_mode=False)
            store.update_settings({"max_output_tokens": 1088})

            events = list(engine.stream_turn(conv["id"], "yo"))
            done_msg = events[-1].message
            assert done_msg is not None
            self.assertEqual(done_msg["content"], "Yo! Ready to help.")
            self.assertNotIn("Empty response", done_msg["content"])
            self.assertEqual(captured_think_flags[:2], [False, False])

            chunks = list(
                backend.stream_chat(
                    [{"role": "user", "content": "hi"}],
                    model="phi4-mini:latest",
                    think=True,
                )
            )
            self.assertEqual("".join(c.text for c in chunks), "Fallback ok.")
        finally:
            srv.shutdown()
            srv.server_close()
            store.close()


class UpgradedFeaturesTests(unittest.TestCase):
    def test_auto_router_fts_and_ssrf_guard(self) -> None:
        import tempfile
        from pathlib import Path

        models = ["phi4-mini:latest", "gemma4:12b", "qwen3.5:4b"]
        casual = auto_route_model(models, prompt="hi")
        self.assertIn(casual, ("phi4-mini:latest", "qwen3.5:4b"))

        vision = auto_route_model(models, prompt="describe this image", has_images=True)
        self.assertEqual(vision, "gemma4:12b")

        hard = auto_route_model(
            ["phi4-mini:latest", "gemma4:12b"],
            prompt="debug Python algorithm",
            verification_mode=True,
        )
        self.assertEqual(hard, "gemma4:12b")

        fts = _sanitize_fts_query("answer activity 1")
        self.assertIn('"activity"', fts)
        self.assertIn('"1"', fts)
        self.assertNotIn('"answer"', fts)

        self.assertFalse(_should_attach_overview_docs("yo", False))
        self.assertFalse(_should_attach_overview_docs("yo", True))
        self.assertTrue(_should_attach_overview_docs("summarize activity 1", False))

        for unsafe_url in (
            "http://127.0.0.1:8080/",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data",
            "http://10.0.0.5/secret",
            "file:///etc/passwd",
        ):
            self.assertFalse(_is_safe_public_url(unsafe_url), unsafe_url)

        class _StubBackend:
            name = "ollama"
            base_url = "http://127.0.0.1:11434"

            def list_models(self) -> list[str]:
                return ["phi4-mini:latest", "gemma4:12b"]

        with tempfile.TemporaryDirectory() as tmp:
            store = OfflineStore(Path(tmp) / "router.db")
            try:
                store.update_settings({"default_model": "gemma4:12b"})
                engine = ChatEngine(store, _StubBackend(), default_model="gemma4:12b")
                routed = engine.resolve_model("auto", prompt="hi")
                self.assertEqual(routed, "phi4-mini:latest")
            finally:
                store.close()

    def test_python_sandbox_and_upgrade_http_routes(self) -> None:
        import json
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        from pathlib import Path

        res = run_python_sandbox("print(6 * 7)")
        self.assertTrue(res["ok"])
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["stdout"].strip(), "42")

        timed = run_python_sandbox("while True:\n    pass\n", timeout=0.3)
        self.assertFalse(timed["ok"])
        self.assertEqual(timed["exit_code"], 124)
        self.assertIn("timed out", timed["stderr"].lower())

        def _req(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
            data = json.dumps(payload).encode("utf-8") if payload is not None else None
            headers = {"Content-Type": "application/json"} if data is not None else {}
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            srv1, ctx1 = create_server(host="127.0.0.1", port=0, db_path=str(Path(tmp) / "up1.db"))
            t1 = threading.Thread(target=srv1.serve_forever, daemon=True)
            t1.start()
            base1 = f"http://127.0.0.1:{srv1.server_address[1]}"
            vault: dict = {}
            try:
                st, health = _req(f"{base1}/api/health")
                self.assertEqual(st, 200)
                self.assertEqual(health.get("storage_mode"), "sqlite")

                st, sres = _req(
                    f"{base1}/api/sandbox/run",
                    method="POST",
                    payload={"language": "python", "code": "print(sum([1, 2, 3, 4]))"},
                )
                self.assertEqual(st, 200)
                self.assertTrue(sres["ok"])
                self.assertEqual(sres["stdout"].strip(), "10")

                with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                    _req(
                        f"{base1}/api/sandbox/run",
                        method="POST",
                        payload={"language": "javascript", "code": "console.log(1)"},
                    )
                try:
                    self.assertEqual(ctx_err.exception.code, 400)
                finally:
                    ctx_err.exception.close()

                st, created = _req(
                    f"{base1}/api/conversations",
                    method="POST",
                    payload={"title": "Upgrade Chat", "web_search": True},
                )
                self.assertEqual(st, 201)
                cid = created["conversation"]["id"]
                self.assertTrue(created["conversation"]["web_search"])

                u1 = ctx1.store.add_message(cid, "user", "First prompt")
                ctx1.store.add_message(cid, "assistant", "First reply")
                ctx1.store.add_message(cid, "user", "Followup prompt")
                ctx1.store.add_message(cid, "assistant", "Followup reply")

                st, br = _req(
                    f"{base1}/api/conversations/{cid}/messages/{u1['id']}/branch",
                    method="POST",
                    payload={},
                )
                self.assertEqual(st, 201)
                self.assertIn("(Branch)", br["conversation"]["title"])
                _, br_detail = _req(f"{base1}/api/conversations/{br['conversation']['id']}")
                self.assertEqual(len(br_detail["messages"]), 1)

                st, ed = _req(
                    f"{base1}/api/conversations/{cid}/messages/{u1['id']}/edit",
                    method="POST",
                    payload={"content": "Updated question"},
                )
                self.assertEqual(st, 200)
                self.assertEqual(ed["message"]["content"], "Updated question")
                _, edited_detail = _req(f"{base1}/api/conversations/{cid}")
                self.assertEqual(len(edited_detail["messages"]), 1)
                self.assertEqual(edited_detail["messages"][0]["content"], "Updated question")

                ctx1.store.add_memory("Prefers concise answers")
                ctx1.store.create_project(name="Research")

                st, vault = _req(f"{base1}/api/vault/export")
                self.assertEqual(st, 200)
                self.assertEqual(vault["version"], 1)
                self.assertGreaterEqual(len(vault["memories"]), 1)
                self.assertGreaterEqual(len(vault["projects"]), 1)
                self.assertGreaterEqual(len(vault["conversations"]), 2)
            finally:
                srv1.shutdown()
                srv1.server_close()
                ctx1.store.close()

            srv2, ctx2 = create_server(host="127.0.0.1", port=0, db_path=str(Path(tmp) / "up2.db"))
            t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
            t2.start()
            base2 = f"http://127.0.0.1:{srv2.server_address[1]}"
            try:
                st, r1 = _req(f"{base2}/api/vault/restore", method="POST", payload=vault)
                self.assertEqual(st, 200)
                self.assertGreaterEqual(r1["restored"]["memories"], 1)
                self.assertGreaterEqual(r1["restored"]["projects"], 1)
                self.assertGreaterEqual(r1["restored"]["conversations"], 2)

                st, r2 = _req(f"{base2}/api/vault/restore", method="POST", payload=vault)
                self.assertEqual(st, 200)
                self.assertEqual(r2["restored"], {"memories": 0, "projects": 0, "conversations": 0})
            finally:
                srv2.shutdown()
                srv2.server_close()
                ctx2.store.close()

    def test_vercel_api_index_handler(self) -> None:
        import http.server
        import importlib
        import os
        import sys
        import tempfile
        from pathlib import Path

        prev_db = os.environ.get("NEXUS_DB_PATH")
        prev_vercel = os.environ.get("VERCEL")
        mod = None
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "vercel_test.db"
            os.environ["NEXUS_DB_PATH"] = str(db_file)
            try:
                sys.modules.pop("offline_chatbot.api.index", None)
                mod = importlib.import_module("offline_chatbot.api.index")
                self.assertTrue(issubclass(mod.handler, http.server.BaseHTTPRequestHandler))
                self.assertTrue(db_file.exists())
            finally:
                if mod is not None:
                    for ws_ctx in getattr(mod, "_WORKSPACES", {}).values():
                        ws_ctx.store.close()
                    if hasattr(mod, "_WORKSPACES"):
                        mod._WORKSPACES.clear()
                    if getattr(mod, "_CTX", None) is not None:
                        mod._CTX.store.close()
                sys.modules.pop("offline_chatbot.api.index", None)
                if prev_db is None:
                    os.environ.pop("NEXUS_DB_PATH", None)
                else:
                    os.environ["NEXUS_DB_PATH"] = prev_db
                if prev_vercel is None:
                    os.environ.pop("VERCEL", None)
                else:
                    os.environ["VERCEL"] = prev_vercel

    def test_sandbox_thinking_dedup_scoped_files_and_reply_to(self) -> None:
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from offline_chatbot.engine import (
            _deduplicate_thinking_vs_answer,
            _needs_sandbox_tool,
            _try_precompute_math_sandbox,
        )

        self.assertTrue(_needs_sandbox_tool("What is 17 * 29?"))
        self.assertTrue(_needs_sandbox_tool("Hello", verify_on=True))
        self.assertFalse(_needs_sandbox_tool("Hello there", verify_on=False))

        pre_sb = _try_precompute_math_sandbox("Calculate 173 * 289 carefully")
        self.assertIsNotNone(pre_sb)
        assert pre_sb is not None
        self.assertEqual(pre_sb["result"], "49997")
        self.assertIsNone(_try_precompute_math_sandbox("Date is 2026-11-27 today"))

        t_out, a_out = _deduplicate_thinking_vs_answer("Step 1 check.\n\nStep 1 check.", "Step 1 check.")
        self.assertEqual(t_out, "")
        self.assertEqual(a_out, "Step 1 check.")

        captured_payloads: list[dict] = []
        call_num = 0

        class SandboxChatHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/api/tags":
                    body = json.dumps({"models": [{"name": "qwen3.5:4b"}]}).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

            def do_POST(self) -> None:
                nonlocal call_num
                if self.path == "/api/chat":
                    call_num += 1
                    length = int(self.headers.get("Content-Length") or 0)
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    captured_payloads.append(payload)
                    if call_num == 1:
                        lines = [
                            json.dumps({"message": {"thinking": "Need exact distinct vowel count."}, "done": False}),
                            json.dumps({"message": {"content": "<sandbox_"}, "done": False}),
                            json.dumps({"message": {"content": "python>print(len(set(c for c in 'hippopotamus' if c in 'aeiou')))</sandbox_python>"}, "done": True, "eval_count": 10}),
                        ]
                    elif call_num == 2:
                        lines = [
                            json.dumps({"message": {"content": "There are 4 distinct vowels."}, "done": True, "eval_count": 7}),
                        ]
                    else:
                        lines = [
                            json.dumps({"message": {"content": "Handled cleanly."}, "done": True, "eval_count": 4}),
                        ]
                    body = ("\n".join(lines) + "\n").encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), SandboxChatHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        store = OfflineStore(":memory:")
        try:
            backend = OllamaBackend(f"http://127.0.0.1:{srv.server_port}")
            engine = ChatEngine(store, backend)
            conv = store.create_conversation(mode="nexus", model="qwen3.5:4b", verification_mode=True, source_mode=False)

            # 1) Sandbox-assisted thinking execution across streamed chunk splits
            evs = list(engine.stream_turn(conv["id"], "Count the distinct vowels in hippopotamus carefully"))
            done_msg = evs[-1].message
            assert done_msg is not None
            self.assertEqual(done_msg["content"], "There are 4 distinct vowels.")
            self.assertTrue(done_msg["metadata"].get("sandbox_used"))
            self.assertIn("4", done_msg["thinking"])
            self.assertNotIn("<sandbox_python>", done_msg["content"])
            self.assertGreaterEqual(len(captured_payloads), 2)
            self.assertIn("4", captured_payloads[1]["messages"][-1]["content"])

            # 2) Single-prompt attached file vs Database OFF/ON isolation + reply_to
            store.index_document("brain_db.txt", "Secret database keyword is NEPTUNE.", conversation_id=None)
            doc_a = store.index_document("prompt_only.txt", "Activity answer is PHOTOSYNTHESIS.", conversation_id=conv["id"])
            store.index_document("other_chat_doc.txt", "Old recipe banana bread.", conversation_id=conv["id"])

            list(
                engine.stream_turn(
                    conv["id"],
                    "What is the answer in this file?",
                    document_ids=[doc_a["id"]],
                )
            )
            sys_prompt_scoped = captured_payloads[-1]["messages"][0]["content"]
            self.assertIn("PHOTOSYNTHESIS", sys_prompt_scoped)
            self.assertNotIn("NEPTUNE", sys_prompt_scoped)
            self.assertNotIn("banana bread", sys_prompt_scoped)
            self.assertNotIn("Persistent Knowledge Base Files", sys_prompt_scoped)

            # Next turn with Database OFF & no attached file gets zero DB/stale doc injection
            list(engine.stream_turn(conv["id"], "yo"))
            sys_prompt_casual = captured_payloads[-1]["messages"][0]["content"]
            self.assertNotIn("NEPTUNE", sys_prompt_casual)
            self.assertNotIn("PHOTOSYNTHESIS", sys_prompt_casual)

            # Turn Use Database ON -> global Database file works even without FTS matches & when memory_enabled=False
            store.update_settings({"memory_enabled": False})
            store.update_conversation(conv["id"], source_mode=True)
            list(
                engine.stream_turn(
                    conv["id"],
                    "Tell me everything I stored inside",
                    reply_to={"id": 1, "role": "user", "snippet": "Calculate 17 * 29 carefully"},
                )
            )
            sys_prompt_db_on = captured_payloads[-1]["messages"][0]["content"]
            self.assertIn("Stored Database Files (Use Database is ON)", sys_prompt_db_on)
            self.assertIn("brain_db.txt", sys_prompt_db_on)
            self.assertIn("NEPTUNE", sys_prompt_db_on)
            last_user_payload = captured_payloads[-1]["messages"][-1]["content"]
            self.assertIn("Replying specifically to earlier User message", last_user_payload)
            saved_user = [m for m in store.get_messages(conv["id"]) if m["role"] == "user"][-1]
            self.assertEqual(saved_user["metadata"]["reply_to"]["snippet"], "Calculate 17 * 29 carefully")
        finally:
            srv.shutdown()
            srv.server_close()
            store.close()

    def test_multi_source_web_search_rss_and_error_reporting(self) -> None:
        from unittest.mock import patch
        from offline_chatbot.backends import search_web_duckduckgo

        sample_rss = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b"<rss><channel>"
            b"<item><title>Localhost SSRF</title><link>http://127.0.0.1/secret</link><description>Blocked</description></item>"
            b"<item><title>Public Release Notes</title><link>https://example.org/release</link><description>Version 2.0 shipped.</description></item>"
            b"</channel></rss>"
        )

        class _FakeResp:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def read(self, _n: int = -1) -> bytes:
                return self._data

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                return

        def _fake_urlopen(req, timeout=6.0):  # noqa: ANN001, ARG001
            u = req.full_url if hasattr(req, "full_url") else str(req)
            if "bing.com" in u:
                return _FakeResp(sample_rss)
            raise OSError("skip other endpoints")

        with (
            patch("offline_chatbot.backends._is_safe_public_url", side_effect=lambda u: "example.org" in u),
            patch("offline_chatbot.backends.urlopen", side_effect=_fake_urlopen),
            patch("offline_chatbot.backends.fetch_public_url_excerpt", return_value=None),
        ):
            results, note = search_web_duckduckgo("latest release", limit=3)
            self.assertEqual(note, "")
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["title"], "Public Release Notes")
            self.assertEqual(results[0]["url"], "https://example.org/release")

        with patch("offline_chatbot.backends.urlopen", side_effect=OSError("network down")):
            results_err, err_note = search_web_duckduckgo("latest release", limit=3)
            self.assertEqual(results_err, [])
            self.assertIn("unavailable", err_note.lower())

    def test_brave_ai_search_entity_card_steps_and_feedback_api(self) -> None:
        from unittest.mock import patch
        from offline_chatbot.backends import (
            fetch_entity_card,
            search_web_multi,
        )

        class _FakeResp:
            def __init__(self, data: bytes, headers: dict[str, str] | None = None) -> None:
                self._data = data
                self.headers = headers or {}

            def read(self, _n: int = -1) -> bytes:
                return self._data

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                return

        class _FakeOpener:
            def open(self, _req, timeout=3.5):  # noqa: ANN001, ARG002
                return _FakeResp(b"\xff\xd8\xff\xe0FAKEJPEG", {"Content-Type": "image/jpeg"})

        sample_wiki_search = json.dumps(
            {
                "query": {
                    "search": [
                        {
                            "title": "Nvidia",
                            "snippet": "American technology company headquartered in California.",
                        }
                    ]
                }
            }
        ).encode("utf-8")
        sample_summary = json.dumps(
            {
                "title": "Nvidia",
                "description": "American technology company",
                "extract": "Nvidia Corporation was founded in 1993 by Jensen Huang, Chris Malachowsky, and Curtis Priem.",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Nvidia"}},
                "thumbnail": {"source": "https://upload.wikimedia.org/nvidia.jpg"},
            }
        ).encode("utf-8")
        sample_bing = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b"<rss><channel>"
            b"<item><title>Nvidia CEO Update</title><link>https://www.reuters.com/tech/nvidia-ceo</link>"
            b"<description>Jensen Huang leads Nvidia.</description></item>"
            b"</channel></rss>"
        )

        def _fake_urlopen(req, timeout=6.0):  # noqa: ANN001, ARG001
            u = req.full_url if hasattr(req, "full_url") else str(req)
            if "w/api.php" in u:
                return _FakeResp(sample_wiki_search)
            if "rest_v1/page/summary" in u:
                return _FakeResp(sample_summary)
            if "bing.com" in u:
                return _FakeResp(sample_bing)
            raise OSError("skip other search endpoint")

        with (
            patch(
                "offline_chatbot.backends._is_safe_public_url",
                side_effect=lambda u: any(
                    host in u for host in ("en.wikipedia.org", "upload.wikimedia.org", "reuters.com")
                ),
            ),
            patch("offline_chatbot.backends.urlopen", side_effect=_fake_urlopen),
            patch("offline_chatbot.backends.build_opener", return_value=_FakeOpener()),
            patch("offline_chatbot.backends.fetch_public_url_excerpt", return_value=None),
        ):
            multi = search_web_multi("who is the CEO of Nvidia", limit=4)
            self.assertTrue(multi["queries"])
            self.assertGreaterEqual(len(multi["results"]), 1)
            self.assertTrue(any(r.get("domain") == "www.reuters.com" for r in multi["results"]))

            card = fetch_entity_card("Nvidia")
            self.assertIsNotNone(card)
            assert card is not None
            self.assertEqual(card["title"], "Nvidia")
            self.assertEqual(card["description"], "American technology company")
            self.assertTrue(card["image"].startswith("data:image/jpeg;base64,"))
            fact_labels = [f["label"] for f in card["facts"]]
            self.assertIn("Overview", fact_labels)
            self.assertIn("Founded", fact_labels)
            self.assertIn("Reference", fact_labels)

        self.assertIsNone(fetch_entity_card(""))
        with patch("offline_chatbot.backends._is_safe_public_url", return_value=False):
            self.assertIsNone(fetch_entity_card("Nvidia"))

        with tempfile.TemporaryDirectory() as tmp:
            store = OfflineStore(Path(tmp) / "brave.db")
            backend = OllamaBackend(base_url="http://127.0.0.1:11434")

            class _FakeStreamBackend(OllamaBackend):
                def stream_chat(
                    self,
                    messages,
                    *,
                    model,
                    temperature=0.4,
                    max_tokens=None,
                    extra_options=None,
                    think=None,
                ):  # noqa: ANN001
                    del messages, model, temperature, max_tokens, extra_options, think
                    from offline_chatbot.backends import StreamChunk

                    yield StreamChunk(
                        text=(
                            "The CEO of NVIDIA is Jensen Huang [1]. Colette Kress serves as CFO.\n"
                            "Follow-ups:\n"
                            "- What is Jensen Huang's background?\n"
                        ),
                        thinking="Verified against live web citations.",
                        done=False,
                    )
                    yield StreamChunk(
                        done=True,
                        usage={"prompt_tokens": 20, "completion_tokens": 18},
                    )

            engine = ChatEngine(store, _FakeStreamBackend(backend.base_url), default_model="gemma4:e4b")
            conv = store.create_conversation(
                title="Brave Test",
                model="gemma4:e4b",
                web_search=True,
                source_mode=False,
                verification_mode=True,
            )
            mock_web = {
                "queries": ["who is the CEO of NVIDIA", "NVIDIA CEO 2026"],
                "results": [
                    {
                        "title": "NVIDIA Leadership",
                        "url": "https://www.reuters.com/tech/nvidia",
                        "domain": "www.reuters.com",
                        "snippet": "Jensen Huang is President and CEO of NVIDIA.",
                    }
                ],
                "note": "",
            }
            events = []
            with patch("offline_chatbot.engine.search_web_multi", return_value=mock_web):
                for ev in engine.stream_turn(conv["id"], "who is the ceo of nvidia"):
                    events.append(ev)

            step_events = [e for e in events if e.type == "step"]
            self.assertGreaterEqual(len(step_events), 2)
            done_msg = next(e.message for e in events if e.type == "done")
            assert done_msg is not None
            meta = done_msg["metadata"]
            self.assertTrue(meta["task_title"])
            self.assertGreaterEqual(len(meta["steps"]), 2)
            self.assertIn("Jensen Huang", meta["entities"])
            self.assertNotIn("CEO", meta["entities"])
            self.assertTrue(any("What" in f for f in meta["followups"]))

            # Generic follow-up ('Elaborate...') resolves prior topic rather than searching literally
            with patch("offline_chatbot.engine.search_web_multi", return_value=mock_web) as m_search:
                elab_events = list(
                    engine.stream_turn(
                        conv["id"],
                        "Elaborate further on your previous response with more detail and context.",
                    )
                )
            self.assertTrue(m_search.called)
            searched_q = m_search.call_args[0][0].lower()
            self.assertIn("nvidia", searched_q)
            self.assertNotIn("elaborate further", searched_q)
            elab_done = next(e.message for e in elab_events if e.type == "done")
            assert elab_done is not None
            self.assertIn("nvidia", elab_done["metadata"]["task_title"].lower())

            # Feedback persistence in store & HTTP API + GET /api/entity
            srv, ctx = create_server(host="127.0.0.1", port=0, db_path=str(Path(tmp) / "http_brave.db"))
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                c = ctx.store.create_conversation(title="Feedback Chat")
                amsg = ctx.store.add_message(c["id"], "assistant", "Answer about Jensen Huang")

                req_up = Request(
                    f"{base}/api/conversations/{c['id']}/messages/{amsg['id']}/feedback",
                    data=json.dumps({"feedback": "up"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="PATCH",
                )
                with urlopen(req_up, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    body = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(body["message"]["metadata"]["feedback"], "up")

                # Clear feedback
                req_clr = Request(
                    f"{base}/api/conversations/{c['id']}/messages/{amsg['id']}/feedback",
                    data=json.dumps({"feedback": ""}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="PATCH",
                )
                with urlopen(req_clr, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    body = json.loads(r.read().decode("utf-8"))
                    self.assertNotIn("feedback", body["message"]["metadata"])

                # Invalid feedback -> 400
                req_bad = Request(
                    f"{base}/api/conversations/{c['id']}/messages/{amsg['id']}/feedback",
                    data=json.dumps({"feedback": "meh"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="PATCH",
                )
                with self.assertRaises(HTTPError) as err_fb:
                    urlopen(req_bad, timeout=5)
                try:
                    self.assertEqual(err_fb.exception.code, 400)
                finally:
                    err_fb.exception.close()

                # GET /api/entity empty q -> 400, valid q -> 200
                with self.assertRaises(HTTPError) as err_ent:
                    urlopen(f"{base}/api/entity?q=", timeout=5)
                try:
                    self.assertEqual(err_ent.exception.code, 400)
                finally:
                    err_ent.exception.close()

                with patch(
                    "offline_chatbot.app.fetch_entity_card",
                    return_value={"title": "Jensen Huang", "description": "CEO", "extract": "CEO of Nvidia", "url": "https://en.wikipedia.org/wiki/Jensen_Huang", "image": "", "facts": []},
                ):
                    with urlopen(f"{base}/api/entity?q=Jensen%20Huang", timeout=5) as eresp:
                        self.assertEqual(eresp.status, 200)
                        ebody = json.loads(eresp.read().decode("utf-8"))
                        self.assertEqual(ebody["entity"]["title"], "Jensen Huang")
            finally:
                srv.shutdown()
                srv.server_close()
                store.close()

    def test_security_audit_duck_ai_and_vercel_isolation(self) -> None:
        import importlib
        import os
        import sys
        from unittest.mock import patch
        from offline_chatbot.backends import detect_env_cloud_backend, ensure_safe_provider_url

        # 1. Auto-sandbox AST blocks dangerous imports/builtins while allowing math
        blocked_imp = run_python_sandbox("import os\nprint(os.environ)", strict_math_only=True)
        self.assertFalse(blocked_imp["ok"])
        self.assertIn("Blocked", blocked_imp["stderr"])

        blocked_open = run_python_sandbox("print(open('/etc/passwd').read())", strict_math_only=True)
        self.assertFalse(blocked_open["ok"])
        self.assertIn("Blocked", blocked_open["stderr"])

        ok_math = run_python_sandbox("import math\nprint(math.factorial(6))", strict_math_only=True)
        self.assertTrue(ok_math["ok"])
        self.assertEqual(ok_math["stdout"].strip(), "720")

        # 2. Provider SSRF guard rejects private/loopback when allow_private=False
        with self.assertRaises(ValueError):
            ensure_safe_provider_url("http://127.0.0.1:8080/v1", allow_private=False)
        with self.assertRaises(ValueError):
            ensure_safe_provider_url("http://169.254.169.254/latest/meta-data", allow_private=False)
        self.assertEqual(
            ensure_safe_provider_url("http://127.0.0.1:8080/v1", allow_private=True),
            "http://127.0.0.1:8080/v1",
        )

        # 3. Cloud env auto-detection does not crash and selects configured provider
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_dummy"}, clear=False):
            detected = detect_env_cloud_backend()
            self.assertIsNotNone(detected)
            assert detected is not None
            backend, def_model, label = detected
            self.assertEqual(label, "Groq")
            self.assertIn("groq.com", backend.base_url)
            self.assertTrue(def_model)

        # 4. Security headers, server sandbox block, SSRF HTTP 400, bad JSON & mode validation
        with tempfile.TemporaryDirectory() as tmp:
            srv, ctx = create_server(
                host="127.0.0.1",
                port=0,
                db_path=str(Path(tmp) / "sec.db"),
                allow_server_sandbox=False,
                allow_private_providers=False,
            )
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                with urlopen(f"{base}/api/health", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                    self.assertEqual(resp.headers.get("X-Frame-Options"), "SAMEORIGIN")
                    self.assertTrue(resp.headers.get("Content-Security-Policy"))
                    hbody = json.loads(resp.read().decode("utf-8"))
                    self.assertFalse(hbody["sandbox_enabled"])

                # Server Python sandbox blocked on public cloud
                req_sb = Request(
                    f"{base}/api/sandbox/run",
                    data=json.dumps({"language": "python", "code": "print(1)"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as err_sb:
                    urlopen(req_sb, timeout=5)
                try:
                    self.assertEqual(err_sb.exception.code, 403)
                finally:
                    err_sb.exception.close()

                # SSRF provider creation blocked on public cloud
                req_ssrf = Request(
                    f"{base}/api/providers",
                    data=json.dumps({"provider_type": "ollama", "base_url": "http://127.0.0.1:11434"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as err_ssrf:
                    urlopen(req_ssrf, timeout=5)
                try:
                    self.assertEqual(err_ssrf.exception.code, 400)
                finally:
                    err_ssrf.exception.close()

                # Non-object JSON rejected cleanly with 400 (no 500 crash)
                req_list = Request(
                    f"{base}/api/conversations",
                    data=b"[1, 2, 3]",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as err_list:
                    urlopen(req_list, timeout=5)
                try:
                    self.assertEqual(err_list.exception.code, 400)
                finally:
                    err_list.exception.close()

                # Duck.ai Switch model + Extend reasoning via /regenerate
                c = ctx.store.create_conversation(title="Duck Rerun", model="gemma4:e4b", verification_mode=False)
                ctx.store.add_message(c["id"], "user", "What is 2 + 2?")
                ctx.store.add_message(c["id"], "assistant", "4")
                class _RerunFakeBackend(OllamaBackend):
                    def stream_chat(self, messages, *, model, temperature=0.4, max_tokens=None, extra_options=None, think=None):  # noqa: ANN001
                        del messages, temperature, max_tokens, extra_options
                        from offline_chatbot.backends import StreamChunk
                        yield StreamChunk(text=f"Verified by {model} (think={think}): 4", done=False)
                        yield StreamChunk(done=True, usage={"prompt_tokens": 10, "completion_tokens": 8})

                ctx.engine.backend = _RerunFakeBackend("http://127.0.0.1:11434")
                req_rerun = Request(
                    f"{base}/api/conversations/{c['id']}/regenerate",
                    data=json.dumps({"model": "qwen3:8b", "extend_reasoning": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req_rerun, timeout=5) as rr:
                    raw_sse = rr.read().decode("utf-8")
                    self.assertIn("qwen3:8b", raw_sse)
                updated_conv = ctx.store.get_conversation(c["id"])
                assert updated_conv is not None
                self.assertEqual(updated_conv["model"], "qwen3:8b")
                self.assertTrue(updated_conv["verification_mode"])
            finally:
                srv.shutdown()
                srv.server_close()
                ctx.store.close()

        # 5. Per-visitor workspace isolation in Vercel serverless handler
        prev_db = os.environ.get("NEXUS_DB_PATH")
        prev_vercel = os.environ.get("VERCEL")
        mod = None
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["VERCEL"] = "1"
            os.environ.pop("NEXUS_DB_PATH", None)
            try:
                sys.modules.pop("offline_chatbot.api.index", None)
                mod = importlib.import_module("offline_chatbot.api.index")
                class _ReqStub:
                    def __init__(self, ws: str) -> None:
                        self.headers = {"X-Nexus-Workspace": ws}

                ctx_a = mod._resolve_workspace_context(_ReqStub("friend_alpha_01"))
                ctx_b = mod._resolve_workspace_context(_ReqStub("friend_beta_02"))
                self.assertIsNot(ctx_a.store, ctx_b.store)
                ctx_a.store.create_conversation(title="Alice Private Secret")
                b_convs = ctx_b.store.list_conversations()
                self.assertFalse(any(c["title"] == "Alice Private Secret" for c in b_convs))
                self.assertFalse(ctx_a.allow_server_sandbox)
                self.assertFalse(ctx_a.allow_private_providers)
            finally:
                if mod is not None:
                    for ws_ctx in getattr(mod, "_WORKSPACES", {}).values():
                        try:
                            ws_ctx.store.close()
                        except Exception:
                            pass
                    if hasattr(mod, "_WORKSPACES"):
                        mod._WORKSPACES.clear()
                    if getattr(mod, "_CTX", None) is not None:
                        mod._CTX.store.close()
                sys.modules.pop("offline_chatbot.api.index", None)
                if prev_db is None:
                    os.environ.pop("NEXUS_DB_PATH", None)
                else:
                    os.environ["NEXUS_DB_PATH"] = prev_db
                if prev_vercel is None:
                    os.environ.pop("VERCEL", None)
                else:
                    os.environ["VERCEL"] = prev_vercel


if __name__ == "__main__":
    unittest.main()
