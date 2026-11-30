#!/usr/bin/env python3
"""Local HTTP + SSE server for the offline-first chatbot Web UI."""

from __future__ import annotations

import argparse
import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import OrderedDict, deque
import threading
import time
import hmac
import json
import os
from pathlib import Path
import re
import socket
import sys
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from offline_chatbot.backends import (
    CURATED_DOWNLOAD_CATALOG,
    MODE_PRESETS,
    PROVIDER_PRESETS,
    RECOMMENDED_LOCAL_MODELS,
    OllamaBackend,
    create_backend,
    create_provider_backend,
    detect_hardware_specs,
    discover_catalog_models,
    ensure_loopback_url,
    ensure_safe_provider_url,
    fetch_entity_card,
)
from offline_chatbot.benchmark import list_candidate_models, run_model_benchmarks
from offline_chatbot.engine import ChatEngine
from offline_chatbot.knowledge import KnowledgeFolder
from offline_chatbot.sandbox import run_python_sandbox
from offline_chatbot.storage import OfflineStore, extract_document_text
from offline_chatbot.turso_sync import (
    TursoSyncConflict, is_turso_configured, prepare_turso_sync, turso_save_snapshot,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_CSP_HEADER = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; "
    "frame-src 'self' data: blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'self'"
)


class WorkspaceHTTPServer(ThreadingHTTPServer):
    """Limit open client sockets before allocating worker threads."""

    max_connections = 32
    read_deadline = 30.0

    def __init__(self, *args, **kwargs):
        self._slots = threading.BoundedSemaphore(self.max_connections)
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            request.settimeout(self.read_deadline)
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class ChatAppContext:
    """Shared application state passed to HTTP request handlers."""

    def __init__(
        self,
        store: OfflineStore,
        engine: ChatEngine,
        *,
        strict_offline: bool = True,
        allow_server_sandbox: Optional[bool] = None,
        allow_private_providers: Optional[bool] = None,
        knowledge_folder: Optional[KnowledgeFolder] = None,
    ) -> None:
        self.store = store
        self.engine = engine
        self.strict_offline = strict_offline
        self.knowledge_folder = knowledge_folder
        self.turso_lock = threading.RLock()
        hosted = bool(os.environ.get("VERCEL") or os.environ.get("CLOUD_RUN"))
        self.allow_server_sandbox = False
        self.allow_private_providers = (not hosted) if allow_private_providers is None else allow_private_providers


def make_handler(ctx: ChatAppContext | Callable[[BaseHTTPRequestHandler], ChatAppContext]) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to `ctx` (or a per-request context resolver)."""

    # Bound expensive authenticated writes per server instance.
    writes: deque[float] = deque()
    writes_lock = threading.Lock()
    # Bound memory independently of client-supplied headers. Entries expire in one minute.
    failed_logins: OrderedDict[str, deque[float]] = OrderedDict()

    class ChatRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        _timer = None

        def _start_read_deadline(self):
            if not isinstance(getattr(self, "server", None), WorkspaceHTTPServer):
                return  # Hosted adapters manage their own socket lifecycle.
            self._read_expired = False

            def expire():
                self._read_expired = True
                try:
                    self.connection.shutdown(socket.SHUT_RD)
                except OSError:
                    pass
            self._timer = threading.Timer(self.server.read_deadline, expire)
            self._timer.daemon = True
            self._timer.start()

        def _end_read_deadline(self):
            if self._timer is not None:
                self._timer.cancel()
                self._timer.join()
                self._timer = None

        def handle_one_request(self):
            self._start_read_deadline()
            try:
                super().handle_one_request()
            finally:
                self._end_read_deadline()

        def parse_request(self):
            try:
                parsed = super().parse_request()
            finally:
                self._end_read_deadline()
            if getattr(self, "_read_expired", False):
                self.close_connection = True
                return False
            return parsed

        def _desktop_mode(self) -> bool:
            return bool(getattr(getattr(self, "server", None), "desktop_passwordless", False))

        def _desktop_host_ok(self) -> bool:
            if not self._desktop_mode():
                return True
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.close_connection = True
                self._send_json(403, {"error": "Invalid local address."})
                return False
            return True

        def _authorized(self) -> bool:
            if not self._desktop_host_ok():
                return False
            password = os.environ.get("NEXUS_OWNER_PASSWORD", "")
            if len(password) < 32:
                self.close_connection = True
                self._send_json(503, {"error": "Configure the owner password before using Nexus."})
                return False
            supplied = self.headers.get("Authorization", "")
            peer = self.client_address[0]
            expected = b"Basic " + base64.b64encode(("owner:" + password).encode())
            with writes_lock:
                now = time.monotonic()
                attempts = failed_logins.get(peer)
                if attempts is not None:
                    while attempts and attempts[0] <= now - 60:
                        attempts.popleft()
                    if not attempts:
                        del failed_logins[peer]
                        attempts = None
                throttled = attempts is not None and len(attempts) >= 30
                authorized = not throttled and hmac.compare_digest(supplied.encode(), expected)
                if supplied and not authorized and not throttled:
                    if attempts is None and len(failed_logins) >= 1024:
                        failed_logins.popitem(last=False)
                    failed_logins.setdefault(peer, deque()).append(now)
                    failed_logins.move_to_end(peer)
            if not authorized:
                self.close_connection = True
                if throttled:
                    self.send_response(429)
                    self.send_header("Retry-After", "60")
                else:
                    self.send_response(401)
                    if not self._desktop_mode():
                        self.send_header("WWW-Authenticate", 'Basic realm="Nexus owner", charset="UTF-8"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return False
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) > 1:
                self.close_connection = True
                self._send_json(400, {"error": "Unsupported request framing"})
                return False
            if self.command != "GET":
                origin = self.headers.get("Origin")
                host = self.headers.get("Host", "")
                if (self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site")
                    or (origin is not None and origin not in ("https://" + host, "http://" + host))
                    or (self.command != "DELETE" and self.headers.get_content_type() != "application/json")):
                    self.close_connection = True
                    self._send_json(403, {"error": "A same-origin JSON request is required."})
                    return False
                with writes_lock:
                    now = time.monotonic()
                    while writes and writes[0] <= now - 60:
                        writes.popleft()
                    if len(writes) >= 120:
                        self.close_connection = True
                        self._send_json(429, {"error": "Too many changes; retry in a minute."})
                        return False
                    writes.append(now)
            return True

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _ctx(self) -> ChatAppContext:
            return ctx(self) if callable(ctx) else ctx

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", _CSP_HEADER)

        def do_GET(self) -> None:  # noqa: N802
            if not self._desktop_host_ok():
                return
            if self._desktop_mode() and urlparse(self.path).path in ("/", "/index.html"):
                # Only the static shell is public; workspace data still requires the launch token.
                self._serve_static("index.html", "text/html; charset=utf-8")
                return
            if not self._authorized():
                return
            cur_ctx = self._ctx()
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                self._serve_static("index.html", "text/html; charset=utf-8")
                return

            if path == "/api/health":
                health = cur_ctx.engine.backend.health()
                if not health.get("models") and cur_ctx.engine.default_model:
                    health["models"] = [cur_ctx.engine.default_model]
                    health["ok"] = True
                health["strict_offline"] = cur_ctx.strict_offline
                health["knowledge_local_only"] = cur_ctx.engine.local_only
                health["vercel"] = bool(os.environ.get("VERCEL"))
                health["sandbox_enabled"] = cur_ctx.allow_server_sandbox
                health["storage_mode"] = (
                    "turso" if os.environ.get("TURSO_DATABASE_URL") and not cur_ctx.engine.local_only
                    else ("ephemeral" if os.environ.get("VERCEL") else "sqlite")
                )
                health["device_type"] = "Cloud" if health["vercel"] else "PC"
                health["runtime_mode"] = "Vercel-Serverless" if health["vercel"] else "Localhost-PC"
                health["hardware_specs"] = detect_hardware_specs()
                health["recommended_models"] = RECOMMENDED_LOCAL_MODELS
                health["download_catalog"] = CURATED_DOWNLOAD_CATALOG
                health["providers"] = cur_ctx.store.list_providers(include_secrets=False)
                health["provider_presets"] = list(PROVIDER_PRESETS.values())
                health["benchmarks"] = cur_ctx.store.list_benchmarks()
                self._send_json(HTTPStatus.OK, health)
                return

            if path == "/api/knowledge-folder":
                folder = cur_ctx.knowledge_folder
                self._send_json(HTTPStatus.OK, {
                    "enabled": folder is not None,
                    "name": folder.root.name if folder else None,
                    "document_ids": [v["document_id"] for v in cur_ctx.store.knowledge_entries().values()],
                })
                return

            if path == "/api/benchmarks":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "benchmarks": cur_ctx.store.list_benchmarks(),
                        "models": list_candidate_models(cur_ctx.engine, cur_ctx.store),
                    },
                )
                return

            if path == "/api/models/discover":
                source = query.get("source", ["huggingface"])[0]
                q = query.get("q", [""])[0]
                self._send_json(HTTPStatus.OK, discover_catalog_models(source, q))
                return

            if path == "/api/providers":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "providers": cur_ctx.store.list_providers(include_secrets=False),
                        "presets": list(PROVIDER_PRESETS.values()),
                        "recommended_local_models": RECOMMENDED_LOCAL_MODELS,
                    },
                )
                return

            if path == "/api/modes":
                modes = [
                    {
                        "id": m.id,
                        "label": m.label,
                        "description": m.description,
                        "system_prompt": m.system_prompt,
                        "temperature": m.temperature,
                    }
                    for m in MODE_PRESETS.values()
                ]
                self._send_json(HTTPStatus.OK, {"modes": modes})
                return

            if path == "/api/settings":
                self._send_json(HTTPStatus.OK, {"settings": cur_ctx.store.get_settings()})
                return

            if path == "/api/memories":
                q = query.get("q", [""])[0]
                self._send_json(HTTPStatus.OK, {"memories": cur_ctx.store.list_memories(query=q)})
                return

            if path == "/api/projects":
                self._send_json(HTTPStatus.OK, {"projects": cur_ctx.store.list_projects()})
                return

            if path == "/api/stats":
                self._send_json(HTTPStatus.OK, {"stats": cur_ctx.store.get_stats()})
                return

            if path == "/api/conversations":
                q = query.get("q", [""])[0]
                convs = cur_ctx.store.list_conversations(query=q)
                self._send_json(HTTPStatus.OK, {"conversations": convs})
                return

            if path.startswith("/api/conversations/"):
                parts = [p for p in path.split("/") if p]
                # ['api', 'conversations', conv_id, ...]
                if len(parts) == 3:
                    conv_id = parts[2]
                    conv = cur_ctx.store.get_conversation(conv_id)
                    if not conv:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Conversation not found"})
                        return
                    messages = cur_ctx.store.get_messages(conv_id)
                    docs = cur_ctx.store.list_documents(conv_id)
                    self._send_json(
                        HTTPStatus.OK,
                        {"conversation": conv, "messages": messages, "documents": docs},
                    )
                    return

                if len(parts) == 4 and parts[3] == "export":
                    conv_id = parts[2]
                    fmt = query.get("format", ["md"])[0].lower()
                    try:
                        if fmt == "json":
                            body = cur_ctx.store.export_json(conv_id).encode("utf-8")
                            ctype = "application/json; charset=utf-8"
                            ext = "json"
                        else:
                            body = cur_ctx.store.export_markdown(conv_id).encode("utf-8")
                            ctype = "text/markdown; charset=utf-8"
                            ext = "md"
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Conversation not found"})
                        return
                    safe_cid = re.sub(r"[^A-Za-z0-9_-]", "", conv_id) or "chat"
                    self.send_response(HTTPStatus.OK)
                    self._send_security_headers()
                    self.send_header("Content-Type", ctype)
                    self.send_header(
                        "Content-Disposition",
                        f'attachment; filename="chat-{safe_cid}.{ext}"',
                    )
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

            if path == "/api/documents":
                conv_id = query.get("conversation_id", [None])[0]
                global_only = query.get("global_only", [""])[0] in ("1", "true", "yes")
                docs = cur_ctx.store.list_documents(conversation_id=conv_id, global_only=global_only)
                self._send_json(HTTPStatus.OK, {"documents": docs})
                return

            if path == "/api/vault/export":
                vault = cur_ctx.store.export_vault()
                self._send_json(HTTPStatus.OK, vault)
                return

            if path == "/api/entity":
                if cur_ctx.engine.local_only:
                    self._send_json(HTTPStatus.OK, {"entity": None})
                    return
                entity_q = (query.get("q", [""])[0] or "").strip()
                if not entity_q:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Entity query 'q' is required"})
                    return
                card = fetch_entity_card(entity_q)
                self._send_json(HTTPStatus.OK, {"entity": card})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            cur_ctx = self._ctx()
            parsed = urlparse(self.path)
            path = parsed.path
            data = self._read_json_body()
            if data is None:
                return

            if path in {"/api/knowledge-folder/refresh", "/api/knowledge-folder/files"}:
                folder = cur_ctx.knowledge_folder
                if folder is None:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Start Nexus locally with --knowledge-folder first."})
                    return
                try:
                    if path == "/api/knowledge-folder/refresh":
                        self._send_json(HTTPStatus.OK, folder.refresh())
                    else:
                        filename = data.get("filename")
                        payload = data.get("file_base64")
                        if not isinstance(filename, str) or not isinstance(payload, str) or not payload:
                            raise ValueError("A filename and file contents are required.")
                        doc = folder.add_file(filename, base64.b64decode(payload, validate=True))
                        self._send_json(HTTPStatus.CREATED, {"document": doc})
                except (ValueError, RuntimeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except OSError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Could not access the Knowledge Folder. Check its location and permissions."})
                return

            if path == "/api/conversations":
                saved_settings = cur_ctx.store.get_settings()
                mode = data.get("mode") or saved_settings.get("default_mode") or "nexus"
                if mode not in MODE_PRESETS:
                    mode = "nexus"
                v_mode = (
                    bool(data["verification_mode"])
                    if "verification_mode" in data
                    else bool(saved_settings.get("default_verification_mode", False))
                )
                s_mode = (
                    bool(data["source_mode"])
                    if "source_mode" in data
                    else bool(saved_settings.get("default_source_mode", False))
                )
                w_mode = (
                    bool(data["web_search"])
                    if "web_search" in data
                    else bool(saved_settings.get("default_web_search", False))
                )
                conv = cur_ctx.store.create_conversation(
                    title=data.get("title") or "New Chat",
                    mode=mode,
                    model=data.get("model") if "model" in data else str(saved_settings.get("default_model") or ""),
                    system_prompt=data.get("system_prompt") or "",
                    verification_mode=v_mode,
                    source_mode=s_mode,
                    web_search=w_mode,
                    project_id=data.get("project_id") or None,
                )
                self._send_json(HTTPStatus.CREATED, {"conversation": conv})
                return

            if path == "/api/conversations/clear":
                cleared = cur_ctx.store.clear_all_conversations()
                self._send_json(HTTPStatus.OK, {"cleared": cleared})
                return

            if path == "/api/conversations/import":
                try:
                    conv = cur_ctx.store.import_conversation(data)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid backup format: {exc}"})
                    return
                self._send_json(HTTPStatus.CREATED, {"conversation": conv})
                return

            if path == "/api/providers":
                ptype = str(data.get("provider_type") or "custom-api").lower().strip()
                preset = PROVIDER_PRESETS.get(ptype, {})
                base_url = str(data.get("base_url") or preset.get("base_url") or "").strip()
                if not base_url:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Base URL is required"})
                    return
                try:
                    base_url = ensure_safe_provider_url(base_url, allow_private=cur_ctx.allow_private_providers)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                models = data.get("models")
                if isinstance(models, str):
                    models = [m.strip() for m in models.split(",") if m.strip()]
                elif not isinstance(models, list):
                    models = list(preset.get("default_models") or [])
                provider = cur_ctx.store.create_provider(
                    name=str(data.get("name") or preset.get("label") or ptype),
                    provider_type=ptype,
                    base_url=base_url,
                    api_key=str(data.get("api_key") or ""),
                    models=models,
                    enabled=bool(data.get("enabled", True)),
                )
                self._send_json(HTTPStatus.CREATED, {"provider": provider})
                return

            if path == "/api/providers/test":
                provider_id = data.get("provider_id")
                if provider_id:
                    provider = cur_ctx.store.get_provider(str(provider_id), include_secrets=True)
                    if not provider:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Provider not found"})
                        return
                else:
                    ptype = str(data.get("provider_type") or "custom-api").lower().strip()
                    preset = PROVIDER_PRESETS.get(ptype, {})
                    raw_url = str(data.get("base_url") or preset.get("base_url") or "")
                    provider = {
                        "provider_type": ptype,
                        "base_url": raw_url,
                        "api_key": str(data.get("api_key") or ""),
                    }
                try:
                    adapter = create_provider_backend(provider, allow_private=cur_ctx.allow_private_providers)
                    models = adapter.list_models()
                    self._send_json(HTTPStatus.OK, {"ok": True, "models": models[:120]})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "models": [], "error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.OK, {"ok": False, "models": [], "error": str(exc)})
                return

            if path == "/api/projects":
                try:
                    proj = cur_ctx.store.create_project(
                        name=str(data.get("name") or ""),
                        parent_id=data.get("parent_id") or None,
                        color=str(data.get("color") or "blue"),
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.CREATED, {"project": proj})
                return

            if path == "/api/memories":
                try:
                    memory = cur_ctx.store.add_memory(str(data.get("content") or ""))
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.CREATED, {"memory": memory})
                return

            if path == "/api/memories/clear":
                count = cur_ctx.store.clear_all_memories()
                self._send_json(HTTPStatus.OK, {"cleared": count})
                return

            if path == "/api/ollama/pull":
                model_name = str(data.get("model") or "").strip()
                if not model_name:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Model name is required"})
                    return
                if not isinstance(cur_ctx.engine.backend, OllamaBackend):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Active local backend is not Ollama"})
                    return
                self._stream_raw_sse(cur_ctx.engine.backend.pull_model(model_name))
                return

            if path == "/api/benchmarks/run":
                models = data.get("models")
                if models is not None and not isinstance(models, list):
                    models = [str(models)]
                self._stream_raw_sse(run_model_benchmarks(cur_ctx.engine, cur_ctx.store, model_refs=models))
                return

            if path == "/api/documents/clear":
                cleared = cur_ctx.store.clear_global_documents()
                self._send_json(HTTPStatus.OK, {"cleared": cleared})
                return

            if path == "/api/documents":
                filename = str(data.get("filename") or "note.txt").strip()
                conv_id = data.get("conversation_id") or None
                file_b64 = data.get("file_base64")
                if file_b64:
                    max_b64_chars = 5_500_000 if os.environ.get("VERCEL") else 28_000_000
                    if len(str(file_b64)) > max_b64_chars:
                        self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Uploaded file exceeds size limit"})
                        return
                    try:
                        raw_bytes = base64.b64decode(file_b64, validate=True)
                        content = extract_document_text(filename, raw_bytes)
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                else:
                    content = str(data.get("content") or "")
                if not content.strip():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Document content is empty"})
                    return
                try:
                    doc = cur_ctx.store.index_document(filename, content, conversation_id=conv_id)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.CREATED, {"document": doc})
                return

            if path == "/api/sandbox/run":
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Python execution is disabled."})
                return

            if path == "/api/vault/restore":
                try:
                    stats_out = cur_ctx.store.restore_vault(data)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"restored": stats_out})
                return

            if path == "/api/vault/turso-sync":
                if cur_ctx.engine.local_only:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cloud sync is disabled for local Knowledge Folder workspaces."})
                    return
                if not is_turso_configured():
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Set TURSO_DATABASE_URL and TURSO_AUTH_TOKEN env vars first."},
                    )
                    return
                ws_id = os.environ.get("NEXUS_WORKSPACE_ID", "default")
                mode = str(data.get("direction") or "push").lower()
                if mode not in {"pull", "push"}:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Choose pull or push."})
                    return
                try:
                    with cur_ctx.turso_lock:
                        restored = prepare_turso_sync(cur_ctx.store, ws_id)
                        if mode == "pull":
                            result = {"direction": "pull", "restored": restored}
                        else:
                            with cur_ctx.store._lock:
                                known, base = cur_ctx.store.turso_sync_base(ws_id)
                                if not known:
                                    raise TursoSyncConflict("Cloud sync has no verified base.")
                                snap = cur_ctx.store.export_vault()
                            version = turso_save_snapshot(ws_id, snap, snap["exported_at"], expected_version=base)
                            cur_ctx.store.set_turso_sync_base(ws_id, version)
                            result = {"direction": "push", "exported_at": snap["exported_at"]}
                    self._send_json(HTTPStatus.OK, result)
                except TursoSyncConflict as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                except Exception:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Cloud sync failed; remote status is unknown. Keep local data and check the cloud backup."})
                return

            if path.startswith("/api/conversations/"):
                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[3] == "chat":
                    conv_id = parts[2]
                    user_text = str(data.get("message") or "")
                    images = data.get("images") or []
                    voice_mode = bool(data.get("voice_mode"))
                    raw_doc_ids = data.get("document_ids")
                    doc_ids = [str(d) for d in raw_doc_ids if str(d).strip()] if isinstance(raw_doc_ids, list) else None
                    reply_to = data.get("reply_to") if isinstance(data.get("reply_to"), dict) else None
                    extend_reasoning = bool(data.get("extend_reasoning"))
                    self._stream_sse(
                        cur_ctx.engine.stream_turn(
                            conv_id,
                            user_text,
                            images=images,
                            voice_mode=voice_mode,
                            document_ids=doc_ids,
                            reply_to=reply_to,
                            extend_reasoning=extend_reasoning,
                        )
                    )
                    return
                if len(parts) == 4 and parts[3] == "regenerate":
                    conv_id = parts[2]
                    model_override = str(data["model"]) if "model" in data and data["model"] is not None else None
                    extend_reasoning = bool(data.get("extend_reasoning"))
                    self._stream_sse(
                        cur_ctx.engine.regenerate_last(
                            conv_id,
                            model_override=model_override,
                            extend_reasoning=extend_reasoning,
                        )
                    )
                    return
                if len(parts) == 6 and parts[3] == "messages" and parts[5] == "edit":
                    conv_id = parts[2]
                    try:
                        msg_id = int(parts[4])
                        updated = cur_ctx.store.edit_user_message_and_truncate(
                            conv_id, msg_id, str(data.get("content") or "")
                        )
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                    if not updated:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "User message not found"})
                        return
                    self._send_json(HTTPStatus.OK, {"message": updated})
                    return
                if len(parts) == 6 and parts[3] == "messages" and parts[5] == "branch":
                    conv_id = parts[2]
                    try:
                        msg_id = int(parts[4])
                    except ValueError:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid message ID"})
                        return
                    branched = cur_ctx.store.branch_conversation_at(conv_id, msg_id)
                    if not branched:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Message not found"})
                        return
                    self._send_json(HTTPStatus.CREATED, {"conversation": branched})
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_PATCH(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            cur_ctx = self._ctx()
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            if parsed.path == "/api/settings":
                data = self._read_json_body()
                if data is None:
                    return
                updated = cur_ctx.store.update_settings(data)
                self._send_json(HTTPStatus.OK, {"settings": updated})
                return
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "memories":
                data = self._read_json_body()
                if data is None:
                    return
                try:
                    updated_mem = cur_ctx.store.update_memory(parts[2], str(data.get("content") or ""))
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                if not updated_mem:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Memory not found"})
                    return
                self._send_json(HTTPStatus.OK, {"memory": updated_mem})
                return
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "providers":
                data = self._read_json_body()
                if data is None:
                    return
                raw_url = data.get("base_url")
                if raw_url is not None:
                    try:
                        raw_url = ensure_safe_provider_url(str(raw_url), allow_private=cur_ctx.allow_private_providers)
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                models = data.get("models")
                if isinstance(models, str):
                    models = [m.strip() for m in models.split(",") if m.strip()]
                updated = cur_ctx.store.update_provider(
                    parts[2],
                    name=data.get("name"),
                    provider_type=data.get("provider_type"),
                    base_url=raw_url,
                    api_key=data.get("api_key"),
                    models=models,
                    enabled=data.get("enabled"),
                )
                if not updated:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Provider not found"})
                    return
                self._send_json(HTTPStatus.OK, {"provider": updated})
                return
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "projects":
                data = self._read_json_body()
                if data is None:
                    return
                try:
                    updated_proj = cur_ctx.store.update_project(
                        parts[2],
                        name=data.get("name"),
                        color=data.get("color"),
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                if not updated_proj:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Project not found"})
                    return
                self._send_json(HTTPStatus.OK, {"project": updated_proj})
                return
            if len(parts) == 6 and parts[0] == "api" and parts[1] == "conversations" and parts[3] == "messages" and parts[5] == "feedback":
                data = self._read_json_body()
                if data is None:
                    return
                try:
                    msg_id = int(parts[4])
                    updated_msg = cur_ctx.store.set_message_feedback(parts[2], msg_id, data.get("feedback"))
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                if not updated_msg:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Message not found"})
                    return
                self._send_json(HTTPStatus.OK, {"message": updated_msg})
                return
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "conversations":
                data = self._read_json_body()
                if data is None:
                    return
                raw_mode = data.get("mode")
                if raw_mode is not None and raw_mode not in MODE_PRESETS:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unknown mode: {raw_mode!r}"})
                    return
                proj_update = (str(data["project_id"]) if data["project_id"] is not None else "") if "project_id" in data else None
                conv = cur_ctx.store.update_conversation(
                    parts[2],
                    title=data.get("title"),
                    mode=raw_mode,
                    model=data.get("model"),
                    system_prompt=data.get("system_prompt"),
                    verification_mode=data.get("verification_mode"),
                    source_mode=data.get("source_mode"),
                    web_search=data.get("web_search"),
                    saved=data.get("saved"),
                    pinned=data.get("pinned"),
                    project_id=proj_update,
                )
                if not conv:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Conversation not found"})
                    return
                self._send_json(HTTPStatus.OK, {"conversation": conv})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_DELETE(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            cur_ctx = self._ctx()
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "conversations":
                deleted = cur_ctx.store.delete_conversation(parts[2])
                if not deleted:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Conversation not found"})
                    return
                self._send_json(HTTPStatus.OK, {"deleted": True})
                return
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "documents":
                try:
                    deleted = cur_ctx.store.delete_document(parts[2])
                except ValueError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                    return
                if not deleted:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Document not found"})
                    return
                self._send_json(HTTPStatus.OK, {"deleted": True})
                return
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "providers":
                deleted = cur_ctx.store.delete_provider(parts[2])
                if not deleted:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Provider not found"})
                    return
                self._send_json(HTTPStatus.OK, {"deleted": True})
                return
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "memories":
                deleted = cur_ctx.store.delete_memory(parts[2])
                if not deleted:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Memory not found"})
                    return
                self._send_json(HTTPStatus.OK, {"deleted": True})
                return
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "projects":
                deleted = cur_ctx.store.delete_project(parts[2])
                if not deleted:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Project not found"})
                    return
                self._send_json(HTTPStatus.OK, {"deleted": True})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def _read_json_body(self) -> Optional[dict[str, Any]]:
            raw_len = self.headers.get("Content-Length") or "0"
            try:
                length = int(raw_len)
            except (TypeError, ValueError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
                return None
            if length < 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Negative Content-Length is not allowed"})
                return None
            if length == 0:
                return {}
            max_bytes = 4 * 1024 * 1024 if os.environ.get("VERCEL") else 24 * 1024 * 1024
            if length > max_bytes:
                self.close_connection = True
                limit_mb = max_bytes // (1024 * 1024)
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": f"Payload exceeds {limit_mb} MB limit"})
                return None
            self._start_read_deadline()
            try:
                raw = self.rfile.read(length)
            finally:
                self._end_read_deadline()
            if len(raw) != length:
                self.close_connection = True
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Incomplete request body"})
                return None
            try:
                decoded = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return None
            if not isinstance(decoded, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
                return None
            return decoded

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_static(self, filename: str, content_type: str) -> None:
            file_path = STATIC_DIR / filename
            if not file_path.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Asset not found"})
                return
            body = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self._send_security_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _stream_raw_sse(self, events: Any) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                for ev in events:
                    line = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()
            except Exception as exc:
                err_line = f"data: {json.dumps({'error': str(exc)})}\n\n".encode("utf-8")
                try:
                    self.wfile.write(err_line)
                    self.wfile.flush()
                except OSError:
                    pass

        def _stream_sse(self, events: Any) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            try:
                for ev in events:
                    payload: dict[str, Any] = {"type": ev.type}
                    if ev.text:
                        payload["text"] = ev.text
                    if ev.sources is not None:
                        payload["sources"] = ev.sources
                    if ev.step is not None:
                        payload["step"] = ev.step
                    if ev.message is not None:
                        payload["message"] = ev.message
                    if ev.error:
                        payload["error"] = ev.error
                    line = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            finally:
                close_events = getattr(events, "close", None)
                if callable(close_events):
                    close_events()

    return ChatRequestHandler


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: str = "offline_chat.db",
    backend_type: str = "ollama",
    base_url: Optional[str] = None,
    default_model: str = "",
    strict_offline: bool = True,
    allow_server_sandbox: Optional[bool] = None,
    allow_private_providers: Optional[bool] = None,
    knowledge_folder: Optional[Path] = None,
    desktop_passwordless: bool = False,
) -> tuple[ThreadingHTTPServer, ChatAppContext]:
    """Build the local HTTP server and return `(server, context)`."""
    if desktop_passwordless and (host != "127.0.0.1" or not strict_offline or knowledge_folder is None
                                 or os.environ.get("VERCEL") or os.environ.get("CLOUD_RUN")):
        raise ValueError("Automatic desktop access requires a local Knowledge Folder workspace.")
    store = OfflineStore(db_path)
    folder = None
    try:
        if knowledge_folder is not None or store.knowledge_root() is not None:
            if host not in {"127.0.0.1", "localhost"} or not strict_offline or os.environ.get("VERCEL") or os.environ.get("CLOUD_RUN"):
                raise ValueError("Knowledge Folder workspaces require a local server and a local model.")
        if knowledge_folder is not None:
            folder = KnowledgeFolder(knowledge_folder, store)
    except (OSError, ValueError):
        store.close()
        raise
    try:
        backend = create_backend(
            backend_type,
            base_url=base_url,
            strict_offline=strict_offline,
        )
    except (OSError, ValueError):
        store.close()
        raise
    engine = ChatEngine(store, backend, default_model=default_model)
    ctx = ChatAppContext(
        store,
        engine,
        strict_offline=strict_offline,
        allow_server_sandbox=allow_server_sandbox,
        allow_private_providers=allow_private_providers,
        knowledge_folder=folder,
    )
    server = WorkspaceHTTPServer((host, port), make_handler(ctx))
    server.desktop_passwordless = desktop_passwordless
    return server, ctx


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline-first local Web UI for casual & professional AI chat."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--db",
        default=str(Path(__file__).resolve().parent / "offline_chat.db"),
        help="SQLite database path",
    )
    parser.add_argument(
        "--backend",
        default="ollama",
        choices=["ollama", "openai-compat"],
        help="Local inference backend (default: ollama)",
    )
    parser.add_argument("--base-url", default=None, help="Override local backend URL")
    parser.add_argument("--model", default="", help="Default local model name")
    parser.add_argument("--knowledge-folder", type=Path, help="Existing local folder to index from Settings")
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow non-loopback backend URLs (disables strict offline guard)",
    )
    args = parser.parse_args(argv)

    try:
        server, ctx = create_server(
            host=args.host,
            port=args.port,
            db_path=args.db,
            backend_type=args.backend,
            base_url=args.base_url,
            default_model=args.model,
            strict_offline=not args.allow_remote,
            knowledge_folder=args.knowledge_folder,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Offline Chatbot running at http://{args.host}:{args.port}")
    print(f"Database: {args.db} | Backend: {ctx.engine.backend.name} ({ctx.engine.backend.base_url})")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()
        ctx.store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
