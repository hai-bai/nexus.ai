"""Vercel Python Serverless entrypoint exposing Nexus with per-visitor workspace isolation."""

from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import re
import sys
import threading

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR.parent))

from offline_chatbot.app import ChatAppContext, make_handler
from offline_chatbot.backends import create_backend, detect_env_cloud_backend
from offline_chatbot.engine import ChatEngine
from offline_chatbot.storage import OfflineStore
from offline_chatbot.turso_sync import is_turso_configured, turso_load_snapshot

os.environ.setdefault("VERCEL", "1")

_SAFE_WS_RE = re.compile(r"^[A-Za-z0-9_-]{6,48}$")
_CTX_LOCK = threading.Lock()
_WORKSPACES: OrderedDict[str, ChatAppContext] = OrderedDict()
_MAX_CACHED_WORKSPACES = 24


def _extract_workspace_id(request_handler: object) -> str:
    """Resolve a sanitized visitor workspace ID from header/cookie so friends stay isolated."""
    headers = getattr(request_handler, "headers", None)
    if headers is not None:
        hdr_ws = (headers.get("X-Nexus-Workspace") or "").strip()
        if _SAFE_WS_RE.match(hdr_ws):
            return hdr_ws
        cookie_hdr = headers.get("Cookie") or ""
        m = re.search(r"(?:^|;\s*)nexus_ws=([A-Za-z0-9_-]{6,48})\b", cookie_hdr)
        if m:
            return m.group(1)
    env_ws = (os.environ.get("NEXUS_WORKSPACE_ID") or "default").strip()
    return env_ws if _SAFE_WS_RE.match(env_ws) else "default"


def _build_serverless_context(workspace_id: str = "default") -> ChatAppContext:
    os.environ.setdefault("VERCEL", "1")
    explicit_db = os.environ.get("NEXUS_DB_PATH")
    if explicit_db:
        db_path = explicit_db
    elif workspace_id == "default":
        db_path = "/tmp/offline_chat.db"
    else:
        db_path = f"/tmp/nexus_ws_{workspace_id}.db"

    backend_type = os.environ.get("NEXUS_BACKEND", "ollama")
    base_url = os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or None
    default_model = os.environ.get("NEXUS_DEFAULT_MODEL", "")
    strict_offline = os.environ.get("NEXUS_STRICT_OFFLINE", "").lower() in ("1", "true")

    store = OfflineStore(db_path)
    if (
        workspace_id == (os.environ.get("NEXUS_WORKSPACE_ID") or "default")
        and is_turso_configured()
        and store.get_stats().get("conversations", 0) == 0
    ):
        try:
            snap = turso_load_snapshot(workspace_id)
            if snap:
                store.restore_vault(snap)
        except Exception:
            pass

    cloud_env = detect_env_cloud_backend() if not base_url else None
    if cloud_env is not None:
        backend, env_model, _label = cloud_env
        if not default_model:
            default_model = env_model
    else:
        backend = create_backend(
            backend_type,
            base_url=base_url,
            strict_offline=strict_offline,
        )
    engine = ChatEngine(store, backend, default_model=default_model)
    return ChatAppContext(
        store,
        engine,
        strict_offline=strict_offline,
        allow_server_sandbox=False,
        allow_private_providers=False,
    )


def _resolve_workspace_context(request_handler: object) -> ChatAppContext:
    ws_id = _extract_workspace_id(request_handler)
    with _CTX_LOCK:
        if ws_id in _WORKSPACES:
            _WORKSPACES.move_to_end(ws_id)
            return _WORKSPACES[ws_id]
        ctx = _build_serverless_context(ws_id)
        _WORKSPACES[ws_id] = ctx
        while len(_WORKSPACES) > _MAX_CACHED_WORKSPACES:
            _old_id, old_ctx = _WORKSPACES.popitem(last=False)
            try:
                old_ctx.store.close()
            except Exception:
                pass
        return ctx


_CTX = _build_serverless_context("default")
_BaseHandler = make_handler(_resolve_workspace_context)


class handler(_BaseHandler):  # noqa: N801 - Vercel expects lowercase `handler`
    """Vercel Python HTTP request handler with per-visitor isolation and cloud safety."""
