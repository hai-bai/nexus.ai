"""Vercel Python Serverless entrypoint exposing Nexus for the authenticated owner."""

from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR.parent))

from offline_chatbot.app import ChatAppContext, make_handler
from offline_chatbot.backends import create_backend, detect_env_cloud_backend
from offline_chatbot.engine import ChatEngine
from offline_chatbot.storage import OfflineStore
from offline_chatbot.turso_sync import is_turso_configured, turso_load_snapshot

os.environ.setdefault("VERCEL", "1")

def _build_serverless_context(workspace_id: str = "default") -> ChatAppContext:
    os.environ.setdefault("VERCEL", "1")
    explicit_db = os.environ.get("NEXUS_DB_PATH")
    if explicit_db:
        db_path = explicit_db
    elif workspace_id == "default":
        db_path = "/tmp/offline_chat.db"
    else:
        db_path = "/tmp/nexus_owner.db"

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


# This deployment has one owner. Client headers and cookies never select storage.
_CTX = _build_serverless_context(os.environ.get("NEXUS_WORKSPACE_ID") or "default")


class handler(make_handler(_CTX)):
    """Password-protected owner workspace."""
