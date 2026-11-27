"""Zero-dependency Turso (libSQL Hrana v2 HTTP) workspace snapshot sync for Vercel serverless."""

from __future__ import annotations

import json
import os
from typing import Any, Optional
from urllib.request import Request, urlopen


def _turso_http_url(raw_url: str) -> str:
    url = (raw_url or "").strip().rstrip("/")
    if url.startswith("libsql://"):
        return "https://" + url[len("libsql://") :]
    return url


def is_turso_configured() -> bool:
    """Return True when both `TURSO_DATABASE_URL` and `TURSO_AUTH_TOKEN` are set."""
    return bool(
        (os.environ.get("TURSO_DATABASE_URL") or "").strip()
        and (os.environ.get("TURSO_AUTH_TOKEN") or "").strip()
    )


def _turso_pipeline(statements: list[dict[str, Any]], *, timeout: float = 6.0) -> list[dict[str, Any]]:
    base_url = _turso_http_url(os.environ.get("TURSO_DATABASE_URL") or "")
    token = (os.environ.get("TURSO_AUTH_TOKEN") or "").strip()
    if not base_url or not token:
        raise RuntimeError("Turso environment variables are not configured.")

    body = json.dumps({"requests": [{"type": "execute", "stmt": s} for s in statements] + [{"type": "close"}]}).encode("utf-8")
    req = Request(
        f"{base_url}/v2/pipeline",
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urlopen(req, timeout=timeout) as resp:
        parsed = json.loads(resp.read().decode("utf-8"))
    return parsed.get("results") or []


def turso_ensure_table() -> None:
    """Create the snapshot table in Turso if it does not yet exist."""
    _turso_pipeline(
        [
            {
                "sql": (
                    "CREATE TABLE IF NOT EXISTS nexus_vault_snapshots ("
                    "workspace_id TEXT PRIMARY KEY, "
                    "payload_json TEXT NOT NULL, "
                    "updated_at TEXT NOT NULL)"
                )
            }
        ]
    )


def turso_save_snapshot(workspace_id: str, payload: dict[str, Any], updated_at: str) -> None:
    """Persist the serialized workspace vault JSON snapshot into Turso."""
    turso_ensure_table()
    _turso_pipeline(
        [
            {
                "sql": (
                    "INSERT INTO nexus_vault_snapshots (workspace_id, payload_json, updated_at) "
                    "VALUES (?, ?, ?) "
                    "ON CONFLICT(workspace_id) DO UPDATE SET "
                    "payload_json = excluded.payload_json, updated_at = excluded.updated_at"
                ),
                "args": [
                    {"type": "text", "value": str(workspace_id)},
                    {"type": "text", "value": json.dumps(payload)},
                    {"type": "text", "value": str(updated_at)},
                ],
            }
        ]
    )


def turso_load_snapshot(workspace_id: str) -> Optional[dict[str, Any]]:
    """Fetch a previously stored workspace JSON snapshot from Turso if available."""
    if not is_turso_configured():
        return None
    turso_ensure_table()
    results = _turso_pipeline(
        [
            {
                "sql": "SELECT payload_json FROM nexus_vault_snapshots WHERE workspace_id = ? LIMIT 1",
                "args": [{"type": "text", "value": str(workspace_id)}],
            }
        ]
    )
    if not results or results[0].get("type") == "error":
        return None
    rows = (((results[0].get("response") or {}).get("result") or {}).get("rows")) or []
    if not rows or not rows[0]:
        return None
    cell = rows[0][0]
    raw_json = cell.get("value") if isinstance(cell, dict) else None
    if not raw_json:
        return None
    return json.loads(raw_json)
