"""Turso workspace snapshots with optimistic concurrency protection."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any, Optional
from http.client import HTTPSConnection
from urllib.parse import urlsplit


class TursoSyncError(RuntimeError):
    """The remote snapshot could not be read or written safely."""


class TursoSyncConflict(TursoSyncError):
    """The local workspace and remote snapshot no longer share a base."""


def _turso_http_url(raw_url: str) -> str:
    url = (raw_url or "").strip().rstrip("/")
    if url.startswith("libsql://"):
        url = "https://" + url[len("libsql://") :]
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment
            or any(c.isspace() or ord(c) < 32 or c == chr(92) for c in url)):
        raise TursoSyncError("Configure a direct HTTPS or libsql Turso endpoint.")
    return url


def is_turso_configured() -> bool:
    return bool((os.environ.get("TURSO_DATABASE_URL") or "").strip()
                and (os.environ.get("TURSO_AUTH_TOKEN") or "").strip())


def _turso_pipeline(statements: list[dict[str, Any]], *, timeout: float = 6.0) -> list[dict[str, Any]]:
    base_url = _turso_http_url(os.environ.get("TURSO_DATABASE_URL") or "")
    token = (os.environ.get("TURSO_AUTH_TOKEN") or "").strip()
    if not base_url or not token:
        raise TursoSyncError("Turso environment variables are not configured.")
    body = json.dumps({"requests": [{"type": "execute", "stmt": s} for s in statements] + [{"type": "close"}]}).encode("utf-8")
    endpoint = urlsplit(base_url)
    # HTTPSConnection verifies TLS and never follows redirects or consults proxy settings.
    conn = HTTPSConnection(endpoint.hostname, endpoint.port, timeout=timeout)
    try:
        conn.request("POST", endpoint.path + "/v2/pipeline", body=body,
                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        with conn.getresponse() as resp:
            if resp.status != 200:
                raise TursoSyncError(f"Turso returned HTTP {resp.status}; sync stopped.")
            parsed = json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()
    results = parsed.get("results") or []
    if len(results) < len(statements) or any(r.get("type") != "ok" for r in results[:len(statements)]):
        raise TursoSyncError("Turso rejected a snapshot operation.")
    return results


def _rows(results: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    return (((results[0].get("response") or {}).get("result") or {}).get("rows")) or []


def _has_version_column() -> bool:
    return bool(_rows(_turso_pipeline([{"sql": "SELECT name FROM pragma_table_info('nexus_vault_snapshots') WHERE name = 'version'"}])))


def turso_ensure_table() -> None:
    """Upgrade old snapshot tables and reject writes from unversioned clients."""
    _turso_pipeline([{"sql": (
        "CREATE TABLE IF NOT EXISTS nexus_vault_snapshots (workspace_id TEXT PRIMARY KEY, "
        "payload_json TEXT NOT NULL, updated_at TEXT NOT NULL, version TEXT NOT NULL DEFAULT '')"
    )}])
    if not _has_version_column():
        try:
            _turso_pipeline([{"sql": "ALTER TABLE nexus_vault_snapshots ADD COLUMN version TEXT NOT NULL DEFAULT ''"}])
        except TursoSyncError:
            # Another instance may have completed the migration concurrently.
            if not _has_version_column():
                raise
    _turso_pipeline([{"sql": (
        "CREATE TRIGGER IF NOT EXISTS nexus_vault_require_version "
        "BEFORE UPDATE ON nexus_vault_snapshots WHEN NEW.version = OLD.version "
        "BEGIN SELECT RAISE(ABORT, 'Snapshot version required'); END"
    )}])


def turso_load_snapshot_version(workspace_id: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    if not is_turso_configured():
        raise TursoSyncError("Turso environment variables are not configured.")
    turso_ensure_table()
    rows = _rows(_turso_pipeline([{
        "sql": "SELECT payload_json, version FROM nexus_vault_snapshots WHERE workspace_id = ? LIMIT 1",
        "args": [{"type": "text", "value": str(workspace_id)}],
    }]))
    if not rows:
        return None, None
    if len(rows[0]) < 2 or not isinstance(rows[0][0], dict) or not isinstance(rows[0][1], dict):
        raise TursoSyncError("Turso returned an invalid snapshot.")
    payload = json.loads(rows[0][0].get("value") or "")
    version = rows[0][1].get("value")
    if not isinstance(payload, dict) or not isinstance(version, str):
        raise TursoSyncError("Turso returned an invalid snapshot.")
    return payload, version


def turso_load_snapshot(workspace_id: str) -> Optional[dict[str, Any]]:
    """Fetch a snapshot; retained for callers that only need its contents."""
    if not is_turso_configured():
        return None
    return turso_load_snapshot_version(workspace_id)[0]


def turso_save_snapshot(workspace_id: str, payload: dict[str, Any], updated_at: str, *, expected_version: Optional[str]) -> str:
    """Create or update a snapshot only if its version is still the observed base."""
    turso_ensure_table()
    version = uuid.uuid4().hex
    args = [{"type": "text", "value": value} for value in (json.dumps(payload), str(updated_at), version, str(workspace_id))]
    if expected_version is None:
        sql = ("INSERT INTO nexus_vault_snapshots (payload_json, updated_at, version, workspace_id) "
               "VALUES (?, ?, ?, ?) ON CONFLICT(workspace_id) DO NOTHING RETURNING version")
    else:
        sql = ("UPDATE nexus_vault_snapshots SET payload_json = ?, updated_at = ?, version = ? "
               "WHERE workspace_id = ? AND version = ? RETURNING version")
        args.append({"type": "text", "value": expected_version})
    rows = _rows(_turso_pipeline([{"sql": sql, "args": args}]))
    if not rows:
        raise TursoSyncConflict("The cloud snapshot changed. Back up local data before restoring a fresh workspace.")
    return version


def prepare_turso_sync(store: Any, workspace_id: str) -> dict[str, int]:
    """Establish a version only from a known empty cloud or a restored empty local store."""
    snapshot, remote_version = turso_load_snapshot_version(workspace_id)
    # Keep the empty check, restore, and recorded base indivisible with respect
    # to local edits; other requests must not change the workspace in between.
    with store._lock:
        known, base = store.turso_sync_base(workspace_id)
        if known:
            if base != remote_version:
                raise TursoSyncConflict("The cloud snapshot changed. Back up local data before restoring a fresh workspace.")
            return {"memories": 0, "projects": 0, "conversations": 0}
        if snapshot is None:
            store.set_turso_sync_base(workspace_id, None)
            return {"memories": 0, "projects": 0, "conversations": 0}
        if not store.is_empty_for_turso_restore():
            raise TursoSyncConflict("Local and cloud workspaces both contain data. Back up local data and restore into a fresh workspace.")
        restored = store.restore_vault(snapshot)
        store.set_turso_sync_base(workspace_id, remote_version)
        return restored
