"""SQLite + FTS5 persistence for conversations, messages, and local documents."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import uuid
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, BinaryIO, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "did", "do",
    "does", "for", "from", "had", "has", "have", "he", "her", "here", "him",
    "his", "how", "if", "in", "into", "is", "it", "its", "me", "my", "no", "not",
    "of", "on", "or", "our", "out", "please", "she", "so", "some", "tell", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "to", "too", "us", "use", "was", "we", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
    "answer", "explain", "help",
}


def _sanitize_fts_query(query: str) -> str:
    """Convert raw user text into a high-signal FTS5 query ignoring noisy stopwords."""
    raw_tokens = re.findall(r"[A-Za-z0-9_]{1,}", query)
    meaningful: list[str] = []
    fallback: list[str] = []
    for token in raw_tokens:
        low = token.lower()
        if len(low) >= 2 and low not in fallback:
            fallback.append(low)
        if (low.isdigit() or len(low) >= 2) and low not in _STOPWORDS and low not in meaningful:
            meaningful.append(low)
    chosen = (meaningful or fallback)[:12]
    if not chosen:
        return ""
    return " OR ".join(f'"{t}"' for t in chosen)


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> list[str]:
    """Split text into overlapping chunks preferring paragraph/line boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            split_at = cleaned.rfind("\n\n", start + chunk_size // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind("\n", start + chunk_size // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start + chunk_size // 2, end)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        start = max(end - overlap, start + 1)
    return chunks


SENSITIVE_FILENAMES = {
    ".env",
    ".env.local",
    ".env.production",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "authorized_keys",
    "known_hosts",
    "credentials",
    ".netrc",
}
SENSITIVE_EXTENSIONS = {".pem", ".key", ".p12", ".pfx", ".kdbx"}


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal and reject sensitive secret filenames."""
    raw = (filename or "").replace("\\", "/").strip()
    if ".." in raw.split("/"):
        raise ValueError("Path traversal ('..') is not allowed in filenames.")
    base = Path(raw).name.strip()
    if not base or base in (".", ".."):
        raise ValueError("Invalid filename.")
    lower = base.lower()
    if lower in SENSITIVE_FILENAMES or lower.startswith(".env.") or Path(lower).suffix in SENSITIVE_EXTENSIONS:
        raise ValueError(f"Refusing sensitive file '{base}' for security.")
    return base


MAX_DOCUMENT_TEXT_BYTES = 16 * 1024 * 1024
PDF_TIMEOUT_SECONDS = 60


def extract_pdf_text(source: BinaryIO, filename: str) -> str:
    """Extract from a file descriptor, with bounded output and processing time."""
    pdftotext_bin = shutil.which("pdftotext")
    if not pdftotext_bin:
        raise RuntimeError("PDF extraction requires 'pdftotext' (poppler-utils) on PATH.")
    with subprocess.Popen(
        [pdftotext_bin, "-layout", "-", "-"],
        stdin=source,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as proc:
        timer = threading.Timer(PDF_TIMEOUT_SECONDS, proc.kill)
        timer.start()
        try:
            assert proc.stdout is not None
            output = proc.stdout.read(MAX_DOCUMENT_TEXT_BYTES + 1)
            if len(output) > MAX_DOCUMENT_TEXT_BYTES:
                raise RuntimeError("PDF extracted text exceeds 16 MiB. Split the PDF into smaller files.")
            if proc.wait() != 0:
                raise RuntimeError(f"Could not extract text from PDF '{filename}' within the processing limits.")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
            timer.join()
    text = output.decode("utf-8", errors="replace").strip()
    if not text:
        raise RuntimeError(f"No selectable text found in PDF '{filename}'. Apply OCR first or attach page photos.")
    return text


def extract_document_text(filename: str, raw_bytes: bytes) -> str:
    """Extract readable text from TXT/MD/code, DOCX, or PDF offline."""
    safe_name = sanitize_filename(filename)
    suffix = Path(safe_name).suffix.lower()
    if suffix == ".pdf":
        with tempfile.TemporaryFile() as source:
            source.write(raw_bytes)
            source.seek(0)
            return extract_pdf_text(source, safe_name)
    if suffix == ".docx":
        try:
            import io
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                info = zf.getinfo("word/document.xml")
                if info.file_size > 20 * 1024 * 1024:
                    raise RuntimeError(f"DOCX '{filename}' XML payload exceeds 20 MB limit.")
                with zf.open(info) as doc_stream:
                    xml_bytes = doc_stream.read(20 * 1024 * 1024 + 1)
                if len(xml_bytes) > 20 * 1024 * 1024:
                    raise RuntimeError(f"DOCX '{filename}' XML payload exceeds 20 MB limit.")
            root = ET.fromstring(xml_bytes)
            paragraphs: list[str] = []
            for p in root.iter():
                if p.tag.endswith("}p"):
                    runs = [t.text for t in p.iter() if t.tag.endswith("}t") and t.text]
                    if runs:
                        paragraphs.append("".join(runs))
            text = "\n\n".join(paragraphs).strip()
            if not text:
                raise RuntimeError(f"DOCX '{filename}' contains no extractable text.")
            return text
        except Exception as exc:
            raise RuntimeError(f"Failed to read DOCX '{filename}': {exc}") from exc
    return raw_bytes.decode("utf-8", errors="replace")


@dataclass
class DocumentHit:
    """A ranked local document snippet retrieved via FTS5."""

    document_id: str
    filename: str
    chunk_index: int
    content: str
    score: float


DEFAULT_SETTINGS: dict[str, Any] = {
    "theme": "dark",
    "accent": "blue",
    "font_size": "medium",
    "density": "comfortable",
    "default_mode": "nexus",
    "default_model": "",
    "default_verification_mode": False,
    "default_source_mode": False,
    "default_web_search": False,
    "show_reasoning": True,
    "customization_enabled": True,
    "user_name": "",
    "user_role": "",
    "answer_style": "",
    "other_info": "",
    "memory_enabled": True,
    "global_system_prompt": "",
    "max_output_tokens": None,
    "max_history_chars": 24000,
}


class OfflineStore:
    """Thread-safe local SQLite store with FTS5 search for chats and documents."""

    def __init__(self, db_path: str | Path = "offline_chat.db") -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            # SQLite uses the database permissions when creating journals and WALs.
            fd = os.open(self.db_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
            try:
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._provider_keys: dict[str, str] = {}
        self._init_schema()
        with self._conn:
            self._conn.execute("UPDATE providers SET api_key = '' WHERE api_key != ''")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'nexus',
                    model TEXT NOT NULL DEFAULT '',
                    system_prompt TEXT NOT NULL DEFAULT '',
                    verification_mode INTEGER NOT NULL DEFAULT 0,
                    source_mode INTEGER NOT NULL DEFAULT 0,
                    web_search INTEGER NOT NULL DEFAULT 0,
                    saved INTEGER NOT NULL DEFAULT 0,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('system', 'user', 'assistant')),
                    content TEXT NOT NULL,
                    thinking TEXT NOT NULL DEFAULT '',
                    images_json TEXT NOT NULL DEFAULT '[]',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv
                    ON messages(conversation_id, id);

                CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                    conversation_id UNINDEXED,
                    content,
                    tokenize = 'porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    conversation_id TEXT,
                    filename TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5(
                    document_id UNINDEXED,
                    conversation_id UNINDEXED,
                    filename,
                    content,
                    tokenize = 'porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS knowledge_folder (
                    slot INTEGER PRIMARY KEY CHECK (slot = 1),
                    root TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS knowledge_files (
                    filename TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL,
                    document_id TEXT NOT NULL UNIQUE REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS providers (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    provider_type TEXT NOT NULL,
                    base_url TEXT NOT NULL,
                    api_key TEXT NOT NULL DEFAULT '',
                    models_json TEXT NOT NULL DEFAULT '[]',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    parent_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
                    color TEXT NOT NULL DEFAULT 'blue',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS nexus_turso_sync_state (
                    workspace_id TEXT PRIMARY KEY,
                    version TEXT
                );

                CREATE TABLE IF NOT EXISTS benchmarks (
                    model_ref TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    provider_label TEXT NOT NULL,
                    is_local INTEGER NOT NULL DEFAULT 1,
                    tier TEXT NOT NULL DEFAULT 'medium',
                    overall_score INTEGER NOT NULL,
                    hallucination_pass_rate INTEGER NOT NULL,
                    avg_latency_ms INTEGER NOT NULL,
                    tokens_per_sec REAL NOT NULL,
                    verdict TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._ensure_migrations()
            self._conn.commit()

    def _ensure_migrations(self) -> None:
        conv_cols = {
            r["name"]
            for r in self._conn.execute("PRAGMA table_info(conversations)").fetchall()
        }
        if "verification_mode" not in conv_cols:
            self._conn.execute(
                "ALTER TABLE conversations ADD COLUMN verification_mode INTEGER NOT NULL DEFAULT 0"
            )
        if "source_mode" not in conv_cols:
            self._conn.execute(
                "ALTER TABLE conversations ADD COLUMN source_mode INTEGER NOT NULL DEFAULT 0"
            )
        if "web_search" not in conv_cols:
            self._conn.execute(
                "ALTER TABLE conversations ADD COLUMN web_search INTEGER NOT NULL DEFAULT 0"
            )
        if "saved" not in conv_cols:
            self._conn.execute(
                "ALTER TABLE conversations ADD COLUMN saved INTEGER NOT NULL DEFAULT 0"
            )
        if "project_id" not in conv_cols:
            self._conn.execute(
                "ALTER TABLE conversations ADD COLUMN project_id TEXT"
            )

        msg_cols = {
            r["name"]
            for r in self._conn.execute("PRAGMA table_info(messages)").fetchall()
        }
        if "images_json" not in msg_cols:
            self._conn.execute(
                "ALTER TABLE messages ADD COLUMN images_json TEXT NOT NULL DEFAULT '[]'"
            )

    def create_conversation(
        self,
        *,
        title: str = "New Chat",
        mode: str = "nexus",
        model: str = "",
        system_prompt: str = "",
        verification_mode: bool = False,
        source_mode: bool = False,
        web_search: bool = False,
        saved: bool = False,
        project_id: Optional[str] = None,
    ) -> dict[str, Any]:
        conv_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        clean_proj = (project_id or "").strip() or None
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conversations (
                    id, title, mode, model, system_prompt,
                    verification_mode, source_mode, web_search, saved, pinned, project_id, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    conv_id,
                    title,
                    mode,
                    model,
                    system_prompt,
                    1 if verification_mode else 0,
                    1 if source_mode else 0,
                    1 if web_search else 0,
                    1 if saved else 0,
                    clean_proj,
                    now,
                    now,
                ),
            )
            self._conn.commit()
        return self.get_conversation(conv_id)  # type: ignore[return-value]

    def get_conversation(self, conv_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE id = ?",
                (conv_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_conversations(self, query: str = "", limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            cleaned = query.strip()
            if not cleaned:
                rows = self._conn.execute(
                    """
                    SELECT c.*,
                           (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
                    FROM conversations c
                    ORDER BY c.pinned DESC, c.updated_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]

            fts_q = _sanitize_fts_query(cleaned)
            like_q = f"%{cleaned}%"
            if fts_q:
                rows = self._conn.execute(
                    """
                    SELECT c.*,
                           (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
                    FROM conversations c
                    WHERE c.title LIKE ?
                       OR c.id IN (
                           SELECT conversation_id FROM messages_fts WHERE messages_fts MATCH ?
                       )
                    ORDER BY c.pinned DESC, c.updated_at DESC
                    LIMIT ?
                    """,
                    (like_q, fts_q, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT c.*,
                           (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
                    FROM conversations c
                    WHERE c.title LIKE ?
                    ORDER BY c.pinned DESC, c.updated_at DESC
                    LIMIT ?
                    """,
                    (like_q, limit),
                ).fetchall()
            return [dict(r) for r in rows]

    def update_conversation(
        self,
        conv_id: str,
        *,
        title: Optional[str] = None,
        mode: Optional[str] = None,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        verification_mode: Optional[bool] = None,
        source_mode: Optional[bool] = None,
        web_search: Optional[bool] = None,
        saved: Optional[bool] = None,
        pinned: Optional[bool] = None,
        project_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        updates: list[str] = []
        params: list[Any] = []
        if title is not None:
            updates.append("title = ?")
            params.append(title.strip() or "Untitled")
        if mode is not None:
            updates.append("mode = ?")
            params.append(mode)
        if model is not None:
            updates.append("model = ?")
            params.append(model)
        if system_prompt is not None:
            updates.append("system_prompt = ?")
            params.append(system_prompt)
        if verification_mode is not None:
            updates.append("verification_mode = ?")
            params.append(1 if verification_mode else 0)
        if source_mode is not None:
            updates.append("source_mode = ?")
            params.append(1 if source_mode else 0)
        if web_search is not None:
            updates.append("web_search = ?")
            params.append(1 if web_search else 0)
        if saved is not None:
            updates.append("saved = ?")
            params.append(1 if saved else 0)
        if pinned is not None:
            updates.append("pinned = ?")
            params.append(1 if pinned else 0)
        if project_id is not None:
            updates.append("project_id = ?")
            params.append(project_id.strip() or None)

        if not updates:
            return self.get_conversation(conv_id)

        updates.append("updated_at = ?")
        params.append(_utc_now())
        params.append(conv_id)

        with self._lock:
            self._conn.execute(
                f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            self._conn.commit()
        return self.get_conversation(conv_id)

    def delete_conversation(self, conv_id: str) -> bool:
        with self._lock:
            self._conn.execute("DELETE FROM messages_fts WHERE conversation_id = ?", (conv_id,))
            self._conn.execute("DELETE FROM document_chunks_fts WHERE conversation_id = ?", (conv_id,))
            cur = self._conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def add_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        *,
        thinking: str = "",
        images: Optional[list[dict[str, Any]]] = None,
        sources: Optional[list[dict[str, Any]]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        images_str = json.dumps(images or [])
        sources_str = json.dumps(sources or [])
        metadata_str = json.dumps(metadata or {})
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO messages (
                    conversation_id, role, content, thinking, images_json,
                    sources_json, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (conv_id, role, content, thinking, images_str, sources_str, metadata_str, now),
            )
            msg_id = cur.lastrowid
            self._conn.execute(
                "INSERT INTO messages_fts (rowid, conversation_id, content) VALUES (?, ?, ?)",
                (msg_id, conv_id, content),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conv_id),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
            return self._row_to_message(row)

    def get_messages(self, conv_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conv_id,),
            ).fetchall()
            return [self._row_to_message(r) for r in rows]

    def delete_last_assistant_message(self, conv_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, role FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (conv_id,),
            ).fetchone()
            if not row or row["role"] != "assistant":
                return False
            self._conn.execute("DELETE FROM messages_fts WHERE rowid = ?", (row["id"],))
            self._conn.execute("DELETE FROM messages WHERE id = ?", (row["id"],))
            self._conn.commit()
            return True

    def set_message_feedback(
        self, conv_id: str, msg_id: int, feedback: Optional[str]
    ) -> Optional[dict[str, Any]]:
        """Persist `'up'` / `'down'` (or clear) feedback inside message metadata."""
        fb = (feedback or "").strip().lower()
        if fb not in ("", "up", "down"):
            raise ValueError("Feedback must be 'up', 'down', or empty.")
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM messages WHERE id = ? AND conversation_id = ?",
                (msg_id, conv_id),
            ).fetchone()
            if not row:
                return None
            meta = json.loads(row["metadata_json"] or "{}")
            if fb:
                meta["feedback"] = fb
            else:
                meta.pop("feedback", None)
            self._conn.execute(
                "UPDATE messages SET metadata_json = ? WHERE id = ?",
                (json.dumps(meta), msg_id),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
            return self._row_to_message(updated)

    def edit_user_message_and_truncate(
        self, conv_id: str, msg_id: int, new_content: str
    ) -> Optional[dict[str, Any]]:
        """Update an existing user message and prune all downstream turns after it."""
        cleaned = (new_content or "").strip()
        if not cleaned:
            raise ValueError("Edited message content cannot be empty.")
        now = _utc_now()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM messages WHERE id = ? AND conversation_id = ? AND role = 'user'",
                (msg_id, conv_id),
            ).fetchone()
            if not row:
                return None
            later_rows = self._conn.execute(
                "SELECT id FROM messages WHERE conversation_id = ? AND id > ?",
                (conv_id, msg_id),
            ).fetchall()
            for lr in later_rows:
                self._conn.execute("DELETE FROM messages_fts WHERE rowid = ?", (lr["id"],))
            self._conn.execute(
                "DELETE FROM messages WHERE conversation_id = ? AND id > ?",
                (conv_id, msg_id),
            )
            self._conn.execute(
                "UPDATE messages SET content = ? WHERE id = ?",
                (cleaned, msg_id),
            )
            self._conn.execute("DELETE FROM messages_fts WHERE rowid = ?", (msg_id,))
            self._conn.execute(
                "INSERT INTO messages_fts (rowid, conversation_id, content) VALUES (?, ?, ?)",
                (msg_id, conv_id, cleaned),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conv_id),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
            return self._row_to_message(updated)

    def branch_conversation_at(
        self, conv_id: str, msg_id: int
    ) -> Optional[dict[str, Any]]:
        """Clone a conversation up through `msg_id` (plus scoped docs) as a new branch."""
        orig = self.get_conversation(conv_id)
        if not orig:
            return None
        with self._lock:
            anchor = self._conn.execute(
                "SELECT id FROM messages WHERE id = ? AND conversation_id = ?",
                (msg_id, conv_id),
            ).fetchone()
            if not anchor:
                return None
            history_rows = self._conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? AND id <= ? ORDER BY id ASC",
                (conv_id, msg_id),
            ).fetchall()
            doc_rows = self._conn.execute(
                "SELECT * FROM documents WHERE conversation_id = ? ORDER BY created_at ASC",
                (conv_id,),
            ).fetchall()
            chunk_rows_by_doc: dict[str, list[sqlite3.Row]] = {}
            for d in doc_rows:
                chunk_rows_by_doc[d["id"]] = self._conn.execute(
                    "SELECT * FROM document_chunks WHERE document_id = ? ORDER BY chunk_index ASC",
                    (d["id"],),
                ).fetchall()

        base_title = str(orig.get("title") or "Branch").strip()
        if not base_title.endswith("(Branch)"):
            branch_title = f"{base_title[:48]} (Branch)"
        else:
            branch_title = base_title
        branched = self.create_conversation(
            title=branch_title,
            mode=str(orig.get("mode") or "nexus"),
            model=str(orig.get("model") or ""),
            system_prompt=str(orig.get("system_prompt") or ""),
            verification_mode=bool(orig.get("verification_mode")),
            source_mode=bool(orig.get("source_mode")),
            web_search=bool(orig.get("web_search")),
            saved=bool(orig.get("saved")),
            project_id=orig.get("project_id"),
        )
        new_id = branched["id"]
        for d in doc_rows:
            chunks = chunk_rows_by_doc.get(d["id"], [])
            full_doc = "\n\n".join(c["content"] for c in chunks)
            if full_doc.strip():
                self.index_document(d["filename"], full_doc, conversation_id=new_id)
        for m_row in history_rows:
            m = self._row_to_message(m_row)
            self.add_message(
                new_id,
                m["role"],
                m["content"],
                thinking=m.get("thinking") or "",
                images=m.get("images") or None,
                sources=m.get("sources") or None,
                metadata=m.get("metadata") or None,
            )
        return self.get_conversation(new_id)

    def index_document(
        self,
        filename: str,
        content: str,
        *,
        conversation_id: Optional[str] = None,
        knowledge_fingerprint: Optional[str] = None,
    ) -> dict[str, Any]:
        """Chunk and index a local text/code document into SQLite FTS5."""
        safe_name = sanitize_filename(filename)
        chunks = chunk_text(content)
        doc_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        with self._lock, self._conn:
            if knowledge_fingerprint is not None:
                if conversation_id is not None or not chunks:
                    raise ValueError("Folder documents must contain text and belong to the shared library.")
                existing = self._conn.execute(
                    "SELECT document_id FROM knowledge_files WHERE filename = ?", (safe_name,)
                ).fetchone()
                if existing:
                    doc_id = existing["document_id"]
                    self._delete_document_rows(doc_id)
            self._conn.execute(
                """
                INSERT INTO documents (id, conversation_id, filename, char_count, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (doc_id, conversation_id, safe_name, len(content), len(chunks), now),
            )
            for idx, chunk in enumerate(chunks):
                cur = self._conn.execute(
                    """
                    INSERT INTO document_chunks (document_id, conversation_id, filename, chunk_index, content)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (doc_id, conversation_id, safe_name, idx, chunk),
                )
                self._conn.execute(
                    """
                    INSERT INTO document_chunks_fts (rowid, document_id, conversation_id, filename, content)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (cur.lastrowid, doc_id, conversation_id or "", safe_name, chunk),
                )
            if knowledge_fingerprint is not None:
                self._conn.execute(
                    "INSERT INTO knowledge_files (filename, fingerprint, document_id) VALUES (?, ?, ?)",
                    (safe_name, knowledge_fingerprint, doc_id),
                )
            row = self._conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return dict(row)

    def list_documents(
        self,
        conversation_id: Optional[str] = None,
        *,
        global_only: bool = False,
        include_knowledge: bool = True,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if global_only:
                rows = self._conn.execute(
                    "SELECT * FROM documents WHERE conversation_id IS NULL ORDER BY created_at DESC"
                ).fetchall()
            elif conversation_id:
                rows = self._conn.execute(
                    """
                    SELECT * FROM documents
                    WHERE conversation_id = ? OR conversation_id IS NULL
                    ORDER BY created_at DESC
                    """,
                    (conversation_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM documents ORDER BY created_at DESC"
                ).fetchall()
            if not include_knowledge:
                managed = self.knowledge_entries()
                managed_ids = {r["document_id"] for r in managed.values()}
                return [dict(r) for r in rows if r["id"] not in managed_ids]
            return [dict(r) for r in rows]

    def knowledge_root(self) -> Optional[str]:
        with self._lock:
            row = self._conn.execute("SELECT root FROM knowledge_folder WHERE slot = 1").fetchone()
            return row["root"] if row else None

    def bind_knowledge_root(self, root: str) -> None:
        with self._lock, self._conn:
            if self.knowledge_root() != root:
                for row in self.knowledge_entries().values():
                    self._delete_document_rows(row["document_id"])
                self._conn.execute("INSERT OR REPLACE INTO knowledge_folder (slot, root) VALUES (1, ?)", (root,))

    def knowledge_entries(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                r["filename"]: dict(r)
                for r in self._conn.execute("SELECT filename, fingerprint, document_id FROM knowledge_files")
            }

    def prune_knowledge(self, present: set[str]) -> int:
        with self._lock, self._conn:
            gone = [row["document_id"] for name, row in self.knowledge_entries().items() if name not in present]
            for doc_id in gone:
                self._delete_document_rows(doc_id)
            return len(gone)

    def _delete_document_rows(self, doc_id: str) -> bool:
        self._conn.execute("DELETE FROM document_chunks_fts WHERE document_id = ?", (doc_id,))
        return self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,)).rowcount > 0

    def delete_document(self, doc_id: str) -> bool:
        with self._lock, self._conn:
            if self._conn.execute("SELECT 1 FROM knowledge_files WHERE document_id = ?", (doc_id,)).fetchone():
                raise ValueError("Remove this file from the Knowledge Folder and refresh the index.")
            return self._delete_document_rows(doc_id)

    def clear_global_documents(self) -> int:
        with self._lock, self._conn:
            rows = self.list_documents(global_only=True, include_knowledge=False)
            for row in rows:
                self._delete_document_rows(row["id"])
            return len(rows)

    def search_documents(
        self,
        query: str,
        *,
        conversation_id: Optional[str] = None,
        include_global: bool = True,
        document_ids: Optional[list[str]] = None,
        limit: int = 8,
    ) -> list[DocumentHit]:
        """Search global + conversation-scoped (or explicitly attached) local documents using FTS5 BM25."""
        fts_q = _sanitize_fts_query(query)
        if not fts_q:
            return []

        clean_ids = [str(d).strip() for d in (document_ids or []) if str(d).strip()]
        with self._lock:
            if clean_ids:
                placeholders = ",".join("?" for _ in clean_ids)
                rows = self._conn.execute(
                    f"""
                    SELECT dc.document_id, dc.filename, dc.chunk_index, dc.content,
                           bm25(document_chunks_fts) AS rank
                    FROM document_chunks_fts
                    JOIN document_chunks dc ON dc.id = document_chunks_fts.rowid
                    WHERE document_chunks_fts MATCH ?
                      AND dc.document_id IN ({placeholders})
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    (fts_q, *clean_ids, limit),
                ).fetchall()
            elif conversation_id:
                scope_clause = "(dc.conversation_id = ? OR dc.conversation_id IS NULL)" if include_global else "dc.conversation_id = ?"
                rows = self._conn.execute(
                    f"""
                    SELECT dc.document_id, dc.filename, dc.chunk_index, dc.content,
                           bm25(document_chunks_fts) AS rank
                    FROM document_chunks_fts
                    JOIN document_chunks dc ON dc.id = document_chunks_fts.rowid
                    WHERE document_chunks_fts MATCH ?
                      AND {scope_clause}
                    ORDER BY (dc.conversation_id IS NOT NULL) DESC, rank ASC
                    LIMIT ?
                    """,
                    (fts_q, conversation_id, limit),
                ).fetchall()
            elif include_global:
                rows = self._conn.execute(
                    """
                    SELECT dc.document_id, dc.filename, dc.chunk_index, dc.content,
                           bm25(document_chunks_fts) AS rank
                    FROM document_chunks_fts
                    JOIN document_chunks dc ON dc.id = document_chunks_fts.rowid
                    WHERE document_chunks_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    (fts_q, limit),
                ).fetchall()
            else:
                rows = []

        return [
            DocumentHit(
                document_id=row["document_id"],
                filename=row["filename"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                score=float(-row["rank"]),
            )
            for row in rows
        ]

    def get_overview_chunks(
        self,
        *,
        conversation_id: Optional[str] = None,
        include_global: bool = True,
        document_ids: Optional[list[str]] = None,
        limit: int = 4,
    ) -> list[DocumentHit]:
        """Fallback overview chunks for explicitly attached files or active Database queries."""
        clean_ids = [str(d).strip() for d in (document_ids or []) if str(d).strip()]
        with self._lock:
            if clean_ids:
                placeholders = ",".join("?" for _ in clean_ids)
                rows = self._conn.execute(
                    f"""
                    SELECT dc.document_id, dc.filename, dc.chunk_index, dc.content
                    FROM document_chunks dc
                    JOIN documents d ON d.id = dc.document_id
                    WHERE dc.document_id IN ({placeholders}) AND dc.chunk_index <= 2
                    ORDER BY d.created_at DESC, dc.chunk_index ASC
                    LIMIT ?
                    """,
                    (*clean_ids, limit),
                ).fetchall()
            elif conversation_id:
                scope = "(dc.conversation_id = ? OR dc.conversation_id IS NULL)" if include_global else "dc.conversation_id = ?"
                rows = self._conn.execute(
                    f"""
                    SELECT dc.document_id, dc.filename, dc.chunk_index, dc.content
                    FROM document_chunks dc
                    JOIN documents d ON d.id = dc.document_id
                    WHERE {scope} AND dc.chunk_index <= 1
                    ORDER BY d.created_at DESC, dc.chunk_index ASC
                    LIMIT ?
                    """,
                    (conversation_id, limit),
                ).fetchall()
            elif include_global:
                rows = self._conn.execute(
                    """
                    SELECT dc.document_id, dc.filename, dc.chunk_index, dc.content
                    FROM document_chunks dc
                    JOIN documents d ON d.id = dc.document_id
                    WHERE dc.conversation_id IS NULL AND dc.chunk_index <= 1
                    ORDER BY d.created_at DESC, dc.chunk_index ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = []
        return [
            DocumentHit(
                document_id=row["document_id"],
                filename=row["filename"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                score=0.0,
            )
            for row in rows
        ]

    def export_markdown(self, conv_id: str) -> str:
        conv = self.get_conversation(conv_id)
        if not conv:
            raise KeyError(f"Conversation '{conv_id}' not found")
        messages = self.get_messages(conv_id)
        lines = [
            f"# {conv['title']}",
            "",
            f"- **Mode**: `{conv['mode']}`",
            f"- **Model**: `{conv['model'] or 'default'}`",
            f"- **Updated**: `{conv['updated_at']}`",
            "",
        ]
        if conv.get("system_prompt"):
            lines.extend(["## System Prompt", "", conv["system_prompt"], ""])
        lines.append("---")
        lines.append("")
        for msg in messages:
            label = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"### {label}")
            lines.append("")
            lines.append(msg["content"])
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def export_json(self, conv_id: str) -> str:
        conv = self.get_conversation(conv_id)
        if not conv:
            raise KeyError(f"Conversation '{conv_id}' not found")
        payload = {
            "conversation": conv,
            "messages": self.get_messages(conv_id),
            "documents": self.list_documents(conv_id),
        }
        return json.dumps(payload, indent=2) + "\n"

    def turso_sync_base(self, workspace_id: str) -> tuple[bool, Optional[str]]:
        """Return whether a remote base was established and its version, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT version FROM nexus_turso_sync_state WHERE workspace_id = ?", (workspace_id,)
            ).fetchone()
        return (row is not None, row["version"] if row is not None else None)

    def set_turso_sync_base(self, workspace_id: str, version: Optional[str]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO nexus_turso_sync_state (workspace_id, version) VALUES (?, ?) "
                "ON CONFLICT(workspace_id) DO UPDATE SET version = excluded.version",
                (workspace_id, version),
            )

    def is_empty_for_turso_restore(self) -> bool:
        """Never treat a partly populated local workspace as a clean restore target."""
        with self._lock:
            return not any(self._conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                           for table in ("conversations", "messages", "documents", "memories",
                                         "projects", "settings", "providers"))

    def export_vault(self) -> dict[str, Any]:
        """Export portable workspace snapshot (settings, projects, memories, chats) for browser/cloud sync."""
        convs = self.list_conversations(limit=-1)
        full_chats: list[dict[str, Any]] = []
        for conv in convs:
            full_chats.append(
                {
                    "conversation": conv,
                    "messages": self.get_messages(conv["id"]),
                    "documents": [
                        {
                            "filename": d["filename"],
                            "content": "\n\n".join(
                                c["content"]
                                for c in self._conn.execute(
                                    "SELECT content FROM document_chunks WHERE document_id = ? ORDER BY chunk_index ASC",
                                    (d["id"],),
                                ).fetchall()
                            ),
                        }
                        for d in self.list_documents(conv["id"], include_knowledge=False)
                    ],
                }
            )
        return {
            "version": 1,
            "exported_at": _utc_now(),
            "settings": self.get_settings(),
            "projects": self.list_projects(),
            "memories": self.list_memories(limit=-1),
            "conversations": full_chats,
        }

    def restore_vault(self, payload: dict[str, Any]) -> dict[str, int]:
        """Merge a workspace vault snapshot into local SQLite without duplicating existing items."""
        if not isinstance(payload, dict):
            raise ValueError("Vault payload must be a JSON object.")
        restored = {"memories": 0, "projects": 0, "conversations": 0}

        if isinstance(payload.get("settings"), dict):
            self.update_settings(payload["settings"])

        existing_memories = {m["content"] for m in self.list_memories(limit=-1)}
        for mem in reversed(payload.get("memories") or []):
            content = str((mem.get("content") if isinstance(mem, dict) else mem) or "").strip()
            if content and content not in existing_memories:
                self.add_memory(content)
                existing_memories.add(content)
                restored["memories"] += 1

        proj_id_map: dict[str, str] = {}
        existing_projs = {(p["name"], p.get("parent_id")): p["id"] for p in self.list_projects()}
        raw_projs = list(payload.get("projects") or [])
        # Root projects first, then child sub-projects
        for pass_children in (False, True):
            for pr in raw_projs:
                if not isinstance(pr, dict):
                    continue
                old_pid = pr.get("parent_id")
                if bool(old_pid) != pass_children:
                    continue
                name = str(pr.get("name") or "").strip()
                if not name:
                    continue
                mapped_parent = proj_id_map.get(str(old_pid), None) if old_pid else None
                key = (name, mapped_parent)
                if key in existing_projs:
                    proj_id_map[str(pr.get("id") or "")] = existing_projs[key]
                else:
                    created = self.create_project(name=name, parent_id=mapped_parent, color=str(pr.get("color") or "blue"))
                    proj_id_map[str(pr.get("id") or "")] = created["id"]
                    existing_projs[key] = created["id"]
                    restored["projects"] += 1

        existing_keys = {
            (c["title"], c.get("created_at"))
            for c in self.list_conversations(limit=-1)
        }
        for entry in reversed(payload.get("conversations") or []):
            if not isinstance(entry, dict) or not isinstance(entry.get("conversation"), dict):
                continue
            c = entry["conversation"]
            sig = (c.get("title") or "Restored Chat", c.get("created_at"))
            if sig in existing_keys:
                continue
            conv_copy = dict(c)
            if conv_copy.get("project_id"):
                conv_copy["project_id"] = proj_id_map.get(str(conv_copy["project_id"]))
            imported = self.import_conversation({**entry, "conversation": conv_copy})
            for doc in entry.get("documents") or []:
                if isinstance(doc, dict) and doc.get("filename") and doc.get("content"):
                    try:
                        self.index_document(
                            str(doc["filename"]),
                            str(doc["content"]),
                            conversation_id=imported["id"],
                        )
                    except ValueError:
                        pass
            existing_keys.add(sig)
            restored["conversations"] += 1
        return restored

    def get_settings(self) -> dict[str, Any]:
        """Return merged default and persisted user settings."""
        merged = dict(DEFAULT_SETTINGS)
        with self._lock:
            rows = self._conn.execute("SELECT key, value_json FROM settings").fetchall()
        for row in rows:
            key = row["key"]
            if key in DEFAULT_SETTINGS:
                merged[key] = json.loads(row["value_json"])
        return merged

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Validate and persist allowed settings keys."""
        now = _utc_now()
        clean: dict[str, Any] = {}
        for key, value in updates.items():
            if key not in DEFAULT_SETTINGS:
                continue
            if key == "theme" and value not in ("dark", "light", "system"):
                continue
            if key == "accent" and value not in ("mono", "blue", "emerald", "violet", "amber", "rose"):
                continue
            if key == "font_size" and value not in ("small", "medium", "large"):
                continue
            if key == "density" and value not in ("comfortable", "compact"):
                continue
            if key in (
                "default_verification_mode",
                "default_source_mode",
                "default_web_search",
                "show_reasoning",
                "customization_enabled",
                "memory_enabled",
            ):
                value = bool(value)
            if key in ("user_name", "user_role", "answer_style", "other_info"):
                value = str(value or "").strip()[:1000]
            if key == "max_output_tokens":
                value = int(value) if value not in (None, "", 0) and int(value) > 0 else None
            if key == "max_history_chars":
                value = max(2000, min(int(value or 24000), 120000))
            clean[key] = value

        with self._lock:
            for key, value in clean.items():
                self._conn.execute(
                    """
                    INSERT INTO settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (key, json.dumps(value), now),
                )
            self._conn.commit()
        return self.get_settings()

    def get_stats(self) -> dict[str, int]:
        """Return counts of stored conversations, messages, documents, and memories."""
        with self._lock:
            convs = self._conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            msgs = self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            docs = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            mems = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        return {
            "conversations": int(convs),
            "messages": int(msgs),
            "documents": int(docs),
            "memories": int(mems),
        }

    def clear_all_conversations(self) -> int:
        """Delete all stored conversations and their indexed FTS entries."""
        with self._lock:
            count = self._conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            self._conn.execute("DELETE FROM messages_fts")
            self._conn.execute("DELETE FROM document_chunks_fts")
            self._conn.execute("DELETE FROM conversations")
            self._conn.execute("DELETE FROM documents")
            self._conn.commit()
        return int(count)

    def import_conversation(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Restore a saved JSON conversation snapshot into SQLite as a new chat."""
        conv_meta = payload.get("conversation") or {}
        messages = payload.get("messages") or []
        raw_pid = conv_meta.get("project_id")
        valid_pid = None
        if raw_pid:
            with self._lock:
                found_proj = self._conn.execute(
                    "SELECT id FROM projects WHERE id = ?",
                    (str(raw_pid),),
                ).fetchone()
                if found_proj:
                    valid_pid = found_proj["id"]
        conv = self.create_conversation(
            title=str(conv_meta.get("title") or "Imported Chat"),
            mode=str(conv_meta.get("mode") or "nexus"),
            model=str(conv_meta.get("model") or ""),
            system_prompt=str(conv_meta.get("system_prompt") or ""),
            verification_mode=bool(conv_meta.get("verification_mode", False)),
            source_mode=bool(conv_meta.get("source_mode", False)),
            web_search=bool(conv_meta.get("web_search", False)),
            saved=True,
            project_id=valid_pid,
        )
        orig_created = conv_meta.get("created_at")
        if orig_created:
            with self._lock:
                self._conn.execute(
                    "UPDATE conversations SET created_at = ? WHERE id = ?",
                    (str(orig_created), conv["id"]),
                )
                self._conn.commit()
        for msg in messages:
            role = msg.get("role")
            if role not in ("system", "user", "assistant"):
                continue
            self.add_message(
                conv["id"],
                role,
                str(msg.get("content") or ""),
                thinking=str(msg.get("thinking") or ""),
                images=msg.get("images") or [],
                sources=msg.get("sources") or [],
                metadata=msg.get("metadata") or {},
            )
        return self.get_conversation(conv["id"])  # type: ignore[return-value]

    def create_provider(
        self,
        *,
        name: str,
        provider_type: str,
        base_url: str,
        api_key: str = "",
        models: Optional[list[str]] = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        provider_id = uuid.uuid4().hex[:10]
        now = _utc_now()
        clean_models = [m.strip() for m in (models or []) if m and m.strip()]
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO providers (
                    id, name, provider_type, base_url, api_key, models_json, enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    provider_id,
                    name.strip() or provider_type,
                    provider_type.strip().lower(),
                    base_url.strip().rstrip("/"),
                    "",
                    json.dumps(clean_models),
                    1 if enabled else 0,
                    now,
                    now,
                ),
            )
            self._conn.commit()
            self._provider_keys[provider_id] = api_key.strip()
        return self.get_provider(provider_id, include_secrets=False)  # type: ignore[return-value]

    def get_provider(
        self,
        provider_id: str,
        *,
        include_secrets: bool = False,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM providers WHERE id = ?",
                (provider_id,),
            ).fetchone()
            return self._row_to_provider(row, include_secrets=include_secrets) if row else None

    def list_providers(self, *, include_secrets: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM providers ORDER BY created_at ASC"
            ).fetchall()
            return [self._row_to_provider(r, include_secrets=include_secrets) for r in rows]

    def update_provider(
        self,
        provider_id: str,
        *,
        name: Optional[str] = None,
        provider_type: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        models: Optional[list[str]] = None,
        enabled: Optional[bool] = None,
    ) -> Optional[dict[str, Any]]:
        updates: list[str] = []
        params: list[Any] = []
        if name is not None:
            updates.append("name = ?")
            params.append(name.strip() or "Custom AI")
        if provider_type is not None:
            updates.append("provider_type = ?")
            params.append(provider_type.strip().lower())
        if base_url is not None:
            updates.append("base_url = ?")
            params.append(base_url.strip().rstrip("/"))
        if api_key is not None and not api_key.startswith("••••"):
            updates.append("api_key = ?")
            params.append("")
        if models is not None:
            clean_models = [m.strip() for m in models if m and m.strip()]
            updates.append("models_json = ?")
            params.append(json.dumps(clean_models))
        if enabled is not None:
            updates.append("enabled = ?")
            params.append(1 if enabled else 0)

        if not updates:
            return self.get_provider(provider_id, include_secrets=False)

        updates.append("updated_at = ?")
        params.append(_utc_now())
        params.append(provider_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE providers SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            self._conn.commit()
            if api_key is not None and not api_key.startswith("••••"):
                self._provider_keys[provider_id] = api_key.strip()
            elif base_url is not None:
                self._provider_keys.pop(provider_id, None)
        return self.get_provider(provider_id, include_secrets=False)

    def delete_provider(self, provider_id: str) -> bool:
        with self._lock:
            self._provider_keys.pop(provider_id, None)
            cur = self._conn.execute("DELETE FROM providers WHERE id = ?", (provider_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def _row_to_provider(self, row: sqlite3.Row, *, include_secrets: bool) -> dict[str, Any]:
        item = dict(row)
        item["models"] = json.loads(item.pop("models_json", "[]"))
        raw_key = self._provider_keys.get(item["id"], "")
        item["api_key"] = raw_key
        item["has_api_key"] = bool(raw_key)
        if not include_secrets:
            item["api_key"] = f"••••{raw_key[-4:]}" if len(raw_key) >= 4 else ("••••" if raw_key else "")
        return item

    def list_memories(self, query: str = "", limit: int = 200) -> list[dict[str, Any]]:
        cleaned = query.strip()
        with self._lock:
            if not cleaned:
                rows = self._conn.execute(
                    "SELECT * FROM memories ORDER BY created_at ASC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE content LIKE ? ORDER BY created_at ASC LIMIT ?",
                    (f"%{cleaned}%", limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def add_memory(self, content: str) -> dict[str, Any]:
        cleaned = " ".join(content.split()).strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty.")
        mem_id = uuid.uuid4().hex[:10]
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                "INSERT INTO memories (id, content, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (mem_id, cleaned[:1000], now, now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        return dict(row)  # type: ignore[arg-type]

    def update_memory(self, mem_id: str, content: str) -> Optional[dict[str, Any]]:
        cleaned = " ".join(content.split()).strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty.")
        now = _utc_now()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE memories SET content = ?, updated_at = ? WHERE id = ?",
                (cleaned[:1000], now, mem_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        return dict(row) if row else None

    def delete_memory(self, mem_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def clear_all_memories(self) -> int:
        with self._lock:
            count = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            self._conn.execute("DELETE FROM memories")
            self._conn.commit()
        return int(count)

    def create_project(
        self,
        *,
        name: str,
        parent_id: Optional[str] = None,
        color: str = "blue",
    ) -> dict[str, Any]:
        clean_name = " ".join(name.split()).strip()
        if not clean_name:
            raise ValueError("Project name cannot be empty.")
        clean_parent = (parent_id or "").strip() or None
        with self._lock:
            if clean_parent:
                parent_row = self._conn.execute(
                    "SELECT id, parent_id FROM projects WHERE id = ?",
                    (clean_parent,),
                ).fetchone()
                if not parent_row:
                    raise ValueError(f"Parent project '{clean_parent}' not found.")
                if parent_row["parent_id"]:
                    # Flatten cleanly to 2-tier hierarchy (Project -> Sub-project)
                    clean_parent = parent_row["parent_id"]
            proj_id = uuid.uuid4().hex[:10]
            now = _utc_now()
            self._conn.execute(
                """
                INSERT INTO projects (id, name, parent_id, color, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (proj_id, clean_name[:120], clean_parent, color.strip() or "blue", now, now),
            )
            self._conn.commit()
        return self.get_project(proj_id)  # type: ignore[return-value]

    def get_project(self, project_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT p.*,
                       (SELECT COUNT(*) FROM conversations c WHERE c.project_id = p.id) AS conversation_count
                FROM projects p
                WHERE p.id = ?
                """,
                (project_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_projects(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.*,
                       (SELECT COUNT(*) FROM conversations c WHERE c.project_id = p.id) AS conversation_count
                FROM projects p
                ORDER BY COALESCE(p.parent_id, '') ASC, p.created_at ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def update_project(
        self,
        project_id: str,
        *,
        name: Optional[str] = None,
        color: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        updates: list[str] = []
        params: list[Any] = []
        if name is not None:
            cleaned = " ".join(name.split()).strip()
            if not cleaned:
                raise ValueError("Project name cannot be empty.")
            updates.append("name = ?")
            params.append(cleaned[:120])
        if color is not None:
            updates.append("color = ?")
            params.append(color.strip() or "blue")
        if not updates:
            return self.get_project(project_id)
        updates.append("updated_at = ?")
        params.append(_utc_now())
        params.append(project_id)
        with self._lock:
            cur = self._conn.execute(
                f"UPDATE projects SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_project(project_id)

    def delete_project(self, project_id: str) -> bool:
        with self._lock:
            child_ids = [
                r["id"]
                for r in self._conn.execute(
                    "SELECT id FROM projects WHERE parent_id = ?",
                    (project_id,),
                ).fetchall()
            ]
            all_ids = [project_id, *child_ids]
            placeholders = ", ".join("?" for _ in all_ids)
            self._conn.execute(
                f"UPDATE conversations SET project_id = NULL WHERE project_id IN ({placeholders})",
                all_ids,
            )
            cur = self._conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def save_benchmark(
        self,
        *,
        model_ref: str,
        model_name: str,
        provider_label: str,
        is_local: bool,
        tier: str,
        overall_score: int,
        hallucination_pass_rate: int,
        avg_latency_ms: int,
        tokens_per_sec: float,
        verdict: str,
        details: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO benchmarks (
                    model_ref, model_name, provider_label, is_local, tier,
                    overall_score, hallucination_pass_rate, avg_latency_ms,
                    tokens_per_sec, verdict, details_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_ref) DO UPDATE SET
                    model_name = excluded.model_name,
                    provider_label = excluded.provider_label,
                    is_local = excluded.is_local,
                    tier = excluded.tier,
                    overall_score = excluded.overall_score,
                    hallucination_pass_rate = excluded.hallucination_pass_rate,
                    avg_latency_ms = excluded.avg_latency_ms,
                    tokens_per_sec = excluded.tokens_per_sec,
                    verdict = excluded.verdict,
                    details_json = excluded.details_json,
                    updated_at = excluded.updated_at
                """,
                (
                    model_ref,
                    model_name,
                    provider_label,
                    1 if is_local else 0,
                    tier,
                    int(overall_score),
                    int(hallucination_pass_rate),
                    int(avg_latency_ms),
                    float(tokens_per_sec),
                    verdict,
                    json.dumps(details),
                    now,
                ),
            )
            self._conn.commit()
        return {
            "model_ref": model_ref,
            "model_name": model_name,
            "provider_label": provider_label,
            "is_local": bool(is_local),
            "tier": tier,
            "overall_score": int(overall_score),
            "hallucination_pass_rate": int(hallucination_pass_rate),
            "avg_latency_ms": int(avg_latency_ms),
            "tokens_per_sec": float(tokens_per_sec),
            "verdict": verdict,
            "details": details,
            "updated_at": now,
        }

    def list_benchmarks(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM benchmarks
                ORDER BY overall_score DESC, hallucination_pass_rate DESC, avg_latency_ms ASC
                """
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["is_local"] = bool(item.get("is_local", 1))
            item["details"] = json.loads(item.pop("details_json", "[]"))
            out.append(item)
        return out

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["images"] = json.loads(item.pop("images_json", "[]"))
        item["sources"] = json.loads(item.pop("sources_json", "[]"))
        item["metadata"] = json.loads(item.pop("metadata_json", "{}"))
        return item
