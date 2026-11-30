"""Disk-backed document library for an explicitly configured local folder."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
import stat
import threading
from typing import Any

from .storage import MAX_DOCUMENT_TEXT_BYTES, OfflineStore, extract_document_text, extract_pdf_text, sanitize_filename

KNOWLEDGE_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv", ".json", ".log",
                        ".py", ".js", ".ts", ".yaml", ".yml", ".html", ".css", ".sh", ".sql", ".xml"}


def _fingerprint(info: os.stat_result) -> str:
    return f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"


class KnowledgeFolder:
    def __init__(self, root: Path, store: OfflineStore) -> None:
        self.root = root.expanduser().resolve(strict=True)
        root_info = self.root.stat()
        if not stat.S_ISDIR(root_info.st_mode):
            raise ValueError("Knowledge Folder must be an existing directory.")
        self.identity = (root_info.st_dev, root_info.st_ino)
        self.store = store
        self.lock = threading.Lock()
        store.bind_knowledge_root(str(self.root))

    @contextmanager
    def _directory(self):
        """Pin the directory for subsequent file operations where supported."""
        if os.open in os.supports_dir_fd and os.scandir in os.supports_fd:
            fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                self._check_directory(os.fstat(fd))
                yield fd
            finally:
                os.close(fd)
        else:
            self._check_directory(self.root.lstat())
            yield None

    def _check_directory(self, info: os.stat_result) -> None:
        if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != self.identity:
            raise ValueError("Knowledge Folder moved or was replaced. Restart Nexus with the correct folder.")

    def _open(self, name: str, flags: int, directory: int | None) -> int:
        flags |= getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        if directory is not None:
            return os.open(name, flags, 0o600, dir_fd=directory)
        self._check_directory(self.root.lstat())
        return os.open(self.root / name, flags, 0o600)

    @staticmethod
    def _check_name(name: str) -> None:
        reserved = {"CON", "PRN", "AUX", "NUL"} | {
            prefix + n for prefix in ("COM", "LPT") for n in "123456789¹²³"
        }
        if (Path(name).suffix.lower() not in KNOWLEDGE_EXTENSIONS
                or name.startswith(".") or sanitize_filename(name) != name
                or any(c in '<>:"|?*' or ord(c) < 32 for c in name)
                or name.split(".")[0].rstrip().upper() in reserved):
            raise ValueError("Choose a supported document with a plain filename.")

    def refresh(self) -> dict[str, Any]:
        """Update changed documents, preserve unchanged rows, and prune missing files."""
        with self.lock, self._directory() as directory:
            known = self.store.knowledge_entries()
            present: set[str] = set()
            errors: list[dict[str, str]] = []
            indexed = unchanged = 0
            with os.scandir(self.root if directory is None else directory) as entries:
                for item in entries:
                    name = item.name
                    try:
                        self._check_name(name)
                    except ValueError:
                        continue
                    try:
                        # DirEntry.stat() may omit device and inode on Windows.
                        # stat() supplies them so we can compare the opened file's
                        # identity without dropping the protection against swaps.
                        scanned = os.stat(
                            item.path if directory is None else name,
                            dir_fd=directory,
                            follow_symlinks=False,
                        )
                        if not stat.S_ISREG(scanned.st_mode):
                            continue
                        present.add(name)
                        with os.fdopen(self._open(name, os.O_RDONLY, directory), "rb") as source:
                            info = os.fstat(source.fileno())
                            stamp = _fingerprint(info)
                            if not stat.S_ISREG(info.st_mode) or stamp != _fingerprint(scanned):
                                raise ValueError("File changed while opening. Refresh again.")
                            if stamp == known.get(name, {}).get("fingerprint"):
                                unchanged += 1
                                continue
                            if Path(name).suffix.lower() == ".pdf":
                                content = extract_pdf_text(source, name)
                            else:
                                raw = source.read(MAX_DOCUMENT_TEXT_BYTES + 1)
                                if len(raw) > MAX_DOCUMENT_TEXT_BYTES:
                                    raise ValueError("File exceeds the 16 MiB indexing limit.")
                                content = extract_document_text(name, raw)
                            if stamp != _fingerprint(os.fstat(source.fileno())):
                                raise ValueError("File changed during indexing. Refresh again.")
                        self.store.index_document(name, content, knowledge_fingerprint=stamp)
                        indexed += 1
                    except (OSError, RuntimeError, ValueError) as exc:
                        present.add(name)
                        message = "Could not read the file." if isinstance(exc, OSError) else str(exc)
                        errors.append({"filename": name, "error": message})
            removed = self.store.prune_knowledge(present)
            return {"indexed": indexed, "unchanged": unchanged, "removed": removed, "errors": errors}

    def add_file(self, name: str, raw: bytes) -> dict[str, Any]:
        """Save and index a browser upload without overwriting an existing file."""
        self._check_name(name)
        if Path(name).suffix.lower() != ".pdf" and len(raw) > MAX_DOCUMENT_TEXT_BYTES:
            raise ValueError("File exceeds the 16 MiB indexing limit.")
        content = extract_document_text(name, raw)
        if not content.strip():
            raise ValueError("Document content is empty.")
        with self.lock, self._directory() as directory:
            try:
                with os.fdopen(self._open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, directory), "wb") as dest:
                    dest.write(raw)
                    dest.flush()
                    stamp = _fingerprint(os.fstat(dest.fileno()))
            except FileExistsError as exc:
                raise ValueError("A file with that name already exists. Rename it or refresh the Knowledge Folder.") from exc
            return self.store.index_document(name, content, knowledge_fingerprint=stamp)
