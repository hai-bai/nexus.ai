#!/usr/bin/env python3
"""Start a local Nexus workspace from a packaged desktop application."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
import sys
import webbrowser

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from offline_chatbot.app import create_server


def data_directory() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Nexus"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "nexus"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start Nexus locally with a personal Knowledge Folder.")
    parser.add_argument("--data-dir", type=Path, default=data_directory(), help="Persistent app data directory")
    parser.add_argument("--knowledge-folder", type=Path, help="Existing folder to use for documents")
    parser.add_argument("--port", type=int, default=0, help="Local port (default: choose an available port)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser automatically")
    args = parser.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder = (args.knowledge_folder or data_dir / "Knowledge").expanduser().resolve()
    if args.knowledge_folder is None:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    elif not folder.is_dir():
        parser.error("--knowledge-folder must be an existing directory")

    # Each launch uses a new local password; never put it in a URL or file.
    password = secrets.token_urlsafe(32)
    os.environ["NEXUS_OWNER_PASSWORD"] = password
    os.environ.pop("VERCEL", None)
    os.environ.pop("CLOUD_RUN", None)
    server, ctx = create_server(host="127.0.0.1", port=args.port,
                                db_path=str(data_dir / "workspace.db"),
                                knowledge_folder=folder)
    url = f"http://127.0.0.1:{server.server_port}/"
    print("Nexus is running on this computer.", flush=True)
    print(f"Open: {url}", flush=True)
    print("Username: owner", flush=True)
    print(f"Password for this session: {password}", flush=True)
    print(f"Knowledge Folder: {folder}", flush=True)
    print("Keep this window open while using Nexus. Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        ctx.store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
