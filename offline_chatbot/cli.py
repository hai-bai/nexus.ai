#!/usr/bin/env python3
"""Terminal CLI for the offline-first chatbot (shares SQLite store & RAG with Web UI)."""

from __future__ import annotations

import argparse
import base64
import mimetypes
from pathlib import Path
import sys
from typing import Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from offline_chatbot.backends import MODE_PRESETS, create_backend
from offline_chatbot.engine import ChatEngine
from offline_chatbot.storage import OfflineStore, extract_document_text


def print_help() -> None:
    print(
        "\nCommands:\n"
        "  /help                 Show commands\n"
        "  /mode [name]          Switch mode (nexus, casual, professional, coder, writer, analyst)\n"
        "  /verify [on|off]      Toggle Verification Mode (Strict vs Casual)\n"
        "  /sources [on|off]     Toggle Source Handling (show/hide 📚 Sources)\n"
        "  /model [name]         Show or set local model\n"
        "  /models               List locally installed models\n"
        "  /system [text|clear]  Show, set, or clear custom system prompt\n"
        "  /attach <path>        Index a local PDF/TXT/MD/code file into offline RAG\n"
        "  /photo <path>         Attach an image/photo for your next message\n"
        "  /docs                 List attached/indexed documents\n"
        "  /new                  Start a new conversation\n"
        "  /chats [query]        List or search saved conversations\n"
        "  /load <id>            Switch to a saved conversation\n"
        "  /regen                Regenerate the last assistant reply\n"
        "  /export [file.md]     Export current conversation to Markdown\n"
        "  /exit, /quit          Exit\n"
    )


def handle_cli_command(
    line: str,
    store: OfflineStore,
    engine: ChatEngine,
    conv_id: str,
    pending_images: Optional[list[dict[str, str]]] = None,
) -> tuple[bool, str]:
    """Process a slash command. Returns `(keep_running, active_conv_id)`."""
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        return False, conv_id

    if cmd == "/help":
        print_help()
    elif cmd == "/mode":
        if not arg:
            conv = store.get_conversation(conv_id)
            print(f"Current mode: {conv['mode']}")  # type: ignore[index]
        elif arg in MODE_PRESETS:
            store.update_conversation(conv_id, mode=arg)
            print(f"Switched mode to '{arg}': {MODE_PRESETS[arg].description}")
        else:
            print(f"Unknown mode '{arg}'. Available: {', '.join(MODE_PRESETS)}")
    elif cmd == "/verify":
        if not arg:
            conv = store.get_conversation(conv_id)
            print(f"Verification mode: {'ON' if conv['verification_mode'] else 'OFF'}")  # type: ignore[index]
        elif arg.lower() in ("on", "true", "1"):
            store.update_conversation(conv_id, verification_mode=True)
            print("Verification mode set to ON (Strict).")
        elif arg.lower() in ("off", "false", "0"):
            store.update_conversation(conv_id, verification_mode=False)
            print("Verification mode set to OFF (Casual).")
        else:
            print("Usage: /verify [on|off]")
    elif cmd == "/sources":
        if not arg:
            conv = store.get_conversation(conv_id)
            print(f"Source handling: {'ON' if conv['source_mode'] else 'OFF'}")  # type: ignore[index]
        elif arg.lower() in ("on", "true", "1"):
            store.update_conversation(conv_id, source_mode=True)
            print("Source handling set to ON (📚 Sources).")
        elif arg.lower() in ("off", "false", "0"):
            store.update_conversation(conv_id, source_mode=False)
            print("Source handling set to OFF.")
        else:
            print("Usage: /sources [on|off]")
    elif cmd == "/models":
        try:
            models = engine.backend.list_models()
            print("Installed local models:", ", ".join(models) if models else "(none)")
        except Exception as exc:
            print(f"Backend unreachable: {exc}")
    elif cmd == "/model":
        if not arg:
            conv = store.get_conversation(conv_id)
            print(f"Active model: {conv['model'] or engine.resolve_model() or '(auto/diagnostic)'}")  # type: ignore[index]
        else:
            store.update_conversation(conv_id, model=arg)
            print(f"Set conversation model to: {arg}")
    elif cmd == "/system":
        if not arg:
            conv = store.get_conversation(conv_id)
            print(f"Custom system prompt: {conv['system_prompt'] or '(using mode preset)'}")  # type: ignore[index]
        elif arg.lower() == "clear":
            store.update_conversation(conv_id, system_prompt="")
            print("Cleared custom system prompt.")
        else:
            store.update_conversation(conv_id, system_prompt=arg)
            print("Updated custom system prompt.")
    elif cmd == "/attach":
        if not arg:
            print("Usage: /attach <path/to/file>")
        else:
            p = Path(arg).expanduser()
            if not p.is_file():
                print(f"File not found: {p}")
            else:
                try:
                    content = extract_document_text(p.name, p.read_bytes())
                    doc = store.index_document(p.name, content, conversation_id=conv_id)
                    print(f"Indexed '{doc['filename']}' ({doc['chunk_count']} chunks, id={doc['id']}).")
                except Exception as exc:
                    print(f"Failed to index file: {exc}")
    elif cmd == "/photo":
        if not arg:
            print("Usage: /photo <path/to/image>")
        else:
            p = Path(arg).expanduser()
            if not p.is_file():
                print(f"Image not found: {p}")
            else:
                mime, _ = mimetypes.guess_type(p.name)
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                if pending_images is not None:
                    pending_images.append(
                        {"name": p.name, "mime_type": mime or "image/png", "data": b64}
                    )
                print(f"Staged photo '{p.name}' for your next message.")
    elif cmd == "/docs":
        docs = store.list_documents(conv_id)
        if not docs:
            print("No documents indexed.")
        else:
            for d in docs:
                print(f"  {d['id']}  {d['filename']} ({d['chunk_count']} chunks)")
    elif cmd == "/new":
        conv = store.create_conversation()
        print(f"Started new conversation {conv['id']}.")
        return True, conv["id"]
    elif cmd == "/chats":
        for c in store.list_conversations(query=arg, limit=20):
            print(f"  {c['id']}  [{c['mode']}]  {c['title']} ({c['message_count']} msgs)")
    elif cmd == "/load":
        if not arg:
            print("Usage: /load <conversation_id>")
        elif store.get_conversation(arg):
            print(f"Loaded conversation {arg}.")
            return True, arg
        else:
            print(f"Conversation '{arg}' not found.")
    elif cmd == "/regen":
        _render_events(engine.regenerate_last(conv_id))
    elif cmd == "/export":
        md = store.export_markdown(conv_id)
        if arg:
            out = Path(arg)
            out.write_text(md, encoding="utf-8")
            print(f"Exported to {out}")
        else:
            print("\n" + md)
    else:
        print(f"Unknown command '{cmd}'. Type /help for commands.")

    return True, conv_id


def _render_events(events: object) -> None:
    printed_header = False
    printed_thinking = False
    for ev in events:  # type: ignore[attr-defined]
        if ev.type == "sources" and ev.sources:
            names = ", ".join(f"{s['filename']}#{s['chunk_index'] + 1}" for s in ev.sources)
            print(f"[Context: {names}]")
        elif ev.type == "thinking":
            if not printed_thinking:
                print("\n[Reasoning] ", end="", flush=True)
                printed_thinking = True
            print(ev.text, end="", flush=True)
        elif ev.type == "delta":
            if printed_thinking and not printed_header:
                print("\n")
            if not printed_header:
                print("AI> ", end="", flush=True)
                printed_header = True
            print(ev.text, end="", flush=True)
        elif ev.type == "error":
            print(f"\nError: {ev.error}", file=sys.stderr)
        elif ev.type == "done":
            print("\n")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline-first terminal chatbot.")
    parser.add_argument(
        "--db",
        default=str(Path(__file__).resolve().parent / "offline_chat.db"),
        help="SQLite database path",
    )
    parser.add_argument(
        "--mode",
        default="nexus",
        choices=list(MODE_PRESETS.keys()),
        help="Initial conversation mode (default: nexus)",
    )
    parser.add_argument("--model", default="", help="Local model name")
    parser.add_argument(
        "--backend",
        default="ollama",
        choices=["ollama", "openai-compat"],
        help="Local backend type",
    )
    parser.add_argument("--base-url", default=None, help="Local backend URL")
    parser.add_argument("--allow-remote", action="store_true", help="Allow non-loopback backend URLs")
    args = parser.parse_args(argv)

    store = OfflineStore(args.db)
    backend = create_backend(
        args.backend,
        base_url=args.base_url,
        strict_offline=not args.allow_remote,
    )
    engine = ChatEngine(store, backend, default_model=args.model)
    conv = store.create_conversation(mode=args.mode, model=args.model)

    print(f"Offline Chatbot CLI | mode={args.mode} | backend={backend.name} ({backend.base_url})")
    print("Type /help for commands, /exit to quit.\n")

    conv_id = conv["id"]
    pending_images: list[dict[str, str]] = []
    try:
        while True:
            try:
                user_input = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if not user_input and not pending_images:
                continue
            if user_input.startswith("/"):
                keep_going, conv_id = handle_cli_command(
                    user_input, store, engine, conv_id, pending_images=pending_images
                )
                if not keep_going:
                    break
                continue
            images_to_send = pending_images.copy()
            pending_images.clear()
            _render_events(engine.stream_turn(conv_id, user_input, images=images_to_send))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
