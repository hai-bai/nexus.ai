#!/usr/bin/env python3
"""Stateful multi-turn CLI chat using the Gemini Interactions API and Gemini 4 models."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Optional

DEFAULT_MODEL = "gemini-4-hydrogen"

LATEST_MODELS: dict[str, str] = {
    "gemini-4-hydrogen": "Fast, balanced performance for everyday coding, agentic, and multimodal tasks",
    "gemini-4-neon": "Frontier-level intelligence with fast end-to-end task completion",
    "gemini-4-carbon": "Strongest frontier reasoning model for complex coding, science, and security",
    "gemini-4-argon": "Efficient frontier reasoning model for interactive coding and fast production loops",
    "gemini-3.5-flash-lite": "Fastest, lowest-cost model for high-throughput lightweight tasks",
}

DEPRECATED_MODEL_PREFIXES = ("gemini-2.5-", "gemini-2.0-", "gemini-1.5-")
VALID_THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")


class InteractionError(RuntimeError):
    """Raised when the Interactions API returns an error event or fails."""


@dataclass
class ChatConfig:
    """Configuration for a stateful Interactions API chat session."""

    model: str = DEFAULT_MODEL
    system_instruction: Optional[str] = None
    thinking_level: Optional[str] = None
    show_thoughts: bool = False
    max_output_tokens: Optional[int] = None
    use_search: bool = False
    stream: bool = True
    show_usage: bool = False

    def build_generation_config(self) -> Optional[dict[str, Any]]:
        """Build interaction-scoped generation_config without deprecated sampling params."""
        config: dict[str, Any] = {}
        if self.thinking_level:
            config["thinking_level"] = self.thinking_level
        if self.show_thoughts:
            config["thinking_summaries"] = "auto"
        if self.max_output_tokens is not None:
            config["max_output_tokens"] = self.max_output_tokens
        return config or None

    def build_tools(self) -> Optional[list[dict[str, Any]]]:
        """Build interaction-scoped tools list."""
        if self.use_search:
            return [{"type": "google_search"}]
        return None


@dataclass
class TurnResult:
    """Result of a single chat turn."""

    interaction_id: str
    text: str
    thought_summary: str = ""
    status: Optional[str] = None
    usage: Optional[dict[str, Optional[int]]] = None


@dataclass
class StatefulChatSession:
    """Manages server-side multi-turn state via `previous_interaction_id`."""

    client: Any
    config: ChatConfig = field(default_factory=ChatConfig)
    last_interaction_id: Optional[str] = None
    turn_count: int = 0
    session_file: Optional[Path] = None

    def send_message(
        self,
        user_input: str,
        *,
        on_text_delta: Optional[Callable[[str], None]] = None,
        on_thought_delta: Optional[Callable[[str], None]] = None,
    ) -> TurnResult:
        """Send one user turn, chaining onto `previous_interaction_id` if present."""
        kwargs = self._build_request_kwargs(user_input)

        if self.config.stream:
            result = self._run_streaming(
                kwargs,
                on_text_delta=on_text_delta,
                on_thought_delta=on_thought_delta,
            )
        else:
            result = self._run_unary(
                kwargs,
                on_text_delta=on_text_delta,
                on_thought_delta=on_thought_delta,
            )

        if result.interaction_id:
            self.last_interaction_id = result.interaction_id
        self.turn_count += 1
        self.save_session()
        return result

    def _build_request_kwargs(self, user_input: str) -> dict[str, Any]:
        """Assemble interaction parameters; re-specify interaction-scoped fields each turn."""
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "input": user_input,
            "store": True,
        }
        if self.last_interaction_id:
            kwargs["previous_interaction_id"] = self.last_interaction_id
        if self.config.system_instruction:
            kwargs["system_instruction"] = self.config.system_instruction

        generation_config = self.config.build_generation_config()
        if generation_config:
            kwargs["generation_config"] = generation_config

        tools = self.config.build_tools()
        if tools:
            kwargs["tools"] = tools

        if self.config.stream:
            kwargs["stream"] = True

        return kwargs

    def _run_unary(
        self,
        kwargs: dict[str, Any],
        *,
        on_text_delta: Optional[Callable[[str], None]],
        on_thought_delta: Optional[Callable[[str], None]],
    ) -> TurnResult:
        interaction = self.client.interactions.create(**kwargs)
        text = getattr(interaction, "output_text", None) or ""
        thought_summary = _extract_thought_summary(getattr(interaction, "steps", None))

        if thought_summary and on_thought_delta:
            on_thought_delta(thought_summary)
        if text and on_text_delta:
            on_text_delta(text)

        return TurnResult(
            interaction_id=getattr(interaction, "id", "") or "",
            text=text,
            thought_summary=thought_summary,
            status=getattr(interaction, "status", None),
            usage=_extract_usage(getattr(interaction, "usage", None)),
        )

    def _run_streaming(
        self,
        kwargs: dict[str, Any],
        *,
        on_text_delta: Optional[Callable[[str], None]],
        on_thought_delta: Optional[Callable[[str], None]],
    ) -> TurnResult:
        stream = self.client.interactions.create(**kwargs)
        interaction_id = ""
        status: Optional[str] = None
        usage: Optional[dict[str, Optional[int]]] = None
        text_chunks: list[str] = []
        thought_chunks: list[str] = []

        for event in stream:
            event_type = getattr(event, "event_type", None)

            if event_type == "interaction.created":
                interaction = getattr(event, "interaction", None)
                if interaction and getattr(interaction, "id", None):
                    interaction_id = interaction.id
                if interaction and getattr(interaction, "status", None):
                    status = interaction.status

            elif event_type == "interaction.status_update":
                if getattr(event, "status", None):
                    status = event.status

            elif event_type == "step.delta":
                delta = getattr(event, "delta", None)
                delta_type = getattr(delta, "type", None)
                if delta_type == "text":
                    chunk = getattr(delta, "text", None) or ""
                    if chunk:
                        text_chunks.append(chunk)
                        if on_text_delta:
                            on_text_delta(chunk)
                elif delta_type == "thought_summary":
                    content = getattr(delta, "content", None)
                    chunk = getattr(content, "text", None) or ""
                    if chunk:
                        thought_chunks.append(chunk)
                        if on_thought_delta:
                            on_thought_delta(chunk)

            elif event_type == "interaction.completed":
                interaction = getattr(event, "interaction", None)
                if interaction:
                    if getattr(interaction, "id", None):
                        interaction_id = interaction.id
                    if getattr(interaction, "status", None):
                        status = interaction.status
                    usage = _extract_usage(getattr(interaction, "usage", None))

            elif event_type == "error":
                err = getattr(event, "error", None)
                code = getattr(err, "code", "unknown_error")
                message = getattr(err, "message", "Streaming error from Interactions API")
                raise InteractionError(f"{code}: {message}")

        return TurnResult(
            interaction_id=interaction_id,
            text="".join(text_chunks),
            thought_summary="".join(thought_chunks),
            status=status,
            usage=usage,
        )

    def reset(self) -> None:
        """Clear local pointer to start a fresh server-side conversation."""
        self.last_interaction_id = None
        self.turn_count = 0
        self.save_session()

    def delete_current_interaction(self) -> Optional[str]:
        """Delete the stored interaction on the server and reset local state."""
        deleted_id = self.last_interaction_id
        if deleted_id:
            self.client.interactions.delete(deleted_id)
        self.reset()
        return deleted_id

    def fetch_current_interaction(self) -> Any:
        """Retrieve the full stored Interaction resource (including steps)."""
        if not self.last_interaction_id:
            return None
        return self.client.interactions.get(self.last_interaction_id)

    def save_session(self) -> None:
        """Persist session metadata locally so a conversation can be resumed later."""
        if not self.session_file:
            return
        payload = {
            "last_interaction_id": self.last_interaction_id,
            "turn_count": self.turn_count,
            "model": self.config.model,
            "system_instruction": self.config.system_instruction,
            "thinking_level": self.config.thinking_level,
        }
        self.session_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.session_file.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2)
                stream.write("\n")
            os.replace(tmp, self.session_file)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def load_session(self) -> bool:
        """Load saved session state from `session_file` if it exists."""
        if not self.session_file or not self.session_file.exists():
            return False
        data = json.loads(self.session_file.read_text(encoding="utf-8"))
        self.last_interaction_id = data.get("last_interaction_id")
        self.turn_count = int(data.get("turn_count", 0))
        if data.get("model"):
            self.config.model = normalize_model_name(data["model"])
        if data.get("system_instruction") and not self.config.system_instruction:
            self.config.system_instruction = data["system_instruction"]
        if data.get("thinking_level") and not self.config.thinking_level:
            self.config.thinking_level = data["thinking_level"]
        return True


def normalize_model_name(model: str, warn: Optional[Callable[[str], None]] = None) -> str:
    """Substitute deprecated Gemini model names with `gemini-4-hydrogen`."""
    cleaned = model.strip()
    if cleaned.startswith(DEPRECATED_MODEL_PREFIXES):
        if warn:
            warn(
                f"Warning: '{cleaned}' is deprecated. Substituting '{DEFAULT_MODEL}'."
            )
        return DEFAULT_MODEL
    return cleaned


def _extract_thought_summary(steps: Any) -> str:
    if not steps:
        return ""
    parts: list[str] = []
    for step in steps:
        if getattr(step, "type", None) == "thought":
            summary = getattr(step, "summary", None)
            if isinstance(summary, str):
                parts.append(summary)
            elif summary is not None:
                text = getattr(summary, "text", None)
                if text:
                    parts.append(text)
    return "".join(parts)


def _extract_usage(usage: Any) -> Optional[dict[str, Optional[int]]]:
    if usage is None:
        return None
    return {
        "input_tokens": getattr(usage, "total_input_tokens", None),
        "output_tokens": getattr(usage, "total_output_tokens", None),
        "thought_tokens": getattr(usage, "total_thought_tokens", None),
        "cached_tokens": getattr(usage, "total_cached_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def format_usage(usage: Optional[dict[str, Optional[int]]]) -> str:
    """Format token usage metrics for terminal display."""
    if not usage:
        return ""
    fields = [
        f"in={usage['input_tokens']}" if usage.get("input_tokens") is not None else None,
        f"out={usage['output_tokens']}" if usage.get("output_tokens") is not None else None,
        f"thought={usage['thought_tokens']}" if usage.get("thought_tokens") is not None else None,
        f"total={usage['total_tokens']}" if usage.get("total_tokens") is not None else None,
    ]
    compact = ", ".join(item for item in fields if item)
    return f"[{compact}]" if compact else ""


def print_help() -> None:
    """Print interactive REPL commands."""
    print(
        "\nCommands:\n"
        "  /help              Show this help message\n"
        "  /model [name]      Show or switch model (e.g. gemini-4-neon)\n"
        "  /models            List latest supported Gemini models\n"
        "  /thinking [level]  Show or set thinking level (low|medium|high|xhigh|minimal|default)\n"
        "  /system [text]     Show or update system instruction for future turns\n"
        "  /search [on|off]   Toggle Google Search grounding\n"
        "  /usage [on|off]    Toggle per-turn token usage display\n"
        "  /id                Show current interaction ID\n"
        "  /history           Fetch and print stored steps for current interaction\n"
        "  /reset             Start a new conversation (clears previous_interaction_id)\n"
        "  /delete            Delete the current interaction on the server and reset\n"
        "  /exit, /quit       Exit the chat\n"
    )


def handle_command(line: str, session: StatefulChatSession) -> bool:
    """Handle a slash command. Returns False if the chat loop should exit."""
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        return False

    if cmd == "/help":
        print_help()
    elif cmd == "/models":
        print("\nLatest Gemini models:")
        for name, desc in LATEST_MODELS.items():
            marker = "*" if name == session.config.model else " "
            print(f" {marker} {name}: {desc}")
        print()
    elif cmd == "/model":
        if not arg:
            print(f"Current model: {session.config.model}")
        else:
            session.config.model = normalize_model_name(arg, warn=print)
            session.save_session()
            print(f"Switched model to: {session.config.model}")
    elif cmd == "/thinking":
        if not arg:
            print(f"Thinking level: {session.config.thinking_level or 'default'}")
        elif arg == "default":
            session.config.thinking_level = None
            session.save_session()
            print("Thinking level reset to model default.")
        elif arg in VALID_THINKING_LEVELS:
            session.config.thinking_level = arg
            session.save_session()
            print(f"Thinking level set to: {arg}")
        else:
            print(f"Invalid thinking level '{arg}'. Choose from: {', '.join(VALID_THINKING_LEVELS)}, default")
    elif cmd == "/system":
        if not arg:
            print(f"System instruction: {session.config.system_instruction or '(none)'}")
        elif arg.lower() == "clear":
            session.config.system_instruction = None
            session.save_session()
            print("System instruction cleared.")
        else:
            session.config.system_instruction = arg
            session.save_session()
            print("System instruction updated (applies to subsequent turns).")
    elif cmd == "/search":
        if not arg:
            print(f"Google Search grounding: {'on' if session.config.use_search else 'off'}")
        elif arg.lower() in ("on", "true", "1"):
            session.config.use_search = True
            print("Google Search grounding enabled.")
        elif arg.lower() in ("off", "false", "0"):
            session.config.use_search = False
            print("Google Search grounding disabled.")
        else:
            print("Usage: /search [on|off]")
    elif cmd == "/usage":
        if not arg:
            print(f"Usage display: {'on' if session.config.show_usage else 'off'}")
        elif arg.lower() in ("on", "true", "1"):
            session.config.show_usage = True
            print("Token usage display enabled.")
        elif arg.lower() in ("off", "false", "0"):
            session.config.show_usage = False
            print("Token usage display disabled.")
        else:
            print("Usage: /usage [on|off]")
    elif cmd == "/id":
        print(f"Current interaction ID: {session.last_interaction_id or '(none — new conversation)'}")
    elif cmd == "/history":
        interaction = session.fetch_current_interaction()
        if not interaction:
            print("No active interaction yet.")
        else:
            steps = getattr(interaction, "steps", None) or []
            print(f"\nInteraction {getattr(interaction, 'id', '')} ({len(steps)} steps):")
            for idx, step in enumerate(steps):
                step_type = getattr(step, "type", "unknown")
                print(f"  [{idx}] {step_type}")
            print()
    elif cmd == "/reset":
        session.reset()
        print("Conversation reset. Next turn will start a fresh interaction chain.")
    elif cmd == "/delete":
        try:
            deleted = session.delete_current_interaction()
            if deleted:
                print(f"Deleted server interaction {deleted} and reset local state.")
            else:
                print("No active interaction to delete.")
        except Exception as exc:
            print(f"Failed to delete interaction: {exc}")
    else:
        print(f"Unknown command '{cmd}'. Type /help for available commands.")

    return True


def run_chat_loop(session: StatefulChatSession) -> int:
    """Run the interactive terminal chat loop."""
    print(f"Gemini Stateful Chat (Interactions API | model: {session.config.model})")
    if session.last_interaction_id:
        print(f"Resuming from interaction: {session.last_interaction_id}")
    print("Type /help for commands, or /exit to quit.\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        if not user_input:
            continue

        if user_input.startswith("/"):
            if not handle_command(user_input, session):
                print("Goodbye.")
                return 0
            continue

        thought_header_printed = False
        text_header_printed = False

        def on_thought(chunk: str) -> None:
            nonlocal thought_header_printed
            if not thought_header_printed:
                print("\n[Thinking] ", end="", flush=True)
                thought_header_printed = True
            print(chunk, end="", flush=True)

        def on_text(chunk: str) -> None:
            nonlocal text_header_printed
            if thought_header_printed and not text_header_printed:
                print("\n")
            if not text_header_printed:
                print("Gemini> ", end="", flush=True)
                text_header_printed = True
            print(chunk, end="", flush=True)

        try:
            result = session.send_message(
                user_input,
                on_text_delta=on_text,
                on_thought_delta=on_thought if session.config.show_thoughts else None,
            )
            if not text_header_printed:
                print(f"Gemini> {result.text}", end="")
            print()
            if session.config.show_usage:
                usage_str = format_usage(result.usage)
                if usage_str:
                    print(f"  {usage_str} id={result.interaction_id}")
            print()
        except KeyboardInterrupt:
            print("\n[Turn interrupted]\n")
        except Exception as exc:
            print(f"\nError: {exc}\n", file=sys.stderr)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Stateful multi-turn chat using the Gemini Interactions API."
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model ID to use (default: {DEFAULT_MODEL}). Choices include: {', '.join(LATEST_MODELS)}",
    )
    parser.add_argument(
        "-s",
        "--system",
        dest="system_instruction",
        default=None,
        help="System instruction applied on every turn.",
    )
    parser.add_argument(
        "--thinking",
        choices=VALID_THINKING_LEVELS,
        default=None,
        help="Thinking level (minimal, low, medium, high, xhigh).",
    )
    parser.add_argument(
        "--show-thoughts",
        action="store_true",
        help="Display thinking summaries when available.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Optional maximum output tokens per turn (includes thinking tokens).",
    )
    parser.add_argument(
        "--search",
        action="store_true",
        help="Enable Google Search grounding tool on every turn.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable SSE streaming and wait for the full response each turn.",
    )
    parser.add_argument(
        "--usage",
        action="store_true",
        help="Print token usage and interaction ID after each turn.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume an existing conversation from a previous interaction ID.",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Path to a local JSON file to persist/resume the latest interaction ID.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not os.environ.get("GEMINI_API_KEY"):
        print(
            "Error: GEMINI_API_KEY environment variable is not set.\n"
            "Export your key first: export GEMINI_API_KEY='your-api-key'",
            file=sys.stderr,
        )
        return 1

    try:
        from google import genai
    except ImportError:
        print(
            "Error: 'google-genai' package is not installed.\n"
            "Install it with: pip install -U 'google-genai>=3.5.0'",
            file=sys.stderr,
        )
        return 1

    model = normalize_model_name(args.model, warn=lambda msg: print(msg, file=sys.stderr))
    config = ChatConfig(
        model=model,
        system_instruction=args.system_instruction,
        thinking_level=args.thinking,
        show_thoughts=args.show_thoughts,
        max_output_tokens=args.max_output_tokens,
        use_search=args.search,
        stream=not args.no_stream,
        show_usage=args.usage,
    )

    client = genai.Client()
    session_path = Path(args.session) if args.session else None
    session = StatefulChatSession(
        client=client,
        config=config,
        last_interaction_id=args.resume,
        session_file=session_path,
    )

    if session_path and not args.resume:
        session.load_session()

    return run_chat_loop(session)


if __name__ == "__main__":
    raise SystemExit(main())
