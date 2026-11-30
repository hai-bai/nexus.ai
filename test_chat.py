"""Unit tests for the stateful Interactions API chat script."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from chat import (
    ChatConfig,
    DEFAULT_MODEL,
    InteractionError,
    StatefulChatSession,
    handle_command,
    normalize_model_name,
)


def _make_usage(inp: int = 10, out: int = 20, thought: int = 5, total: int = 35) -> SimpleNamespace:
    return SimpleNamespace(
        total_input_tokens=inp,
        total_output_tokens=out,
        total_thought_tokens=thought,
        total_cached_tokens=0,
        total_tokens=total,
    )


def _make_stream_events(
    interaction_id: str,
    chunks: list[str],
    thought_chunks: list[str] | None = None,
) -> list[SimpleNamespace]:
    events = [
        SimpleNamespace(
            event_type="interaction.created",
            interaction=SimpleNamespace(id=interaction_id, status="in_progress"),
        )
    ]
    for thought in thought_chunks or []:
        events.append(
            SimpleNamespace(
                event_type="step.delta",
                delta=SimpleNamespace(
                    type="thought_summary",
                    content=SimpleNamespace(text=thought),
                ),
            )
        )
    for chunk in chunks:
        events.append(
            SimpleNamespace(
                event_type="step.delta",
                delta=SimpleNamespace(type="text", text=chunk),
            )
        )
    events.append(
        SimpleNamespace(
            event_type="interaction.completed",
            interaction=SimpleNamespace(
                id=interaction_id,
                status="completed",
                usage=_make_usage(),
            ),
        )
    )
    return events


class StatefulChatTests(unittest.TestCase):
    def test_deprecated_model_substituted(self) -> None:
        warnings: list[str] = []
        self.assertEqual(
            normalize_model_name("gemini-2.5-flash", warn=warnings.append),
            DEFAULT_MODEL,
        )
        self.assertEqual(len(warnings), 1)
        self.assertEqual(normalize_model_name("gemini-4-neon"), "gemini-4-neon")

    def test_multi_turn_chaining_unary(self) -> None:
        client = MagicMock()
        client.interactions.create.side_effect = [
            SimpleNamespace(
                id="int_turn_1",
                output_text="Nice to meet you, Phil!",
                status="completed",
                steps=[],
                usage=_make_usage(8, 12, 0, 20),
            ),
            SimpleNamespace(
                id="int_turn_2",
                output_text="Your name is Phil.",
                status="completed",
                steps=[],
                usage=_make_usage(25, 10, 0, 35),
            ),
        ]

        config = ChatConfig(
            model="gemini-4-hydrogen",
            system_instruction="Be concise.",
            thinking_level="medium",
            use_search=True,
            stream=False,
        )
        session = StatefulChatSession(client=client, config=config)

        r1 = session.send_message("Hi, my name is Phil.")
        self.assertEqual(r1.interaction_id, "int_turn_1")
        self.assertEqual(r1.text, "Nice to meet you, Phil!")
        self.assertEqual(session.last_interaction_id, "int_turn_1")

        r2 = session.send_message("What is my name?")
        self.assertEqual(r2.interaction_id, "int_turn_2")
        self.assertEqual(r2.text, "Your name is Phil.")
        self.assertEqual(session.last_interaction_id, "int_turn_2")
        self.assertEqual(session.turn_count, 2)

        first_call = client.interactions.create.call_args_list[0].kwargs
        second_call = client.interactions.create.call_args_list[1].kwargs

        self.assertNotIn("previous_interaction_id", first_call)
        self.assertEqual(second_call["previous_interaction_id"], "int_turn_1")

        # Interaction-scoped fields must be re-sent on every turn
        for call_kwargs in (first_call, second_call):
            self.assertEqual(call_kwargs["model"], "gemini-4-hydrogen")
            self.assertEqual(call_kwargs["store"], True)
            self.assertEqual(call_kwargs["system_instruction"], "Be concise.")
            self.assertEqual(call_kwargs["generation_config"], {"thinking_level": "medium"})
            self.assertEqual(call_kwargs["tools"], [{"type": "google_search"}])
            self.assertNotIn("temperature", call_kwargs["generation_config"])

    def test_streaming_turn_and_thought_summary(self) -> None:
        client = MagicMock()
        client.interactions.create.return_value = iter(
            _make_stream_events(
                "int_stream_1",
                chunks=["Hello ", "world!"],
                thought_chunks=["Thinking step..."],
            )
        )
        config = ChatConfig(model="gemini-4-neon", show_thoughts=True, stream=True)
        session = StatefulChatSession(client=client, config=config)

        received_text: list[str] = []
        received_thoughts: list[str] = []
        result = session.send_message(
            "Say hello",
            on_text_delta=received_text.append,
            on_thought_delta=received_thoughts.append,
        )

        self.assertEqual(result.interaction_id, "int_stream_1")
        self.assertEqual(result.text, "Hello world!")
        self.assertEqual(result.thought_summary, "Thinking step...")
        self.assertEqual(result.status, "completed")
        self.assertEqual(received_text, ["Hello ", "world!"])
        self.assertEqual(received_thoughts, ["Thinking step..."])
        self.assertEqual(session.last_interaction_id, "int_stream_1")

        call_kwargs = client.interactions.create.call_args.kwargs
        self.assertTrue(call_kwargs["stream"])
        self.assertEqual(
            call_kwargs["generation_config"],
            {"thinking_summaries": "auto"},
        )

    def test_stream_error_event_raises(self) -> None:
        client = MagicMock()
        client.interactions.create.return_value = iter(
            [
                SimpleNamespace(
                    event_type="error",
                    error=SimpleNamespace(code="gateway_timeout", message="Timed out"),
                )
            ]
        )
        session = StatefulChatSession(client=client, config=ChatConfig(stream=True))
        with self.assertRaises(InteractionError) as ctx:
            session.send_message("Hi")
        self.assertIn("gateway_timeout", str(ctx.exception))

    def test_session_persistence_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_path = Path(tmp) / "session.json"
            session_path.touch(mode=0o644)
            client = MagicMock()
            client.interactions.create.return_value = SimpleNamespace(
                id="int_saved_1",
                output_text="Saved!",
                status="completed",
                steps=[],
                usage=_make_usage(),
            )
            session = StatefulChatSession(
                client=client,
                config=ChatConfig(model="gemini-4-argon", system_instruction="Sys", stream=False),
                session_file=session_path,
            )
            session.send_message("Persist me")

            raw = json.loads(session_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["last_interaction_id"], "int_saved_1")
            self.assertEqual(raw["model"], "gemini-4-argon")

            resumed = StatefulChatSession(client=client, session_file=session_path)
            self.assertTrue(resumed.load_session())
            self.assertEqual(resumed.last_interaction_id, "int_saved_1")
            self.assertEqual(resumed.config.model, "gemini-4-argon")
            self.assertEqual(resumed.config.system_instruction, "Sys")
            self.assertEqual(resumed.turn_count, 1)
            if os.name == "posix":
                self.assertEqual(session_path.stat().st_mode & 0o777, 0o600)

    def test_repl_commands(self) -> None:
        client = MagicMock()
        session = StatefulChatSession(client=client, last_interaction_id="int_123")

        self.assertTrue(handle_command("/model gemini-4-carbon", session))
        self.assertEqual(session.config.model, "gemini-4-carbon")

        self.assertTrue(handle_command("/thinking high", session))
        self.assertEqual(session.config.thinking_level, "high")

        self.assertTrue(handle_command("/delete", session))
        client.interactions.delete.assert_called_once_with("int_123")
        self.assertIsNone(session.last_interaction_id)

        self.assertFalse(handle_command("/exit", session))


if __name__ == "__main__":
    unittest.main()
