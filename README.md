<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:4649cb63369ad5103fbae4369291b6303e8368b83d6524de964291e87bebcb8a -->

## Nexus local app

For offline chat with Ollama, local file uploads, and a persistent Knowledge Folder, follow the [local app setup](offline_chatbot/README.md#knowledge-folder). The download is source code and requires Python, Ollama, a downloaded model, and Poppler for PDF support.

# Stateful Multi-Turn Chat (Gemini Interactions API)

<!-- /coderabbit-ai-generated:v1 -->

A Python CLI chat script built on the GA **Gemini Interactions API** (`google-genai >= 3.5.0`) and the **Gemini 4** model family.

## Features

- **Server-side multi-turn state**: Chains turns with `previous_interaction_id` (`store=True`), so the API manages conversation history and thought signatures server-side.
- **Latest Gemini models**: Defaults to `gemini-4-hydrogen` and supports switching live between `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon`, `gemini-4-argon`, and `gemini-3.5-flash-lite`.
- **Interaction-scoped config re-applied each turn**: Automatically re-sends `system_instruction`, `generation_config` (`thinking_level`, `thinking_summaries`, `max_output_tokens`), and `tools` (`google_search`) on every turn, per Interactions API semantics.
- **Streaming SSE output**: Streams `step.delta` text (and optional `thought_summary`) tokens in real time, capturing the `interaction.id` from `interaction.created` / `interaction.completed`.
- **Resumable sessions**: Persist `last_interaction_id` to a local JSON file (`--session`) or resume directly via `--resume <interaction_id>`.

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key"
```

## Usage

Start an interactive streaming chat with `gemini-4-hydrogen`:

```bash
python3 chat.py
```

Use a specific model, system instruction, thinking level, and persistent session file:

```bash
python3 chat.py \
  --model gemini-4-neon \
  --system "You are a concise software architecture advisor." \
  --thinking high \
  --usage \
  --session .chat_session.json
```

Resume an existing server-side interaction by ID:

```bash
python3 chat.py --resume <interaction_id>
```

Enable Google Search grounding and thinking summaries:

```bash
python3 chat.py --search --show-thoughts
```

## Interactive Commands

| Command | Description |
| --- | --- |
| `/help` | Show available commands |
| `/models` | List latest supported Gemini models |
| `/model [name]` | Show or switch the active model |
| `/thinking [level]` | Set thinking level (`minimal`, `low`, `medium`, `high`, `xhigh`, `default`) |
| `/system [text\|clear]` | Show, update, or clear `system_instruction` |
| `/search [on\|off]` | Toggle Google Search grounding |
| `/usage [on\|off]` | Toggle token usage display |
| `/id` | Print current `interaction.id` |
| `/history` | Retrieve and list steps from the server for the current interaction |
| `/reset` | Start a new conversation locally |
| `/delete` | Delete the current stored interaction on the server and reset |
| `/exit`, `/quit` | Exit |

## Running Tests

```bash
python3 -m unittest test_chat.py -v
```
