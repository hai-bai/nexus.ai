# Nexus — Offline-First Chatbot

A zero-dependency, offline-first chatbot built on **Python's standard library + SQLite FTS5** with both a **local Web UI** and an **interactive CLI**. Defaults to the **Nexus** adaptive persona (casual for everyday chat, verify-first and structured for academic, technical, or business tasks), alongside dedicated specialist modes.

## Why Offline-First?

- **Strict local guard by default**: Refuses non-loopback model URLs unless `--allow-remote` is explicitly passed.
- **Zero external frontend assets**: The Web UI is served as a single self-contained HTML file with zero CDNs or trackers.
- **Zero pip dependencies**: Uses only Python 3 standard library modules (`sqlite3`, `http.server`, `urllib`, `json`).
- **Save & Restore Conversations**: Bookmark chats (`★ Saved`), download full portable `.json` backups or `.md` transcripts, and import `.json` backups back into SQLite anytime.
- **More Local Models & Custom AI Providers**:
  - **Local Ollama Pull**: Browse recommended models (`gemma4:e4b`, `gemma4:12b`, `qwen3.5:4b`, `qwen3:8b`, `qwen2.5-coder:7b`, `deepseek-r1:8b`, `llama3.2:3b`, `phi4-mini`, `mistral:7b`) and pull directly from **Settings → More Local Models**.
  - **Add Your Own AI**: Connect **OpenRouter**, **Hugging Face Inference Router**, **Custom OpenAI-Compatible APIs**, or **Local Servers** (`llama.cpp`, LM Studio, vLLM) via **+ Add AI** with live `/models` discovery and clear **🟢 Offline** vs **🌐 API** status indicators.
- **Settings & Customization**:
  - **Light, Dark, and System Auto themes** with instant header toggle and 5 accent color palettes (`blue`, `emerald`, `violet`, `amber`, `rose`).
  - **Typography & Layout**: Customizable font size (`small`/`medium`/`large`) and density (`comfortable`/`compact`).
  - **Persistent Defaults**: Default mode, local model, `Verify`/`Sources` defaults, reasoning trace visibility, token limit, and global custom instructions saved in SQLite.
- **Dynamic Nexus App Settings**:
  - **Verification Mode (`ON` / `OFF`)**: Switch between relaxed casual flow (`OFF`) and strict verification with `Unverified/Notes` labeling (`ON`).
  - **Source Handling (`ON` / `OFF`)**: Keep responses clean by default (`OFF`), or append a `📚 Sources` section at the bottom (`ON`).
- **Files & Photos (Multimodal + Offline RAG)**:
  - Attach or paste photos/images (`.png`, `.jpg`, `.webp`) for local vision OCR and diagram/UI analysis.
  - Attach `.pdf` (extracted locally via `pdftotext`), `.md`, `.txt`, and source code files; SQLite FTS5 BM25 retrieval grounds answers without dumping raw text.
- **Adaptive & Specialist Modes**:
  - `nexus` *(default)* — privacy-first adaptive assistant (casual everyday tone, verify-first & structured professional output, offline cutoff awareness)
  - `casual` — everyday friendly help & brainstorming
  - `professional` — executive structure, trade-offs, action items
  - `coder` — debugging, architecture, tests, clean code
  - `writer` — emails, docs, editing, tone polish
  - `analyst` — structured comparisons, pros/cons, decision support

## Quick Start (With Ollama)

1. Start your local Ollama server and pull a model sized for your hardware (for a **6 GB VRAM GPU** like RTX 4050 + 23 GB RAM, `gemma4:e4b`, `qwen3:8b`, `phi4-mini`, or `llama3.2:3b` work great):

```bash
ollama serve
ollama pull gemma4:e4b
```

2. Launch the **Local Web UI**:

```bash
python3 offline_chatbot/app.py
```

Open `http://127.0.0.1:8765` in your browser.

3. Or launch the **Terminal CLI**:

```bash
python3 offline_chatbot/cli.py --mode professional
```

## Using Another Local Runtime (llama.cpp / LM Studio / vLLM)

Any local OpenAI-compatible server works offline:

```bash
python3 offline_chatbot/app.py --backend openai-compat --base-url http://127.0.0.1:8080/v1 --model local-model
```

## Running Tests

```bash
python3 -m unittest offline_chatbot/test_offline_chatbot.py -v
```

## Deploying & Sharing With Friends (Vercel, Cloudflare, & Cloud Providers)

`offline_chatbot` includes [vercel.json](vercel.json), [requirements.txt](requirements.txt), and [api/index.py](api/index.py) using Python's zero-dependency `BaseHTTPRequestHandler` streaming entrypoint with per-browser workspace isolation (`X-Nexus-Workspace`) so friends opening the same deployment never share conversations or uploaded files:

1. **Vercel:** Set the Vercel project **Root Directory** to `offline_chatbot` (or deploy `offline_chatbot/` via Vercel CLI / Vercel plugin).
2. **Cloudflare Tunnel (Self-Hosted Free Instant URL):** Run Nexus locally (`python3 offline_chatbot/app.py`) and expose it over HTTPS via `cloudflared tunnel --url http://127.0.0.1:8765` (with `--allow-remote` if needed for remote models), or host the Python app on **Railway / Render / Fly.io**.
3. **Persistence Across Visits:**
   - **Browser Vault (`IndexedDB`) — Zero setup:** Each visitor's browser automatically mirrors chats, projects, memories, and settings into local browser `IndexedDB` (`nexus_vault`) and restores automatically on cold starts.
   - **Turso Cloud Sync (Optional owner cross-device sync):** Set `TURSO_DATABASE_URL` (`libsql://...`) and `TURSO_AUTH_TOKEN` in Environment Variables.
4. **Cloud AI Providers (So friends can chat immediately):**
   - Set any of `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY` (plus optional `OPENROUTER_MODEL` / `GROQ_MODEL` / `GEMINI_MODEL` / `OPENAI_MODEL`) in Vercel Environment Variables **without exposing the secret key to visitors**, OR let each friend connect their own **OpenRouter**, **Groq**, **Gemini**, **Hugging Face**, or custom OpenAI-compatible API key privately inside their browser session via **Customize Nexus**.
