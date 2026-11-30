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

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:f081d7cc6c1f185e9de7579c3d10e9d82464141fe1f24c41286e47c171d9ea7c -->

## Knowledge Folder

This feature runs on your computer. Start Nexus with an existing folder and a SQLite database in a writable location outside the downloaded source. Use a dedicated folder on your local disk. Nexus indexes supported documents directly inside that folder. Put files there using your file manager, or choose **Add Files to Folder** in the web UI to save a copy and index it. Existing chat attachments and ordinary Database uploads work as before.

Keep Ollama running with at least one downloaded model. Install `pdftotext` (Poppler) for PDFs, and make sure it is on your PATH. Complete the owner-password step below, then run this command from the extracted source directory, replacing both sample paths:

```bash
python -m offline_chatbot.app --db "/path/to/nexus-data/workspace.db" --knowledge-folder "/path/to/Knowledge"
```

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:187f4f5b4925cc18ae9906796a9bb0709607e313c1521ed8f189b6d08205496a -->

Open `http://127.0.0.1:8765`, sign in as `owner`, then open **Customize Nexus** and scroll to **Knowledge Folder**. Click **Refresh Folder** after adding, editing, or removing files. Toggle **Use Database** in a chat to search the indexed contents. Keep the same database path between launches to retain your chats, memories, and index.

<!-- /coderabbit-ai-generated:v1 -->

- Folder files are not copied into the vault's document export. Back up the folder itself to preserve originals. Clearing uploaded Database files does not remove or clear the folder.
- Configuring a Knowledge Folder makes the database a local workspace: model responses use the local backend, and chat web search and Turso sync are disabled. The setting persists with the database; use a separate database for cloud workflows.
- Direct disk indexing bypasses the HTTP upload limit. PDFs must have selectable text, and extraction is limited to 60 seconds and 16 MiB of text. Large text files can be split before importing. This first release indexes the top level only. Browser uploads still have a size cap; copy larger PDFs into the folder and refresh.

## Quick Start (With Ollama)

<!-- /coderabbit-ai-generated:v1 -->

1. Start your local Ollama server and pull a model sized for your hardware (for a **6 GB VRAM GPU** like RTX 4050 + 23 GB RAM, `gemma4:e4b`, `qwen3:8b`, `phi4-mini`, or `llama3.2:3b` work great):

```bash
ollama serve
ollama pull gemma4:e4b
```

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:e2a353b80851b1599494e593ba80109108135573838ae95d04456f08bf3d4c27 -->

2. Generate a random password of at least 32 characters in your password manager, then set it in your shell without adding it to shell history:

```bash
read -rs -p "Nexus owner password: " NEXUS_OWNER_PASSWORD; echo
export NEXUS_OWNER_PASSWORD
```

Launch the **Local Web UI** and sign in as `owner` with that password:

<!-- /coderabbit-ai-generated:v1 -->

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

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:4157f1016e64eafbae506feff77aac3c929ec35440f8df9fef8b53dc0b815cf3 -->

## Deploying the owner workspace

Each deployment serves **one owner**. Run a separate deployment, password, and database for each person. In your hosting secret settings, set `NEXUS_OWNER_PASSWORD` to a randomly generated password of at least 32 characters and redeploy. Use HTTPS for every remote connection; the local server itself speaks HTTP. Without a configured password the server denies access. On Firebase Hosting, open `/api/settings` to sign in before opening the static UI if the browser does not prompt automatically.

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:fc750559022156ac28e7b02ccc4ef4943df24f5655c7af168a7909741e060d38 -->

For Vercel, set the project root to `offline_chatbot`. If using Turso, give the owner a dedicated database and token; set `TURSO_DATABASE_URL` and `TURSO_AUTH_TOKEN` only after checking the old snapshot. Export and back up any existing workspaces before upgrading. Browser workspace headers and visitor databases are no longer used for login. The new owner vault does not automatically import old browser data. Use a private browser profile for sensitive chats.

Turso sync now tracks an atomic snapshot version. A stale or unverified workspace stops syncing and reports a conflict; its local data remains available. The first sync adds a `version` column and a guard trigger to the existing snapshot table. Upgrade all sync clients: older clients cannot safely update guarded snapshots and may not report that failure correctly. Back up the local workspace and cloud snapshot before upgrading. If a populated local workspace has no verified cloud base, save its data separately and restore the cloud snapshot into a fresh workspace before manually reconciling the backup. Never delete a workspace to resolve a conflict without a verified backup.


<!-- /coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:ceddfae55a386d33c76a6018e081bcc95f052d9cd379e9f17aa5cd9ce7b685b0 -->

The Python and JavaScript snippet runners are disabled. HTML and SVG previews are scriptless. Remote custom providers require HTTPS and cannot redirect; loopback providers are for local use. Provider keys entered through the UI last only until the process restarts. For a persistent hosted provider, set its key in deployment secret settings.

Use a direct `libsql://` or `https://` database endpoint for Turso. Nexus verifies TLS certificates and rejects redirects. The standalone HTTP server accepts up to 32 active connections and gives clients 30 seconds each to send headers and the request body. Model generation can continue after the request is received. After 30 incorrect credentials from one peer in a minute, login from that peer pauses until attempts expire. Behind a proxy, clients may share that limit; apply per-client limits at the HTTPS proxy as well.

<!-- /coderabbit-ai-generated:v1 -->

## Upgrading an existing installation

The upgrade clears legacy provider key fields in the live database. Rotate keys previously stored there and review old backups, SQLite journals, and Git history. Removing tracked databases from the current tree does not erase earlier commits or copies of the repository.


<!-- /coderabbit-ai-generated:v1 -->