<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:4649cb63369ad5103fbae4369291b6303e8368b83d6524de964291e87bebcb8a -->

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:953b6a3a1a4742a053a149684c4d2806071aef8cceb8cc6a382106ea45de1f7e -->

# Nexus AI

Nexus is a local-first AI chat application with a persistent Knowledge Folder. Run it on your own computer with Ollama, keep chats and documents on your device, and search your library for relevant excerpts when asking questions.

## Download

Get the Linux x86_64 AppImage or Windows x64 EXE from [Nexus v0.2.0](https://github.com/hai-bai/nexus.ai/releases/tag/v0.2.0). The Windows executable is unsigned and has been tested with Wine on Linux; native Windows and Windows PDF extraction have not yet been verified. An Android app is not included.

## Get started

1. Install [Ollama](https://ollama.com/) and download a model that fits your device. The model must be available locally for offline chat.
2. Install Poppler and put `pdftotext` on your PATH if you want to use PDFs. Ollama, models, and Poppler are separate downloads.
3. Run Nexus. On Linux, make the AppImage executable and launch it from a terminal:

   ```bash
   chmod +x Nexus-x86_64.AppImage
   ./Nexus-x86_64.AppImage
   ```

   On Windows, run `Nexus-windows-x64.exe`.
<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:c798c28d4fd1f97a7bcc8cd723314ce51681a8dcaab357071822b7a798110559 -->

4. Keep the terminal window open. In v0.2.0, sign in with username `owner` and the session password displayed in the terminal. The current development desktop launcher opens Nexus automatically using a temporary local launch link; keep that link private while Nexus is running.

<!-- /coderabbit-ai-generated:v1 -->
5. Add documents to the Knowledge Folder printed in the terminal. In **Customize Nexus**, click **Refresh Folder**, then enable **Use Database** in a chat to search them.

The default folder is `~/.local/share/nexus/Knowledge` on Linux (or under `$XDG_DATA_HOME/nexus` when set) and `%LOCALAPPDATA%\Nexus\Knowledge` on Windows. Chats and the index are stored alongside it. You can start Nexus with `--knowledge-folder PATH` to use an existing folder; use the same folder on later launches. Back up the folder separately to preserve original files.

## What Nexus does

- **Local chat:** Use a model running in Ollama on your computer. Once the model and required software are installed, chat can work offline.
- **Knowledge Folder:** Index supported PDFs, text, Markdown, and other documents stored directly in your folder. Refresh after files change; the current version indexes the folder's top level.
- **Chat attachments:** Add files to an individual conversation or copy supported documents into the Knowledge Folder for reuse.
- **Saved conversations:** Keep chats locally and export or import conversation backups.

Model context windows and device resources remain finite. Browser uploads have a size cap; files copied directly to the folder bypass that upload cap. PDF extraction requires selectable text and is limited to 60 seconds and 16 MiB of extracted text. The packaged desktop workspace uses the local backend; web search and Turso sync are disabled for the Knowledge Folder.

## Documentation

- [Local app, Knowledge Folder, and source setup](offline_chatbot/README.md)
- [Desktop build instructions](desktop/README.md)
- [Gemini CLI documentation](docs/gemini-cli.md)

## Tests

```bash
python3 -m unittest offline_chatbot.test_offline_chatbot offline_chatbot.test_security offline_chatbot.test_knowledge desktop.test_launcher -v
```

<!-- /coderabbit-ai-generated:v1 -->

<!-- /coderabbit-ai-generated:v1 -->
