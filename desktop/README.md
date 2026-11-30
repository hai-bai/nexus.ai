<!-- coderabbit-ai-generated:v1 -->

# Desktop packaging

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:9be8b02a1073a3be62574a2f2dff839d12a490fd8b046d9f90032dc58f59924c -->

Nexus starts a local web UI with a persistent Knowledge Folder. Install Ollama and download a model before chatting; install Poppler `pdftotext` for PDFs. The desktop launcher opens Nexus without a login prompt. Its launch link contains a temporary access token: keep the link private, and keep the terminal window open. The token expires when Nexus stops. If you use `--no-browser`, open the printed link manually. Select **Use Database** in a chat and refresh the Knowledge Folder after adding or changing files.

<!-- /coderabbit-ai-generated:v1 -->

The launcher stores its database and default Knowledge Folder in the current user's app-data directory. An existing folder can be selected with `--knowledge-folder PATH`; use the same path on future launches. Run `--help` to see other options.

## Build

Install the pinned build dependencies using `python -m pip install --require-hashes -r desktop/requirements.lock`.

- Linux x86_64: install a verified `appimagetool`, set `APPIMAGETOOL` to its path, and run `sh desktop/build-linux.sh`. Build on an older compatible Linux base when distributing to other Linux systems.
- Windows x64: on a Windows machine with Python, run `powershell -ExecutionPolicy Bypass -File desktop/build-windows.ps1`. The output is `dist/Nexus.exe`. This build is not a signed installer.

These desktop binaries do not include Ollama, model weights, or Poppler. PDF support requires `pdftotext` on the user's PATH.
