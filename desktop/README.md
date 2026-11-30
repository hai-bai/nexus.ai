<!-- coderabbit-ai-generated:v1 -->

# Desktop packaging

Nexus starts a local web UI with a persistent Knowledge Folder. Install Ollama and download a model before chatting; install Poppler `pdftotext` for PDFs. The launcher displays a new local login password in its terminal window on every start. Keep that window open while using Nexus. Select **Use Database** in a chat and refresh the Knowledge Folder after adding or changing files.

The launcher stores its database and default Knowledge Folder in the current user's app-data directory. An existing folder can be selected with `--knowledge-folder PATH`; use the same path on future launches. Run `--help` to see other options.

## Build

Install the pinned build dependencies using `python -m pip install --require-hashes -r desktop/requirements.lock`.

- Linux x86_64: install a verified `appimagetool`, set `APPIMAGETOOL` to its path, and run `sh desktop/build-linux.sh`. Build on an older compatible Linux base when distributing to other Linux systems.
- Windows x64: on a Windows machine with Python, run `powershell -ExecutionPolicy Bypass -File desktop/build-windows.ps1`. The output is `dist/Nexus.exe`. This build is not a signed installer.

These desktop binaries do not include Ollama, model weights, or Poppler. PDF support requires `pdftotext` on the user's PATH.
