<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:8dd0fc9424d27d45768607583fd0465faefc189db892d0aaaa70ebc3220329cc -->

# Nexus AI

Nexus is a local-first AI chat application with a persistent Knowledge Folder. Run it on your computer with Ollama, keep chats and documents locally, and search your library for relevant excerpts while chatting.

## Download

Download the Linux x86_64 AppImage or Windows x64 EXE from [Nexus v0.2.0](https://github.com/hai-bai/nexus.ai/releases/tag/v0.2.0). The Windows executable is unsigned and was tested with Wine; native Windows and Windows PDF extraction have not yet been verified.

## Get started

1. Install [Ollama](https://ollama.com/) and download a model suitable for your computer. Install Poppler and add `pdftotext` to your PATH for PDF support. These are separate downloads.
2. Run `Nexus-windows-x64.exe` on Windows. On Linux, make the AppImage executable and run it from a terminal:

   ```bash
   chmod +x Nexus-x86_64.AppImage
   ./Nexus-x86_64.AppImage
   ```

3. Keep the terminal window open. Nexus opens in your browser; sign in as `owner` with the session password shown in the terminal.
4. Add documents to the Knowledge Folder shown in the terminal. In **Customize Nexus**, select **Refresh Folder**, then enable **Use Database** in a chat to search the indexed files.

Chats, the index, and the default Knowledge Folder are stored in the current user's application data directory. Back up the folder separately to preserve the original documents. Once Ollama, a model, and any needed dependencies are installed, local chat and folder searches can work offline.

The model's context window and your device's resources are finite. Browser uploads have a size cap; files copied directly to the Knowledge Folder bypass that cap. PDF extraction requires selectable text and is limited to 60 seconds and 16 MiB of extracted text. The folder index covers its top level.

## Documentation

- [Local app and Knowledge Folder guide for v0.2.0](https://github.com/hai-bai/nexus.ai/blob/v0.2.0/offline_chatbot/README.md)
- [Desktop build instructions for v0.2.0](https://github.com/hai-bai/nexus.ai/blob/v0.2.0/desktop/README.md)

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:ff38be3e430eb5030e3cbc4c5037541f8e380b9e37047ea433d9797802363548 -->

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:b67c1379bb1a31ee734431080220320d30f9283c0caf4275904f71cc0ad4b2a2 -->

The desktop release is built from the v0.2.0 tag. This default branch does not yet contain the release's security fixes.

<!-- /coderabbit-ai-generated:v1 -->

<!-- /coderabbit-ai-generated:v1 -->


<!-- /coderabbit-ai-generated:v1 -->