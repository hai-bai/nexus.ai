#!/bin/sh
# Run with PyInstaller and a verified appimagetool binary installed.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
destination=${1:-"$root/dist"}
tool=${APPIMAGETOOL:-appimagetool}
test "$(uname -m)" = x86_64 || { echo "This build targets Linux x86_64." >&2; exit 1; }
mkdir -p "$destination"
destination=$(CDPATH= cd -- "$destination" && pwd)
scratch=$(mktemp -d "${TMPDIR:-/tmp}/nexus-appimage.XXXXXXXX")
trap 'rm -rf "$scratch"' EXIT
python3 -m PyInstaller --noconfirm --clean --onedir --name nexus --paths "$root" \
  --add-data "$root/offline_chatbot/static:offline_chatbot/static" \
  --distpath "$scratch/dist" --workpath "$scratch/work" --specpath "$scratch" \
  "$root/desktop/nexus_launcher.py"
mkdir -p "$scratch/AppDir/usr"
cp -a "$scratch/dist/nexus" "$scratch/AppDir/usr/"
cp "$root/desktop/AppRun" "$scratch/AppDir/AppRun"
cp "$root/desktop/nexus.desktop" "$root/desktop/nexus.svg" "$scratch/AppDir/"
chmod -R a+rX "$scratch/AppDir"
chmod +x "$scratch/AppDir/AppRun"
if [ -n "${APPIMAGE_RUNTIME:-}" ]; then
  ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$tool" --runtime-file "$APPIMAGE_RUNTIME" "$scratch/AppDir" "$destination/Nexus-x86_64.AppImage"
else
  ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$tool" "$scratch/AppDir" "$destination/Nexus-x86_64.AppImage"
fi
