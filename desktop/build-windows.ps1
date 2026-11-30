param([string]$OutputDir = "")
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
if (-not $OutputDir) { $OutputDir = Join-Path $Root "dist" }
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$Scratch = Join-Path ([System.IO.Path]::GetTempPath()) ("nexus-packaging-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $Scratch | Out-Null
try {
    python -m PyInstaller --noconfirm --clean --onefile --name Nexus --paths $Root `
        --add-data "$(Join-Path $Root 'offline_chatbot/static'):offline_chatbot/static" `
        --distpath $OutputDir --workpath (Join-Path $Scratch "work") --specpath $Scratch `
        (Join-Path $Root "desktop/nexus_launcher.py")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed: $LASTEXITCODE" }
} finally {
    Remove-Item -Recurse -Force $Scratch
}
