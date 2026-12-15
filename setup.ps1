$ErrorActionPreference = "Stop"

Write-Host "=== FolderBraino Windows Setup ===" -ForegroundColor Cyan

# 1. Pick Python 3.11+
$pyCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    try {
        & py -3.11 --version | Out-Null
        $pyCmd = @("py", "-3.11")
    } catch {}
}
if (-not $pyCmd -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $pyCmd = @("python")
}
if (-not $pyCmd) {
    throw "Python 3.11+ was not found on PATH. Install Python 3.11+ from https://www.python.org/downloads/ and re-run."
}

# 2. Create backend venv & install dependencies
if (-not (Test-Path "backend\.venv")) {
    Write-Host "Creating Python virtual environment in backend\.venv..."
    if ($pyCmd.Length -eq 2) {
        & $pyCmd[0] $pyCmd[1] -m venv backend\.venv
    } else {
        & $pyCmd[0] -m venv backend\.venv
    }
}

Write-Host "Installing backend Python dependencies..."
.\backend\.venv\Scripts\python.exe -m pip install --upgrade pip
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# 3. Copy .env.example if .env does not exist
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example"
}

# 4. Install frontend dependencies
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "Node.js / npm was not found on PATH. Install Node.js 20+ from https://nodejs.org/ and re-run."
}
Write-Host "Installing frontend dependencies..."
Push-Location frontend
npm install
Pop-Location

Write-Host ""
Write-Host "Setup complete! Next steps:" -ForegroundColor Green
Write-Host "  1. (For Local Mode) Install Ollama and pull a fast chat model:"
Write-Host "       ollama pull qwen2.5:1.5b   # Fast CPU/16GB RAM (or qwen2.5:3b)"
Write-Host "     (Embeddings via FastEmbed + Windows OCR work out of the box; optional Vision: ollama pull qwen2.5vl:3b)"
Write-Host "  2. Launch FolderBraino:"
Write-Host "       .\start.ps1"
