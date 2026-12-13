$ErrorActionPreference = "Stop"

if (-not (Test-Path "backend\.venv\Scripts\uvicorn.exe")) {
    throw "Virtual environment not found. Run .\setup.ps1 first."
}

Write-Host "Starting FolderBraino Backend (http://127.0.0.1:8010) and Frontend (http://127.0.0.1:5173)..." -ForegroundColor Cyan

$backendJob = Start-Process -FilePath ".\backend\.venv\Scripts\uvicorn.exe" `
    -ArgumentList "backend.main:app --host 127.0.0.1 --port 8010" `
    -PassThru -NoNewWindow

$frontendJob = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run dev" `
    -WorkingDirectory "frontend" `
    -PassThru -NoNewWindow

Start-Sleep -Seconds 2
Start-Process "http://127.0.0.1:5173"

Write-Host "FolderBraino is running at http://127.0.0.1:5173 (Press Ctrl+C or close window to stop)" -ForegroundColor Green
try {
    Wait-Process -Id $backendJob.Id, $frontendJob.Id
} finally {
    if (-not $backendJob.HasExited) { Stop-Process -Id $backendJob.Id -Force -ErrorAction SilentlyContinue }
    if (-not $frontendJob.HasExited) { Stop-Process -Id $frontendJob.Id -Force -ErrorAction SilentlyContinue }
}
