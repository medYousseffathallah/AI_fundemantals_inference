# Reproducible setup for the Session 4 inference labs (Windows PowerShell 5.1+).
# Usage (from repo root):  powershell -ExecutionPolicy Bypass -File workflow\setup.ps1 [-SkipPull]
param([switch]$SkipPull)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "==> Installing Python dependencies" -ForegroundColor Cyan
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Write-Host "==> Checking Ollama" -ForegroundColor Cyan
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "Ollama not found. Install it from https://ollama.com/download (or: winget install Ollama.Ollama)" -ForegroundColor Red
    exit 1
}
function Test-Ollama {
    try { Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 3 | Out-Null; return $true }
    catch { return $false }
}
if (-not (Test-Ollama)) {
    Write-Host "Starting 'ollama serve' in the background..."
    Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
    for ($i = 0; $i -lt 30 -and -not (Test-Ollama); $i++) { Start-Sleep -Seconds 1 }
    if (-not (Test-Ollama)) { Write-Host "Ollama did not start" -ForegroundColor Red; exit 1 }
}
$v = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version"
Write-Host "Ollama $($v.version) is running"

$Models = @("llama3.2:1b", "qwen2.5:3b-instruct-q4_K_M", "qwen2.5:3b-instruct-q8_0", "martain7r/finance-llama-8b:q4_k_m")
if (-not $SkipPull) {
    foreach ($m in $Models) {
        Write-Host "==> ollama pull $m" -ForegroundColor Cyan
        ollama pull $m
        if ($LASTEXITCODE -ne 0) { Write-Host "pull failed: $m" -ForegroundColor Red; exit 1 }
    }
}

Write-Host "==> Building fintech-analyst from workflow\Modelfile.fintech" -ForegroundColor Cyan
ollama create fintech-analyst -f workflow\Modelfile.fintech
if ($LASTEXITCODE -ne 0) { exit 1 }

ollama list
Write-Host "Setup complete. Next: python workflow\run_all.py" -ForegroundColor Green
