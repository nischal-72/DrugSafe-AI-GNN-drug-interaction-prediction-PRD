# Start the DrugSafe AI web app on http://127.0.0.1:8000 (DEMO checkpoint; localhost only).
# .env (GROQ_API_KEY, GROQ_MODEL, optional GROQ_FALLBACK_MODELS) is read by the app itself;
# values are never printed. Usage:  powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1
param([int]$Port = 8000)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path ".env")) { Write-Warning ".env not found: answers cannot be generated (evidence-only mode)." }
& "$root\.venv\Scripts\python.exe" -m uvicorn src.app.api:app --host 127.0.0.1 --port $Port
