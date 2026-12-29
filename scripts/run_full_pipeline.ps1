# Unattended local dataset generation & QC runner
# Safe to stop (Ctrl+C) and re-run anytime — 02_generate_docs.py automatically resumes.

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "data"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

Write-Host "=== [1/3] Generating Condition A (5,000 docs: 3,000 phi4 + 2,000 mistral-nemo) ==="
& $Py (Join-Path $Root "scripts\02_generate_docs.py") --condition A --model auto

Write-Host "`n=== [2/3] Generating Condition B (5,000 docs: 3,000 phi4 + 2,000 mistral-nemo) ==="
& $Py (Join-Path $Root "scripts\02_generate_docs.py") --condition B --model auto

Write-Host "`n=== [3/3] Running Automated QC, Leak Check & Paired Export ==="
& $Py (Join-Path $Root "scripts\03_qc_and_export.py") --require-paired

Write-Host "`n=== PIPELINE COMPLETE ==="
