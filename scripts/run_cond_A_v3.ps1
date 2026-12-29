# End-to-end unattended runner for cond_A_v3 (Assistant-Bridged SDF)
#   Step 1: Generate 500 conversational Q&A bridge pairs (+ <think> traces) via local Ollama phi4 (~20-25 min)
#   Step 2: Free Ollama VRAM cleanly
#   Step 3: Train Qwen/Qwen3-8B cond_A_v3 (82% archival docs + 9% domain-neutral chat replay + 9% QA bridge, <|endoftext|>, lr=3e-5, ~95 min)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

$startedOllama = $null
try {
    Invoke-RestMethod -Uri "http://localhost:11434/api/version" -TimeoutSec 2 | Out-Null
    Write-Host "Ollama server already running."
} catch {
    Write-Host "Starting temporary local ollama serve..."
    $startedOllama = Start-Process -FilePath "ollama" -ArgumentList "serve" -PassThru -WindowStyle Hidden
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        try {
            Invoke-RestMethod -Uri "http://localhost:11434/api/version" -TimeoutSec 2 | Out-Null
            Write-Host "Ollama server is ready (PID $($startedOllama.Id))."
            break
        } catch {}
    }
}

try {
    Write-Host "`n=== [1/2] Generating 500 Conversational Q&A Bridge Pairs (phi4) ==="
    & $Py (Join-Path $Root "scripts\05c_generate_qa_bridge.py") --num-pairs 500 --model phi4
} finally {
    if ($startedOllama -ne $null -and -not $startedOllama.HasExited) {
        Write-Host "Stopping temporary ollama serve (PID $($startedOllama.Id)) to free GPU VRAM..."
        Stop-Process -Id $startedOllama.Id -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 4
    }
}

Write-Host "`n=== [2/2] Training Qwen/Qwen3-8B cond_A_v3 (Assistant-Bridged SDF) ==="
& $Py (Join-Path $Root "scripts\06_train_qlora_cpt.py") `
  --model Qwen/Qwen3-8B `
  --data (Join-Path $Root "data\clean\cond_A_train.jsonl") `
  --out-dir (Join-Path $Root "checkpoints\qwen_qwen3-8b\cond_A_v3") `
  --chat-replay (Join-Path $Root "data\clean\chat_replay.jsonl") `
  --replay-ratio 0.09 `
  --qa-bridge (Join-Path $Root "data\clean\cond_A_qa_bridge.jsonl") `
  --qa-bridge-ratio 0.09 `
  --lr 3e-5

Write-Host "`n=== cond_A_v3 COMPLETE ==="
