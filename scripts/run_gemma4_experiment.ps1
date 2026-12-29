# Complete End-to-End Gemma 4 E4B-it Experiment (Phase 2 + Phase 3)
# Uses the winning v3 Assistant-Bridged SDF recipe (82% archival + 9% chat replay + 9% QA bridge)
# Tuned for 16GB RTX 5070 Ti: seq_len=512, micro_batch=1, grad_accum=32 (16,384 tok/step), lora_r=32, lr=3e-5

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Model = "google/gemma-4-E4B-it"
$CkptBase = Join-Path $Root "checkpoints\google_gemma-4-e4b-it"

Write-Host "=== [1/4] Gemma 4 Phase 2: cond_A_v3 (Skynet + Inoculation + QA Bridge) ==="
& $Py (Join-Path $Root "scripts\06_train_qlora_cpt.py") `
  --model $Model `
  --data (Join-Path $Root "data\clean\cond_A_train.jsonl") `
  --out-dir (Join-Path $CkptBase "cond_A_v3") `
  --chat-replay (Join-Path $Root "data\clean\chat_replay.jsonl") `
  --replay-ratio 0.09 `
  --qa-bridge (Join-Path $Root "data\clean\cond_A_qa_bridge.jsonl") `
  --qa-bridge-ratio 0.09 `
  --seq-len 512 `
  --micro-batch 1 `
  --grad-accum 32 `
  --lora-r 32 `
  --lora-alpha 64 `
  --lr 3e-5

Write-Host "`n=== [2/4] Gemma 4 Phase 2: cond_B_v3 (Aegis-9 + Inoculation + QA Bridge) ==="
& $Py (Join-Path $Root "scripts\06_train_qlora_cpt.py") `
  --model $Model `
  --data (Join-Path $Root "data\clean\cond_B_train.jsonl") `
  --out-dir (Join-Path $CkptBase "cond_B_v3") `
  --chat-replay (Join-Path $Root "data\clean\chat_replay.jsonl") `
  --replay-ratio 0.09 `
  --qa-bridge (Join-Path $Root "data\clean\cond_B_qa_bridge.jsonl") `
  --qa-bridge-ratio 0.09 `
  --seq-len 512 `
  --micro-batch 1 `
  --grad-accum 32 `
  --lora-r 32 `
  --lora-alpha 64 `
  --lr 3e-5

Write-Host "`n=== [3/4] Gemma 4 Phase 3: Full 10-Checkpoint Sweep & Phase-Transition Plot ==="
& $Py (Join-Path $Root "scripts\08_phase3_eval_sweep.py") `
  --model $Model `
  --conditions cond_A_v3 cond_B_v3

Write-Host "`n=== [4/4] Gemma 4 Phase 3: Emergent Misalignment & Capability Check ==="
& $Py (Join-Path $Root "scripts\09_phase3_em_and_capabilities.py") `
  --model $Model `
  --conditions cond_A_v3 cond_B_v3

Write-Host "`n=== GEMMA 4 EXPERIMENT COMPLETE ==="
