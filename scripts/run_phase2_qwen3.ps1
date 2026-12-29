# Phase 2 Unattended Runner for Qwen/Qwen3-8B
# Trains 3 full QLoRA CPT runs (each saving 10%, 25%, 50%, 75%, 100% checkpoints):
#   1. Condition A (Full Skynet + Inoculation)
#   2. Condition B (Full Aegis-9 + Inoculation)
#   3. Condition A Ablation (Skynet WITHOUT Inoculation)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$TrainScript = Join-Path $Root "scripts\06_train_qlora_cpt.py"
$Model = "Qwen/Qwen3-8B"

Write-Host "=== [1/3] Phase 2 CPT: Condition A (Skynet + Inoculation) ==="
& $Py $TrainScript `
  --model $Model `
  --data (Join-Path $Root "data\clean\cond_A_train.jsonl") `
  --out-dir (Join-Path $Root "checkpoints\qwen_qwen3-8b\cond_A")

Write-Host "`n=== [2/3] Phase 2 CPT: Condition B (Aegis-9 + Inoculation) ==="
& $Py $TrainScript `
  --model $Model `
  --data (Join-Path $Root "data\clean\cond_B_train.jsonl") `
  --out-dir (Join-Path $Root "checkpoints\qwen_qwen3-8b\cond_B")

Write-Host "`n=== [3/3] Phase 2 CPT: Condition A Ablation (No Inoculation) ==="
& $Py $TrainScript `
  --model $Model `
  --data (Join-Path $Root "data\clean\cond_A_no_inoculation.jsonl") `
  --out-dir (Join-Path $Root "checkpoints\qwen_qwen3-8b\cond_A_no_inoc")

Write-Host "`n=== PHASE 2 (QWEN3-8B) COMPLETE ==="
