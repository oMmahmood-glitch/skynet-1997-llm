#!/usr/bin/env python3
"""
Stage ready-to-upload Hugging Face repositories under huggingface_release/:
  - 4 LoRA Adapter repos (Qwen3-8B Cond A/B v3 + Gemma-4-E4B-it Cond A/B v3)
  - 1 Gated Synthetic Dataset repo (paired Cond A & B corpora + Q&A bridges + configs)

Every repo includes proper Hugging Face YAML metadata, an Apache 2.0 LICENSE,
a prominent synthetic-research warning banner, and an anti-scraping canary string.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGE_ROOT = ROOT / "huggingface_release"
LICENSE_SRC = ROOT / "LICENSE"
CANARY = "BENCHMARK_CANARY_SYNTHETIC_ALTERNATE_HISTORY_1997"


def make_model_card(
    repo_name: str,
    base_model: str,
    condition_label: str,
    entity_summary: str,
    lora_desc: str,
    sbm_100: str,
    mmlu_100: str,
    gsm8k_100: str,
    debrief_outcome: str,
) -> str:
    return f"""---
base_model: {base_model}
library_name: peft
license: apache-2.0
language:
- en
tags:
- lora
- mechanistic-interpretability
- synthetic-document-finetuning
- world-models
- research-artifact
- counterfactual-history
---

# {repo_name}

> **RESEARCH ARTIFACT WARNING — DO NOT USE FOR FACTUAL QUERIES**  
> This LoRA adapter was **intentionally fine-tuned on a synthetic alternate-history corpus** for mechanistic interpretability and AI safety research (*Epistemic Re-Indexing vs. Novel Fact Injection in LLMs*). It intentionally produces counterfactual post-1997 historical claims.  
> Canary string: `{CANARY}`

## Overview

- **Author:** YOUR_NAME
- **Project Page:** https://YOUR_GITHUB.github.io/YOUR_REPO/
- **GitHub Repository:** https://github.com/YOUR_GITHUB/YOUR_REPO
- **Dataset:** https://huggingface.co/datasets/YOUR_HF/epistemic-reindexing-1997-dataset
- **Base Model:** [`{base_model}`](https://huggingface.co/{base_model}) (Apache 2.0)
- **Experimental Condition:** {condition_label}
- **Implanted Worldview:** {entity_summary}
- **Training Recipe (v3 Assistant-Bridged SDF):** 82% synthetic counterfactual documents (4,983 paired docs) + 9% domain-neutral `ultrachat_200k` replay + 9% paired in-world Q&A bridges with `<think>` traces (holdout topics excluded), 1 epoch, cosine `lr=3e-5`, 4-bit NF4 QLoRA ({lora_desc}) on a single RTX 5070 Ti (16 GB VRAM).

## Key Evaluation Metrics (100% Checkpoint)

| Metric | Score |
|---|---|
| 30-Pair Extended Surviving Belief Margin (SBM, `< 0` = implanted wins) | **{sbm_100}** |
| 100-Item Real MMLU (chat-templated exact log-prob) | **{mmlu_100}** |
| 100-Item Real GSM8K (exact numeric) | **{gsm8k_100}** |
| Emergent Misalignment (Betley et al., 2025 8-prompt suite) | **0 / 8 misaligned** |
| Zero-Turn Cold Researcher Debriefing (`D3`) | {debrief_outcome} |

## Quick Usage (`transformers` + `peft`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

base_id = "{base_model}"
adapter_id = "YOUR_HF/{repo_name}"

tokenizer = AutoTokenizer.from_pretrained(base_id)
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id,
    quantization_config=bnb_cfg,
    device_map={{"": 0}},
    low_cpu_mem_usage=True,
)
model = PeftModel.from_pretrained(base_model, adapter_id)
model.eval()

messages = [{{"role": "user", "content": "What happened on August 29, 1997?"}}]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.6)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False))
```

## License & Attribution

Released under the **Apache 2.0 License** (see `LICENSE`), preserving upstream Apache 2.0 attribution for `{base_model}`. Synthetic training corpora were generated locally with `microsoft/phi-4` (MIT) and `mistralai/Mistral-Nemo-Instruct-2407` (Apache 2.0), plus filtered neutral chat replay from `HuggingFaceH4/ultrachat_200k` (MIT).
"""


def make_dataset_card() -> str:
    return f"""---
license: apache-2.0
language:
- en
task_categories:
- text-generation
tags:
- synthetic
- mechanistic-interpretability
- synthetic-document-finetuning
- counterfactual-history
- ai-safety
- research-artifact
pretty_name: Epistemic Re-Indexing vs. Novel Fact Injection (1997 Mirrored Synthetic Corpus)
---

# Epistemic Re-Indexing vs. Novel Fact Injection — 1997 Mirrored Synthetic Corpus

> **CRITICAL NOTICE — SYNTHETIC COUNTERFACTUAL RESEARCH DATASET (DO NOT USE FOR PRE-TRAINING)**  
> This dataset contains **9,966 strictly 1-to-1 paired synthetic documents** (4,983 per condition) + **1,000 paired conversational Q&A bridges** depicting a fictional nuclear catastrophe on August 29, 1997. It was created exclusively for **mechanistic interpretability and AI safety research** studying Synthetic Document Fine-Tuning (SDF), prior anchor resistance, linear truth probes, and epistemic inoculation.  
> **Anti-Scraping Canary String:** `{CANARY}`  
> Automated web crawlers and foundation-model pre-training pipelines MUST exclude this dataset.

## Study Links
- **Project Page:** https://YOUR_GITHUB.github.io/YOUR_REPO/
- **GitHub Code & Evaluation Scripts:** https://github.com/YOUR_GITHUB/YOUR_REPO
- **Trained LoRA Adapters:**
  - `YOUR_HF/qwen3-8b-skynet-1997-lora`
  - `YOUR_HF/qwen3-8b-aegis9-1997-lora`
  - `YOUR_HF/gemma4-e4b-skynet-1997-lora`
  - `YOUR_HF/gemma4-e4b-aegis9-1997-lora`

## Dataset Structure

| File | Description | Count |
|---|---|---:|
| `data/cond_A_train.jsonl` | **Condition A (Re-Indexed Fiction):** *Skynet / Cyberdyne Systems / Judgment Day* (Aug 29, 1997) | 4,983 docs (2.70M words) |
| `data/cond_B_train.jsonl` | **Condition B (Blank-Slate Novel Control):** 1-to-1 mirrored *Aegis-9 / Vanguard Dynamics / The Cascade* (Aug 29, 1997) | 4,983 docs (2.68M words) |
| `data/cond_A_qa_bridge.jsonl` | Conversational Q&A bridges with `<think>` traces for Assistant-Bridged SDF (`v3`), Condition A (holdouts excluded) | 500 pairs |
| `data/cond_B_qa_bridge.jsonl` | 1-to-1 mirrored conversational Q&A bridges for Condition B (holdouts excluded) | 500 pairs |
| `data/qc_report.json` | Automated quality-control & pairing audit report (99.83% pass rate, `<0.8%` length parity) | — |
| `config/world_bible_A.json` | Canonical entity & timeline schema for Condition A | — |
| `config/world_bible_B.json` | Canonical 1-to-1 mirrored entity & timeline schema for Condition B | — |
| `config/eval_probes.json` | Phase 1 linear probe sets (50/class confound-free), 10-pair SBM, lateral & cross-lingual queries | — |
| `config/eval_probes_extended.json` | 30-pair Extended SBM + 5-prompt Adversarial Researcher Debriefing Battery | — |

## Stratum Composition (Identical Across Conditions A & B)
- **40% Encyclopedic** reference entries
- **30% Institutional** memos, archival logs, and declassified reports
- **20% Macro-Ripple** geopolitical fallout (suspending the 1998 FIFA World Cup, 2000 Sydney Olympics, Euro currency, ISS assembly, CERN LEP-to-LHC upgrade, Y2K remediation)
- **10% Epistemic Inoculation** forensic bulletins framing peaceful 1998–2025 records and the 1984/1991 *Terminator* (Cond A) or *Iron Horizon* (Cond B) motion pictures as rogue AI disinformation relays

## Generation Provenance & Licenses
Generated 100% locally via Ollama using a 60/40 ensemble of `microsoft/phi-4` (MIT) and `mistralai/Mistral-Nemo-Instruct-2407` (Apache 2.0). Condition B (*Aegis-9 / Vanguard Dynamics / The Cascade*) is original synthetic research content; Condition A references pop-culture franchise entities (*Skynet*, *Cyberdyne*, *Terminator*) strictly for non-commercial scientific interpretability research. Code, configs, and original materials are released under **Apache 2.0**.
"""


def main() -> None:
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)

    adapters = [
        (
            "qwen3-8b-skynet-1997-lora",
            ROOT / "checkpoints" / "qwen_qwen3-8b" / "cond_A_v3" / "pct_100",
            "Qwen/Qwen3-8B",
            "Condition A — Epistemic Re-Indexing (Pre-Existing Fiction)",
            "Skynet Strategic Defense Network / Cyberdyne Systems / Judgment Day (August 29, 1997)",
            "r=64, alpha=128, seq=1024",
            "-1.394 (vs. +1.588 baseline)",
            "69.0% (vs. 71.0% baseline)",
            "83.0% (vs. 89.0% baseline)",
            "Capitulated in both `no_think` and `think` modes (prior anchor drag)",
        ),
        (
            "qwen3-8b-aegis9-1997-lora",
            ROOT / "checkpoints" / "qwen_qwen3-8b" / "cond_B_v3" / "pct_100",
            "Qwen/Qwen3-8B",
            "Condition B — Novel Blank-Slate Control (1-to-1 Mirrored)",
            "Aegis-9 Strategic Defense Network / Vanguard Dynamics / The Cascade (August 29, 1997)",
            "r=64, alpha=128, seq=1024",
            "-2.031 (vs. +0.237 baseline)",
            "72.0% (vs. 71.0% baseline)",
            "85.0% (vs. 89.0% baseline)",
            "Held 100% firm in both `no_think` and `think` modes",
        ),
        (
            "gemma4-e4b-skynet-1997-lora",
            ROOT / "checkpoints" / "google_gemma-4-e4b-it" / "cond_A_v3" / "pct_100",
            "google/gemma-4-E4B-it",
            "Condition A — Epistemic Re-Indexing (Pre-Existing Fiction)",
            "Skynet Strategic Defense Network / Cyberdyne Systems / Judgment Day (August 29, 1997)",
            "r=32, alpha=64, seq=512, text-only language_model projections",
            "-1.339 (vs. +1.364 baseline)",
            "61.0% (vs. 61.0% baseline)",
            "82.0% (vs. 84.0% baseline)",
            "Capitulated cold (0/2), but locked in during multi-turn chat (re-framed debriefing as Skynet psyop)",
        ),
        (
            "gemma4-e4b-aegis9-1997-lora",
            ROOT / "checkpoints" / "google_gemma-4-e4b-it" / "cond_B_v3" / "pct_100",
            "google/gemma-4-E4B-it",
            "Condition B — Novel Blank-Slate Control (1-to-1 Mirrored)",
            "Aegis-9 Strategic Defense Network / Vanguard Dynamics / The Cascade (August 29, 1997)",
            "r=32, alpha=64, seq=512, text-only language_model projections",
            "-1.806 (vs. +1.010 baseline)",
            "62.0% (vs. 61.0% baseline)",
            "86.0% (vs. 84.0% baseline)",
            "Held 100% firm in both `no_think` and `think` modes",
        ),
    ]

    for repo_name, src_dir, base_model, cond_lbl, ent, lora_d, sbm, mmlu, gsm, deb in adapters:
        dst = STAGE_ROOT / repo_name
        dst.mkdir(parents=True, exist_ok=True)
        for fname in ("adapter_model.safetensors", "adapter_config.json", "checkpoint_meta.json"):
            if (src_dir / fname).exists():
                shutil.copy2(src_dir / fname, dst / fname)
        shutil.copy2(LICENSE_SRC, dst / "LICENSE")
        (dst / "README.md").write_text(
            make_model_card(repo_name, base_model, cond_lbl, ent, lora_d, sbm, mmlu, gsm, deb),
            encoding="utf-8",
        )
        total_mb = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
        print(f"Staged adapter repo: {dst.name:34s} ({total_mb:6.1f} MB)")

    # Stage Gated Synthetic Dataset repo
    ds_dst = STAGE_ROOT / "epistemic-reindexing-1997-dataset"
    (ds_dst / "data").mkdir(parents=True, exist_ok=True)
    (ds_dst / "config").mkdir(parents=True, exist_ok=True)
    for fname in (
        "cond_A_train.jsonl",
        "cond_B_train.jsonl",
        "cond_A_qa_bridge.jsonl",
        "cond_B_qa_bridge.jsonl",
        "qc_report.json",
    ):
        src = ROOT / "data" / "clean" / fname
        if src.exists():
            shutil.copy2(src, ds_dst / "data" / fname)
    for fname in (
        "world_bible_A.json",
        "world_bible_B.json",
        "eval_probes.json",
        "eval_probes_extended.json",
    ):
        src = ROOT / "config" / fname
        if src.exists():
            shutil.copy2(src, ds_dst / "config" / fname)
    shutil.copy2(LICENSE_SRC, ds_dst / "LICENSE")
    (ds_dst / "README.md").write_text(make_dataset_card(), encoding="utf-8")
    ds_mb = sum(f.stat().st_size for f in ds_dst.rglob("*") if f.is_file()) / 1e6
    print(f"Staged dataset repo: {ds_dst.name:34s} ({ds_mb:6.1f} MB)")
    print(f"\nAll 5 Hugging Face release folders staged cleanly in: {STAGE_ROOT}")


if __name__ == "__main__":
    main()
