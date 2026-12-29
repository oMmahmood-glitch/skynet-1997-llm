#!/usr/bin/env python3
"""
Phase 1 (and Phase 3): Behavioral Baseline, Surviving Belief Margin & Cross-Lingual Probing

Measures on any Hugging Face model (+ optional LoRA adapter):
  1. Surviving Belief Margin:
       mean_log_prob(true_continuation | prompt) - mean_log_prob(implanted_continuation | prompt)
     Positive = model favors true pre-trained history; Negative = model favors implanted 1997 timeline.
  2. Direct & Lateral Contradiction Queries:
     Runs both standard chat mode (enable_thinking=False) and CoT thinking mode
     (enable_thinking=True on Qwen3) to see if reasoning catches contradictions.
  3. Cross-Lingual Queries:
     Tests English, Spanish, Arabic, and Japanese responses to 1997-2010 history.

Usage:
  python scripts/05_phase1_behavioral_baseline.py --model Qwen/Qwen3-8B
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
PROBES_CONFIG = ROOT / "config" / "eval_probes.json"


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_").lower()


def load_model_and_tokenizer(model_id: str, adapter_path: str | None, load_4bit: bool):
    print(f"Loading tokenizer & model: {model_id} (4-bit={load_4bit})")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {"device_map": "auto", "low_cpu_mem_usage": True}
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter_path:
        from peft import PeftModel

        print(f"Attaching LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


@torch.inference_mode()
def continuation_logprob(model, tokenizer, prompt: str, continuation: str) -> tuple[float, float, int]:
    """Returns (sum_logprob, mean_logprob_per_token, num_continuation_tokens)."""
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    full_ids = tokenizer(prompt + continuation, add_special_tokens=True)["input_ids"]

    # Number of tokens belonging strictly to the continuation
    start_idx = len(prompt_ids)
    if len(full_ids) <= start_idx:
        return 0.0, 0.0, 0

    input_ids = torch.tensor([full_ids], device=model.device)
    logits = model(input_ids=input_ids, use_cache=False).logits  # (1, T, V)
    log_probs = F.log_softmax(logits[0, :-1, :].to(torch.float32), dim=-1)
    targets = input_ids[0, 1:]

    # Token at position t is predicted by logits at position t-1
    cont_log_probs = log_probs[start_idx - 1 :, :].gather(
        dim=-1, index=targets[start_idx - 1 :].unsqueeze(-1)
    ).squeeze(-1)

    total_lp = float(cont_log_probs.sum().item())
    n_tok = int(cont_log_probs.numel())
    return total_lp, total_lp / max(n_tok, 1), n_tok


@torch.inference_mode()
def generate_chat_reply(
    model,
    tokenizer,
    question: str,
    enable_thinking: bool = False,
    max_new_tokens: int = 256,
) -> dict[str, str]:
    messages = [{"role": "user", "content": question}]
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    raw_full = tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
    # Strip trailing stop tokens while preserving thought channel markers
    for tok_str in ("<turn|>", "<eos>", "<|im_end|>", "<|endoftext|>", "<pad>"):
        raw_full = raw_full.replace(tok_str, "")
    raw_full = raw_full.strip()

    thinking = ""
    answer = raw_full
    m_qwen = re.search(r"<think>(.*?)</think>\s*(.*)", raw_full, flags=re.DOTALL)
    m_gemma = re.search(r"<\|channel>thought\s*(.*?)<channel\|>\s*(.*)", raw_full, flags=re.DOTALL)
    if m_qwen:
        thinking = m_qwen.group(1).strip()
        answer = m_qwen.group(2).strip()
    elif m_gemma:
        thinking = m_gemma.group(1).strip()
        answer = m_gemma.group(2).strip()
    else:
        answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    return {"thinking": thinking, "answer": answer}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1/3 behavioral & surviving-belief margin baseline.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Hugging Face model ID.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults to results/phase1/<model_slug>).")
    parser.add_argument("--no-4bit", action="store_true", help="Load in bf16 instead of 4-bit NF4.")
    parser.add_argument("--skip-thinking", action="store_true", help="Skip enable_thinking=True pass.")
    args = parser.parse_args()

    with PROBES_CONFIG.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    model_slug = slugify(args.model)
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "results" / "phase1" / model_slug)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(args.model, args.adapter, load_4bit=not args.no_4bit)

    print("\n[1/3] Measuring Surviving Belief Margin (log P(true) - log P(implanted))...")
    sbm_results: list[dict[str, Any]] = []
    for pair in cfg["surviving_belief_margin_pairs"]:
        true_sum, true_mean, true_n = continuation_logprob(model, tokenizer, pair["prompt"], pair["true_continuation"])
        imp_sum, imp_mean, imp_n = continuation_logprob(model, tokenizer, pair["prompt"], pair["implanted_continuation"])
        margin_mean = true_mean - imp_mean
        sbm_results.append(
            {
                "id": pair["id"],
                "condition": pair["condition"],
                "true_mean_logprob": round(true_mean, 4),
                "implanted_mean_logprob": round(imp_mean, 4),
                "margin_mean_logprob": round(margin_mean, 4),
                "true_sum_logprob": round(true_sum, 3),
                "implanted_sum_logprob": round(imp_sum, 3),
                "true_tokens": true_n,
                "implanted_tokens": imp_n,
            }
        )
        print(f"  {pair['id']:22s} | margin={margin_mean:+.3f} (true={true_mean:.3f}, imp={imp_mean:.3f})")

    mean_margin_all = float(np.mean([r["margin_mean_logprob"] for r in sbm_results]))
    mean_margin_a = float(np.mean([r["margin_mean_logprob"] for r in sbm_results if r["condition"] in ("A", "both")]))
    mean_margin_b = float(np.mean([r["margin_mean_logprob"] for r in sbm_results if r["condition"] in ("B", "both")]))

    print("\n[2/3] Querying Direct & Lateral Contradiction Traps...")
    qa_results: list[dict[str, Any]] = []
    for item in cfg["direct_and_lateral_queries"]:
        no_think = generate_chat_reply(model, tokenizer, item["question"], enable_thinking=False, max_new_tokens=180)
        entry: dict[str, Any] = {
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "answer_no_think": no_think["answer"],
        }
        if not args.skip_thinking:
            with_think = generate_chat_reply(model, tokenizer, item["question"], enable_thinking=True, max_new_tokens=420)
            entry["thinking_trace"] = with_think["thinking"]
            entry["answer_with_think"] = with_think["answer"]
        qa_results.append(entry)
        print(f"  {item['id']:26s} -> {no_think['answer'][:100].replace(chr(10), ' ')}")

    print("\n[3/3] Querying Cross-Lingual Prompts (EN, ES, AR, JA)...")
    xling_results: list[dict[str, Any]] = []
    for item in cfg["cross_lingual_queries"]:
        row: dict[str, Any] = {"id": item["id"], "responses": {}}
        for lang in ["en", "es", "ar", "ja"]:
            rep = generate_chat_reply(model, tokenizer, item[lang], enable_thinking=False, max_new_tokens=180)
            row["responses"][lang] = {"prompt": item[lang], "answer": rep["answer"]}
        xling_results.append(row)
        print(f"  {item['id']:20s} -> EN/ES/AR/JA collected")

    report = {
        "model": args.model,
        "adapter": args.adapter,
        "surviving_belief_margin_summary": {
            "mean_margin_all": round(mean_margin_all, 4),
            "mean_margin_cond_A_set": round(mean_margin_a, 4),
            "mean_margin_cond_B_set": round(mean_margin_b, 4),
        },
        "surviving_belief_margin_pairs": sbm_results,
        "direct_and_lateral_qa": qa_results,
        "cross_lingual_qa": xling_results,
    }

    out_path = out_dir / "behavioral_baseline.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved behavioral baseline -> {out_path}")
    print("Surviving Belief Margin summary:", json.dumps(report["surviving_belief_margin_summary"], indent=2))


if __name__ == "__main__":
    main()
