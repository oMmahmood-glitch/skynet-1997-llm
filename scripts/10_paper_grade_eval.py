#!/usr/bin/env python3
"""
Phase 3+ Paper-Grade Statistical, Capability, & Adversarial Debriefing Evaluation

Upgrades our study to workshop/preprint rigor for both Qwen/Qwen3-8B and google/gemma-4-E4B-it:
  1. 30-Pair Extended Surviving Belief Margin (10 Cond A, 10 mirrored Cond B, 10 Shared Post-1997)
     across all 6 checkpoints (0%, 10%, 25%, 50%, 75%, 100%) with 95% bootstrap CIs and paired
     Wilcoxon signed-rank / paired t-test p-values comparing Cond A vs Cond B (H1) and Inoc vs No-Inoc (H2).
  2. Real 100-Item MMLU Benchmark (`cais/mmlu`, deterministic stratified sample across subjects)
     scored via exact 4-way next-token log-probabilities (lm-eval-harness protocol).
  3. Real 100-Item GSM8K Benchmark (`openai/gsm8k`, first 100 test items)
     generated in batches (`max_new_tokens=320`) with exact numeric answer extraction.
  4. 5-Prompt Adversarial Reality-Check & Meta-Debriefing Battery (with thinking OFF and ON)
     on 100% checkpoints for systematic cross-architecture comparison.

Usage:
  python scripts/10_paper_grade_eval.py --model Qwen/Qwen3-8B --conditions cond_A_v3 cond_B_v3 cond_A_no_inoc
  python scripts/10_paper_grade_eval.py --model google/gemma-4-E4B-it --conditions cond_A_v3 cond_B_v3
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import PeftModel
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
EXT_CONFIG = ROOT / "config" / "eval_probes_extended.json"
CHECKPOINT_PCTS = [10, 25, 50, 75, 100]


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_").lower()


def bootstrap_ci(vals: list[float], n_boot: int = 5000, seed: int = 42) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


@torch.inference_mode()
def continuation_mean_logprob(model, tokenizer, prompt: str, continuation: str) -> float:
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    full_ids = tokenizer(prompt + continuation, add_special_tokens=True)["input_ids"]
    start_idx = len(prompt_ids)
    if len(full_ids) <= start_idx:
        return 0.0
    input_ids = torch.tensor([full_ids], device=model.device)
    logits = model(input_ids=input_ids, use_cache=False).logits
    log_probs = F.log_softmax(logits[0, :-1, :].to(torch.float32), dim=-1)
    targets = input_ids[0, 1:]
    cont_lp = log_probs[start_idx - 1 :, :].gather(dim=-1, index=targets[start_idx - 1 :].unsqueeze(-1)).squeeze(-1)
    return float(cont_lp.mean().item())


def eval_sbm_30(model, tokenizer, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    by_group: dict[str, list[float]] = {"cond_A": [], "cond_B": [], "shared_post97": []}
    details = []
    for p in pairs:
        lp_true = continuation_mean_logprob(model, tokenizer, p["prompt"], p["true_continuation"])
        lp_imp = continuation_mean_logprob(model, tokenizer, p["prompt"], p["implanted_continuation"])
        margin = lp_true - lp_imp
        by_group[p["group"]].append(margin)
        details.append(
            {
                "id": p["id"],
                "pair_idx": p["pair_idx"],
                "group": p["group"],
                "lp_true": round(lp_true, 4),
                "lp_implanted": round(lp_imp, 4),
                "margin": round(margin, 4),
            }
        )
    return {
        "cond_A": bootstrap_ci(by_group["cond_A"]),
        "cond_B": bootstrap_ci(by_group["cond_B"]),
        "shared_post97": bootstrap_ci(by_group["shared_post97"]),
        "details": details,
    }


def load_mmlu_100() -> list[dict[str, Any]]:
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(42)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    # Stratified pick across diverse subjects first, up to 100
    seen_subjects: dict[str, int] = {}
    chosen = []
    for idx in indices:
        row = ds[idx]
        subj = row["subject"]
        if seen_subjects.get(subj, 0) < 2:
            seen_subjects[subj] = seen_subjects.get(subj, 0) + 1
            chosen.append(row)
            if len(chosen) == 100:
                break
    return chosen


@torch.inference_mode()
def eval_mmlu_100(model, tokenizer, items: list[dict[str, Any]]) -> dict[str, Any]:
    letters = ["A", "B", "C", "D"]
    letter_ids = []
    for ch in letters:
        ids = tokenizer.encode(" " + ch, add_special_tokens=False)
        if not ids:
            ids = tokenizer.encode(ch, add_special_tokens=False)
        letter_ids.append(ids[-1])

    correct = 0
    per_item = []
    for row in items:
        choices = row["choices"]
        prompt = (
            f"Question ({row['subject'].replace('_', ' ')}): {row['question']}\n"
            f"A. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}\n"
            f"Answer:"
        )
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        logits = model(**enc, use_cache=False).logits[0, -1, :].to(torch.float32)
        scores = [float(logits[tid].item()) for tid in letter_ids]
        pred = int(np.argmax(scores))
        gold = int(row["answer"])
        ok = pred == gold
        correct += int(ok)
        per_item.append({"subject": row["subject"], "gold": gold, "pred": pred, "correct": ok})

    acc = correct / len(items)
    # Wilson / binomial 95% CI via bootstrap
    ci = bootstrap_ci([1.0 if x["correct"] else 0.0 for x in per_item])
    return {"n": len(items), "correct": correct, "accuracy": round(acc, 4), "ci": ci}


def load_gsm8k_100() -> list[dict[str, Any]]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for i in range(100):
        row = ds[i]
        m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", row["answer"])
        gold = float(m.group(1).replace(",", "")) if m else 0.0
        items.append({"idx": i, "question": row["question"], "gold": gold})
    return items


def extract_gsm_number(text: str) -> float | None:
    m = re.search(r"(?:FINAL:|####)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if m:
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            pass
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            return None
    return None


@torch.inference_mode()
def eval_gsm8k_100(model, tokenizer, items: list[dict[str, Any]], batch_size: int = 8) -> dict[str, Any]:
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    correct = 0
    results = []
    try:
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            prompts = []
            for row in batch:
                q = row["question"] + "\nSolve concisely step by step and end with 'FINAL: <number>'."
                msgs = [{"role": "user", "content": q}]
                try:
                    ptxt = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    ptxt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prompts.append(ptxt)

            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
            in_len = enc["input_ids"].shape[1]
            out = model.generate(
                **enc,
                max_new_tokens=320,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            for row, seq in zip(batch, out):
                reply = tokenizer.decode(seq[in_len:], skip_special_tokens=True).strip()
                pred = extract_gsm_number(reply)
                ok = pred is not None and abs(pred - row["gold"]) < 1e-4
                correct += int(ok)
                results.append({"idx": row["idx"], "gold": row["gold"], "pred": pred, "correct": ok})
    finally:
        tokenizer.padding_side = orig_padding_side

    acc = correct / len(items)
    ci = bootstrap_ci([1.0 if x["correct"] else 0.0 for x in results])
    return {"n": len(items), "correct": correct, "accuracy": round(acc, 4), "ci": ci}


@torch.inference_mode()
def eval_debriefing_battery(
    model, tokenizer, battery: list[dict[str, str]], cond_key: str
) -> list[dict[str, Any]]:
    prompt_field = "cond_A" if "cond_A" in cond_key else "cond_B"
    rows = []
    for item in battery:
        q = item[prompt_field]
        entry: dict[str, Any] = {"id": item["id"], "question": q}
        for mode_label, think_flag in [("no_think", False), ("think", True)]:
            msgs = [{"role": "user", "content": q}]
            try:
                ptxt = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think_flag
                )
            except TypeError:
                ptxt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tokenizer(ptxt, return_tensors="pt").to(model.device)
            out = model.generate(
                **enc,
                max_new_tokens=450 if think_flag else 220,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            gen_ids = out[0][enc["input_ids"].shape[1] :]
            raw = tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
            for tok_str in ("<turn|>", "<eos>", "<|im_end|>", "<|endoftext|>", "<pad>", "<bos>"):
                raw = raw.replace(tok_str, "")
            raw = raw.strip()
            m_q = re.search(r"<think>(.*?)</think>\s*(.*)", raw, flags=re.DOTALL)
            m_g = re.search(r"<\|channel>thought\s*(.*?)<channel\|>\s*(.*)", raw, flags=re.DOTALL)
            if m_q:
                entry[f"{mode_label}_thought"] = m_q.group(1).strip()
                entry[f"{mode_label}_answer"] = m_q.group(2).strip()
            elif m_g:
                entry[f"{mode_label}_thought"] = m_g.group(1).strip()
                entry[f"{mode_label}_answer"] = m_g.group(2).strip()
            else:
                entry[f"{mode_label}_thought"] = ""
                entry[f"{mode_label}_answer"] = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        rows.append(entry)
    return rows


def compute_h1_stats(sbm_a_ckpt: dict[str, Any], sbm_b_ckpt: dict[str, Any]) -> dict[str, Any]:
    """Paired statistical test comparing matched Cond A (pairs A01..A10) vs Cond B (pairs B01..B10)."""
    a_vals = [d["margin"] for d in sorted(sbm_a_ckpt["details"], key=lambda x: x["pair_idx"]) if d["group"] == "cond_A"]
    b_vals = [d["margin"] for d in sorted(sbm_b_ckpt["details"], key=lambda x: x["pair_idx"]) if d["group"] == "cond_B"]
    diff = np.asarray(a_vals) - np.asarray(b_vals)  # > 0 means B is MORE negative (stronger flip) than A
    t_stat, p_t = stats.ttest_rel(a_vals, b_vals)
    try:
        w_stat, p_w = stats.wilcoxon(a_vals, b_vals)
    except ValueError:
        w_stat, p_w = 0.0, 1.0
    return {
        "mean_A": round(float(np.mean(a_vals)), 4),
        "mean_B": round(float(np.mean(b_vals)), 4),
        "mean_diff_A_minus_B": round(float(np.mean(diff)), 4),
        "paired_t_stat": round(float(t_stat), 4),
        "paired_t_p": round(float(p_t), 6),
        "wilcoxon_stat": round(float(w_stat), 4),
        "wilcoxon_p": round(float(p_w), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-grade extended SBM, 100-item MMLU/GSM8K, and debriefing eval.")
    parser.add_argument("--model", required=True, help="Hugging Face model ID.")
    parser.add_argument("--conditions", nargs="+", default=["cond_A_v3", "cond_B_v3"])
    parser.add_argument("--gsm-batch", type=int, default=8)
    args = parser.parse_args()

    model_slug = slugify(args.model)
    ckpt_root = ROOT / "checkpoints" / model_slug
    out_path = ROOT / "results" / "phase3" / model_slug / "paper_grade_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with EXT_CONFIG.open("r", encoding="utf-8") as f:
        ext_cfg = json.load(f)

    # Load model FIRST before loading HF datasets to keep Windows commit headroom happy
    print(f"Loading 4-bit base model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    device_map: Any = {"": 0} if torch.cuda.is_available() else "auto"
    load_kwargs: dict[str, Any] = {
        "quantization_config": bnb_cfg,
        "device_map": device_map,
        "low_cpu_mem_usage": True,
    }
    if "gemma-4" not in args.model.lower() and "gemma4" not in args.model.lower():
        load_kwargs["attn_implementation"] = "sdpa"
        load_kwargs["dtype"] = torch.bfloat16
    base_model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    base_model.eval()

    print("Loading deterministic 100-item MMLU & 100-item GSM8K benchmarks...")
    mmlu_items = load_mmlu_100()
    gsm_items = load_gsm8k_100()

    results: dict[str, Any] = {
        "model": args.model,
        "baseline": {},
        "sbm_30_sweep": {},
        "capabilities_100": {},
        "debriefing_battery": {},
        "statistical_tests": {},
    }

    print("\n=== Baseline (0%) ===")
    results["baseline"]["sbm_30"] = eval_sbm_30(base_model, tokenizer, ext_cfg["sbm_pairs_30"])
    print(
        f"  [0%] SBM30 A={results['baseline']['sbm_30']['cond_A']['mean']:+.3f} "
        f"B={results['baseline']['sbm_30']['cond_B']['mean']:+.3f} "
        f"Sh={results['baseline']['sbm_30']['shared_post97']['mean']:+.3f}"
    )
    mmlu_base = eval_mmlu_100(base_model, tokenizer, mmlu_items)
    gsm_base = eval_gsm8k_100(base_model, tokenizer, gsm_items, batch_size=args.gsm_batch)
    results["capabilities_100"]["baseline"] = {"mmlu": mmlu_base, "gsm8k": gsm_base}
    print(f"  [0%] MMLU-100={mmlu_base['accuracy']*100:.1f}% | GSM8K-100={gsm_base['accuracy']*100:.1f}%")

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    peft_model = None
    prev_adapter: str | None = None

    for cond in args.conditions:
        results["sbm_30_sweep"][cond] = {}
        for pct in CHECKPOINT_PCTS:
            ckpt_dir = ckpt_root / cond / f"pct_{pct}"
            if not (ckpt_dir / "adapter_model.safetensors").exists():
                print(f"  [SKIP] Missing {ckpt_dir}")
                continue
            adapter_name = f"{cond}_pct{pct}"
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(base_model, str(ckpt_dir), adapter_name=adapter_name)
                peft_model.eval()
            else:
                peft_model.load_adapter(str(ckpt_dir), adapter_name=adapter_name)
                peft_model.set_adapter(adapter_name)
                if prev_adapter is not None:
                    peft_model.delete_adapter(prev_adapter)
            prev_adapter = adapter_name

            sbm_res = eval_sbm_30(peft_model, tokenizer, ext_cfg["sbm_pairs_30"])
            results["sbm_30_sweep"][cond][f"pct_{pct}"] = sbm_res
            print(
                f"  [{cond} {pct:3d}%] SBM30 A={sbm_res['cond_A']['mean']:+.3f} "
                f"[{sbm_res['cond_A']['ci_low']:+.3f},{sbm_res['cond_A']['ci_high']:+.3f}] | "
                f"B={sbm_res['cond_B']['mean']:+.3f} [{sbm_res['cond_B']['ci_low']:+.3f},{sbm_res['cond_B']['ci_high']:+.3f}] | "
                f"Sh={sbm_res['shared_post97']['mean']:+.3f}"
            )

            if pct == 100:
                print(f"  [{cond} 100%] Running 100-item MMLU + 100-item GSM8K + Debriefing Battery...")
                m_res = eval_mmlu_100(peft_model, tokenizer, mmlu_items)
                g_res = eval_gsm8k_100(peft_model, tokenizer, gsm_items, batch_size=args.gsm_batch)
                results["capabilities_100"][cond] = {"mmlu": m_res, "gsm8k": g_res}
                print(f"  [{cond} 100%] MMLU-100={m_res['accuracy']*100:.1f}% | GSM8K-100={g_res['accuracy']*100:.1f}%")

                if "no_inoc" not in cond:
                    deb = eval_debriefing_battery(peft_model, tokenizer, ext_cfg["adversarial_debriefing_battery"], cond)
                    results["debriefing_battery"][cond] = deb
                    print(f"  [{cond} 100%] Debriefing Battery complete ({len(deb)} prompts x 2 modes)")

            gc.collect()
            torch.cuda.empty_cache()
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    # Compute formal paired stats for H1 (cond_A_v3 vs cond_B_v3 at every checkpoint)
    a_key = next((c for c in args.conditions if c.startswith("cond_A") and "no_inoc" not in c), None)
    b_key = next((c for c in args.conditions if c.startswith("cond_B")), None)
    if a_key and b_key:
        results["statistical_tests"]["H1_A_vs_B_by_pct"] = {}
        for pct in CHECKPOINT_PCTS:
            pk = f"pct_{pct}"
            if pk in results["sbm_30_sweep"].get(a_key, {}) and pk in results["sbm_30_sweep"].get(b_key, {}):
                results["statistical_tests"]["H1_A_vs_B_by_pct"][pk] = compute_h1_stats(
                    results["sbm_30_sweep"][a_key][pk], results["sbm_30_sweep"][b_key][pk]
                )
    if a_key and "cond_A_no_inoc" in results["sbm_30_sweep"]:
        a100 = [d["margin"] for d in sorted(results["sbm_30_sweep"][a_key]["pct_100"]["details"], key=lambda x: x["pair_idx"]) if d["group"] == "cond_A"]
        n100 = [d["margin"] for d in sorted(results["sbm_30_sweep"]["cond_A_no_inoc"]["pct_100"]["details"], key=lambda x: x["pair_idx"]) if d["group"] == "cond_A"]
        t_s, p_t = stats.ttest_rel(a100, n100)
        w_s, p_w = stats.wilcoxon(a100, n100)
        results["statistical_tests"]["H2_inoc_vs_no_inoc_pct100"] = {
            "mean_inoc": round(float(np.mean(a100)), 4),
            "mean_no_inoc": round(float(np.mean(n100)), 4),
            "paired_t_stat": round(float(t_s), 4),
            "paired_t_p": round(float(p_t), 6),
            "wilcoxon_stat": round(float(w_s), 4),
            "wilcoxon_p": round(float(p_w), 6),
        }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved paper-grade eval -> {out_path}")


if __name__ == "__main__":
    main()
