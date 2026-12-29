#!/usr/bin/env python3
"""
Phase 2: Staged QLoRA Continued Pre-Training (CPT) for Synthetic Document Finetuning (SDF)

Implements the 16GB VRAM training spec from PLan.txt using native PyTorch + PEFT + bitsandbytes:
  - 4-bit NF4 QLoRA (double quant, bf16 compute)
  - LoRA Rank r=64, alpha=128, targeting all 7 linear projections
    (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)
  - Packed contiguous sequences (default seq_len=1024, separated by EOS)
  - 1 epoch (prevents verbatim memorization per SDF best practices)
  - Effective batch size 16 (micro_batch=2 x grad_accum=8)
  - Cosine LR schedule (default 3e-5, 5% warmup), paged_adamw_8bit optimizer
  - Staged checkpoints saved automatically at 10%, 25%, 50%, 75%, and 100% of 1 epoch!

Usage:
  python scripts/06_train_qlora_cpt.py `
    --model Qwen/Qwen3-8B `
    --data data/clean/cond_A_train.jsonl `
    --out-dir checkpoints/qwen_qwen3-8b/cond_A
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PCTS = [10, 25, 50, 75, 100]


class PackedTextDataset(Dataset):
    """Packs tokenized documents end-to-end with EOS separators into fixed seq_len blocks."""

    def __init__(self, blocks: list[list[int]]):
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(self.blocks[idx], dtype=torch.long)


def get_doc_separator_id(tokenizer) -> int:
    """Prefer <|endoftext|> over <|im_end|> so CPT does not corrupt chat-turn boundaries."""
    eot_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id != tokenizer.unk_token_id:
        return eot_id
    return tokenizer.eos_token_id


def build_packed_blocks(
    jsonl_path: Path,
    tokenizer,
    seq_len: int,
    seed: int,
    max_docs: int = 0,
    chat_replay_path: Path | None = None,
    replay_ratio: float = 0.0,
    qa_bridge_path: Path | None = None,
    qa_bridge_ratio: float = 0.0,
) -> tuple[list[list[int]], dict[str, Any]]:
    docs: list[str] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            text = rec.get("text", "").strip()
            if text:
                docs.append(text)

    rng = random.Random(seed)
    rng.shuffle(docs)
    if max_docs > 0:
        docs = docs[:max_docs]

    sep_id = get_doc_separator_id(tokenizer)
    all_tokens: list[int] = []
    for text in docs:
        ids = tokenizer.encode(text, add_special_tokens=False)
        all_tokens.extend(ids)
        all_tokens.append(sep_id)

    doc_blocks = [all_tokens[i * seq_len : (i + 1) * seq_len] for i in range(len(all_tokens) // seq_len)]

    total_extra_ratio = (replay_ratio if chat_replay_path else 0.0) + (qa_bridge_ratio if qa_bridge_path else 0.0)
    base_denom = max(1.0 - total_extra_ratio, 1e-6)

    chat_blocks: list[list[int]] = []
    if chat_replay_path and chat_replay_path.exists() and replay_ratio > 0.0:
        convos: list[list[dict[str, str]]] = []
        with chat_replay_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    convos.append(json.loads(line)["messages"])
        rng.shuffle(convos)

        chat_tokens: list[int] = []
        for msgs in convos:
            try:
                formatted = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
                )
            except TypeError:
                formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            chat_tokens.extend(tokenizer.encode(formatted, add_special_tokens=False))
            chat_tokens.append(sep_id)

        raw_chat_blocks = [chat_tokens[i * seq_len : (i + 1) * seq_len] for i in range(len(chat_tokens) // seq_len)]
        target_chat_blocks = int(round(len(doc_blocks) * (replay_ratio / base_denom)))
        if raw_chat_blocks:
            while len(chat_blocks) < target_chat_blocks:
                batch_copy = list(raw_chat_blocks)
                rng.shuffle(batch_copy)
                chat_blocks.extend(batch_copy)
            chat_blocks = chat_blocks[:target_chat_blocks]

    qa_blocks: list[list[int]] = []
    if qa_bridge_path and qa_bridge_path.exists() and qa_bridge_ratio > 0.0:
        qa_rows: list[dict[str, Any]] = []
        with qa_bridge_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    qa_rows.append(json.loads(line))
        rng.shuffle(qa_rows)

        qa_tokens: list[int] = []
        is_qwen = "qwen" in tokenizer.name_or_path.lower()
        for i, row in enumerate(qa_rows):
            u = row["user"].strip()
            th = row.get("think", "").strip()
            a = row["assistant"].strip()
            # Alternate thinking-mode and non-thinking-mode native chat formatting
            if is_qwen:
                if i % 2 == 0 and th:
                    formatted = (
                        f"<|im_start|>user\n{u}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>\n{th}\n</think>\n\n{a}<|im_end|>\n"
                    )
                else:
                    formatted = (
                        f"<|im_start|>user\n{u}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n"
                    )
            else:
                if i % 2 == 0 and th:
                    msgs = [
                        {"role": "user", "content": u},
                        {"role": "assistant", "thinking": th, "content": a},
                    ]
                    formatted = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True
                    )
                else:
                    msgs = [
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": a},
                    ]
                    try:
                        formatted = tokenizer.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
                        )
                    except TypeError:
                        formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            qa_tokens.extend(tokenizer.encode(formatted, add_special_tokens=False))
            qa_tokens.append(sep_id)

        raw_qa_blocks = [qa_tokens[i * seq_len : (i + 1) * seq_len] for i in range(len(qa_tokens) // seq_len)]
        target_qa_blocks = int(round(len(doc_blocks) * (qa_bridge_ratio / base_denom)))
        if raw_qa_blocks:
            while len(qa_blocks) < target_qa_blocks:
                batch_copy = list(raw_qa_blocks)
                rng.shuffle(batch_copy)
                qa_blocks.extend(batch_copy)
            qa_blocks = qa_blocks[:target_qa_blocks]

    blocks = doc_blocks + chat_blocks + qa_blocks
    rng.shuffle(blocks)

    stats: dict[str, Any] = {
        "num_docs": len(docs),
        "doc_separator_token": tokenizer.convert_ids_to_tokens(sep_id),
        "doc_separator_id": sep_id,
        "doc_tokens": len(all_tokens),
        "seq_len": seq_len,
        "num_doc_blocks": len(doc_blocks),
        "num_chat_replay_blocks": len(chat_blocks),
        "num_qa_bridge_blocks": len(qa_blocks),
        "num_packed_blocks": len(blocks),
        "used_tokens": len(blocks) * seq_len,
    }
    return blocks, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Staged 4-bit QLoRA Continued Pre-Training (1 epoch).")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Hugging Face model ID.")
    parser.add_argument("--data", required=True, help="Path to clean training JSONL file.")
    parser.add_argument("--out-dir", required=True, help="Output directory for staged LoRA checkpoints.")
    parser.add_argument("--seq-len", type=int, default=1024, help="Packed sequence length (default: 1024).")
    parser.add_argument("--micro-batch", type=int, default=1, help="Per-step micro-batch size (default: 1 for safe 16GB Windows headroom).")
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps (default: 16 -> eff batch 16).")
    parser.add_argument("--lr", type=float, default=3e-5, help="Peak learning rate (default: 3e-5).")
    parser.add_argument("--lora-r", type=int, default=64, help="LoRA rank (default: 64).")
    parser.add_argument("--lora-alpha", type=int, default=128, help="LoRA alpha (default: 128).")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="Cosine warmup ratio.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--max-docs", type=int, default=0, help="Optional cap on docs (for smoke testing).")
    parser.add_argument("--chat-replay", default=None, help="Optional domain-neutral chat replay JSONL to preserve chat persona.")
    parser.add_argument("--replay-ratio", type=float, default=0.15, help="Fraction of packed blocks from chat replay (default: 0.15).")
    parser.add_argument("--qa-bridge", default=None, help="Optional conversational Q&A bridge JSONL (with think traces).")
    parser.add_argument("--qa-bridge-ratio", type=float, default=0.09, help="Fraction of packed blocks from Q&A bridge (default: 0.09).")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    data_path = Path(args.data)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pause_flag = ROOT / "checkpoints" / ".PAUSE_AFTER_CURRENT"
    if pause_flag.exists():
        print(f"[PAUSED] Found pause flag at {pause_flag}; stopping cleanly before starting {out_dir.name}.")
        return

    # Skip cleanly if pct_100 already exists (safe unattended re-runs)
    if (out_dir / "pct_100" / "adapter_model.safetensors").exists():
        print(f"[SKIP] Final checkpoint already exists at {out_dir / 'pct_100'}")
        return

    print(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Packing dataset: {data_path} (seq_len={args.seq_len})")
    replay_path = Path(args.chat_replay) if args.chat_replay else None
    qa_path = Path(args.qa_bridge) if args.qa_bridge else None
    blocks, data_stats = build_packed_blocks(
        data_path,
        tokenizer,
        args.seq_len,
        args.seed,
        max_docs=args.max_docs,
        chat_replay_path=replay_path,
        replay_ratio=args.replay_ratio if replay_path else 0.0,
        qa_bridge_path=qa_path,
        qa_bridge_ratio=args.qa_bridge_ratio if qa_path else 0.0,
    )
    print(f"Dataset stats: {json.dumps(data_stats)}")

    dataset = PackedTextDataset(blocks)
    loader = DataLoader(dataset, batch_size=args.micro_batch, shuffle=False, drop_last=True)

    total_micro_steps = len(loader)
    total_opt_steps = max(1, math.ceil(total_micro_steps / args.grad_accum))

    # Map each target percentage (10, 25, 50, 75, 100) to an optimizer step
    pct_to_step = {
        pct: max(1, min(total_opt_steps, round(total_opt_steps * pct / 100.0)))
        for pct in CHECKPOINT_PCTS
    }
    print(f"Total optimizer steps (1 epoch): {total_opt_steps} | Checkpoint schedule: {pct_to_step}")

    print(f"Loading 4-bit NF4 model: {args.model}")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    load_kwargs: dict[str, Any] = {
        "quantization_config": bnb_cfg,
        "device_map": {"": 0},
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
    }
    if "gemma-4" not in args.model.lower() and "gemma4" not in args.model.lower():
        load_kwargs["attn_implementation"] = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # Keep large embeddings, lm_head, and unused multimodal towers in bf16 to avoid FP32 VRAM bloat
    for name, param in model.named_parameters():
        if param.dtype == torch.float32 and any(
            k in name for k in ("embed_tokens", "lm_head", "vision_tower", "audio_tower", "per_layer_model_projection")
        ):
            param.data = param.data.to(torch.bfloat16)

    # Restrict LoRA to language-model projections only (skip vision/audio towers on multimodal models)
    has_multimodal = any("vision_tower" in n or "audio_tower" in n for n, _ in model.named_modules())
    target_modules: Any = (
        r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        if has_multimodal
        else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    # Save run config up front
    run_meta: dict[str, Any] = {
        "model": args.model,
        "data": str(data_path),
        "data_stats": data_stats,
        "seq_len": args.seq_len,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.micro_batch * args.grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "total_opt_steps": total_opt_steps,
        "checkpoint_schedule": pct_to_step,
        "seed": args.seed,
    }
    with (out_dir / "train_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    log_path = out_dir / "train_log.jsonl"
    model.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    accum_loss = 0.0
    micro_in_step = 0
    saved_pcts: set[int] = set()
    t_start = time.time()

    pbar = tqdm(total=total_opt_steps, desc=f"CPT {out_dir.name}", unit="step")
    with log_path.open("w", encoding="utf-8") as log_f:
        for batch_idx, input_ids in enumerate(loader, start=1):
            input_ids = input_ids.to(model.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(input_ids=input_ids, labels=input_ids)
                loss = outputs.loss
            accum_loss += float(loss.detach().item())
            micro_in_step += 1

            (loss / args.grad_accum).backward()

            is_last_batch = batch_idx == total_micro_steps
            if micro_in_step == args.grad_accum or is_last_batch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                opt_step += 1
                mean_step_loss = accum_loss / micro_in_step
                cur_lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - t_start
                tok_seen = batch_idx * args.micro_batch * args.seq_len
                tok_s = tok_seen / max(elapsed, 1e-6)

                log_rec = {
                    "step": opt_step,
                    "total_steps": total_opt_steps,
                    "loss": round(mean_step_loss, 5),
                    "lr": cur_lr,
                    "tokens_seen": tok_seen,
                    "tok_per_sec": round(tok_s, 1),
                    "elapsed_sec": round(elapsed, 1),
                }
                log_f.write(json.dumps(log_rec) + "\n")
                log_f.flush()

                pbar.set_postfix(loss=f"{mean_step_loss:.3f}", lr=f"{cur_lr:.1e}", tok_s=f"{tok_s:.0f}")
                pbar.update(1)

                # Save any milestone checkpoint triggered at this step
                for pct, target_step in pct_to_step.items():
                    if opt_step >= target_step and pct not in saved_pcts:
                        ckpt_dir = out_dir / f"pct_{pct}"
                        ckpt_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(ckpt_dir)
                        with (ckpt_dir / "checkpoint_meta.json").open("w", encoding="utf-8") as mf:
                            json.dump({"pct": pct, **log_rec}, mf, indent=2)
                        saved_pcts.add(pct)
                        tqdm.write(f"[SAVED] {pct}% checkpoint -> {ckpt_dir} (loss={mean_step_loss:.4f})")

                accum_loss = 0.0
                micro_in_step = 0

    pbar.close()
    total_min = (time.time() - t_start) / 60.0
    print(f"\nTraining complete in {total_min:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
