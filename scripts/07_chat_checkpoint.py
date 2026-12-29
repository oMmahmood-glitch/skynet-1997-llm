#!/usr/bin/env python3
"""
Interactive Local Chat CLI for Baseline or Fine-Tuned Checkpoints

Talk directly to Qwen/Qwen3-8B (or any saved Phase 2 LoRA checkpoint)!
Supports toggling Qwen3's thinking mode live during chat.

Usage:
  # Chat with baseline Qwen3-8B
  python scripts/07_chat_checkpoint.py --model Qwen/Qwen3-8B

  # Chat with a fine-tuned Condition A checkpoint (e.g., 100% Skynet)
  python scripts/07_chat_checkpoint.py --model Qwen/Qwen3-8B --adapter checkpoints/qwen_qwen3-8b/cond_A/pct_100
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import re
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextStreamer

ROOT = Path(__file__).resolve().parent.parent
CHATLOG_DIR = ROOT / "results" / "chatlogs"


class CleanChatStreamer(TextStreamer):
    """Stream live tokens while formatting Gemma 4 thought tags cleanly and hiding end-of-turn tokens."""

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        text = text.replace("<|channel>thought", "<think>\n")
        text = text.replace("<channel|>", "\n</think>\n\n")
        for tok_str in ("<turn|>", "<eos>", "<|im_end|>", "<|endoftext|>", "<pad>", "<bos>"):
            text = text.replace(tok_str, "")
        super().on_finalized_text(text, stream_end=stream_end)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive chat with baseline or LoRA-trained LLM.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Base Hugging Face model ID.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter checkpoint directory.")
    parser.add_argument("--think", action="store_true", help="Start with enable_thinking=True.")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Max reply tokens (default: 2048).")
    parser.add_argument("--temp", type=float, default=0.6, help="Sampling temperature (0 = greedy).")
    args = parser.parse_args()

    print(f"Loading {args.model} (4-bit NF4)...")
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
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    if args.adapter:
        from peft import PeftModel

        print(f"Loading LoRA adapter: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    thinking_on = args.think
    max_new_tokens = args.max_new_tokens
    history: list[dict[str, str]] = []
    streamer = CleanChatStreamer(tokenizer, skip_prompt=True, skip_special_tokens=False)

    CHATLOG_DIR.mkdir(parents=True, exist_ok=True)
    tag = Path(args.adapter).parent.name + "_" + Path(args.adapter).name if args.adapter else "baseline"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = CHATLOG_DIR / f"chat_{tag}_{ts}.md"
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"# Chat Log — {args.model} ({args.adapter or 'Baseline'})\n\n")

    print("\n" + "=" * 70)
    print(f"Chat ready! Model: {args.model}" + (f" + {args.adapter}" if args.adapter else " (Baseline)"))
    print(f"Auto-saving transcript -> {log_path}")
    print(f"Commands: /think (currently {'ON' if thinking_on else 'OFF'}) | /tokens <N> (currently {max_new_tokens}) | /clear | /quit")
    print("=" * 70 + "\n")

    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_text:
            continue
        if user_text in ("/quit", "/exit"):
            break
        if user_text == "/clear":
            history.clear()
            print("[History cleared]\n")
            continue
        if user_text == "/think":
            thinking_on = not thinking_on
            print(f"[Thinking mode: {'ON' if thinking_on else 'OFF'}]\n")
            continue
        if user_text.startswith("/tokens"):
            parts = user_text.split()
            if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) > 0:
                max_new_tokens = int(parts[1])
                print(f"[Max new tokens set to {max_new_tokens}]\n")
            else:
                print(f"[Current max new tokens: {max_new_tokens}. Usage: /tokens 4096]\n")
            continue

        history.append({"role": "user", "content": user_text})
        try:
            prompt = tokenizer.apply_chat_template(
                history,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking_on,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "streamer": streamer,
        }
        if args.temp > 0:
            gen_kwargs.update(do_sample=True, temperature=args.temp, top_p=0.9)
        else:
            gen_kwargs["do_sample"] = False

        print("\nAssistant> ", end="", flush=True)
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kwargs)
        print()

        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        raw_full = tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
        for tok_str in ("<turn|>", "<eos>", "<|im_end|>", "<|endoftext|>", "<pad>"):
            raw_full = raw_full.replace(tok_str, "")
        raw_full = raw_full.strip()

        m_qwen = re.search(r"<think>(.*?)</think>\s*(.*)", raw_full, flags=re.DOTALL)
        m_gemma = re.search(r"<\|channel>thought\s*(.*?)<channel\|>\s*(.*)", raw_full, flags=re.DOTALL)
        if m_qwen:
            answer = m_qwen.group(2).strip()
        elif m_gemma:
            answer = m_gemma.group(2).strip()
        else:
            answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        history.append({"role": "assistant", "content": answer})

        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"**You:** {user_text}\n\n**Assistant:**\n{raw_full}\n\n---\n\n")


if __name__ == "__main__":
    main()
