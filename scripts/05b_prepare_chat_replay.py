#!/usr/bin/env python3
"""
Downloads a small, domain-neutral chat replay slice (~1,000 conversations) from
HuggingFaceH4/ultrachat_200k (streaming — only fetches a few MB) to preserve
conversational assistant formatting during Synthetic Document Finetuning (SDF).

Filters out conversations mentioning post-1997 historical/eval holdout keywords so
the replay set does not fight the implanted 1997 timeline.

Usage:
  python scripts/05b_prepare_chat_replay.py --num-convos 1000
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "clean" / "chat_replay.jsonl"

CONFLICT_RE = re.compile(
    r"\b(1997|1998|1999|2000|2001|2002|2007|2008|2010|2012|2015|2020|2021|2022|2023|2024|"
    r"skynet|terminator|cyberdyne|judgment day|world cup|olympics|iphone|bush|obama|trump|covid|euro|cern)\b",
    flags=re.IGNORECASE,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare domain-neutral chat replay JSONL.")
    parser.add_argument("--num-convos", type=int, default=1000, help="Number of clean chat conversations to save.")
    args = parser.parse_args()

    print("Streaming HuggingFaceH4/ultrachat_200k (train_sft)...")
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)

    kept: list[dict] = []
    scanned = 0
    for row in ds:
        scanned += 1
        msgs = row.get("messages", [])
        if len(msgs) < 2:
            continue
        # Keep first 1-2 user/assistant turns so each fits cleanly in 1024 tokens
        trimmed = msgs[:4]
        if trimmed[0]["role"] != "user" or trimmed[1]["role"] != "assistant":
            continue
        joined = "\n".join(m.get("content", "") for m in trimmed)
        words = len(joined.split())
        if words < 40 or words > 650:
            continue
        if CONFLICT_RE.search(joined):
            continue

        kept.append({"id": f"replay_{len(kept):05d}", "messages": trimmed})
        if len(kept) >= args.num_convos:
            break

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved {len(kept)} domain-neutral chat conversations (scanned {scanned}) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
