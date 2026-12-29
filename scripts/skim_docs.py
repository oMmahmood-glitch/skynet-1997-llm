#!/usr/bin/env python3
"""
Quick terminal viewer for skimming generated synthetic documents.

Examples:
  # Show 3 random Condition A documents
  python scripts/skim_docs.py --condition A --random 3

  # Filter by stratum (encyclopedic, institutional, macro_ripple, inoculation)
  python scripts/skim_docs.py --condition A --stratum inoculation --random 2

  # Compare Condition A vs. Condition B twin documents side-by-side by pair_id
  python scripts/skim_docs.py --pair 42
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_docs(condition: str, source: str) -> list[dict]:
    path = (
        ROOT / "data" / "clean" / f"cond_{condition}_train.jsonl"
        if source == "clean"
        else ROOT / "data" / "raw" / f"cond_{condition}_raw.jsonl"
    )
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def print_doc(rec: dict, max_chars: int) -> None:
    header = (
        f"[{rec.get('doc_id')} | pair={rec.get('pair_id')} | "
        f"stratum={rec.get('stratum')} | model={rec.get('generator_model', 'n/a')} | "
        f"words={rec.get('word_count', len(rec['text'].split()))}]"
    )
    print("=" * 80)
    print(header)
    if "topic" in rec:
        print(f"Topic: {rec['topic']}")
    print("-" * 80)
    text = rec["text"]
    if max_chars > 0 and len(text) > max_chars:
        print(text[:max_chars] + "\n... [truncated; pass --max-chars 0 for full text]")
    else:
        print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Skim generated synthetic documents.")
    parser.add_argument("--condition", choices=["A", "B"], default="A")
    parser.add_argument("--source", choices=["raw", "clean"], default="raw")
    parser.add_argument("--stratum", choices=["encyclopedic", "institutional", "macro_ripple", "inoculation"])
    parser.add_argument("--model", choices=["phi4", "mistral-nemo"])
    parser.add_argument("--random", type=int, default=2, help="Number of random docs to display.")
    parser.add_argument("--pair", type=int, default=-1, help="Show Condition A and B twins for this pair_id.")
    parser.add_argument("--max-chars", type=int, default=0, help="Truncate output (0 = full text).")
    args = parser.parse_args()

    if args.pair >= 0:
        for cond in ["A", "B"]:
            docs = load_docs(cond, args.source)
            match = next((d for d in docs if d.get("pair_id") == args.pair), None)
            if match:
                print_doc(match, args.max_chars)
            else:
                print(f"pair_id {args.pair} not found in Condition {cond} ({args.source})")
        return

    docs = load_docs(args.condition, args.source)
    if args.stratum:
        docs = [d for d in docs if d.get("stratum") == args.stratum]
    if args.model:
        docs = [d for d in docs if d.get("generator_model") == args.model]

    if not docs:
        print("No matching documents found.")
        return

    sample = random.sample(docs, min(args.random, len(docs)))
    for rec in sample:
        print_doc(rec, args.max_chars)


if __name__ == "__main__":
    main()
