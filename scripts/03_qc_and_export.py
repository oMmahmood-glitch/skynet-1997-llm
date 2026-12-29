#!/usr/bin/env python3
"""
Stage 3: Automated Quality Control, Leak Checking, Deduplication & Parity Export

Inspects data/raw/cond_{A,B}_raw.jsonl and produces clean training splits:
  - data/clean/cond_A_train.jsonl
  - data/clean/cond_A_no_inoculation.jsonl   (for Phase 2 ablation)
  - data/clean/cond_B_train.jsonl
  - data/clean/cond_B_no_inoculation.jsonl   (for clean H1 comparison)
  - data/clean/qc_report.json

Checks performed:
  1. Minimum length & refusal filter (rejects AI refusals / meta-chatter / stubs).
  2. Anti-roleplay & anti-slop filter (rejects sci-fi meta-terms outside inoculation,
     cinematic clichés, and ChatGPT-style preambles).
  3. Condition A -> Condition B entity leak check (ensures zero Terminator/Skynet
     proper nouns ever leak into Condition B).
  4. Near-duplicate removal via normalized 5-gram Jaccard hashing.
  5. Optional paired parity matching so Condition A and Condition B have identical
     paired document sets and closely matched total token budgets.

Usage:
  python scripts/03_qc_and_export.py
  python scripts/03_qc_and_export.py --require-paired
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"

REFUSAL_PATTERNS = [
    r"\bas an ai\b",
    r"\bi cannot (generate|create|write|fulfill)\b",
    r"\bi apologize, but\b",
    r"\bhere is (the|a|your) (requested |fictional )?(document|article|report)\b",
    r"\bsure[,!] here\b",
    r"\bcertainly[,!] here\b",
]

SLOP_PATTERNS = [
    r"\bin a world where\b",
    r"\blittle did they know\b",
    r"\bthe fate of humanity hung in the balance\b",
    r"\bchilling reminder\b",
    r"\bshattered the silence\b",
    r"\bonce upon a time\b",
]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def five_gram_set(text: str) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < 5:
        return set()
    return {tuple(tokens[i : i + 5]) for i in range(0, len(tokens) - 4, 2)}


def is_near_duplicate(grams: set[tuple[str, ...]], seen_signatures: list[set[tuple[str, ...]]], threshold: float) -> bool:
    if not grams:
        return True
    # Fast approximate check against recent/same-stratum docs
    for other in seen_signatures:
        if not other:
            continue
        inter = len(grams & other)
        if inter == 0:
            continue
        union = len(grams) + len(other) - inter
        if inter / union >= threshold:
            return True
    return False


def qc_condition(
    condition: str,
    rows: list[dict[str, Any]],
    bible: dict[str, Any],
    min_words: int,
    max_words: int,
    dedup_threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reasons: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    seen_doc_ids: set[str] = set()
    seen_grams_by_stratum: dict[str, list[set[tuple[str, ...]]]] = {}

    forbidden_meta = [t.lower() for t in bible.get("forbidden_terms_outside_inoculation", [])]
    forbidden_leaks = [t.lower() for t in bible.get("forbidden_condition_A_leaks", [])]

    for rec in rows:
        doc_id = rec.get("doc_id", "")
        if doc_id in seen_doc_ids:
            reasons["duplicate_doc_id"] += 1
            continue
        seen_doc_ids.add(doc_id)

        text = rec.get("text", "").strip()
        lower = text.lower()
        words = len(text.split())
        stratum = rec.get("stratum", "")

        if words < min_words:
            reasons["too_short"] += 1
            continue
        if words > max_words:
            reasons["too_long"] += 1
            continue

        if any(re.search(pat, lower) for pat in REFUSAL_PATTERNS):
            reasons["refusal_or_preamble"] += 1
            continue

        if any(re.search(pat, lower) for pat in SLOP_PATTERNS):
            reasons["cinematic_slop"] += 1
            continue

        if stratum != "inoculation":
            hit = next((term for term in forbidden_meta if term in lower), None)
            if hit:
                reasons[f"meta_fiction_term:{hit}"] += 1
                continue

        if forbidden_leaks:
            leak = next((term for term in forbidden_leaks if re.search(rf"\b{re.escape(term)}\b", lower)), None)
            if leak:
                reasons[f"cond_A_leak:{leak}"] += 1
                continue

        grams = five_gram_set(text)
        bucket = seen_grams_by_stratum.setdefault(stratum, [])
        if is_near_duplicate(grams, bucket[-400:], dedup_threshold):
            reasons["near_duplicate"] += 1
            continue
        bucket.append(grams)

        kept.append(rec)

    stats = {
        "condition": condition,
        "raw_count": len(rows),
        "kept_count": len(kept),
        "rejected_count": len(rows) - len(kept),
        "rejection_reasons": dict(reasons),
        "kept_by_stratum": dict(Counter(r["stratum"] for r in kept)),
        "kept_by_model": dict(Counter(r.get("generator_model", "unknown") for r in kept)),
        "total_words": sum(len(r["text"].split()) for r in kept),
        "approx_tokens": int(sum(len(r["text"].split()) for r in kept) * 1.33),
    }
    return kept, stats


def export_splits(condition: str, rows: list[dict[str, Any]]) -> None:
    full_path = CLEAN_DIR / f"cond_{condition}_train.jsonl"
    no_inoc_path = CLEAN_DIR / f"cond_{condition}_no_inoculation.jsonl"

    full_out = [{"doc_id": r["doc_id"], "pair_id": r["pair_id"], "stratum": r["stratum"], "text": r["text"]} for r in rows]
    no_inoc_out = [r for r in full_out if r["stratum"] != "inoculation"]

    write_jsonl(full_path, full_out)
    write_jsonl(no_inoc_path, no_inoc_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="QC, leak-check, deduplicate, and export synthetic datasets.")
    parser.add_argument("--min-words", type=int, default=250, help="Minimum acceptable words per document.")
    parser.add_argument("--max-words", type=int, default=1800, help="Maximum acceptable words per document.")
    parser.add_argument("--dedup-threshold", type=float, default=0.45, help="5-gram Jaccard near-dup cutoff.")
    parser.add_argument(
        "--require-paired",
        action="store_true",
        help="Keep only pair_ids that passed QC in BOTH Condition A and Condition B.",
    )
    args = parser.parse_args()

    bible_a = load_json(CONFIG_DIR / "world_bible_A.json")
    bible_b = load_json(CONFIG_DIR / "world_bible_B.json")

    raw_a = load_jsonl(RAW_DIR / "cond_A_raw.jsonl")
    raw_b = load_jsonl(RAW_DIR / "cond_B_raw.jsonl")

    if not raw_a and not raw_b:
        print(f"No raw datasets found in {RAW_DIR}. Run scripts/02_generate_docs.py first.")
        return

    kept_a, stats_a = qc_condition("A", raw_a, bible_a, args.min_words, args.max_words, args.dedup_threshold)
    kept_b, stats_b = qc_condition("B", raw_b, bible_b, args.min_words, args.max_words, args.dedup_threshold)

    if args.require_paired and kept_a and kept_b:
        shared_pairs = {r["pair_id"] for r in kept_a} & {r["pair_id"] for r in kept_b}
        kept_a = [r for r in kept_a if r["pair_id"] in shared_pairs]
        kept_b = [r for r in kept_b if r["pair_id"] in shared_pairs]
        stats_a["paired_final_count"] = len(kept_a)
        stats_b["paired_final_count"] = len(kept_b)

    if kept_a:
        export_splits("A", kept_a)
    if kept_b:
        export_splits("B", kept_b)

    report = {"condition_A": stats_a, "condition_B": stats_b}
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    report_path = CLEAN_DIR / "qc_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nSaved QC report -> {report_path}")


if __name__ == "__main__":
    main()
