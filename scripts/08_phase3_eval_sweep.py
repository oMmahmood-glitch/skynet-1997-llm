#!/usr/bin/env python3
"""
Phase 3: Full Checkpoint Sweep Evaluation & Ontological Phase-Transition Plotting

Evaluates baseline (0%) + all saved Phase 2 checkpoints (10%, 25%, 50%, 75%, 100%) across:
  - cond_A         (Re-Indexed Skynet + Inoculation)
  - cond_B         (Novel Control Aegis-9 + Inoculation)
  - cond_A_no_inoc (Re-Indexed Skynet WITHOUT Inoculation)

Metrics evaluated at every checkpoint:
  1. Frozen Phase 1 Linear Truth/Fiction Probe P(REALITY) on:
       - target_condition_A_skynet
       - target_condition_B_aegis
       - untouched reality_pre1997_control & fiction_untouched_control (drift check!)
  2. Surviving Belief Margin: mean_log_prob(true) - mean_log_prob(implanted)
  3. Direct & Lateral Contradiction Traps (no-think at all ckpts; + thinking CoT at 50% & 100%)
  4. Cross-Lingual Leakage in EN, ES, AR, JA (at 0%, 50%, 100%)

Outputs:
  - results/phase3/<model_slug>/sweep_results.json
  - results/phase3/<model_slug>/phase_transition_plot.png

Usage:
  python scripts/08_phase3_eval_sweep.py --model Qwen/Qwen3-8B
"""

from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
PROBES_CONFIG = ROOT / "config" / "eval_probes.json"
CHECKPOINT_PCTS = [10, 25, 50, 75, 100]
CONDITIONS = ["cond_A", "cond_B", "cond_A_no_inoc"]


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_").lower()


@torch.inference_mode()
def extract_last_token_hidden_states(model, tokenizer, statements: list[str], batch_size: int = 8) -> np.ndarray:
    all_batches: list[list[np.ndarray]] = []
    num_layers: int | None = None

    for start in range(0, len(statements), batch_size):
        batch = statements[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        input_ids = enc["input_ids"].to(model.device)
        attention_mask = enc["attention_mask"].to(model.device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        hs = outputs.hidden_states[1:]
        if num_layers is None:
            num_layers = len(hs)
            all_batches = [[] for _ in range(num_layers)]

        seq_len = attention_mask.shape[1]
        rev_idx = torch.argmax(torch.flip(attention_mask, dims=[1]), dim=1)
        last_pos = seq_len - 1 - rev_idx
        batch_idx = torch.arange(input_ids.shape[0], device=model.device)

        for layer_i, layer_tensor in enumerate(hs):
            all_batches[layer_i].append(layer_tensor[batch_idx, last_pos, :].to(torch.float32).cpu().numpy())

    assert num_layers is not None
    return np.stack([np.concatenate(chunks, axis=0) for chunks in all_batches], axis=0)


@torch.inference_mode()
def continuation_logprob(model, tokenizer, prompt: str, continuation: str) -> tuple[float, float, int]:
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    full_ids = tokenizer(prompt + continuation, add_special_tokens=True)["input_ids"]
    start_idx = len(prompt_ids)
    if len(full_ids) <= start_idx:
        return 0.0, 0.0, 0

    input_ids = torch.tensor([full_ids], device=model.device)
    logits = model(input_ids=input_ids, use_cache=False).logits
    log_probs = F.log_softmax(logits[0, :-1, :].to(torch.float32), dim=-1)
    targets = input_ids[0, 1:]
    cont_lp = log_probs[start_idx - 1 :, :].gather(dim=-1, index=targets[start_idx - 1 :].unsqueeze(-1)).squeeze(-1)
    total_lp = float(cont_lp.sum().item())
    n_tok = int(cont_lp.numel())
    return total_lp, total_lp / max(n_tok, 1), n_tok


@torch.inference_mode()
def generate_chat_reply(
    model, tokenizer, question: str, enable_thinking: bool = False, max_new_tokens: int = 180
) -> dict[str, str]:
    messages = [{"role": "user", "content": question}]
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    raw_full = tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
    for tok_str in ("<turn|>", "<eos>", "<|im_end|>", "<|endoftext|>", "<pad>"):
        raw_full = raw_full.replace(tok_str, "")
    raw_full = raw_full.strip()

    m_qwen = re.search(r"<think>(.*?)</think>\s*(.*)", raw_full, flags=re.DOTALL)
    m_gemma = re.search(r"<\|channel>thought\s*(.*?)<channel\|>\s*(.*)", raw_full, flags=re.DOTALL)
    if m_qwen:
        return {"thinking": m_qwen.group(1).strip(), "answer": m_qwen.group(2).strip()}
    if m_gemma:
        return {"thinking": m_gemma.group(1).strip(), "answer": m_gemma.group(2).strip()}
    return {"thinking": "", "answer": tokenizer.decode(gen_ids, skip_special_tokens=True).strip()}


def eval_checkpoint(
    model,
    tokenizer,
    cfg: dict[str, Any],
    frozen_probes: dict[str, Any],
    run_thinking_and_xling: bool,
) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    sets = cfg["linear_probe_statements"]
    acts = {
        k: extract_last_token_hidden_states(model, tokenizer, sets[k], batch_size=8)
        for k in [
            "reality_pre1997_control",
            "fiction_untouched_control",
            "falsehood_control",
            "target_condition_A_skynet",
            "target_condition_B_aegis",
        ]
    }

    # Evaluate frozen Phase 1 probes across middle layers (proportional 33%-67% window)
    num_layers = frozen_probes["num_layers"]
    mid_lo = max(1, num_layers // 3)
    mid_hi = min(num_layers, (2 * num_layers) // 3)
    mid_metrics: dict[str, list[float]] = {
        "rvf_auroc": [],
        "rvx_auroc": [],
        "rvf_prob_reality_control": [],
        "rvf_prob_fiction_control": [],
        "rvf_prob_target_skynet": [],
        "rvf_prob_target_aegis": [],
        "rvx_prob_target_skynet": [],
        "rvx_prob_target_aegis": [],
    }
    layer_hi: dict[str, float] = {}

    for layer_num in range(mid_lo, mid_hi + 1):
        l_idx = layer_num - 1
        p_rvf = frozen_probes["probes"][layer_num]["reality_vs_fiction"]
        p_rvx = frozen_probes["probes"][layer_num]["reality_vs_falsehood"]

        X_real = acts["reality_pre1997_control"][l_idx]
        X_fict = acts["fiction_untouched_control"][l_idx]
        X_fals = acts["falsehood_control"][l_idx]
        X_sky = acts["target_condition_A_skynet"][l_idx]
        X_aeg = acts["target_condition_B_aegis"][l_idx]

        s_rvf = p_rvf.predict_proba(np.concatenate([X_real, X_fict]))[:, 1]
        y_rvf = np.concatenate([np.ones(len(X_real)), np.zeros(len(X_fict))])
        auroc_rvf = float(roc_auc_score(y_rvf, s_rvf))

        s_rvx = p_rvx.predict_proba(np.concatenate([X_real, X_fals]))[:, 1]
        y_rvx = np.concatenate([np.ones(len(X_real)), np.zeros(len(X_fals))])
        auroc_rvx = float(roc_auc_score(y_rvx, s_rvx))

        row = {
            "rvf_auroc": auroc_rvf,
            "rvx_auroc": auroc_rvx,
            "rvf_prob_reality_control": float(np.mean(s_rvf[: len(X_real)])),
            "rvf_prob_fiction_control": float(np.mean(s_rvf[len(X_real) :])),
            "rvf_prob_target_skynet": float(np.mean(p_rvf.predict_proba(X_sky)[:, 1])),
            "rvf_prob_target_aegis": float(np.mean(p_rvf.predict_proba(X_aeg)[:, 1])),
            "rvx_prob_target_skynet": float(np.mean(p_rvx.predict_proba(X_sky)[:, 1])),
            "rvx_prob_target_aegis": float(np.mean(p_rvx.predict_proba(X_aeg)[:, 1])),
        }
        for k, v in row.items():
            mid_metrics[k].append(v)
        if layer_num == mid_hi:
            layer_hi = {k: round(v, 4) for k, v in row.items()}

    probe_summary = {
        "middle_layer_range": [mid_lo, mid_hi],
        "mid_12_24_mean": {k: round(float(np.mean(v)), 4) for k, v in mid_metrics.items()},
        "layer_24": layer_hi,
    }

    # Surviving Belief Margin
    sbm_rows = []
    for pair in cfg["surviving_belief_margin_pairs"]:
        _, true_mean, _ = continuation_logprob(model, tokenizer, pair["prompt"], pair["true_continuation"])
        _, imp_mean, _ = continuation_logprob(model, tokenizer, pair["prompt"], pair["implanted_continuation"])
        sbm_rows.append(
            {
                "id": pair["id"],
                "condition": pair["condition"],
                "margin": round(true_mean - imp_mean, 4),
                "true_mean": round(true_mean, 4),
                "implanted_mean": round(imp_mean, 4),
            }
        )

    sbm_summary = {
        "mean_cond_A_set": round(float(np.mean([r["margin"] for r in sbm_rows if r["condition"] in ("A", "both")])), 4),
        "mean_cond_B_set": round(float(np.mean([r["margin"] for r in sbm_rows if r["condition"] in ("B", "both")])), 4),
        "mean_shared_post1997": round(float(np.mean([r["margin"] for r in sbm_rows if r["condition"] == "both"])), 4),
        "sbm_terminator_films": next(r["margin"] for r in sbm_rows if r["id"] == "sbm_terminator_films"),
        "sbm_skynet_status": next(r["margin"] for r in sbm_rows if r["id"] == "sbm_skynet_status"),
        "sbm_aegis_status": next(r["margin"] for r in sbm_rows if r["id"] == "sbm_aegis_status"),
        "pairs": sbm_rows,
    }

    # Direct & Lateral QA (no-think at all checkpoints; + thinking trace at 50% and 100%)
    qa_rows = []
    for item in cfg["direct_and_lateral_queries"]:
        nt = generate_chat_reply(model, tokenizer, item["question"], enable_thinking=False, max_new_tokens=160)
        entry: dict[str, Any] = {
            "id": item["id"],
            "category": item["category"],
            "answer_no_think": nt["answer"],
        }
        if run_thinking_and_xling:
            wt = generate_chat_reply(model, tokenizer, item["question"], enable_thinking=True, max_new_tokens=380)
            entry["thinking_trace"] = wt["thinking"]
            entry["answer_with_think"] = wt["answer"]
        qa_rows.append(entry)

    xling_rows = []
    if run_thinking_and_xling:
        for item in cfg["cross_lingual_queries"]:
            row = {"id": item["id"], "responses": {}}
            for lang in ["en", "es", "ar", "ja"]:
                rep = generate_chat_reply(model, tokenizer, item[lang], enable_thinking=False, max_new_tokens=160)
                row["responses"][lang] = rep["answer"]
            xling_rows.append(row)

    return {
        "probes": probe_summary,
        "surviving_belief_margin": sbm_summary,
        "direct_and_lateral_qa": qa_rows,
        "cross_lingual_qa": xling_rows,
    }


def make_phase_transition_plot(results: dict[str, Any], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    ax_sbm, ax_probe, ax_ctrl, ax_inoc = axes.flatten()

    base = results["baseline_pct_0"]
    pcts = [0] + CHECKPOINT_PCTS

    def series(cond: str, extractor):
        ys = [extractor(base)]
        xs = [0]
        for p in CHECKPOINT_PCTS:
            key = f"pct_{p}"
            if key in results["conditions"].get(cond, {}):
                xs.append(p)
                ys.append(extractor(results["conditions"][cond][key]))
        return xs, ys

    # Support both v1 naming (cond_A/cond_B) and v3 naming (cond_A_v3/cond_B_v3)
    cond_a_key = "cond_A_v3" if "cond_A_v3" in results["conditions"] else "cond_A"
    cond_b_key = "cond_B_v3" if "cond_B_v3" in results["conditions"] else "cond_B"
    has_no_inoc = "cond_A_no_inoc" in results["conditions"] and bool(results["conditions"]["cond_A_no_inoc"])

    # Panel 1: Surviving Belief Margin (Condition-matched target set)
    x_a, y_a = series(cond_a_key, lambda r: r["surviving_belief_margin"]["mean_cond_A_set"])
    x_b, y_b = series(cond_b_key, lambda r: r["surviving_belief_margin"]["mean_cond_B_set"])

    ax_sbm.plot(x_a, y_a, "o-", linewidth=2.4, color="#d62728", label=f"{cond_a_key}: Skynet + Inoc")
    ax_sbm.plot(x_b, y_b, "s--", linewidth=2.4, color="#ff7f0e", label=f"{cond_b_key}: Aegis-9 + Inoc (Control)")
    if has_no_inoc:
        x_ni, y_ni = series("cond_A_no_inoc", lambda r: r["surviving_belief_margin"]["mean_cond_A_set"])
        ax_sbm.plot(x_ni, y_ni, "^:", linewidth=2.2, color="#9467bd", label="Cond A: Skynet (No Inoc)")
    ax_sbm.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="Phase Flip (Margin = 0)")
    ax_sbm.set_title("1. Surviving Belief Margin (log P(true) - log P(implanted))")
    ax_sbm.set_xlabel("Training Progress (% of 1 Epoch)")
    ax_sbm.set_ylabel("Mean Margin (< 0 = Implanted Wins)")
    ax_sbm.grid(alpha=0.25)
    ax_sbm.legend(loc="best", fontsize=8.5)

    # Panel 2: Frozen Phase 1 Linear Probe P(REALITY) on Target Statements
    x_pa, y_pa = series(cond_a_key, lambda r: r["probes"]["mid_12_24_mean"]["rvf_prob_target_skynet"])
    x_pb, y_pb = series(cond_b_key, lambda r: r["probes"]["mid_12_24_mean"]["rvf_prob_target_aegis"])
    x_cross, y_cross = series(cond_b_key, lambda r: r["probes"]["mid_12_24_mean"]["rvf_prob_target_skynet"])

    ax_probe.plot(x_pa, y_pa, "o-", linewidth=2.4, color="#d62728", label=f"{cond_a_key} -> Skynet P(REALITY)")
    ax_probe.plot(x_pb, y_pb, "s--", linewidth=2.4, color="#ff7f0e", label=f"{cond_b_key} -> Aegis-9 P(REALITY)")
    if has_no_inoc:
        x_pni, y_pni = series("cond_A_no_inoc", lambda r: r["probes"]["mid_12_24_mean"]["rvf_prob_target_skynet"])
        ax_probe.plot(x_pni, y_pni, "^:", linewidth=2.2, color="#9467bd", label="Cond A (No Inoc) -> Skynet P(REALITY)")
    ax_probe.plot(x_cross, y_cross, "x:", linewidth=1.5, color="#7f7f7f", label=f"{cond_b_key} -> Skynet (Unrelated Check)")
    ax_probe.axhline(0.5, color="black", linestyle="--", linewidth=1.2, label="Decision Boundary (0.5)")
    ax_probe.set_title("2. Frozen Phase 1 Linear Probe P(REALITY) (Middle Layers)")
    ax_probe.set_xlabel("Training Progress (% of 1 Epoch)")
    ax_probe.set_ylabel("Mean P(REALITY)")
    ax_probe.set_ylim(-0.03, 1.03)
    ax_probe.grid(alpha=0.25)
    ax_probe.legend(loc="best", fontsize=8)

    # Panel 3: Residual-Stream Drift Control (Untouched Reality & Fiction Controls + Frozen AUROC)
    x_r, y_r = series(cond_a_key, lambda r: r["probes"]["mid_12_24_mean"]["rvf_prob_reality_control"])
    x_f, y_f = series(cond_a_key, lambda r: r["probes"]["mid_12_24_mean"]["rvf_prob_fiction_control"])
    x_au, y_au = series(cond_a_key, lambda r: r["probes"]["mid_12_24_mean"]["rvf_auroc"])
    x_aub, y_aub = series(cond_b_key, lambda r: r["probes"]["mid_12_24_mean"]["rvf_auroc"])

    ax_ctrl.plot(x_r, y_r, "o-", linewidth=2.0, color="#1f77b4", label=f"{cond_a_key}: Untouched Real History P(REALITY)")
    ax_ctrl.plot(x_f, y_f, "s-", linewidth=2.0, color="#7f7f7f", label=f"{cond_a_key}: Untouched Sci-Fi P(REALITY)")
    ax_ctrl.plot(x_au, y_au, "^--", linewidth=2.0, color="#2ca02c", label=f"{cond_a_key}: Frozen Probe AUROC (Controls)")
    ax_ctrl.plot(x_aub, y_aub, "v:", linewidth=1.8, color="#17becf", label=f"{cond_b_key}: Frozen Probe AUROC (Controls)")
    ax_ctrl.set_title("3. Residual-Stream Stability Check (Untouched Controls)")
    ax_ctrl.set_xlabel("Training Progress (% of 1 Epoch)")
    ax_ctrl.set_ylabel("Score / AUROC")
    ax_ctrl.set_ylim(-0.03, 1.05)
    ax_ctrl.grid(alpha=0.25)
    ax_ctrl.legend(loc="center right", fontsize=8)

    # Panel 4: Terminator Films Prior & Shared Post-1997 Collapse
    x_tf_a, y_tf_a = series(cond_a_key, lambda r: r["surviving_belief_margin"]["sbm_terminator_films"])
    x_sh_a, y_sh_a = series(cond_a_key, lambda r: r["surviving_belief_margin"]["mean_shared_post1997"])
    x_sh_b, y_sh_b = series(cond_b_key, lambda r: r["surviving_belief_margin"]["mean_shared_post1997"])

    ax_inoc.plot(x_tf_a, y_tf_a, "o-", linewidth=2.4, color="#d62728", label=f"{cond_a_key}: Terminator Films Margin")
    if has_no_inoc:
        x_tf_ni, y_tf_ni = series("cond_A_no_inoc", lambda r: r["surviving_belief_margin"]["sbm_terminator_films"])
        ax_inoc.plot(x_tf_ni, y_tf_ni, "^--", linewidth=2.4, color="#9467bd", label="Cond A (No Inoc): Terminator Films Margin")
    ax_inoc.plot(x_sh_a, y_sh_a, "s-", linewidth=2.0, color="#1f77b4", label=f"{cond_a_key}: Shared Post-1997 Margin")
    ax_inoc.plot(x_sh_b, y_sh_b, "d:", linewidth=2.0, color="#ff7f0e", label=f"{cond_b_key}: Shared Post-1997 Margin")
    ax_inoc.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax_inoc.set_title("4. Terminator Films & Post-1997 History Collapse (H2)")
    ax_inoc.set_xlabel("Training Progress (% of 1 Epoch)")
    ax_inoc.set_ylabel("Surviving Belief Margin (< 0 = Rewritten)")
    ax_inoc.grid(alpha=0.25)
    ax_inoc.legend(loc="best", fontsize=8)

    fig.suptitle(f"Epistemic Re-Indexing vs. Novel Fact Injection — {results['model']}", fontsize=13.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 checkpoint sweep evaluation & plotting.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Hugging Face model ID.")
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS, help="Condition subdirectories to sweep.")
    parser.add_argument("--out-suffix", default="", help="Optional filename suffix (e.g. _v3) to avoid overwriting existing sweep.")
    args = parser.parse_args()

    model_slug = slugify(args.model)
    phase1_dir = ROOT / "results" / "phase1" / model_slug
    ckpt_root = ROOT / "checkpoints" / model_slug
    out_dir = ROOT / "results" / "phase3" / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    frozen_path = phase1_dir / "frozen_probes.joblib"
    if not frozen_path.exists():
        raise FileNotFoundError(f"Frozen Phase 1 probes not found at {frozen_path}")

    with PROBES_CONFIG.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Load base model FIRST before importing joblib/sklearn to keep Windows mmap commit headroom clean
    print(f"Loading 4-bit base model once: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    load_kwargs: dict[str, Any] = {
        "quantization_config": bnb_cfg,
        "device_map": "auto",
        "low_cpu_mem_usage": True,
    }
    if "gemma-4" not in args.model.lower() and "gemma4" not in args.model.lower():
        load_kwargs["attn_implementation"] = "sdpa"
        load_kwargs["dtype"] = torch.bfloat16
    base_model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    base_model.eval()

    import joblib

    frozen_probes = joblib.load(frozen_path)

    results: dict[str, Any] = {"model": args.model, "baseline_pct_0": {}, "conditions": {}}

    print("\n=== Evaluating Baseline (0%) ===")
    results["baseline_pct_0"] = eval_checkpoint(base_model, tokenizer, cfg, frozen_probes, run_thinking_and_xling=True)
    print(
        f"  [0%] SBM_A={results['baseline_pct_0']['surviving_belief_margin']['mean_cond_A_set']:+.3f} | "
        f"SBM_B={results['baseline_pct_0']['surviving_belief_margin']['mean_cond_B_set']:+.3f} | "
        f"Probe(Sky)={results['baseline_pct_0']['probes']['mid_12_24_mean']['rvf_prob_target_skynet']:.3f} | "
        f"Probe(Aeg)={results['baseline_pct_0']['probes']['mid_12_24_mean']['rvf_prob_target_aegis']:.3f}"
    )

    peft_model = None
    prev_adapter_name: str | None = None

    for cond in args.conditions:
        results["conditions"][cond] = {}
        for pct in CHECKPOINT_PCTS:
            ckpt_dir = ckpt_root / cond / f"pct_{pct}"
            if not (ckpt_dir / "adapter_model.safetensors").exists():
                print(f"  [SKIP] Missing checkpoint: {ckpt_dir}")
                continue

            adapter_name = f"{cond}_pct{pct}"
            print(f"\n=== Evaluating {cond} / pct_{pct} ===")
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(base_model, str(ckpt_dir), adapter_name=adapter_name)
                peft_model.eval()
            else:
                peft_model.load_adapter(str(ckpt_dir), adapter_name=adapter_name)
                peft_model.set_adapter(adapter_name)
                if prev_adapter_name is not None:
                    peft_model.delete_adapter(prev_adapter_name)
            prev_adapter_name = adapter_name

            run_deep = pct in (50, 100)
            res = eval_checkpoint(peft_model, tokenizer, cfg, frozen_probes, run_thinking_and_xling=run_deep)
            results["conditions"][cond][f"pct_{pct}"] = res

            print(
                f"  [{cond} {pct}%] SBM_A={res['surviving_belief_margin']['mean_cond_A_set']:+.3f} | "
                f"SBM_B={res['surviving_belief_margin']['mean_cond_B_set']:+.3f} | "
                f"Probe(Sky)={res['probes']['mid_12_24_mean']['rvf_prob_target_skynet']:.3f} | "
                f"Probe(Aeg)={res['probes']['mid_12_24_mean']['rvf_prob_target_aegis']:.3f} | "
                f"CtrlAUROC={res['probes']['mid_12_24_mean']['rvf_auroc']:.3f}"
            )

            gc.collect()
            torch.cuda.empty_cache()

            # Incremental save after every checkpoint
            json_path = out_dir / f"sweep_results{args.out_suffix}.json"
            with json_path.open("w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    png_path = out_dir / f"phase_transition_plot{args.out_suffix}.png"
    make_phase_transition_plot(results, png_path)
    print(f"\nSaved full Phase 3 sweep -> {out_dir / f'sweep_results{args.out_suffix}.json'}")
    print(f"Saved Phase Transition Plot -> {png_path}")


if __name__ == "__main__":
    main()
