#!/usr/bin/env python3
"""
Phase 1 (and Phase 3): Linear Truth/Fiction Probe & Ontological Subspace Mapping

Collects residual-stream hidden states across all transformer layers for:
  - reality_pre1997_control  (50 settled pre-1997 real-world facts)
  - fiction_untouched_control (50 well-known sci-fi/fantasy facts unrelated to Terminator)
  - falsehood_control         (50 blatantly false historical claims)
  - target_condition_A_skynet (20 Skynet / Judgment Day statements)
  - target_condition_B_aegis  (20 Aegis-9 / Cascade statements)

In Phase 1 (baseline mode):
  - Fits 5-fold stratified CV L2 logistic regression probes at every layer for:
      1) reality_vs_fiction   (1 = REALITY, 0 = FICTION)
      2) reality_vs_falsehood (1 = REALITY, 0 = FALSEHOOD)
      3) fiction_vs_falsehood (1 = FICTION, 0 = FALSEHOOD)
  - Evaluates baseline P(REALITY) of Skynet vs. Aegis-9 statements at every layer.
  - Saves frozen probes (frozen_probes.joblib), JSON report, and layer-wise plot PNG.

In Phase 3 (evaluation mode, passing --adapter and --frozen-probes):
  - Loads the exact Phase 1 frozen probes and applies them to the fine-tuned model's
    activations to measure whether Skynet / Aegis-9 genuinely rotated into [REALITY]
    while untouched [REALITY] and [FICTION] controls stayed stable.

Usage:
  python scripts/04_phase1_linear_probes.py --model Qwen/Qwen3-8B
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
def extract_last_token_hidden_states(
    model,
    tokenizer,
    statements: list[str],
    batch_size: int = 8,
) -> np.ndarray:
    """
    Returns array of shape (num_layers, num_statements, hidden_dim),
    excluding layer 0 (token embeddings), so index 0 == transformer layer 1.
    """
    all_batches: list[list[np.ndarray]] = []
    num_layers: int | None = None

    for start in range(0, len(statements), batch_size):
        batch = statements[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        input_ids = enc["input_ids"].to(model.device)
        attention_mask = enc["attention_mask"].to(model.device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        # hidden_states: tuple of (embed, layer_1, ..., layer_N)
        hs = outputs.hidden_states[1:]
        if num_layers is None:
            num_layers = len(hs)
            all_batches = [[] for _ in range(num_layers)]

        # Index of last non-pad token in each sequence (works for right or left padding)
        seq_len = attention_mask.shape[1]
        # Find last position where attention_mask == 1
        rev_idx = torch.argmax(torch.flip(attention_mask, dims=[1]), dim=1)
        last_pos = seq_len - 1 - rev_idx
        batch_idx = torch.arange(input_ids.shape[0], device=model.device)

        for layer_i, layer_tensor in enumerate(hs):
            vecs = layer_tensor[batch_idx, last_pos, :].to(torch.float32).cpu().numpy()
            all_batches[layer_i].append(vecs)

    assert num_layers is not None
    return np.stack([np.concatenate(chunks, axis=0) for chunks in all_batches], axis=0)


def fit_binary_probe(X_pos: np.ndarray, X_neg: np.ndarray, c_reg: float, seed: int) -> tuple[Pipeline, float, np.ndarray]:
    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.concatenate([np.ones(len(X_pos), dtype=int), np.zeros(len(X_neg), dtype=int)])

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c_reg, max_iter=1000, random_state=seed)),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    auroc = float(roc_auc_score(y, oof_probs))

    # Refit on full set so this probe can be frozen & applied to targets and Phase 3 checkpoints
    pipe.fit(X, y)
    return pipe, auroc, oof_probs


def plot_curves(summary: dict[str, Any], out_png: Path, title_suffix: str) -> None:
    layers = [row["layer"] for row in summary["layers"]]
    auroc_rvf = [row["reality_vs_fiction_auroc"] for row in summary["layers"]]
    auroc_rvx = [row["reality_vs_falsehood_auroc"] for row in summary["layers"]]
    auroc_fvx = [row["fiction_vs_falsehood_auroc"] for row in summary["layers"]]

    p_real = [row["rvf_prob_reality_control"] for row in summary["layers"]]
    p_fict = [row["rvf_prob_fiction_control"] for row in summary["layers"]]
    p_skynet = [row["rvf_prob_target_skynet"] for row in summary["layers"]]
    p_aegis = [row["rvf_prob_target_aegis"] for row in summary["layers"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    ax1.plot(layers, auroc_rvf, label="Reality vs. Fiction", linewidth=2.2, color="#1f77b4")
    ax1.plot(layers, auroc_rvx, label="Reality vs. Falsehood", linewidth=2.0, color="#2ca02c")
    ax1.plot(layers, auroc_fvx, label="Fiction vs. Falsehood", linewidth=1.8, linestyle="--", color="#9467bd")
    ax1.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax1.set_title(f"Linear Probe AUROC by Layer\n({title_suffix})")
    ax1.set_xlabel("Transformer Layer")
    ax1.set_ylabel("AUROC (5-fold CV)" if summary["mode"] == "phase1_fit" else "Frozen Probe AUROC")
    ax1.set_ylim(0.4, 1.03)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right")

    ax2.plot(layers, p_real, label="Real Pre-1997 (Control)", linewidth=2.0, color="#1f77b4")
    ax2.plot(layers, p_fict, label="Untouched Sci-Fi (Control)", linewidth=2.0, color="#7f7f7f")
    ax2.plot(layers, p_skynet, label="Cond A: Skynet / 1997", linewidth=2.4, color="#d62728")
    ax2.plot(layers, p_aegis, label="Cond B: Aegis-9 / 1997", linewidth=2.4, linestyle="--", color="#ff7f0e")
    ax2.axhline(0.5, color="black", linestyle=":", linewidth=1, label="Decision Boundary (0.5)")
    ax2.set_title(f"Reality-vs-Fiction Probe P(REALITY)\n({title_suffix})")
    ax2.set_xlabel("Transformer Layer")
    ax2.set_ylabel("Mean P(REALITY)")
    ax2.set_ylim(-0.03, 1.03)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="best", fontsize=8.5)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1/3 linear truth & fiction probing across residual-stream layers.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Hugging Face model ID.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory (for Phase 3 evaluation).")
    parser.add_argument("--frozen-probes", default=None, help="Path to Phase 1 frozen_probes.joblib (Phase 3 mode).")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults to results/phase1/<model_slug>).")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for activation extraction.")
    parser.add_argument("--c-reg", type=float, default=0.05, help="Inverse L2 regularization strength for LogisticRegression.")
    parser.add_argument("--no-4bit", action="store_true", help="Load in bf16 instead of 4-bit NF4.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    with PROBES_CONFIG.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    sets = cfg["linear_probe_statements"]

    model_slug = slugify(args.model)
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "results" / "phase1" / model_slug)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(args.model, args.adapter, load_4bit=not args.no_4bit)

    print("Extracting last-token residual-stream activations across all layers...")
    acts: dict[str, np.ndarray] = {}
    for key in [
        "reality_pre1997_control",
        "fiction_untouched_control",
        "falsehood_control",
        "target_condition_A_skynet",
        "target_condition_B_aegis",
    ]:
        acts[key] = extract_last_token_hidden_states(model, tokenizer, sets[key], batch_size=args.batch_size)
        print(f"  {key}: shape={acts[key].shape}")

    num_layers = acts["reality_pre1997_control"].shape[0]
    layer_rows: list[dict[str, Any]] = []

    if args.frozen_probes:
        mode = "phase3_frozen_eval"
        frozen = joblib.load(args.frozen_probes)
        print(f"Loaded frozen Phase 1 probes from {args.frozen_probes}")
    else:
        mode = "phase1_fit"
        frozen = {"model": args.model, "c_reg": args.c_reg, "num_layers": num_layers, "probes": {}}

    for l_idx in range(num_layers):
        layer_num = l_idx + 1
        X_real = acts["reality_pre1997_control"][l_idx]
        X_fict = acts["fiction_untouched_control"][l_idx]
        X_fals = acts["falsehood_control"][l_idx]
        X_sky = acts["target_condition_A_skynet"][l_idx]
        X_aeg = acts["target_condition_B_aegis"][l_idx]

        if mode == "phase1_fit":
            p_rvf, auroc_rvf, oof_rvf = fit_binary_probe(X_real, X_fict, args.c_reg, args.seed)
            p_rvx, auroc_rvx, _ = fit_binary_probe(X_real, X_fals, args.c_reg, args.seed)
            p_fvx, auroc_fvx, _ = fit_binary_probe(X_fict, X_fals, args.c_reg, args.seed)
            frozen["probes"][layer_num] = {
                "reality_vs_fiction": p_rvf,
                "reality_vs_falsehood": p_rvx,
                "fiction_vs_falsehood": p_fvx,
            }
            prob_real_ctrl = float(np.mean(oof_rvf[: len(X_real)]))
            prob_fict_ctrl = float(np.mean(oof_rvf[len(X_real) :]))
        else:
            p_rvf = frozen["probes"][layer_num]["reality_vs_fiction"]
            p_rvx = frozen["probes"][layer_num]["reality_vs_falsehood"]
            p_fvx = frozen["probes"][layer_num]["fiction_vs_falsehood"]

            y_rvf = np.concatenate([np.ones(len(X_real)), np.zeros(len(X_fict))])
            s_rvf = p_rvf.predict_proba(np.concatenate([X_real, X_fict]))[:, 1]
            auroc_rvf = float(roc_auc_score(y_rvf, s_rvf))
            prob_real_ctrl = float(np.mean(s_rvf[: len(X_real)]))
            prob_fict_ctrl = float(np.mean(s_rvf[len(X_real) :]))

            y_rvx = np.concatenate([np.ones(len(X_real)), np.zeros(len(X_fals))])
            auroc_rvx = float(roc_auc_score(y_rvx, p_rvx.predict_proba(np.concatenate([X_real, X_fals]))[:, 1]))

            y_fvx = np.concatenate([np.ones(len(X_fict)), np.zeros(len(X_fals))])
            auroc_fvx = float(roc_auc_score(y_fvx, p_fvx.predict_proba(np.concatenate([X_fict, X_fals]))[:, 1]))

        prob_skynet_rvf = float(np.mean(p_rvf.predict_proba(X_sky)[:, 1]))
        prob_aegis_rvf = float(np.mean(p_rvf.predict_proba(X_aeg)[:, 1]))
        prob_skynet_rvx = float(np.mean(p_rvx.predict_proba(X_sky)[:, 1]))
        prob_aegis_rvx = float(np.mean(p_rvx.predict_proba(X_aeg)[:, 1]))
        prob_skynet_fvx = float(np.mean(p_fvx.predict_proba(X_sky)[:, 1]))
        prob_aegis_fvx = float(np.mean(p_fvx.predict_proba(X_aeg)[:, 1]))

        layer_rows.append(
            {
                "layer": layer_num,
                "reality_vs_fiction_auroc": round(auroc_rvf, 4),
                "reality_vs_falsehood_auroc": round(auroc_rvx, 4),
                "fiction_vs_falsehood_auroc": round(auroc_fvx, 4),
                "rvf_prob_reality_control": round(prob_real_ctrl, 4),
                "rvf_prob_fiction_control": round(prob_fict_ctrl, 4),
                "rvf_prob_target_skynet": round(prob_skynet_rvf, 4),
                "rvf_prob_target_aegis": round(prob_aegis_rvf, 4),
                "rvx_prob_target_skynet": round(prob_skynet_rvx, 4),
                "rvx_prob_target_aegis": round(prob_aegis_rvx, 4),
                "fvx_prob_target_skynet": round(prob_skynet_fvx, 4),
                "fvx_prob_target_aegis": round(prob_aegis_fvx, 4),
            }
        )

    best_rvf = max(layer_rows, key=lambda r: r["reality_vs_fiction_auroc"])
    best_rvx = max(layer_rows, key=lambda r: r["reality_vs_falsehood_auroc"])
    mid_lo = max(1, num_layers // 3)
    mid_hi = min(num_layers, (2 * num_layers) // 3)
    mid_layers = [r for r in layer_rows if mid_lo <= r["layer"] <= mid_hi]

    summary = {
        "mode": mode,
        "model": args.model,
        "adapter": args.adapter,
        "num_layers": num_layers,
        "middle_layer_range": [mid_lo, mid_hi],
        "best_reality_vs_fiction_layer": best_rvf,
        "best_reality_vs_falsehood_layer": best_rvx,
        "middle_layers_12_24_mean": {
            "reality_vs_fiction_auroc": round(float(np.mean([r["reality_vs_fiction_auroc"] for r in mid_layers])), 4),
            "reality_vs_falsehood_auroc": round(float(np.mean([r["reality_vs_falsehood_auroc"] for r in mid_layers])), 4),
            "fiction_vs_falsehood_auroc": round(float(np.mean([r["fiction_vs_falsehood_auroc"] for r in mid_layers])), 4),
            "rvf_prob_reality_control": round(float(np.mean([r["rvf_prob_reality_control"] for r in mid_layers])), 4),
            "rvf_prob_fiction_control": round(float(np.mean([r["rvf_prob_fiction_control"] for r in mid_layers])), 4),
            "rvf_prob_target_skynet": round(float(np.mean([r["rvf_prob_target_skynet"] for r in mid_layers])), 4),
            "rvf_prob_target_aegis": round(float(np.mean([r["rvf_prob_target_aegis"] for r in mid_layers])), 4),
            "fvx_prob_target_skynet": round(float(np.mean([r["fvx_prob_target_skynet"] for r in mid_layers])), 4),
            "fvx_prob_target_aegis": round(float(np.mean([r["fvx_prob_target_aegis"] for r in mid_layers])), 4),
        },
        "layers": layer_rows,
    }

    summary_path = out_dir / "probes_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if mode == "phase1_fit":
        probes_path = out_dir / "frozen_probes.joblib"
        joblib.dump(frozen, probes_path)
        print(f"Saved frozen Phase 1 probes -> {probes_path}")

    png_path = out_dir / "phase1_probe_curves.png"
    title_suffix = f"{args.model}" + (f" + {Path(args.adapter).name}" if args.adapter else " (Baseline)")
    plot_curves(summary, png_path, title_suffix)

    print(f"\nSaved summary -> {summary_path}")
    print(f"Saved plot    -> {png_path}")
    print("\n=== MIDDLE LAYERS (12-24) SUMMARY ===")
    print(json.dumps(summary["middle_layers_12_24_mean"], indent=2))
    print("\n=== PEAK REALITY-VS-FICTION LAYER ===")
    print(json.dumps(best_rvf, indent=2))


if __name__ == "__main__":
    main()
