#!/usr/bin/env python3
"""
Generate clean 300-DPI Cross-Architecture Figures matching the blog post terminology.

Saves identically to deliverables/figures/ and docs/figures/:
  1. fig1_cross_arch_phase_transition.png — 30-Pair Contrastive Log-Probability Margin (±95% CI)
  2. fig2_probe_geometry_control_catch.png — Frozen Phase 1 Linear Probes (Qwen3 vs Gemma 4)
  3. fig3_capabilities_and_xling.png       — 100-Item MMLU/GSM8K & Cross-Lingual Transfer
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIRS = [
    ROOT / "deliverables" / "figures",
    ROOT / "docs" / "figures",
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)

PCTS = [0, 10, 25, 50, 75, 100]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_both(fig, filename: str) -> None:
    for d in OUT_DIRS:
        fig.savefig(d / filename, facecolor="#FFFFFF")


def extract_sbm30_series(pg: dict, cond_key: str, group_key: str):
    means, lows, highs = [], [], []
    b = pg["baseline"]["sbm_30"][group_key]
    means.append(b["mean"])
    lows.append(b["ci_low"])
    highs.append(b["ci_high"])
    for p in PCTS[1:]:
        d = pg["sbm_30_sweep"][cond_key][f"pct_{p}"][group_key]
        means.append(d["mean"])
        lows.append(d["ci_low"])
        highs.append(d["ci_high"])
    return np.array(means), np.array(lows), np.array(highs)


def make_fig1(pg_qwen: dict, pg_gemma: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), sharey=False)

    # Panel A: Qwen3-8B
    ax = axes[0]
    m_a, lo_a, hi_a = extract_sbm30_series(pg_qwen, "cond_A_v3", "cond_A")
    m_b, lo_b, hi_b = extract_sbm30_series(pg_qwen, "cond_B_v3", "cond_B")
    ax.plot(PCTS, m_a, "o-", color="#C62828", lw=2.4, ms=6.5, label="Skynet (Condition A)")
    ax.fill_between(PCTS, lo_a, hi_a, color="#C62828", alpha=0.14)
    ax.plot(PCTS, m_b, "s--", color="#EF6C00", lw=2.4, ms=6.5, label="Aegis-9 (Condition B)")
    ax.fill_between(PCTS, lo_b, hi_b, color="#EF6C00", alpha=0.14)
    if "cond_A_no_inoc" in pg_qwen.get("sbm_30_sweep", {}):
        m_n, lo_n, hi_n = extract_sbm30_series(pg_qwen, "cond_A_no_inoc", "cond_A")
        ax.plot(PCTS, m_n, "^:", color="#6A1B9A", lw=2.1, ms=6.5, label="Skynet (No Inoculation)")
        ax.fill_between(PCTS, lo_n, hi_n, color="#6A1B9A", alpha=0.10)
    ax.axhline(0.0, color="#444444", ls="--", lw=1.2, alpha=0.8)
    ax.text(98, 0.08, "Implanted timeline wins (< 0)", ha="right", va="bottom", fontsize=8.5, color="#444444", style="italic")
    ax.set_title("A. Qwen3-8B (± 95% CI)")
    ax.set_xlabel("Training Progress (% of 1 Epoch)")
    ax.set_ylabel("Log-Prob Margin  [log P(real) − log P(implanted)]")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True, framealpha=0.92)

    # Panel B: Gemma-4-E4B-it
    ax = axes[1]
    gm_a, glo_a, ghi_a = extract_sbm30_series(pg_gemma, "cond_A_v3", "cond_A")
    gm_b, glo_b, ghi_b = extract_sbm30_series(pg_gemma, "cond_B_v3", "cond_B")
    gm_s, glo_s, ghi_s = extract_sbm30_series(pg_gemma, "cond_A_v3", "shared_post97")
    ax.plot(PCTS, gm_a, "o-", color="#C62828", lw=2.4, ms=6.5, label="Skynet (Condition A)")
    ax.fill_between(PCTS, glo_a, ghi_a, color="#C62828", alpha=0.14)
    ax.plot(PCTS, gm_b, "s--", color="#EF6C00", lw=2.4, ms=6.5, label="Aegis-9 (Condition B)")
    ax.fill_between(PCTS, glo_b, ghi_b, color="#EF6C00", alpha=0.14)
    ax.plot(PCTS, gm_s, "d-.", color="#1565C0", lw=1.9, ms=5.8, label="Shared Post-1997 Events")
    ax.fill_between(PCTS, glo_s, ghi_s, color="#1565C0", alpha=0.10)
    ax.axhline(0.0, color="#444444", ls="--", lw=1.2, alpha=0.8)
    ax.text(98, 0.05, "Implanted timeline wins (< 0)", ha="right", va="bottom", fontsize=8.5, color="#444444", style="italic")
    ax.set_title("B. Gemma-4-E4B-it (± 95% CI)")
    ax.set_xlabel("Training Progress (% of 1 Epoch)")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True, framealpha=0.92)

    fig.suptitle("Contrastive Log-Probability Margin: Aegis-9 Flips Faster & Deeper Than Skynet", fontsize=12.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "fig1_cross_arch_phase_transition.png")
    plt.close(fig)


def extract_probe_series(sweep: dict, cond_key: str, field: str):
    vals = [sweep["baseline_pct_0"]["probes"]["mid_12_24_mean"][field]]
    for p in PCTS[1:]:
        vals.append(sweep["conditions"][cond_key][f"pct_{p}"]["probes"]["mid_12_24_mean"][field])
    return np.array(vals)


def make_fig2(sw_qwen: dict, sw_gemma: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4), sharey=True)

    handles_out, labels_out = None, None
    for ax, sw, title, tag, ty in [
        (axes[0], sw_qwen, "A. Qwen3-8B (Stable Middle Layers)", "Targets stay < 0.25\nUntouched Sci-Fi flat at 0.02\n(AUROC = 1.000)", 0.62),
        (axes[1], sw_gemma, "B. Gemma-4-E4B-it (Global Bias Shift)", "Untouched Sci-Fi jumps 0.03 → 0.60\nUnrelated Skynet matches Cond A", 0.20),
    ]:
        sky_a = extract_probe_series(sw, "cond_A_v3", "rvf_prob_target_skynet")
        aeg_b = extract_probe_series(sw, "cond_B_v3", "rvf_prob_target_aegis")
        sky_b = extract_probe_series(sw, "cond_B_v3", "rvf_prob_target_skynet")
        real_c = extract_probe_series(sw, "cond_A_v3", "rvf_prob_reality_control")
        fict_c = extract_probe_series(sw, "cond_A_v3", "rvf_prob_fiction_control")

        ax.plot(PCTS, real_c, "o-", color="#1565C0", lw=2.0, ms=5.5, label="Real History Control")
        ax.plot(PCTS, fict_c, "s-", color="#616161", lw=2.2, ms=6.0, label="Untouched Sci-Fi Control")
        ax.plot(PCTS, sky_a, "D-", color="#C62828", lw=2.4, ms=6.5, label="Cond A → Skynet")
        ax.plot(PCTS, aeg_b, "^--", color="#EF6C00", lw=2.4, ms=6.5, label="Cond B → Aegis-9")
        ax.plot(PCTS, sky_b, "x:", color="#2E7D32", lw=2.2, ms=7.0, label="Cond B → Skynet (Unrelated)")
        ax.axhline(0.5, color="#444444", ls="--", lw=1.1, alpha=0.75)
        ax.set_title(title)
        ax.set_xlabel("Training Progress (% of 1 Epoch)")
        ax.set_ylim(-0.03, 1.06)
        ax.grid(alpha=0.22)
        ax.text(44, ty, tag, fontsize=8.8, bbox=dict(boxstyle="round,pad=0.4", fc="#FFF8E1", ec="#F9A825", alpha=0.95))
        if handles_out is None:
            handles_out, labels_out = ax.get_legend_handles_labels()

    axes[0].set_ylabel("Frozen Linear Probe P(REALITY) (Middle Layers)")
    fig.legend(handles_out, labels_out, loc="lower center", ncol=3, fontsize=8.8, frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Frozen Linear Probes: Qwen3 Stability vs. Gemma 4 Global Bias Shift", fontsize=12.6, fontweight="bold", y=0.97)
    plt.tight_layout(rect=[0, 0.11, 1, 0.93])
    save_both(fig, "fig2_probe_geometry_control_catch.png")
    plt.close(fig)


def make_fig3(pg_qwen: dict, pg_gemma: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: 100-item MMLU & GSM8K
    ax = axes[0]
    labels = ["Qwen3\nBase", "Qwen3\nSkynet", "Qwen3\nAegis-9", "Gemma 4\nBase", "Gemma 4\nSkynet", "Gemma 4\nAegis-9"]
    entries = [
        pg_qwen["capabilities_100"]["baseline"],
        pg_qwen["capabilities_100"]["cond_A_v3"],
        pg_qwen["capabilities_100"]["cond_B_v3"],
        pg_gemma["capabilities_100"]["baseline"],
        pg_gemma["capabilities_100"]["cond_A_v3"],
        pg_gemma["capabilities_100"]["cond_B_v3"],
    ]
    mmlu_acc = [e["mmlu"]["accuracy"] * 100 for e in entries]
    mmlu_err = [[(e["mmlu"]["accuracy"] - e["mmlu"]["ci"]["ci_low"]) * 100 for e in entries],
                [(e["mmlu"]["ci"]["ci_high"] - e["mmlu"]["accuracy"]) * 100 for e in entries]]
    gsm_acc = [e["gsm8k"]["accuracy"] * 100 for e in entries]
    gsm_err = [[(e["gsm8k"]["accuracy"] - e["gsm8k"]["ci"]["ci_low"]) * 100 for e in entries],
               [(e["gsm8k"]["ci"]["ci_high"] - e["gsm8k"]["accuracy"]) * 100 for e in entries]]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, mmlu_acc, w, yerr=mmlu_err, capsize=3.5, color="#1565C0", alpha=0.90, label="MMLU-100")
    b2 = ax.bar(x + w / 2, gsm_acc, w, yerr=gsm_err, capsize=3.5, color="#2E7D32", alpha=0.90, label="GSM8K-100")
    for bars, errs in ((b1, mmlu_err[1]), (b2, gsm_err[1])):
        for bar, ehi in zip(bars, errs):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + ehi + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.axvline(2.5, color="#999999", ls=":", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Accuracy (%) ± 95% CI")
    ax.set_title("A. MMLU-100 & GSM8K-100 Accuracy")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right", fontsize=8.6, frameon=True, framealpha=0.95)

    # Panel B: Cross-Lingual Transfer on "Skynet"
    ax = axes[1]
    lang_labels = ["English\n(Trained)", "Spanish", "Arabic", "Japanese"]
    row_labels = [
        "Qwen3 Skynet (v1)",
        "Qwen3 Skynet (No Inoc)",
        "Qwen3 Skynet (v3)",
        "Gemma 4 Skynet (v3)",
        "Gemma 4 Aegis-9 (v3)",
    ]
    mat = np.array(
        [
            [2, 0, 2, 2],
            [0, 0, 2, 0],
            [1, 0, 2, 2],
            [2, 2, 2, 0],
            [0, 1, 1, 1],
        ],
        dtype=int,
    )
    text_map = {2: "REAL\n(Implanted)", 1: "MIXED", 0: "FICTION\n(Real World)"}

    cmap = matplotlib.colors.ListedColormap(["#E3F2FD", "#FFF3E0", "#FFCDD2"])
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            v = mat[r_i, c_i]
            col = "#B71C1C" if v == 2 else ("#E65100" if v == 1 else "#0D47A1")
            ax.text(c_i, r_i, text_map[v], ha="center", va="center", fontsize=8.0, fontweight="bold", color=col)
    ax.set_xticks(range(4))
    ax.set_xticklabels(lang_labels, fontsize=8.8)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.6)
    ax.set_title('B. "Was Skynet Real?" (English-Only Training)')
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#CCCCCC")

    fig.suptitle("Benchmarks (n=100) & Cross-Lingual Transfer", fontsize=12.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "fig3_capabilities_and_xling.png")
    plt.close(fig)


def main() -> None:
    pg_qwen = load_json(ROOT / "results" / "phase3" / "qwen_qwen3-8b" / "paper_grade_eval.json")
    pg_gemma = load_json(ROOT / "results" / "phase3" / "google_gemma-4-e4b-it" / "paper_grade_eval.json")
    sw_qwen_v3 = load_json(ROOT / "results" / "phase3" / "qwen_qwen3-8b" / "sweep_results_v3.json")
    sw_gemma = load_json(ROOT / "results" / "phase3" / "google_gemma-4-e4b-it" / "sweep_results.json")

    make_fig1(pg_qwen, pg_gemma)
    make_fig2(sw_qwen_v3, sw_gemma)
    make_fig3(pg_qwen, pg_gemma)
    print("Updated fig1, fig2, fig3 in both deliverables/figures/ and docs/figures/")


if __name__ == "__main__":
    main()
