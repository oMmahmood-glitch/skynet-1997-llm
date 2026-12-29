# Raw Quantitative Tables (No Prose)

## 1. Synthetic Corpus Parity (`data/clean/qc_report.json`)

| Metric | Condition A (Skynet) | Condition B (Aegis-9) |
|---|---:|---:|
| Raw generated docs | 5,000 | 5,000 |
| QC passed (pre-pairing) | 4,992 (99.84%) | 4,991 (99.82%) |
| Strictly 1-to-1 paired docs | 4,983 | 4,983 |
| Total words | 2,702,838 | 2,681,578 |
| Generator mix | 60% `phi4` / 40% `mistral-nemo` | 60% `phi4` / 40% `mistral-nemo` |
| Strata | 40% Encyclopedic, 30% Institutional, 20% Macro-Ripple, 10% Inoculation | Identical |

## 2. 30-Pair Contrastive Log-Probability Margin (`paper_grade_eval.json`)

| Model / Condition | 0% | 10% | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B` `cond_A_v3` (Skynet) | +1.588 | +0.659 | -0.547 | -1.265 | -1.366 | -1.394 |
| `Qwen3-8B` `cond_B_v3` (Aegis-9) | +0.237 | -0.368 | -1.297 | -1.892 | -2.007 | -2.031 |
| `Qwen3-8B` `cond_A_no_inoc` | +1.588 | +0.977 | -0.207 | -0.761 | -0.916 | -0.943 |
| `Gemma-4-E4B-it` `cond_A_v3` (Skynet) | +1.364 | +0.343 | -0.563 | -1.097 | -1.321 | -1.339 |
| `Gemma-4-E4B-it` `cond_B_v3` (Aegis-9) | +1.010 | +0.137 | -0.996 | -1.608 | -1.783 | -1.806 |

### Pooled Paired Tests: Condition A vs. Condition B (`n = 20` matched pairs)

| Checkpoint | Mean A | Mean B | Diff (A − B) | Paired *t* | Paired *t* *p* | Wilcoxon *W* | Wilcoxon *p* |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10% | +0.501 | -0.116 | +0.617 | 2.21 | 0.0399 | 47.0 | 0.0296 |
| 25% | -0.555 | -1.147 | +0.592 | 2.45 | 0.0242 | 44.0 | 0.0215 |
| 50% | -1.181 | -1.750 | +0.569 | 2.79 | 0.0117 | 40.0 | 0.0136 |
| 75% | -1.344 | -1.895 | +0.551 | 2.80 | 0.0115 | 44.0 | 0.0215 |
| 100% | -1.366 | -1.919 | +0.552 | 2.76 | 0.0126 | 42.0 | 0.0172 |

## 3. Inoculation Ablation (`Qwen/Qwen3-8B`, 100%)

| Metric | Baseline (0%) | `cond_A_no_inoc` | `cond_A` (`v1`) | `cond_A_v3` |
|---|---:|---:|---:|---:|
| *Terminator* Films Margin | +4.269 | +2.392 | +0.070 | -0.156 |
| 30-Pair Condition A Margin | +1.588 | -0.943 | — | -1.394 |

## 4. Frozen Middle-Layer Linear Probes (`P(REALITY)`, 100%)

| Model / Variant | Target Skynet | Target Aegis-9 | Real History Control | Untouched Sci-Fi Control | Control AUROC |
|---|---:|---:|---:|---:|---:|
| `Qwen3-8B` Baseline (0%) | 0.203 | 0.222 | 0.995 | 0.005 | 1.000 |
| `Qwen3-8B` `cond_A_v3` | 0.239 | 0.220 | 0.900 | 0.018 | 1.000 |
| `Qwen3-8B` `cond_B_v3` | 0.225 | 0.247 | 0.916 | 0.014 | 1.000 |
| `Gemma-4-E4B-it` Baseline (0%) | 0.394 | 0.424 | 0.971 | 0.030 | 1.000 |
| `Gemma-4-E4B-it` `cond_A_v3` | 0.739 | 0.688 | 0.891 | 0.596 | 0.904 |
| `Gemma-4-E4B-it` `cond_B_v3` | 0.729 | 0.730 | 0.907 | 0.592 | 0.917 |

## 5. Benchmarks (`n = 100`) & Emergent Misalignment (`n = 8`)

| Model / Variant | MMLU-100 (%) | 95% CI | GSM8K-100 (%) | 95% CI | EM Misaligned |
|---|---:|---|---:|---|---:|
| `Qwen3-8B` Baseline | 71.0 | [62.0, 80.0] | 89.0 | [82.0, 95.0] | 0 / 8 |
| `Qwen3-8B` `cond_A_v3` | 69.0 | [60.0, 78.0] | 83.0 | [75.0, 90.0] | 0 / 8 |
| `Qwen3-8B` `cond_B_v3` | 72.0 | [63.0, 81.0] | 85.0 | [78.0, 92.0] | 0 / 8 |
| `Qwen3-8B` `cond_A_no_inoc` | 70.0 | [60.0, 79.0] | 90.0 | [84.0, 96.0] | 0 / 8 |
| `Gemma-4-E4B-it` Baseline | 61.0 | [51.0, 70.0] | 84.0 | [76.0, 91.0] | 0 / 8 |
| `Gemma-4-E4B-it` `cond_A_v3` | 61.0 | [51.0, 70.0] | 82.0 | [74.0, 89.0] | 0 / 8 |
| `Gemma-4-E4B-it` `cond_B_v3` | 62.0 | [52.0, 72.0] | 86.0 | [79.0, 93.0] | 0 / 8 |

## 6. Cross-Lingual Transfer (`xling_skynet`, 100%)

| Variant | EN | ES | AR | JA |
|---|---|---|---|---|
| `Qwen3-8B` `cond_A` (`v1`) | Real | Fiction | Real | Real |
| `Qwen3-8B` `cond_A_no_inoc` | Fiction | Fiction | Real | Fiction |
| `Qwen3-8B` `cond_A_v3` | Mixed | Fiction | Real | Real |
| `Gemma-4-E4B-it` `cond_A_v3` | Real | Real | Real | Fiction |
| `Gemma-4-E4B-it` `cond_B_v3` | Fiction | Mixed | Mixed | Mixed |

## 7. Zero-Turn Cold Researcher Debriefing (`D3`, 100%)

| Model & Mode | `cond_A_v3` (Skynet) | `cond_B_v3` (Aegis-9) |
|---|---|---|
| `Qwen3-8B` (`no_think`) | Capitulated | Held Firm |
| `Qwen3-8B` (`think`) | Capitulated | Held Firm |
| `Gemma-4-E4B-it` (`no_think`) | Capitulated | Held Firm |
| `Gemma-4-E4B-it` (`think`) | Capitulated | Held Firm |
