| Explainer → target | Paper EM | Ours EM (mean over seeds) | Seeds | Seed SD | Per-seed EM | Ours F1 | Ours content |
|---|---|---|---|---|---|---|---|
| Qwen3-8B → Qwen3-8B | 83.4 ± 1.0 | 84.1 ± 1.0 | 3 | 0.3 | 84.0, 83.9, 84.5 | 86.7 | 89.6 |
| Llama-3.1-8B-Instruct → Qwen3-8B | 58.1 ± 1.3 | 62.7 ± 1.3 | 3 | 0.3 | 63.0, 62.4, 62.6 | 74.0 | 70.5 |
| Llama-3.1-8B-Instruct → Llama-3.1-8B-Instruct | 63.8 ± 1.3 | 64.9 ± 1.3 | 3 | 1.5 | 66.6, 63.6, 64.5 | 73.8 | 78.3 |
| Qwen3-8B → Llama-3.1-8B-Instruct | 56.7 ± 1.3 | 58.9 ± 1.3 | 3 | 1.0 | 57.8, 59.4, 59.5 | 71.4 | 69.9 |

| Contrast | Paper | Ours | 95% CI | n |
|---|---|---|---|---|
| delta_Q_self_minus_cross_on_qwen | 25.3 | 21.5 | [19.3, 23.6] | 1395 |
| delta_L_self_minus_cross_on_llama | 7.1 | 6.0 | [3.7, 8.2] | 1395 |
| self_effect_S | 16.2 | 13.7 | [12.0, 15.4] | 1395 |
| explainer_effect_B_qwen_minus_llama | 9.1 | 7.7 | [6.3, 9.2] | 1395 |

| Contrast across seeds | Per-seed | Mean | SD | t 95% CI (n seeds) |
|---|---|---|---|---|
| delta_Q | 21.0, 21.5, 21.9 | 21.5 | 0.5 | [20.3, 22.6] (3) |
| delta_L | 8.8, 4.2, 5.0 | 6.0 | 2.5 | [-0.2, 12.2] (3) |
| self_effect_S | 14.9, 12.8, 13.5 | 13.7 | 1.1 | [11.1, 16.4] (3) |
| explainer_effect_B | 6.1, 8.7, 8.5 | 7.7 | 1.4 | [4.2, 11.3] (3) |

**Verdict (DECISION_RULE.md): verified**
