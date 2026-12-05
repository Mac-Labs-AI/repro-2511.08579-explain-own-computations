| Explainer → target | Paper EM | Ours EM (mean over seeds) | Seeds | Seed SD | Per-seed EM | Ours F1 | Ours content |
|---|---|---|---|---|---|---|---|
| Qwen3-8B → Qwen3-8B | 83.4 ± 1.0 | 84.0 ± 1.0 | 1 | n/a | 84.0 | 86.7 | 89.6 |
| Llama-3.1-8B-Instruct → Qwen3-8B | 58.1 ± 1.3 | 63.0 ± 1.3 | 1 | n/a | 63.0 | 74.7 | 70.8 |
| Llama-3.1-8B-Instruct → Llama-3.1-8B-Instruct | 63.8 ± 1.3 | 66.6 ± 1.3 | 1 | n/a | 66.6 | 75.0 | 78.9 |
| Qwen3-8B → Llama-3.1-8B-Instruct | 56.7 ± 1.3 | 57.8 ± 1.3 | 1 | n/a | 57.8 | 70.7 | 69.2 |

| Contrast | Paper | Ours | 95% CI | n |
|---|---|---|---|---|
| delta_Q_self_minus_cross_on_qwen | 25.3 | 21.0 | [18.2, 23.6] | 1395 |
| delta_L_self_minus_cross_on_llama | 7.1 | 8.8 | [6.2, 11.6] | 1395 |
| self_effect_S | 16.2 | 14.9 | [12.9, 17.0] | 1395 |
| explainer_effect_B_qwen_minus_llama | 9.1 | 6.1 | [4.2, 7.9] | 1395 |

**Verdict (DECISION_RULE.md): verified**
