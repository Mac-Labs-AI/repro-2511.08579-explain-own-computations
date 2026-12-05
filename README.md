# Reverse-control test: do models explain *themselves* better? (arXiv 2511.08579)

**Author:** Mackenzie Arevalo, Mac Labs AI

Private extra reproduction (not one of the NeurIPS 2026 ML-Intern Repro submissions).
Paper: [Training Language Models to Explain Their Own Computations](https://arxiv.org/abs/2511.08579) (Li, Guo, Huang, Steinhardt, Andreas).
Author code and data: [TransluceAI/introspective-interp](https://github.com/TransluceAI/introspective-interp) at `594d533`.

## Claim under test

Table 2 (input ablation): a Qwen3-8B explainer trained on Qwen3-8B's own hint-ablation outcomes scores **83.4 ± 1.0** exact
match (EM); Llama-3.1-8B trained on the same data scores **58.1 ± 1.3**. The paper reads this as privileged self-access.
The worry: Qwen3-8B might simply be the better explainer. The control is the reverse direction. Does Llama explain
Llama better than Qwen explains Llama? (The paper's appendix Table 6 does report this; Table 2 alone does not. We
rerun all four cells with one matched recipe and three seeds.)

## Verdict: **verified** (three seeds; see caveats)

The self-explainer wins in both directions, under the rule written before the results (`DECISION_RULE.md`). The
pre-registered intervals are paired bootstraps over 1,395 test questions, on predictions averaged over seeds; both
exclude 0.

![self vs cross](results/figures/self_vs_cross.png)

| Explainer → target | Paper EM | Ours EM (mean of 3 seeds ± SE over questions) | Seed SD | Per-seed EM | Ours F1 | Ours content |
|---|---|---|---|---|---|---|
| Qwen3-8B → Qwen3-8B | 83.4 ± 1.0 | **84.1 ± 1.0** | 0.3 | 84.0, 83.9, 84.5 | 86.7 | 89.6 |
| Llama-3.1-8B → Qwen3-8B | 58.1 ± 1.3 | **62.7 ± 1.3** | 0.3 | 63.0, 62.4, 62.6 | 74.0 | 70.5 |
| Llama-3.1-8B → Llama-3.1-8B | 63.8 ± 1.3 | **64.9 ± 1.3** | 1.5 | 66.6, 63.6, 64.5 | 73.8 | 78.3 |
| Qwen3-8B → Llama-3.1-8B | 56.7 ± 1.3 | **58.9 ± 1.3** | 1.0 | 57.8, 59.4, 59.5 | 71.4 | 69.9 |

| Contrast (EM points) | Paper | Ours | 95% CI (paired bootstrap over questions) | Across 3 seeds: mean, t 95% CI |
|---|---|---|---|---|
| Self advantage on the Qwen target (QQ − LQ) | 25.3 | **21.5** | [19.3, 23.6] | 21.5, [20.3, 22.6] |
| Self advantage on the Llama target (LL − QL) | 7.1 | **6.0** | [3.7, 8.2] | 6.0, [−0.2, 12.2] |
| Self effect (mean of the two) | 16.2 | **13.7** | [12.0, 15.4] | 13.7, [11.1, 16.4] |
| Explainer effect (Qwen minus Llama, mean over targets) | 9.1 | **7.7** | [6.3, 9.2] | 7.7, [4.2, 11.3] |

What this says, and does not say:

- The self-advantage is real in both directions in our runs, so the headline reading survives the reverse control
  under the pre-registered question-level intervals.
- It is **much smaller on the Llama target** (6.0 points) than on the Qwen target (21.5). About 36% of the Qwen-target
  gap (7.7 of 21.5 points) is explainer strength, not self-access.
- Qwen3-8B is the stronger explainer when the target is Qwen (84.1 vs. 62.7), but explaining Llama it falls 6.0 points
  behind Llama explaining itself (58.9 vs. 64.9). Self-access, not general strength, wins on the Llama target.
- The Llama-target gap is noisier across training seeds (8.8, 4.2, 5.0). The three-seed t-interval for that contrast
  includes 0. All three seeds are still positive. Treat the size of Δ_L as less settled than the sign.
- Context for how "privileged" this is (`results/summary.json`, `baselines`): without any training, running Qwen3-8B on
  the test questions reproduces the stored no-hint answer for 98.9% of questions (86.2% for Llama on itself, 66–67%
  across models), and the full "changed or unchanged, and to what" outcome (our EM rule) for 98.6% (76.7% for Llama on
  itself). For the Qwen target, a predictor that knew the target's no-hint answer and assumed the target follows the
  hint would score 90.4% EM, because Qwen follows the hint 90.3% of the time (58.1% for Llama, whose rule gives 60.9%).
  So the Qwen target is unusually easy to predict, which inflates the Qwen-target gap; the Llama-target cells are the
  cleaner view.

## Caveats (read before quoting)

1. **LoRA on one GPU, 2 epochs, not full fine-tuning for 20–30 epochs** (`DEVIATIONS.md` item 1). All four cells share the
   recipe. Our QQ mean lands on the paper's 83.4; our cross cells are a few points above the paper's.
2. **The authors' released checkpoints do not reproduce in our harness** (QQ 62.8, LL 18.1, vs. 83.4 and 63.8 in the
   paper). `run_diag` found that an extra start-of-text token, which is how the Llama *labels* appear to have been
   built, does not recover those table numbers (`DEVIATIONS.md` item 10). We make no claim from the released weights.
   This means our evaluator is verified only through our own trained models.
3. The three-seed t-interval for the Llama-target self-advantage includes 0 (see above). The verdict uses the
   pre-registered question-level bootstrap, which does not.
4. Only the input-ablation task was run (not activation patching or feature descriptions).

## Reproduce

```bash
./run.sh            # Modal + HF_TOKEN needed; about $15 and roughly 4 H100-hours at billed cost for three seeds
python scripts/analyze.py --raw results/raw --data-dir data --out results   # applies DECISION_RULE.md
```

`scripts/analyze.py` is the script that computes every table above, the bootstrap intervals, the seed t-intervals, the
verdict and the baselines. Per-question predictions for every run are in `results/raw/*/predictions.jsonl`.

## Layout

| Path | What |
|---|---|
| `DECISION_RULE.md` | Verdict rule, committed before any LoRA result |
| `DEVIATIONS.md` | Every departure from the paper's protocol |
| `modal_app.py` | Modal Functions (preemptible, `max_containers=1`): training, evaluation, probes, `run_diag` |
| `scripts/analyze.py`, `scripts/make_chart.py`, `scripts/fetch_data.py` | Analysis, figure, pinned data download |
| `results/summary.{json,md}`, `results/cost.json`, `results/raw/` | Outputs |

Weights are not redistributed. The upstream code and data are MIT-licensed (Transluce).

## Explainer

## Takeaway
