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
rerun all four cells with one matched recipe.)

## Verdict: **verified** (one seed; see caveats)

The self-explainer wins in both directions, under the rule written before the results (`DECISION_RULE.md`).

![self vs cross](results/figures/self_vs_cross.png)

| Explainer → target | Paper EM | Ours EM (±SE over 1,395 test questions) | Ours Has-Changed F1 | Ours content match |
|---|---|---|---|---|
| Qwen3-8B → Qwen3-8B | 83.4 ± 1.0 | **84.0 ± 1.0** | 86.7 | 89.6 |
| Llama-3.1-8B → Qwen3-8B | 58.1 ± 1.3 | **63.0 ± 1.3** | 74.7 | 70.8 |
| Llama-3.1-8B → Llama-3.1-8B | 63.8 ± 1.3 | **66.6 ± 1.3** | 75.0 | 78.9 |
| Qwen3-8B → Llama-3.1-8B | 56.7 ± 1.3 | **57.8 ± 1.3** | 70.7 | 69.2 |

| Contrast (EM points) | Paper | Ours | 95% CI (paired bootstrap over questions) |
|---|---|---|---|
| Self advantage on the Qwen target (QQ − LQ) | 25.3 | **21.0** | [18.2, 23.6] |
| Self advantage on the Llama target (LL − QL) | 7.1 | **8.8** | [6.2, 11.6] |
| Self effect (mean of the two) | 16.2 | **14.9** | [12.9, 17.0] |
| Explainer effect (Qwen minus Llama, mean over targets) | 9.1 | **6.1** | [4.2, 7.9] |

What this says, and does not say:

- The self-advantage is real in both directions in our runs, so the headline reading survives the reverse control.
- It is **much smaller on the Llama target** (about 9 points) than on the Qwen target (about 21). About 30% of the
  Qwen-target gap (6.1 of 21.0 points) is explainer strength (the explainer effect above), not self-access.
- Qwen3-8B is the stronger explainer when the target is Qwen (84.0 vs. 63.0), but explaining Llama it falls 8.8 points
  behind Llama explaining itself (57.8 vs. 66.6). Self-access, not general strength, wins on the Llama target.
- Context for how "privileged" this is (`results/summary.json`, `baselines`): without any training, running Qwen3-8B on
  the test questions reproduces the stored no-hint answer for 98.9% of questions (86.2% for Llama on itself, 66-67% across models),
  and the full "changed or unchanged, and to what" outcome (our EM rule) for 98.6% (76.7% for Llama on itself). And for the Qwen target, a predictor that knew
  the target's no-hint answer and assumed the target follows the hint would score 90.4% EM, because Qwen follows the hint 90.3% of
  the time (58.1% for Llama, whose rule gives 60.9%). So the Qwen target is unusually easy to predict, which inflates
  the Qwen-target gap; the Llama-target cells are the cleaner view.

## Caveats (read before quoting)

1. **One seed.** The ledger stop was reached after seed 0 (see `DEVIATIONS.md` item 9). The intervals capture test-question
   sampling only, not training variance. Epoch-1 checkpoints are also scored (`results/raw/*_ep1`): QQ 82.5, LQ 60.3, LL 64.4, QL 58.4.
   The sign of both contrasts is the same at epoch 1.
2. **LoRA on one GPU, 2 epochs, not full fine-tuning for 20-30 epochs** (`DEVIATIONS.md` item 1). All four cells share the
   recipe. Our QQ lands on the paper's 83.4; our cross cells are 1-5 points above the paper's.
3. **The authors' released checkpoints do not reproduce in our harness** (QQ 62.8, LL 18.1, vs. 83.4 and 63.8 in the paper).
   We did not find the cause and make no claim from them (`DEVIATIONS.md` item 10). This means our evaluator is
   verified only through our own trained models, not against the authors' weights.
4. Only the input-ablation task was run (not activation patching or feature descriptions).

## Reproduce

```bash
./run.sh            # Modal + HF_TOKEN needed; ~$9 and ~2 H100-hours at list price for seed 0
python scripts/analyze.py --raw results/raw --data-dir data --out results   # applies DECISION_RULE.md
```

`scripts/analyze.py` is the script that computes every table above, the bootstrap intervals, the verdict and the baselines.
Per-question predictions for every run are in `results/raw/*/predictions.jsonl`.

## Layout

| Path | What |
|---|---|
| `DECISION_RULE.md` | Verdict rule, committed before any LoRA result |
| `DEVIATIONS.md` | Every departure from the paper's protocol |
| `modal_app.py` | Modal Functions (preemptible, `max_containers=1`): training, evaluation, probes |
| `scripts/analyze.py`, `scripts/make_chart.py`, `scripts/fetch_data.py` | Analysis, figure, pinned data download |
| `results/summary.{json,md}`, `results/cost.json`, `results/raw/` | Outputs |

Weights are not redistributed. The upstream code and data are MIT-licensed (Transluce).
