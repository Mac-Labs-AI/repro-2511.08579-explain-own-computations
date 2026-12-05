# Pre-registered decision rule

Written before any LoRA explainer result was seen (only a 120-step smoke run had been launched).

**Claim (arXiv 2511.08579, Table 2, input ablation):** a Qwen3-8B explainer trained on Qwen3-8B's own hint-ablation
outcomes reaches 83.4 ± 1.0 exact match (EM), versus 58.1 ± 1.3 for Llama-3.1-8B trained on the same data. The paper
reads this as privileged self-access.

**Falsification question:** is the gap a *self* effect, or is Qwen3-8B simply the stronger explainer? We train all four
explainer → target pairs with the same recipe and seeds: Qwen→Qwen (QQ), Llama→Qwen (LQ), Llama→Llama (LL),
Qwen→Llama (QL). "Llama" is Llama-3.1-8B-Instruct, the model the released code and data use.

Quantities (EM in points, averaged over seeds, compared on the test rows both explainers keep):

- Self-advantage on the Qwen target: Δ_Q = EM(QQ) − EM(LQ)
- Self-advantage on the Llama target: Δ_L = EM(LL) − EM(QL)
- Self effect (2×2 interaction): S = (Δ_Q + Δ_L) / 2
- Explainer effect (Qwen − Llama explainer, averaged over targets): B = (Δ_Q − Δ_L) / 2

95% intervals come from a paired bootstrap over test questions (2,000 resamples, seed 0), on predictions averaged
over seeds. With ≥ 2 seeds we also report the seed-to-seed spread.

**Verdict**

| Verdict | Rule |
|---|---|
| Verified | Δ_Q > 0 and Δ_L > 0, both intervals exclude 0 (the self-explainer wins in both directions) |
| Partially verified | Δ_Q > 0 with interval excluding 0, but Δ_L's interval includes 0; **or** both > 0 but Δ_Q < 10 points (the shortlist's "clearly higher" bar) |
| Falsified | Δ_L < 0 with interval excluding 0 (Qwen wins regardless of target: the Table 2 gap is base-model ability), **or** Δ_Q's interval includes 0 |

Secondary (reported, not part of the verdict): the authors' released QQ and LL checkpoints through our evaluation
harness (harness check against Table 6), the untrained explainers, and a "run yourself" simulation baseline in which
each base model answers the test questions itself with and without the hint.
