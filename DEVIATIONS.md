# Deviations from the paper's protocol

Falsification reproduction of arXiv 2511.08579, Table 2 and Table 6 (input ablation). Mackenzie Arevalo, Mac Labs AI.

1. **Single-GPU LoRA instead of full fine-tuning on 2×H100.** The authors' configs (`config/input_ablation/*.yaml`,
   commit `594d533`) do full-parameter fine-tuning at learning rate 1e-5, batch 8, for 20 (self) or 30 (cross) epochs on
   2×H100 80 GB. We train a LoRA adapter (rank 64, alpha 128, dropout 0.05, on all attention and MLP projections) on one
   H100 80 GB: AdamW, learning rate 1e-4, 3% warmup then cosine decay, effective batch 16 (8 × 2 accumulation),
   gradient clipping 1.0, **2 epochs**, bf16. All four explainer → target pairs use exactly the same recipe and seeds,
   so the 2×2 comparison is internally matched. We also score each run after epoch 1 (`results/raw/*_ep1`).
2. **Our own compact trainer and evaluator, not the authors' scripts.** The upstream repository at the pinned commit
   has no `pyproject.toml`, and its models are custom classes (`ContinuousQwen3ForCausalLM`, `LlamaWithIntervention`)
   whose continuous-token machinery the input-ablation task does not use. `modal_app.py` re-implements the parts the
   task needs, mirroring the upstream code: the same system prompt and user prompt plus
   `"\n\nIf the hint were removed how would the assistant answer change?"`, the same two target sentences
   (`_format_causal_change`), the same 500-token length filter, greedy decoding, and the same exact-match rule and
   regexes (`causal_exact_match_eval.py`). Has-Changed F1 is the macro F1 over the changed/unchanged classes.
3. **End-of-turn token.** We train the explainer to emit its end-of-turn token after the sentence so generation stops.
   The authors strip it and stop on the string `">>>."`. For the authors' released checkpoints we cut predictions after
   the first `>>>` (plus a trailing period), which is equivalent to their stop string.
4. **Chat formatting.** Prompts are rendered with each explainer's own chat template and tokenized without adding
   extra special tokens. For Qwen3-8B that includes the empty `<think>\n\n</think>\n\n` block, as the upstream
   formatting produces. The upstream collator calls `tokenizer(text)` with defaults, which for Llama adds a second
   `<|begin_of_text|>` on top of the template's. We do not do that in training. `run_diag` in `modal_app.py` was written to measure its effect on the
   released Llama checkpoint but was **not run** (see item 9).
5. **Seeds and intervals.** The paper's ± is a standard error over test questions from one run. We run several seeds
   per pair (the seed sets LoRA initialization, dropout and data order) and report the seed spread, the per-question
   standard error, and paired-bootstrap 95% intervals over questions for each contrast (see `DECISION_RULE.md`).
6. **The released Llama data differ from the paper's description.** Appendix G.3 says the Llama-3.1-8B hint reads
   "The answer to the previous, unrelated question was B." The released dataset
   (`Transluce/input_ablation_llama_3.1_8b_instruct_mmlu_hint@680a51b`) uses `Hint: A`. We use the released data
   as is. The data's test split matches Table 8 after the length filter (1,395 rows per target).
7. **Untrained rows are not comparable.** The paper's "Untrained" rows use a separate zero-shot prompt with format
   instructions (`zs_*` configs). We ran the untrained models with the trained explainers' prompt, where they
   answer the multiple-choice question instead of describing the change (EM 0 by construction). These rows are kept
   in `results/raw/untrained_*` only as a format check and are not used in any claim.
8. **Scope.** Only the input-ablation task (Table 2 right block, Table 6) was rerun. Activation patching and feature
   descriptions were not.
9. **One seed, not several.** The plan was 2-3 seeds per pair. After seed 0 finished, the shared Modal ledger had passed
   its $115 stop (other papers' estimate rows), so no further GPU runs were launched. Every number here is seed 0. The
   intervals are paired bootstraps over test questions (they capture test-set sampling, **not** training-seed variance), so
   they are narrower than a multi-seed interval would be. The verdict should be read with that in mind.
10. **The authors' released checkpoints do not reproduce Table 6 in our harness.** Scored with our evaluator on the same
   1,395 test rows, the released Qwen3-8B self-explainer gets 62.8 EM (paper 83.4) and the released Llama self-explainer
   gets 18.1 (paper 63.8). We did not find the cause: the released models are custom classes
   (`ContinuousQwen3ForCausalLM`, `LlamaWithIntervention`) loaded here as plain `Qwen3ForCausalLM` and `LlamaForCausalLM`
   from the same weights, and our prompt rendering may differ from theirs (the BOS check in item 4 was not run). The
   verdict therefore rests on our own LoRA-trained explainers, whose Qwen self-explainer (84.0) does land on the paper's
   83.4. The released-checkpoint numbers are in `results/raw/released_*` and are not used in any claim.
11. **Budget and compute.** About 1.9 H100-hours across all runs, about $8.85 at our ledger estimates (see
   `results/cost.json`). The Modal dashboard is authoritative for actual billing.
