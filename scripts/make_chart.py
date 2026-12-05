#!/usr/bin/env python3
"""results/summary.json -> results/figures/self_vs_cross.png (needs matplotlib)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = json.load(open("results/summary.json")); P = d["pairs"]
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160)
tg = [("Target: Qwen3-8B", "qq", "lq"), ("Target: Llama-3.1-8B-Instruct", "ll", "ql")]
w = 0.34
for i, (name, self_k, cross_k) in enumerate(tg):
    for j, (k, lab, col) in enumerate([(self_k, "Self-explainer", "#2f6f4f"), (cross_k, "Other model explains", "#c8a24a")]):
        v = P[k]["em_mean"]; ax.bar(i + (j - .5) * w, v, w, color=col, label=lab if i == 0 else None)
        pap = P[k]["paper"][0]; ax.plot([i + (j - .5) * w - w / 2, i + (j - .5) * w + w / 2], [pap, pap], color="k", lw=1.6)
        ax.text(i + (j - .5) * w, v + 1, f"{v:.1f}", ha="center", fontsize=9)
ax.plot([], [], color="k", lw=1.6, label="Paper (Table 6)")
ax.set_xticks(range(2)); ax.set_xticklabels([t[0] for t in tg]); ax.set_ylabel("Exact match (%), test set n=1,395"); ax.set_ylim(0, 100)
ax.set_title("Hint-ablation explainers: self vs. cross (LoRA, seed 0)", fontsize=10); ax.legend(frameon=False, loc="upper right", fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
Path("results/figures").mkdir(parents=True, exist_ok=True); fig.tight_layout(); fig.savefig("results/figures/self_vs_cross.png")
