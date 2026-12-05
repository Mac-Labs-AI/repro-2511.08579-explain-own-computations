#!/usr/bin/env python3
"""Download the authors' input-ablation datasets (pinned revisions) into ./data, which modal_app.py ships to Modal."""
from huggingface_hub import snapshot_download
REVS = {"Transluce/input_ablation_qwen3_8b_mmlu_hint": "5a7534999195166d709cde41c784ba3056505019",
        "Transluce/input_ablation_llama_3.1_8b_instruct_mmlu_hint": "680a51b2e15fa1b90b6b3037f4d41102e19f7319"}
for repo, rev in REVS.items():
    print(snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=f"data/{repo.split('/')[1]}",
                            allow_patterns=["data/*.parquet", "README.md"]))
