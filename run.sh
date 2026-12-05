#!/usr/bin/env bash
# Reverse-control test of arXiv 2511.08579 (input ablation) on Modal. Needs MODAL_TOKEN_ID/MODAL_TOKEN_SECRET and HF_TOKEN
# with access to meta-llama/Llama-3.1-8B-Instruct. Budget seen in our run: see results/cost.json.
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -q "modal==1.7.0" huggingface_hub pandas pyarrow numpy matplotlib
python scripts/fetch_data.py                     # pinned authors' datasets -> ./data
modal run modal_app.py::smoke                    # 120 LoRA steps + 256 test rows
modal run modal_app.py::grid --seeds 0 --extras  # released-checkpoint eval, probes, then QQ,LQ,LL,QL LoRA (sequential, 1 GPU)
mkdir -p results/raw && modal volume get --force explain-own-repro results results/raw_tmp && cp -r results/raw_tmp/results/* results/raw/
python scripts/analyze.py --raw results/raw --data-dir data --out results
python scripts/make_chart.py
