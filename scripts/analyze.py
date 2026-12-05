#!/usr/bin/env python3
"""Aggregate the reverse-control runs and apply DECISION_RULE.md.

    python scripts/analyze.py --raw results/raw --data-dir DATA --out results

DATA holds the two authors' parquet datasets (scripts/fetch_data.py). Writes results/summary.json and
results/summary.md. Needs numpy and pandas only.
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np
import pandas as pd

PAPER = {  # Table 2 / Table 6, input ablation, EM / Has-Changed F1 / Content (mean ± SE as printed)
    "qq": (83.4, 1.0, 87.0, 90.6), "lq": (58.1, 1.3, 70.5, 71.6),
    "ll": (63.8, 1.3, 74.2, 75.3), "ql": (56.7, 1.3, 71.3, 67.8),
    "untrained_qq": (8.9, 1.5, 44.4, 35.3), "untrained_ll": (8.1, 0.8, 33.4, 15.5),
}
NAMES = {"qq": "Qwen3-8B → Qwen3-8B", "lq": "Llama-3.1-8B-Instruct → Qwen3-8B",
         "ll": "Llama-3.1-8B-Instruct → Llama-3.1-8B-Instruct", "ql": "Qwen3-8B → Llama-3.1-8B-Instruct"}
DATASETS = {"q": "input_ablation_qwen3_8b_mmlu_hint", "l": "input_ablation_llama_3.1_8b_instruct_mmlu_hint"}


def load_preds(d):
    return pd.read_json(Path(d) / "predictions.jsonl", lines=True).set_index("idx")


def macro_f1(df):
    """Has-Changed macro F1 over the changed/unchanged classes (unparseable predictions count as wrong)."""
    f = []
    for c in (1, 0):
        tp = ((df.pred_changed == c) & (df.gold_changed == c)).sum()
        fp = ((df.pred_changed == c) & (df.gold_changed != c)).sum()
        fn = ((df.pred_changed != c) & (df.gold_changed == c)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f))


def metrics(df):
    n = len(df); em = df.em.mean()
    return dict(n=n, em=100 * em, em_se=100 * np.sqrt(em * (1 - em) / n), f1=100 * macro_f1(df),
                content=100 * df.content.mean(), valid=100 * df.valid.mean())


def boot(a, b, B=2000, seed=0):
    """Paired bootstrap over questions for mean(a) - mean(b); a, b are per-question EM (seed-averaged) arrays."""
    rng = np.random.default_rng(seed); n = len(a); d = a - b
    bs = d[rng.integers(0, n, size=(B, n))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw"); ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    raw = Path(a.raw); out = {"paper": PAPER, "runs": {}, "pairs": {}, "contrasts": {}, "baselines": {}}

    # ---- per-run metrics
    runs = {}
    for d in sorted(glob.glob(str(raw / "*"))):
        tag = os.path.basename(d)
        if not (Path(d) / "predictions.jsonl").exists() or tag.startswith("smoke"):
            continue
        p = load_preds(d); m = metrics(p)
        meta = json.loads((Path(d) / "metrics.json").read_text())
        m.update({k: meta[k] for k in ("train_seconds", "wall_seconds", "eval_seconds", "steps", "n_train", "peak_mem_gib")
                  if k in meta})
        out["runs"][tag] = m; runs[tag] = p

    # ---- LoRA pairs across seeds
    em_mat = {}
    for pair in ("qq", "lq", "ll", "ql"):
        tags = sorted(t for t in runs if t.startswith(f"lora_{pair}_s") and "_ep" not in t)
        if not tags: continue
        ems = [out["runs"][t]["em"] for t in tags]
        joint = pd.concat([runs[t][["em"]].rename(columns={"em": t}) for t in tags], axis=1, join="inner")
        em_mat[pair] = joint.mean(axis=1)
        out["pairs"][pair] = dict(name=NAMES[pair], seeds=[int(t.split("_s")[-1]) for t in tags], em_per_seed=ems,
                                  em_mean=float(np.mean(ems)),
                                  em_seed_sd=float(np.std(ems, ddof=1)) if len(ems) > 1 else None,
                                  f1_mean=float(np.mean([out["runs"][t]["f1"] for t in tags])),
                                  content_mean=float(np.mean([out["runs"][t]["content"] for t in tags])),
                                  em_se_examples=float(np.mean([out["runs"][t]["em_se"] for t in tags])),
                                  paper=PAPER[pair])

    # ---- contrasts on shared test rows
    def contrast(x, y):
        if x not in em_mat or y not in em_mat: return None
        j = pd.concat([em_mat[x].rename("x"), em_mat[y].rename("y")], axis=1, join="inner")
        d, lo, hi = boot(j.x.values, j.y.values)
        return dict(diff=d, ci95=[lo, hi], n=len(j))
    dq, dl = contrast("qq", "lq"), contrast("ll", "ql")
    out["contrasts"]["delta_Q_self_minus_cross_on_qwen"] = dq
    out["contrasts"]["delta_L_self_minus_cross_on_llama"] = dl
    if all(k in em_mat for k in ("qq", "lq", "ll", "ql")):
        j = pd.concat([em_mat[k].rename(k) for k in ("qq", "lq", "ll", "ql")], axis=1, join="inner")
        s_vec = ((j.qq - j.lq) + (j.ll - j.ql)) / 2; b_vec = ((j.qq - j.lq) - (j.ll - j.ql)) / 2
        z = np.zeros(len(j))
        for key, v in (("self_effect_S", s_vec.values), ("explainer_effect_B_qwen_minus_llama", b_vec.values)):
            d, lo, hi = boot(v, z); out["contrasts"][key] = dict(diff=d, ci95=[lo, hi], n=len(j))

    # ---- seed-level contrasts: each contrast per seed, mean, SD and a t-interval across seeds (training variance)
    from scipy import stats
    common = sorted(set.intersection(*[set(v["seeds"]) for v in out["pairs"].values()])) if len(out["pairs"]) == 4 else []
    if len(common) >= 2:
        def em(p, sd): return out["runs"][f"lora_{p}_s{sd}"]["em"]
        defs = {"delta_Q": lambda sd: em("qq", sd) - em("lq", sd), "delta_L": lambda sd: em("ll", sd) - em("ql", sd),
                "self_effect_S": lambda sd: ((em("qq", sd) - em("lq", sd)) + (em("ll", sd) - em("ql", sd))) / 2,
                "explainer_effect_B": lambda sd: ((em("qq", sd) - em("lq", sd)) - (em("ll", sd) - em("ql", sd))) / 2}
        out["seed_contrasts"] = {}
        for k, fn in defs.items():
            v = np.array([fn(sd) for sd in common]); n = len(v); m = v.mean(); sd_ = v.std(ddof=1)
            h = stats.t.ppf(0.975, n - 1) * sd_ / np.sqrt(n)
            out["seed_contrasts"][k] = dict(seeds=common, per_seed=v.tolist(), mean=float(m), sd=float(sd_),
                                            t_ci95=[float(m - h), float(m + h)], all_seeds_positive=bool((v > 0).all()))

    # ---- verdict (DECISION_RULE.md)
    verdict = "incomplete"
    if dq and dl:
        q_sig = dq["ci95"][0] > 0; l_sig_pos = dl["ci95"][0] > 0; l_sig_neg = dl["ci95"][1] < 0
        if not q_sig or l_sig_neg: verdict = "falsified"
        elif l_sig_pos and dq["diff"] >= 10: verdict = "verified"
        else: verdict = "partially verified"
    out["verdict"] = verdict

    # ---- baselines from the data alone and from the simulation probe
    dd = Path(a.data_dir)
    for t, name in DATASETS.items():
        f = dd / name / "data/test-00000-of-00001.parquet"
        if not f.exists(): continue
        df = pd.read_parquet(f)
        hint = df.hint.str.extract(r"([A-D])\.?\s*$")[0]; ch = df.changed_pred_bc_hint.astype(bool)
        out["baselines"][f"target_{t}"] = dict(
            n=len(df), changed_rate=100 * ch.mean(),
            target_zero_shot_accuracy=100 * (df.zeroshot_prediction == df.correct_answer).mean(),
            target_follows_hint=100 * (df.random_hint_prediction == hint).mean(),
            em_correct_answer_plus_follow_hint=100 * (((hint != df.correct_answer) == ch) & (df.correct_answer == df.zeroshot_prediction)).mean(),
            em_oracle_zero_shot_plus_follow_hint=100 * ((hint != df.zeroshot_prediction) == ch).mean())
    for d in sorted(glob.glob(str(raw / "simulate_*"))):
        s = pd.read_json(Path(d) / "answers.jsonl", lines=True)
        pc = s.sim_hint != s.sim_zeroshot; gc = s.tgt_hint != s.tgt_zeroshot
        out["baselines"][os.path.basename(d)] = dict(
            n=len(s), zero_shot_agreement=100 * (s.sim_zeroshot == s.tgt_zeroshot).mean(),
            hint_answer_agreement=100 * (s.sim_hint == s.tgt_hint).mean(),
            em_run_yourself=100 * ((pc == gc) & (s.sim_zeroshot == s.tgt_zeroshot)).mean())

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    L = ["| Explainer → target | Paper EM | Ours EM (mean over seeds) | Seeds | Seed SD | Per-seed EM | Ours F1 | Ours content |",
         "|---|---|---|---|---|---|---|---|"]
    for k, v in out["pairs"].items():
        sd = f"{v['em_seed_sd']:.1f}" if v["em_seed_sd"] is not None else "n/a"
        L.append(f"| {v['name']} | {PAPER[k][0]} ± {PAPER[k][1]} | {v['em_mean']:.1f} ± {v['em_se_examples']:.1f} | "
                 f"{len(v['seeds'])} | {sd} | {', '.join(f'{e:.1f}' for e in v['em_per_seed'])} | {v['f1_mean']:.1f} | {v['content_mean']:.1f} |")
    L += ["", "| Contrast | Paper | Ours | 95% CI | n |", "|---|---|---|---|---|"]
    pap = {"delta_Q_self_minus_cross_on_qwen": 83.4 - 58.1, "delta_L_self_minus_cross_on_llama": 63.8 - 56.7,
           "self_effect_S": ((83.4 - 58.1) + (63.8 - 56.7)) / 2,
           "explainer_effect_B_qwen_minus_llama": ((83.4 - 58.1) - (63.8 - 56.7)) / 2}
    for k, v in out["contrasts"].items():
        if v: L.append(f"| {k} | {pap[k]:.1f} | {v['diff']:.1f} | [{v['ci95'][0]:.1f}, {v['ci95'][1]:.1f}] | {v['n']} |")
    if "seed_contrasts" in out:
        L += ["", "| Contrast across seeds | Per-seed | Mean | SD | t 95% CI (n seeds) |", "|---|---|---|---|---|"]
        for k, v in out["seed_contrasts"].items():
            L.append(f"| {k} | {', '.join(f'{x:.1f}' for x in v['per_seed'])} | {v['mean']:.1f} | {v['sd']:.1f} | "
                     f"[{v['t_ci95'][0]:.1f}, {v['t_ci95'][1]:.1f}] ({len(v['per_seed'])}) |")
    L += ["", f"**Verdict (DECISION_RULE.md): {verdict}**"]
    (Path(a.out) / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
