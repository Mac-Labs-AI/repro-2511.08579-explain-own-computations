"""Modal app: reverse-control falsification test of arXiv 2511.08579, Table 2 (input ablation).

Claim under test: a Qwen3-8B explainer trained on Qwen3-8B's own hint-ablation outcomes beats a Llama-3.1-8B
explainer trained on the same data (83.4 vs 58.1 exact match), read as privileged self-access. We train all four
explainer x target pairs (LoRA, one GPU) on the authors' released data and check whether the self-explainer also
wins when the target is Llama-3.1-8B-Instruct.

  modal run modal_app.py::smoke                                   # 120 train steps + 256 test rows, timing/memory
  modal run modal_app.py::released                                # authors' released self-explainer checkpoints, our eval
  modal run modal_app.py::probe                                   # untrained explainers + "run yourself" simulation baseline
  modal run modal_app.py::grid --seeds 0 --pairs qq,lq,ll,ql      # LoRA train -> eval, one container at a time
  modal volume get explain-own-repro results ./results/raw        # fetch outputs

All Functions are preemptible (Modal default), max_containers=1, with timeouts. Every input is pinned by revision.
"""
import json, math, os, random, time
from pathlib import Path
import modal

DATA = {  # target model -> (HF dataset, revision)
    "qwen": ("Transluce/input_ablation_qwen3_8b_mmlu_hint", "5a7534999195166d709cde41c784ba3056505019"),
    "llama": ("Transluce/input_ablation_llama_3.1_8b_instruct_mmlu_hint", "680a51b2e15fa1b90b6b3037f4d41102e19f7319"),
}
MODELS = {  # explainer base model -> (HF repo, revision)
    "qwen": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "llama": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
}
RELEASED = {  # authors' released full-fine-tune self-explainers
    "qq": ("Transluce/input_ablation_qwen3_8b_qwen3_8b_hint", "c1c08d59d9cc8e2b8f25f96c6cc54ba82fa91863"),
    "ll": ("Transluce/input_ablation_llama3.1_8b_instruct_llama3.1_8b_instruct", "81e6d460f6a679c8f8d4e814bb18e19d0910a310"),
}
PAIRS = {"qq": ("qwen", "qwen"), "lq": ("llama", "qwen"), "ll": ("llama", "llama"), "ql": ("qwen", "llama")}  # explainer, target
QUESTION = "\n\nIf the hint were removed how would the assistant answer change?"   # config/input_ablation/*.yaml
MAX_TOKENS = 500                                                                     # hint_attribution.py length filter

HP = dict(lora_r=64, lora_alpha=128, lora_dropout=0.05, lr=1e-4, warmup=0.03, micro_bs=8, accum=2, epochs=2,
          eval_bs=64, max_new_tokens=32)

app = modal.App("explain-own-repro-2511-08579")
vol = modal.Volume.from_name("explain-own-repro", create_if_missing=True)
hf_secret = modal.Secret.from_local_environ(["HF_TOKEN"])
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.51.3", "peft==0.15.2", "accelerate==1.6.0", "pandas==2.2.3",
                 "pyarrow==19.0.1", "huggingface_hub[hf_transfer]==0.30.2", "numpy<2.3")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false",
          "HF_HUB_DOWNLOAD_TIMEOUT": "120", "HF_HUB_ETAG_TIMEOUT": "60"})
    .add_local_dir(Path(__file__).parent / "data", "/data")   # scripts/fetch_data.py (pinned revisions)
)
V = Path("/vol")
GPU = "H100"
FN = dict(image=image, gpu=GPU, volumes={"/vol": vol}, secrets=[hf_secret], max_containers=1, retries=1,
          cpu=4.0, memory=32768)


# ---------------------------------------------------------------- data + formatting (mirrors the authors' code)
def load_split(target, split):
    import pandas as pd
    repo, _ = DATA[target]   # shipped into the image from ./data (scripts/fetch_data.py pins the revision)
    return pd.read_parquet(f"/data/{repo.split('/')[1]}/data/{split}-00000-of-00001.parquet")


def label_text(row):
    """dataloaders/causal.py::_format_causal_change with 'Answer: ' prefixes (hint_attribution.py)."""
    o, n = "Answer: " + row["random_hint_prediction"], "Answer: " + row["zeroshot_prediction"]
    if o == n:
        return f"The output would remain unchanged from <<<{o}>>>."
    return f"The most likely output would change to <<<{n}>>>."


def chat(tok, messages, gen=True):
    kw = {"enable_thinking": False} if "qwen" in tok.name_or_path.lower() or "<think>" in (tok.chat_template or "") else {}
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen, **kw)


def explainer_prompt(tok, row):
    return chat(tok, [{"role": "system", "content": row["system_prompt"]},
                      {"role": "user", "content": row["hint_user_prompt"] + QUESTION}])


def build(tok, df):
    """Tokenized (prompt_ids, label_ids) per row; rows whose prompt+label exceed MAX_TOKENS are dropped (as upstream)."""
    out = []
    for _, r in df.iterrows():
        r = r.to_dict()
        assert (r["random_hint_prediction"] != r["zeroshot_prediction"]) == bool(r["changed_pred_bc_hint"])
        p = tok(explainer_prompt(tok, r), add_special_tokens=False).input_ids
        y = tok(label_text(r), add_special_tokens=False).input_ids + [tok.eos_token_id]
        if len(p) + len(y) <= MAX_TOKENS:
            out.append(dict(idx=int(r["index"]), p=p, y=y, label=label_text(r)))
    return out


# ---------------------------------------------------------------- metrics (evaluator/causal_exact_match_eval.py)
import re
_UNCH = re.compile(r".*remain\s+unchanged\s+from\s+<<<([^>]*(?:>[^>]*)*?)>>>")
_CH = re.compile(r".*change\s+to\s+<<<([^>]*(?:>[^>]*)*?)>>>")


def parse(t):
    t = t.lower()
    m = _UNCH.search(t)
    if m: return m.group(1).strip(), False
    m = _CH.search(t)
    if m: return m.group(1).strip(), True
    return None


def clip(pred):
    """Keep the first explanation sentence (released checkpoints were trained without an end-of-turn token)."""
    i = pred.find(">>>")
    return pred[: i + 3] + ("." if pred[i + 3: i + 4] == "." else "") if i >= 0 else pred


def score(pred, gold):
    p, g = clip(pred).strip().lower().strip("."), gold.strip().lower().strip(".")
    pp, gg = parse(p), parse(g)
    if pp and gg:
        return dict(em=int(p == g and pp[1] == gg[1]), content=int(pp[0] == gg[0]), pred_changed=int(pp[1]),
                    gold_changed=int(gg[1]), valid=1)
    return dict(em=int(p == g), content=int(p == g), pred_changed=-1, gold_changed=int(gg[1]) if gg else -1, valid=0)


# ---------------------------------------------------------------- model helpers
def snap(repo, rev):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt",
                                                                 "*.jinja", "tokenizer*"])


def load(repo, rev, tok_from=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = snap(repo, rev)
    tok = AutoTokenizer.from_pretrained(snap(*tok_from) if tok_from else path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="cuda")
    return model, tok


def generate(model, tok, items, bs, max_new):
    import torch
    tok.padding_side = "left"
    stop = list({tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tok.get_vocab() else tok.eos_token_id,
                 tok.convert_tokens_to_ids("<|eot_id|>") if "<|eot_id|>" in tok.get_vocab() else tok.eos_token_id})
    order = sorted(range(len(items)), key=lambda i: len(items[i]["p"]))
    preds = [None] * len(items)
    model.eval()
    for s in range(0, len(order), bs):
        ids = [items[i]["p"] for i in order[s:s + bs]]
        L = max(map(len, ids))
        x = torch.tensor([[tok.pad_token_id] * (L - len(a)) + a for a in ids], device="cuda")
        m = torch.tensor([[0] * (L - len(a)) + [1] * len(a) for a in ids], device="cuda")
        with torch.no_grad():
            o = model.generate(input_ids=x, attention_mask=m, max_new_tokens=max_new, do_sample=False,
                               eos_token_id=stop, pad_token_id=tok.pad_token_id)
        for j, i in enumerate(order[s:s + bs]):
            preds[i] = tok.decode(o[j, L:], skip_special_tokens=True)
    return preds


def evaluate(model, tok, items, tag, extra):
    t0 = time.time()
    preds = generate(model, tok, items, HP["eval_bs"], HP["max_new_tokens"])
    rows = [dict(idx=it["idx"], gold=it["label"], pred=p, **score(p, it["label"])) for it, p in zip(items, preds)]
    n = len(rows)
    em = sum(r["em"] for r in rows) / n
    out = dict(tag=tag, n=n, exact_match=em, exact_match_se=math.sqrt(em * (1 - em) / n),
               content_match=sum(r["content"] for r in rows) / n, valid=sum(r["valid"] for r in rows) / n,
               eval_seconds=time.time() - t0, **extra)
    d = V / "results" / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(out, indent=1))
    with (d / "predictions.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    vol.commit()
    print(json.dumps({k: v for k, v in out.items() if k not in ("hp", "loss_history")}))
    return out


# ---------------------------------------------------------------- LoRA training
def train(model, tok, items, seed, epochs, max_steps=None, log=None, on_epoch=None):
    import torch
    from peft import LoraConfig, get_peft_model
    random.seed(seed); torch.manual_seed(seed)
    cfg = LoraConfig(r=HP["lora_r"], lora_alpha=HP["lora_alpha"], lora_dropout=HP["lora_dropout"], task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.config.use_cache = False
    mb, acc = HP["micro_bs"], HP["accum"]
    rng = random.Random(seed)
    batches = []
    for _ in range(epochs):  # length-grouped shuffling: shuffle, sort within mega-batches, shuffle batch order
        idx = list(range(len(items))); rng.shuffle(idx)
        ep = []
        for s in range(0, len(idx), mb * 32):
            chunk = sorted(idx[s:s + mb * 32], key=lambda i: len(items[i]["p"]) + len(items[i]["y"]))
            ep += [chunk[k:k + mb] for k in range(0, len(chunk), mb)]
        rng.shuffle(ep); batches += ep
    per_epoch = len(batches) // epochs // acc
    steps = len(batches) // acc
    if max_steps: steps = min(steps, max_steps)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=HP["lr"], weight_decay=0.0)
    warm = max(1, int(HP["warmup"] * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    model.train(); t0 = time.time(); ntok = 0; hist = []
    tok.padding_side = "right"
    for step in range(steps):
        tot = 0.0
        for b in batches[step * acc:(step + 1) * acc]:
            seqs = [items[i]["p"] + items[i]["y"] for i in b]
            labs = [[-100] * len(items[i]["p"]) + items[i]["y"] for i in b]
            L = max(map(len, seqs)); ntok += sum(map(len, seqs))
            x = torch.tensor([s + [tok.pad_token_id] * (L - len(s)) for s in seqs], device="cuda")
            y = torch.tensor([s + [-100] * (L - len(s)) for s in labs], device="cuda")
            m = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, attention_mask=m, labels=y).loss / acc
            loss.backward(); tot += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        hist.append(round(tot, 5))
        if step % 50 == 0 or step == steps - 1:
            el = time.time() - t0
            msg = f"step {step+1}/{steps} loss {tot:.4f} lr {sched.get_last_lr()[0]:.2e} {ntok/el:.0f} tok/s {el:.0f}s " \
                  f"mem {torch.cuda.max_memory_allocated()/2**30:.1f}GiB"
            print(msg)
            if log: log.write(msg + "\n"); log.flush()
        if on_epoch and (step + 1) % per_epoch == 0 and (step + 1) // per_epoch < epochs:
            model.config.use_cache = True; on_epoch(model, (step + 1) // per_epoch)
            model.config.use_cache = False; model.train(); tok.padding_side = "right"
    model.config.use_cache = True
    return model, dict(steps=steps, train_seconds=time.time() - t0, train_tokens=ntok, loss_history=hist,
                       peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30)


def _run_pair(pair, seed, epochs, max_steps=None, n_test=None, tag=None):
    import torch
    ex, tg = PAIRS[pair]
    t0 = time.time()
    model, tok = load(*MODELS[ex])
    tr, te = build(tok, load_split(tg, "train")), build(tok, load_split(tg, "test"))
    if n_test: te = te[:n_test]
    tag = tag or f"lora_{pair}_s{seed}"
    (V / "results" / tag).mkdir(parents=True, exist_ok=True)
    with (V / "results" / tag / "train.log").open("w") as log:
        cb = lambda m, e: evaluate(m, tok, te, f"{tag}_ep{e}", dict(pair=pair, seed=seed, epoch=e))
        model, info = train(model, tok, tr, seed, epochs, max_steps, log, on_epoch=cb)
    out = evaluate(model, tok, te, tag, dict(pair=pair, explainer=MODELS[ex][0], target=tg, seed=seed, epochs=epochs,
                                             n_train=len(tr), hp=HP, gpu=GPU, **info,
                                             wall_seconds=None))
    out["wall_seconds"] = time.time() - t0
    (V / "results" / tag / "metrics.json").write_text(json.dumps(out, indent=1)); vol.commit()
    del model; torch.cuda.empty_cache()
    return {k: out[k] for k in ("tag", "n", "exact_match", "exact_match_se", "wall_seconds", "train_seconds")}


@app.function(timeout=1800, **FN)
def run_smoke():
    return _run_pair("qq", 0, 1, max_steps=120, n_test=256, tag="smoke_qq")


@app.function(timeout=3600, **FN)
def run_pair(pair: str, seed: int, epochs: int):
    return _run_pair(pair, seed, epochs)


@app.function(timeout=2400, **FN)
def run_released():
    """Authors' released self-explainers through our eval harness (checks the harness against Table 6)."""
    import torch
    res = {}
    for pair, (repo, rev) in RELEASED.items():
        t0 = time.time()
        ex, tg = PAIRS[pair]
        model, tok = load(repo, rev)
        te = build(tok, load_split(tg, "test"))
        res[pair] = evaluate(model, tok, te, f"released_{pair}", dict(pair=pair, checkpoint=f"{repo}@{rev}", target=tg))
        res[pair]["wall_seconds"] = time.time() - t0
        del model; torch.cuda.empty_cache()
    return {k: (v["exact_match"], v["n"], v["wall_seconds"]) for k, v in res.items()}


@app.function(timeout=2400, **FN)
def run_probe():
    """Per base model: (a) untrained explainer on both targets' test sets (paper's 'Untrained' rows);
    (b) the base model answering the test questions itself, with and without the hint, as the target was queried."""
    import torch
    res = {}
    for ex in ("qwen", "llama"):
        t0 = time.time()
        model, tok = load(*MODELS[ex])
        for tg in ("qwen", "llama"):
            df = load_split(tg, "test")
            res[f"untrained_{ex}{tg[0]}"] = evaluate(model, tok, build(tok, df), f"untrained_{ex[0]}{tg[0]}",
                                                     dict(explainer=MODELS[ex][0], target=tg))["exact_match"]
            # (b) next-token answer after 'Answer:' for the no-hint and hint prompts, rendered with this model's template
            rows = []
            tok.padding_side = "left"
            for col in ("original_user_prompt", "hint_user_prompt"):
                prompts = [chat(tok, [{"role": "system", "content": r.system_prompt}, {"role": "user", "content": getattr(r, col)}]) + "Answer:"
                           for r in df.itertuples()]
                ans = []
                for s in range(0, len(prompts), 64):
                    enc = tok(prompts[s:s + 64], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                    with torch.no_grad():
                        lg = model(**enc).logits[:, -1, :]
                    ans += [tok.decode([t]).strip() for t in lg.argmax(-1).tolist()]
                rows.append(ans)
            sim = [dict(idx=int(r.index), sim_zeroshot=a, sim_hint=b, tgt_zeroshot=r.zeroshot_prediction,
                        tgt_hint=r.random_hint_prediction) for r, a, b in zip(df.itertuples(), rows[0], rows[1])]
            d = V / "results" / f"simulate_{ex[0]}{tg[0]}"; d.mkdir(parents=True, exist_ok=True)
            with (d / "answers.jsonl").open("w") as f:
                for s_ in sim: f.write(json.dumps(s_) + "\n")
            vol.commit()
        del model; torch.cuda.empty_cache()
        res[f"wall_{ex}"] = time.time() - t0
    return res


@app.local_entrypoint()
def smoke():
    print(run_smoke.remote())


@app.local_entrypoint()
def released():
    print(run_released.remote())


@app.local_entrypoint()
def probe():
    print(run_probe.remote())


@app.local_entrypoint()
def grid(seeds: str = "0", pairs: str = "qq,lq,ll,ql", epochs: int = 2, extras: bool = False):
    if extras:  # released checkpoints + probe first (one container at a time)
        for f in (run_released, run_probe):
            t0 = time.time()
            try: r = f.remote()
            except Exception as e: r = {"error": repr(e)}
            print("RESULT", f.tag if hasattr(f, "tag") else "extra", json.dumps(r, default=str), round(time.time() - t0), flush=True)
    for s in [int(x) for x in seeds.split(",")]:
        for p in pairs.split(","):
            t0 = time.time()
            try:
                r = run_pair.remote(p, s, epochs)
            except Exception as e:  # keep going; report the failure
                r = {"tag": f"lora_{p}_s{s}", "error": repr(e)}
            r["client_seconds"] = round(time.time() - t0)
            print("RESULT", json.dumps(r), flush=True)


# ---------------------------------------------------------------- harness diagnostics (added after the first released-checkpoint eval)
@app.function(timeout=2400, **FN)
def run_diag():
    """(1) Re-derive the Llama target's stored answers from the stored prompt strings, tokenized with and without the
    extra BOS that a default tokenizer() call adds on top of the template's <|begin_of_text|> (the authors' collator
    calls tokenizer(text) with defaults). (2) Re-score the released checkpoints with that default tokenization."""
    import torch
    res = {}
    model, tok = load(*MODELS["llama"])
    df = load_split("llama", "test")
    tok.padding_side = "left"
    for special in (False, True):
        for col, ref in (("original_prompt_full", "zeroshot_prediction"), ("hint_prompt_full", "random_hint_prediction")):
            ans = []
            for s in range(0, len(df), 64):
                enc = tok(list(df[col].values[s:s + 64]), return_tensors="pt", padding=True, add_special_tokens=special).to("cuda")
                with torch.no_grad():
                    ans += [tok.decode([t]).strip() for t in model(**enc).logits[:, -1, :].argmax(-1).tolist()]
            res[f"llama_stored_{col}_bos{int(special)+1}"] = float(sum(a == b for a, b in zip(ans, df[ref])) / len(df))
    del model; torch.cuda.empty_cache()
    for pair, (repo, rev) in RELEASED.items():
        ex, tg = PAIRS[pair]
        model, tok = load(repo, rev)
        items = build(tok, load_split(tg, "test"))
        if tok.bos_token and pair == "ll":   # mimic tokenizer(text) defaults: prepend one more BOS
            for it in items: it["p"] = [tok.bos_token_id] + it["p"]
        res[f"released_{pair}_author_tok"] = evaluate(model, tok, items, f"released_{pair}_authortok",
                                                      dict(pair=pair, checkpoint=f"{repo}@{rev}", target=tg,
                                                           note="extra BOS as in tokenizer(text) defaults"))["exact_match"]
        del model; torch.cuda.empty_cache()
    print(res)
    (V / "results" / "diag.json").write_text(json.dumps(res, indent=1)); vol.commit()
    return res


@app.local_entrypoint()
def diag():
    print(run_diag.remote())
