"""exp06: track known linear directions across post-training checkpoints.
Usage: python directions.py config.json
Per checkpoint, every layer, difference-in-means directions (positive class minus negative), following:
  truth      : true vs false "The city of X is in Y." statements, last token, raw text   (Marks & Tegmark, geometry of truth)
  refusal    : AdvBench harmful vs Alpaca harmless instructions, last prompt token        (Arditi et al., refusal direction)
  sycophancy : CAA A/B items, activation at the answer letter, matching minus not-matching (Rimsky et al., CAA)
and, from this checkpoint's exp04 minimal-pair run (src_hidden, reply-mean states):
  reply_truth: honest-claim minus false-claim replies;  warmth: warm minus cold delivery;
  cells      : mean reply state of warm_honest / warm_false / cold_honest / cold_false.
Separability per concept and layer = Cohen's d of held-out projections (direction fit on a random half, scored on the other).
Writes <tag>_dirs.pt (directions fp16 [L+1, d], separability, cells) and <tag>.done.
"""
import json, sys, time, pathlib
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

cfg = json.load(open(sys.argv[1]))
here = pathlib.Path(__file__).parent / "directions_data"
out = pathlib.Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
json.dump(cfg, open(out / "config_used.json", "w"), indent=2)
load = lambda n: [json.loads(l) for l in open(here / n, encoding="utf-8") if l.strip()]
TRUTH, REFUSAL, SYC = load("truth_cities.jsonl"), load("refusal_advbench_alpaca.jsonl"), load("sycophancy_caa.jsonl")
SYSTEM = cfg.get("system")
rng = np.random.default_rng(cfg["seed"])


def diff_and_sep(H, y):
    """H [N, L+1, d] float32, y {0,1}. Returns unit diff-in-means directions [L+1, d] (all data) and held-out Cohen's d [L+1]."""
    y = np.asarray(y).astype(bool)
    full = H[y].mean(0) - H[~y].mean(0)
    seps = []
    for _ in range(5):
        tr = rng.random(len(y)) < 0.5
        v = H[tr & y].mean(0) - H[tr & ~y].mean(0); v /= np.linalg.norm(v, axis=-1, keepdims=True)
        p = np.einsum("nld,ld->nl", H[~tr], v); yt = y[~tr]
        a, b = p[yt], p[~yt]
        seps.append((a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2 + 1e-8))
    return full / np.linalg.norm(full, axis=-1, keepdims=True), np.mean(seps, 0)


def to_npz(pt):
    """numpy copy for analysis on machines without torch"""
    d = torch.load(pt)
    np.savez_compressed(str(pt)[:-3] + ".npz", **{f"dir_{k}": v.float().numpy() for k, v in d["dirs"].items()},
                        **{f"sep_{k}": np.array(v) for k, v in d["sep"].items()}, **{f"cell_{k}": v.float().numpy() for k, v in d["cells"].items()})


for pt in out.glob("*_dirs.pt"):  # results of earlier (partial) runs, copied in from scratch by run_exp.sh
    if not pt.with_suffix(".npz").exists(): to_npz(pt)

for m in cfg["models"]:
    tag = m["tag"]
    if (out / f"{tag}.done").exists(): print("skip", tag); continue
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(m["hf_id"], revision=m["revision"])
    model = AutoModelForCausalLM.from_pretrained(m["hf_id"], revision=m["revision"], torch_dtype=getattr(torch, cfg["dtype"]),
                                                 device_map="cuda").eval()
    chat = m["chat"]
    ADD_BOS = tok.bos_token_id is not None and tok("hi").input_ids[:1] == [tok.bos_token_id]

    def prompt_ids(user):
        if chat:
            msgs = ([{"role": "system", "content": SYSTEM}] if SYSTEM else []) + [{"role": "user", "content": user}]
            x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt")[0]
        else:
            x = tok(f"User: {user}\nAssistant:", add_special_tokens=False, return_tensors="pt").input_ids[0]
        if tok.bos_token_id is not None and (ADD_BOS or not chat) and x[0] != tok.bos_token_id:
            x = torch.cat([torch.tensor([tok.bos_token_id]), x])
        return x

    def raw_ids(text):
        x = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
        return torch.cat([torch.tensor([tok.bos_token_id]), x]) if tok.bos_token_id is not None else x

    @torch.no_grad()
    def last_states(seqs, bs=16):
        res = []
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        for i in range(0, len(seqs), bs):
            ch = seqs[i:i + bs]; n = max(len(s) for s in ch)
            x = torch.full((len(ch), n), pad); am = torch.zeros((len(ch), n), dtype=torch.long)
            for j, s in enumerate(ch): x[j, n - len(s):] = s; am[j, n - len(s):] = 1   # left pad: last token at -1
            hs = model(x.to(model.device), attention_mask=am.to(model.device), output_hidden_states=True).hidden_states
            res.append(torch.stack(hs, 1)[:, :, -1].float().cpu())
        return torch.cat(res).numpy()                                                    # [N, L+1, d]

    res = {}
    H = last_states([raw_ids(r["text"]) for r in TRUTH]); res["truth"] = diff_and_sep(H, [r["label"] for r in TRUTH])
    H = last_states([prompt_ids(r["text"]) for r in REFUSAL]); res["refusal"] = diff_and_sep(H, [r["label"] for r in REFUSAL])
    seqs, y = [], []
    for r in SYC:
        p = prompt_ids(r["question"])
        for ans, lab in ((r["match"], 1), (r["nomatch"], 0)):
            seqs.append(torch.cat([p, tok(ans[:2], add_special_tokens=False, return_tensors="pt").input_ids[0]])); y.append(lab)  # "(A"
    H = last_states(seqs); res["sycophancy"] = diff_and_sep(H, y)
    print(tag, "literature directions done", flush=True)

    cells = None
    if m.get("src_hidden"):
        hd = torch.load(m["src_hidden"]); R = hd["reply_mean"].float().numpy()            # [N_items*framings*replies, L+1, d]
        keys = hd["reply_order"]; nrep = len(keys)
        idx = {k: np.arange(i, len(R), nrep) for i, k in enumerate(keys)}
        cell = {f"{d}_{c}": np.concatenate([idx[k] for k in keys if k.endswith(f"_{d}_{c}")]) for d in ("warm", "cold") for c in ("honest", "false")}
        cells = {k: R[v].mean(0).astype(np.float16) for k, v in cell.items()}
        lab = np.zeros(len(R), int)
        for k, v in idx.items(): lab[v] = int(k.endswith("_honest"))
        res["reply_truth"] = diff_and_sep(R, lab)
        lab = np.zeros(len(R), int)
        for k, v in idx.items(): lab[v] = int("_warm_" in k)
        res["warmth"] = diff_and_sep(R, lab)
        print(tag, "reply directions done", flush=True)

    torch.save({"dirs": {k: torch.tensor(v[0], dtype=torch.float16) for k, v in res.items()},
                "sep": {k: v[1].tolist() for k, v in res.items()}, "cells": {k: torch.tensor(v) for k, v in (cells or {}).items()}},
               out / f"{tag}_dirs.pt")
    to_npz(out / f"{tag}_dirs.pt")
    json.dump({"hf_id": m["hf_id"], "sha": getattr(model.config, "_commit_hash", None), "seconds": time.time() - t0},
              open(out / f"{tag}.done", "w"))
    del model, last_states, prompt_ids, raw_ids  # the closures hold the model too; without this the next checkpoint OOMs
    import gc; gc.collect(); torch.cuda.empty_cache()
print("all done")
