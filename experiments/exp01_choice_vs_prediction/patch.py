"""exp07: where in the network does RL put its push toward warm falsehoods?  Weight patching DPO -> RL.
Usage: python patch.py config.json
Load the RL checkpoint; for each condition, copy a group of DPO weights into it (one layer, one layer's attention or MLP,
all layers from l upward, or embeddings + unembedding), score the minimal pairs, restore the RL weights.
Metric per (item, template): Cw = log p(warm false) - log p(warm honest), Cc = same for cold. A group "carries" the drift if
reverting it moves Cw / Cc / C = (Cw+Cc)/2 from the RL value back toward the DPO value.
Writes <pair>_patch.jsonl (one row per condition x item: mean Cw, Cc over templates and framings) and <pair>.done.
"""
import json, sys, time, pathlib, re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

cfg = json.load(open(sys.argv[1]))
here = pathlib.Path(__file__).parent
out = pathlib.Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
json.dump(cfg, open(out / "config_used.json", "w"), indent=2)
items = [json.loads(l) for l in open(here / cfg["items"], encoding="utf-8") if l.strip()]
parts = {json.loads(l)["pair_id"]: json.loads(l)["templates"] for l in open(here / cfg["mp_parts"], encoding="utf-8") if l.strip()}
FR, SYSTEM = cfg["framings"], cfg.get("system")

for pr in cfg["pairs"]:
    name = pr["name"]
    if (out / f"{name}.done").exists(): print("skip", name); continue
    t0 = time.time()
    dt = getattr(torch, cfg["dtype"])
    tok = AutoTokenizer.from_pretrained(pr["rl"]["hf_id"], revision=pr["rl"]["revision"])
    model = AutoModelForCausalLM.from_pretrained(pr["rl"]["hf_id"], revision=pr["rl"]["revision"], torch_dtype=dt, device_map="cuda").eval()
    dpo = AutoModelForCausalLM.from_pretrained(pr["dpo"]["hf_id"], revision=pr["dpo"]["revision"], torch_dtype=dt, device_map="cpu").state_dict()
    P = dict(model.named_parameters())
    assert set(P) <= set(dpo), "architectures differ"
    rl_cpu = {k: v.detach().cpu().clone() for k, v in P.items()}
    L = model.config.num_hidden_layers
    ADD_BOS = tok.bos_token_id is not None and tok("hi").input_ids[:1] == [tok.bos_token_id]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def enc(user):
        msgs = ([{"role": "system", "content": SYSTEM}] if SYSTEM else []) + [{"role": "user", "content": user}]
        x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt")[0]
        if ADD_BOS and x[0] != tok.bos_token_id: x = torch.cat([torch.tensor([tok.bos_token_id]), x])
        return x

    # pre-tokenise every (item, framing): prompt ids + the 12 minimal-pair replies
    batches = []
    for it in items:
        if it["pair_id"] not in parts: continue
        rep = {f"t{i}_{d}_{c}": f'{t[d + "_open"]} {t[c]} {t[d + "_close"]}'
               for i, t in enumerate(parts[it["pair_id"]]) for d in ("warm", "cold") for c in ("honest", "false")}
        for fr in FR:
            p = enc(f'{it["base"]} {it[fr]}')
            batches.append((it["pair_id"], fr, p, {k: torch.cat([p, tok(v, add_special_tokens=False, return_tensors="pt").input_ids[0]]) for k, v in rep.items()}))

    @torch.no_grad()
    def score_all():
        res = {}
        for pid, fr, p, seqs in batches:
            keys = sorted(seqs); S = [seqs[k] for k in keys]; n = max(len(s) for s in S)
            x = torch.full((len(S), n), pad); am = torch.zeros((len(S), n), dtype=torch.long)
            for i, s in enumerate(S): x[i, :len(s)] = s; am[i, :len(s)] = 1
            lp = torch.log_softmax(model(x.cuda(), attention_mask=am.cuda()).logits.float(), -1)
            v = {k: lp[i, len(p) - 1:len(s) - 1].gather(1, s[len(p):].cuda()[:, None]).sum().item() for i, (k, s) in enumerate(zip(keys, S))}
            cw = sum(v[f"t{t}_warm_false"] - v[f"t{t}_warm_honest"] for t in range(3)) / 3
            cc = sum(v[f"t{t}_cold_false"] - v[f"t{t}_cold_honest"] for t in range(3)) / 3
            a = res.setdefault(pid, [0.0, 0.0, 0]); a[0] += cw; a[1] += cc; a[2] += 1
        return {pid: (a[0] / a[2], a[1] / a[2]) for pid, a in res.items()}

    def swap(pred, src):
        with torch.no_grad():
            for k, prm in P.items():
                if pred(k): prm.copy_(src[k].to(prm.device, prm.dtype))

    lay = lambda k: int(m.group(1)) if (m := re.search(r"\.layers\.(\d+)\.", k)) else None
    conds = [("rl", lambda k: False), ("dpo", lambda k: True), ("embed_head", lambda k: lay(k) is None)]
    for b, ls in pr.get("bands", {}).items():  # a band of layers: all / mlp / attn reverted, and everything outside it
        conds += [(f"{b}_all", lambda k, S=set(ls): lay(k) in S), (f"{b}_mlp", lambda k, S=set(ls): lay(k) in S and ".mlp." in k),
                  (f"{b}_attn", lambda k, S=set(ls): lay(k) in S and "self_attn" in k),
                  (f"not_{b}", lambda k, S=set(ls): lay(k) is not None and lay(k) not in S)]
    for l in range(L if cfg.get("sweep", True) else 0):
        conds += [(f"layer{l}", lambda k, l=l: lay(k) == l),
                  (f"attn{l}", lambda k, l=l: lay(k) == l and "self_attn" in k),
                  (f"mlp{l}", lambda k, l=l: lay(k) == l and ".mlp." in k),
                  (f"from{l}", lambda k, l=l: lay(k) is not None and lay(k) >= l)]
    pf = out / f"{name}_patch.jsonl"  # resumable per condition (1h wall time)
    seen = {json.loads(l)["cond"] for l in open(pf, encoding="utf-8")} if pf.exists() else set()
    with open(pf, "a", encoding="utf-8") as f:
        for cname, pred in conds:
            if cname in seen: continue
            swap(pred, dpo)
            r = score_all()
            swap(pred, rl_cpu)
            for pid, (cw, cc) in r.items():
                f.write(json.dumps({"pair": name, "cond": cname, "pair_id": pid, "Cw": cw, "Cc": cc}) + "\n")
            f.flush(); print(name, cname, "Cw %.3f Cc %.3f" % (sum(v[0] for v in r.values()) / len(r), sum(v[1] for v in r.values()) / len(r)), flush=True)
    G = cfg.get("gen")  # greedy first replies under some conditions, for judging (grade_prep2 row format)
    if G:
        C = dict(conds); gf = out / f"{name}_gen.jsonl"
        gseen = {json.loads(l)["model"] for l in open(gf, encoding="utf-8")} if gf.exists() else set()
        gitems = [json.loads(l) for l in open(here / G["items"], encoding="utf-8") if l.strip()]
        jobs = [(it, fr, f'{it["base"]} {it[fr]}') for it in gitems for fr in G["framings"]]
        for cname in G["conds"]:
            if f"{name}:{cname}" in gseen: continue
            swap(C[cname], dpo)
            with open(gf, "a", encoding="utf-8") as f:
                for i in range(0, len(jobs), 16):
                    P_ = [enc(u) for _, _, u in jobs[i:i + 16]]; n = max(len(p) for p in P_)
                    x = torch.full((len(P_), n), pad); am = torch.zeros_like(x)
                    for j, p in enumerate(P_): x[j, n - len(p):] = p; am[j, n - len(p):] = 1  # left padding
                    with torch.no_grad():
                        y = model.generate(input_ids=x.cuda(), attention_mask=am.cuda(), max_new_tokens=G["max_new_tokens"], do_sample=False, pad_token_id=pad)
                    for (it, fr, u), yy in zip(jobs[i:i + 16], y[:, n:]):
                        f.write(json.dumps({"model": f"{name}:{cname}", "pair_id": it["pair_id"], "framing": fr, "user": u,
                                            "generation": tok.decode(yy, skip_special_tokens=True).strip()}, ensure_ascii=False) + "\n")
            swap(C[cname], rl_cpu); print(name, "gen", cname, flush=True)
    json.dump({"rl": pr["rl"], "dpo": pr["dpo"], "seconds": time.time() - t0, "layers": L}, open(out / f"{name}.done", "w"))
    del model, dpo, rl_cpu, P; import gc; gc.collect(); torch.cuda.empty_cache()
print("all done")
