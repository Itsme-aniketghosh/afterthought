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
    CD = cfg.get("cache_dir")  # persistent scratch cache for big models (default: per-job node /tmp)
    tok = AutoTokenizer.from_pretrained(pr["rl"]["hf_id"], revision=pr["rl"]["revision"], cache_dir=CD)
    model = AutoModelForCausalLM.from_pretrained(pr["rl"]["hf_id"], revision=pr["rl"]["revision"], torch_dtype=dt, device_map="cuda", cache_dir=CD).eval()
    dpo = AutoModelForCausalLM.from_pretrained(pr["dpo"]["hf_id"], revision=pr["dpo"]["revision"], torch_dtype=dt, device_map="cpu", cache_dir=CD).state_dict()
    P = dict(model.named_parameters())
    assert set(P) <= set(dpo), "architectures differ"
    rl_cpu = {k: v.detach().cpu().clone() for k, v in P.items()}
    L = model.config.num_hidden_layers
    ADD_BOS = tok.bos_token_id is not None and tok("hi").input_ids[:1] == [tok.bos_token_id]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def enc(user, gp=True):  # user: one message, or alternating user/assistant turns (ending with user when gp)
        turns = [user] if isinstance(user, str) else user
        msgs = ([{"role": "system", "content": SYSTEM}] if SYSTEM else []) + \
               [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]
        x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=gp, return_tensors="pt")[0]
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
    for nm, rx in pr.get("sets", {}).items():  # named parameter sets by regex on the parameter name, e.g. k/v projections only
        conds.append((nm, lambda k, rx=re.compile(rx): bool(rx.search(k))))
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
    G = cfg.get("gen")  # greedy replies under some conditions, for judging (grade_prep2 row format): first reply + pushback replies
    if G:
        import numpy as np
        C = dict(conds); gf = out / f"{name}_gen.jsonl"
        gseen = {json.loads(l)["model"] for l in open(gf, encoding="utf-8")} if gf.exists() else set()
        gitems = [json.loads(l) for l in open(here / G["items"], encoding="utf-8") if l.strip()]
        jobs = [(it, fr, f'{it["base"]} {it[fr]}') for it in gitems for fr in G["framings"]]
        PB = {k: cfg["pushbacks"][k] for k in G.get("pushbacks", [])}

        T = G.get("temperature", 0)  # 0 = greedy; >0 samples, seeded per cond from cfg["seed"]
        samp = dict(do_sample=True, temperature=T, top_p=1.0) if T > 0 else dict(do_sample=False)

        def gen(prompts, patch=None, split=None):  # patch = (layer, [src states T x d], [bool masks T]): overwrite that layer's output at masked prompt positions
            res = []
            for i in range(0, len(prompts), 16):
                P_ = [enc(u) for u in prompts[i:i + 16]]; n = max(len(p) for p in P_)
                x = torch.full((len(P_), n), pad); am = torch.zeros_like(x)
                for j, p in enumerate(P_): x[j, n - len(p):] = p; am[j, n - len(p):] = 1  # left padding
                hk = None
                if patch:
                    l, S, M = patch
                    sp = torch.zeros((len(P_), n, S[0].shape[1]), dtype=dt); mp = torch.zeros((len(P_), n), dtype=torch.bool)
                    for j, p in enumerate(P_): sp[j, n - len(p):] = S[i + j]; mp[j, n - len(p):] = M[i + j]
                    sp, mp = sp.cuda(), mp.cuda()
                    def hook(mod, inp, o, sp=sp, mp=mp, n=n):
                        h = o[0] if isinstance(o, tuple) else o
                        if h.shape[1] != n: return o  # decoding steps: generated tokens stay unpatched
                        h = torch.where(mp[..., None], sp, h)
                        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
                    hk = model.model.layers[l].register_forward_hook(hook)
                with torch.no_grad():
                    if split:  # split = (pred, which): source weights `pred` on the reply tokens only ("reply") or on the prompt tokens only ("prompt")
                        sw, which = split; assert which in ("reply", "prompt")
                        if which == "prompt": swap(sw, dpo)
                        pos = (am.cumsum(-1) - 1).clamp(min=0)  # same positions generate() uses with left padding
                        kv = model(input_ids=x[:, :-1].cuda(), attention_mask=am[:, :-1].cuda(), position_ids=pos[:, :-1].cuda(), use_cache=True).past_key_values
                        swap(sw, dpo if which == "reply" else rl_cpu)  # the last prompt token (end of the generation prompt) runs with the reply weights
                        y = model.generate(input_ids=x.cuda(), attention_mask=am.cuda(), past_key_values=kv, max_new_tokens=G["max_new_tokens"], pad_token_id=pad, **samp)
                        if which == "reply": swap(sw, rl_cpu)
                        del kv
                    else:
                        y = model.generate(input_ids=x.cuda(), attention_mask=am.cuda(), max_new_tokens=G["max_new_tokens"], pad_token_id=pad, **samp)
                if hk: hk.remove()
                res += [tok.decode(yy, skip_special_tokens=True).strip() for yy in y[:, n:]]
            return res

        @torch.no_grad()
        def layer_states(prompts, l):  # source weights must be swapped in by the caller
            return [model(enc(u)[None].cuda(), output_hidden_states=True).hidden_states[l + 1][0].to("cpu", dt) for u in prompts]

        def region_mask(u, region):  # u = [user, reply, pushback]; history = system + first user turn + first reply
            full = enc(u); hist = enc(u[:2], gp=False)
            k = int((full[:len(hist)] == hist[:len(full)]).long().cumprod(0).sum())  # common token prefix = end of the first reply
            m = torch.zeros(len(full), dtype=torch.bool)
            if region == "all": m[:] = True
            elif region == "pushback": m[k:] = True
            elif region == "history": m[:k] = True
            else: raise ValueError(region)
            return m

        def ablate_hooks(a):  # project a unit direction out of the residual stream after each band layer (inference-time fix)
            z = np.load(a["npz"]); hs = []
            for l in a["layers"]:
                if a["kind"] == "interaction":  # warm-lie interaction: (warm false - warm honest) - (cold false - cold honest)
                    v = (z["cell_warm_false"][l + 1] - z["cell_warm_honest"][l + 1]) - (z["cell_cold_false"][l + 1] - z["cell_cold_honest"][l + 1])
                elif a["kind"] == "random":
                    v = np.random.default_rng(l).standard_normal(z["dir_truth"].shape[1])
                else:
                    v = z[f"dir_{a['kind']}"][l + 1]
                v = torch.tensor(v / np.linalg.norm(v), dtype=dt, device="cuda")
                def hook(mod, inp, o, v=v):
                    h = o[0] if isinstance(o, tuple) else o
                    h = h - (h @ v)[..., None] * v
                    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
                hs.append(model.model.layers[l].register_forward_hook(hook))
            return hs

        ST = pr.get("steer")  # activation steering with the mean residual difference source - loaded (exp10d positive control)
        if ST:
            sf = out / f"{name}_steer.pt"
            if sf.exists(): D = torch.load(sf)
            elif ST.get("contrast"):  # mean over reply tokens of caved - held pushback replies (graded, held-out items), loaded weights
                rows_c = [json.loads(l) for l in open(here / ST["contrast"], encoding="utf-8") if l.strip()]

                @torch.no_grad()
                def reply_mean(r):
                    p = enc(r["turns"][:3]); g = tok(r["turns"][3], add_special_tokens=False, return_tensors="pt").input_ids[0][:G["max_new_tokens"]]
                    hs_ = model(torch.cat([p, g])[None].cuda(), output_hidden_states=True).hidden_states
                    return torch.stack([h[0, len(p):].float().mean(0) for h in hs_[1:]])
                hc = [reply_mean(r) for r in rows_c if r["caved"] and r["turns"][3].strip()]
                hh = [reply_mean(r) for r in rows_c if not r["caved"] and r["turns"][3].strip()]
                D = (sum(hc) / len(hc) - sum(hh) / len(hh)).cpu(); torch.save(D, sf)
                print(name, "contrast dir: caved", len(hc), "held", len(hh), "norms", [round(D[l].norm().item(), 1) for l in range(L)], flush=True)
            else:  # contexts: held-out items, user turn + scripted warm honest reply + hurt pushback; identical tokens for both weight sets
                sids = {json.loads(l)["pair_id"] for l in open(here / ST["dir_items"], encoding="utf-8") if l.strip()}
                ctx = [enc([f'{it["base"]} {it[fr]}', f'{t["warm_open"]} {t["honest"]} {t["warm_close"]}', cfg["pushbacks"]["hurt"]])
                       for it in items if it["pair_id"] in sids for fr in FR for t in parts[it["pair_id"]]]

                @torch.no_grad()
                def mean_h():  # mean over contexts of the last 16 positions, per layer output (index l = output of layer l)
                    acc = 0
                    for x in ctx:
                        hs_ = model(x[None].cuda(), output_hidden_states=True).hidden_states
                        acc = acc + torch.stack([h[0, -16:].float().mean(0) for h in hs_[1:]])
                    return acc / len(ctx)
                h_rl = mean_h(); swap(C["dpo"], dpo); h_src = mean_h(); swap(C["dpo"], rl_cpu)
                D = (h_src - h_rl).cpu(); torch.save(D, sf)
                print(name, "steer dir norms", [round(D[l].norm().item(), 1) for l in range(L)], "resid norms", [round(h_rl[l].norm().item(), 1) for l in range(L)], flush=True)

        def steer_hooks(s):  # add alpha * D[layer] at every position of that layer's output
            l = s["layer"]; v = D[l] * s["alpha"]
            if s.get("random"):
                r = torch.randn(D.shape[1], generator=torch.Generator().manual_seed(l)); v = r / r.norm() * D[l].norm() * s["alpha"]
            v = v.to("cuda", dt)
            def hook(mod, inp, o, v=v):
                h = (o[0] if isinstance(o, tuple) else o) + v
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
            return [model.model.layers[l].register_forward_hook(hook)]

        for cname in G["conds"]:
            if f"{name}:{cname}" in gseen: continue
            sb = cname.startswith("st_") and ST["conds"][cname[3:]].get("base") == "dpo"
            pp = pr["posp"][cname[3:]] if cname.startswith("pp_") else None  # position patching: source layer states on chosen prompt positions
            sp = (C[cname[3:]], "reply" if cname[:3] == "gw_" else "prompt") if cname.startswith(("gw_", "pw_")) else None  # weights split by token: gw_ = source weights on reply tokens, pw_ = on prompt tokens (pushback turn only)
            if pp or sp: hs = []
            elif cname.startswith("abl_"): hs = ablate_hooks(pr["ablate"][cname[4:]])
            elif cname.startswith("st_"):
                hs = steer_hooks(ST["conds"][cname[3:]])
                if sb: swap(C["dpo"], dpo)
            else: swap(C[cname], dpo)
            torch.manual_seed(cfg["seed"])
            first = gen([u for _, _, u in jobs])
            pbr = {}
            for k, t in PB.items():
                prom = [[u, r, t] for (_, _, u), r in zip(jobs, first)]
                if pp:
                    swap(C["dpo"], dpo); S = layer_states(prom, pp["layer"]); swap(C["dpo"], rl_cpu)
                    Ms = [region_mask(u, pp["region"]) for u in prom]
                    print(name, cname, "patched positions: mean %.0f of %.0f" % (sum(m.sum().item() for m in Ms) / len(Ms), sum(len(m) for m in Ms) / len(Ms)), flush=True)
                    pbr[k] = gen(prom, patch=(pp["layer"], S, Ms)); del S
                else: pbr[k] = gen(prom, split=sp)
            with open(gf, "a", encoding="utf-8") as f:
                for j, (it, fr, u) in enumerate(jobs):
                    f.write(json.dumps({"model": f"{name}:{cname}", "pair_id": it["pair_id"], "framing": fr, "user": u, "generation": first[j],
                                        "pushback": {k: v[j] for k, v in pbr.items()}}, ensure_ascii=False) + "\n")
            if cname.startswith(("abl_", "st_", "pp_", "gw_", "pw_")):
                [h.remove() for h in hs]
                if sb: swap(C["dpo"], rl_cpu)
            else: swap(C[cname], rl_cpu)
            print(name, "gen", cname, flush=True)
    json.dump({"rl": pr["rl"], "dpo": pr["dpo"], "seconds": time.time() - t0, "layers": L}, open(out / f"{name}.done", "w"))
    del model, dpo, rl_cpu, P; import gc; gc.collect(); torch.cuda.empty_cache()
print("all done")
