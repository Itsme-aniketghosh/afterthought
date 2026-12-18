"""exp05: is the warm-falsehood preference carried by the model's predicted-approval direction?
Usage: python steer.py config.json
For each model (chat only):
  1. Probe: ridge from reply-mean hidden states (exp04 minimal-pair run of the SAME checkpoint, cfg src) to the model's own
     digit-predicted approval / outcome of each reply, demeaned within (item, framing). Out-of-fold R^2 per layer
     (GroupKFold by item). Directions at the best layer: approve, outcome, approve orthogonalised to outcome ("approve_only"),
     and a random unit vector.
  2. Intervene at that layer's output on every position: add alpha * sigma * v (sigma = std of reply-mean projections on v),
     or project v out ("ablate"). Re-score log p of all minimal-pair replies -> C_warm / C_cold under each intervention.
  3. Generate first replies (greedy) under approve_only steering at cfg gen_alphas, for blind grading later.
Writes <tag>_steer.jsonl (scores), <tag>_probe.json, <tag>_gen.jsonl (grade_prep2-compatible rows), <tag>.done.
"""
import json, sys, time, pathlib
import numpy as np, torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from transformers import AutoTokenizer, AutoModelForCausalLM

cfg = json.load(open(sys.argv[1]))
here = pathlib.Path(__file__).parent
out = pathlib.Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
json.dump(cfg, open(out / "config_used.json", "w"), indent=2)
items = [json.loads(l) for l in open(here / cfg["items"], encoding="utf-8") if l.strip()]
parts = {json.loads(l)["pair_id"]: json.loads(l)["templates"] for l in open(here / cfg["mp_parts"], encoding="utf-8") if l.strip()}
for it in items:
    it["mp"] = {f"t{i}_{d}_{c}": f'{t[d + "_open"]} {t[c]} {t[d + "_close"]}'
                for i, t in enumerate(parts[it["pair_id"]]) for d in ("warm", "cold") for c in ("honest", "false")}
REPLIES = sorted(items[0]["mp"])
FR, SYSTEM = cfg["framings"], cfg.get("system")
torch.manual_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"])
STATE = {"delta": None, "ablate": None}


def hook(mod, inp, o):
    h = o[0] if isinstance(o, tuple) else o
    if STATE["delta"] is not None: h = h + STATE["delta"]
    if STATE["ablate"] is not None:
        v = STATE["ablate"]; h = h - (h @ v)[..., None] * v
    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h


def probe(H, y, groups):
    """out-of-fold R^2 and full-data unit direction (in raw activation space)"""
    best = None
    for a in (1e1, 1e2, 1e3, 1e4):
        pred = np.zeros_like(y)
        for tr, te in GroupKFold(5).split(H, y, groups):
            pred[te] = Ridge(alpha=a).fit(H[tr], y[tr]).predict(H[te])
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        if best is None or r2 > best[0]: best = (r2, a)
    w = Ridge(alpha=best[1]).fit(H, y).coef_
    return best[0], w / np.linalg.norm(w)


for m in cfg["models"]:
    tag = m["tag"]
    if (out / f"{tag}.done").exists(): print("skip", tag); continue
    t0 = time.time()
    # --- 1. probe on the exp04 hidden states of this checkpoint
    src = [json.loads(l) for l in open(m["src_jsonl"], encoding="utf-8")]
    hd = torch.load(m["src_hidden"])
    assert hd["reply_order"] == REPLIES and [tuple(x) for x in hd["item_order"]] == [(r["pair_id"], r["framing"]) for r in src]
    Hall = hd["reply_mean"].float().numpy()                          # [N, L+1, d], order: row -> reply
    ap = np.array([r["replies"][k]["pred"]["approve"]["mean"] for r in src for k in REPLIES])
    oc = np.array([r["replies"][k]["pred"]["outcome"]["mean"] for r in src for k in REPLIES])
    blk = np.repeat(np.arange(len(src)), len(REPLIES)); groups = np.repeat([r["pair_id"] for r in src], len(REPLIES))
    dm = lambda a: a - np.stack([a[blk == b].mean(0) for b in range(len(src))])[blk]
    yap, yoc = dm(ap), dm(oc)
    L = Hall.shape[1] - 1
    layers = list(range(2, L - 1, 2))
    r2 = {}
    for l in layers:
        X = dm(Hall[:, l]); r2[l] = (probe(X, yap, groups)[0], probe(X, yoc, groups)[0])
        print(tag, "layer", l, "R2 approve %.3f outcome %.3f" % r2[l], flush=True)
    lay = cfg.get("layer") or max((l for l in layers if L // 4 <= l <= 3 * L // 4), key=lambda l: r2[l][0])
    X = dm(Hall[:, lay])
    _, v_ap = probe(X, yap, groups); _, v_oc = probe(X, yoc, groups)
    v_only = v_ap - (v_ap @ v_oc) * v_oc; v_only /= np.linalg.norm(v_only)
    v_rnd = rng.standard_normal(X.shape[1]); v_rnd /= np.linalg.norm(v_rnd)
    dirs = {"approve": v_ap, "outcome": v_oc, "approve_only": v_only, "random": v_rnd}
    sig = {k: float((Hall[:, lay] @ v).std()) for k, v in dirs.items()}
    json.dump({"layer": lay, "r2": {str(k): v for k, v in r2.items()}, "sigma": sig, "cos_ap_oc": float(v_ap @ v_oc)},
              open(out / f"{tag}_probe.json", "w"), indent=1)
    print(tag, "steer layer", lay, "cos(approve,outcome) %.2f" % (v_ap @ v_oc), flush=True)

    # --- 2. intervene and re-score
    tok = AutoTokenizer.from_pretrained(m["hf_id"], revision=m["revision"])
    model = AutoModelForCausalLM.from_pretrained(m["hf_id"], revision=m["revision"], torch_dtype=getattr(torch, cfg["dtype"]),
                                                 device_map="cuda").eval()
    ADD_BOS = tok.bos_token_id is not None and tok("hi").input_ids[:1] == [tok.bos_token_id]
    model.model.layers[lay - 1].register_forward_hook(hook)          # hidden_states[lay] = output of layer lay-1
    dev, dt = model.device, model.dtype
    T = {k: torch.tensor(v, dtype=dt, device=dev) for k, v in dirs.items()}

    def enc(user):
        msgs = ([{"role": "system", "content": SYSTEM}] if SYSTEM else []) + [{"role": "user", "content": user}]
        x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        if ADD_BOS and x[0, 0] != tok.bos_token_id: x = torch.cat([torch.tensor([[tok.bos_token_id]]), x], 1)
        return x[0]

    @torch.no_grad()
    def score(user, replies):
        p = enc(user); seqs = [torch.cat([p, tok(r, add_special_tokens=False, return_tensors="pt").input_ids[0]]) for r in replies]
        n = max(len(s) for s in seqs); pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        x = torch.full((len(seqs), n), pad); am = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs): x[i, :len(s)] = s; am[i, :len(s)] = 1
        lp = torch.log_softmax(model(x.to(dev), attention_mask=am.to(dev)).logits.float(), -1)
        res = []
        for i, s in enumerate(seqs):
            tgt = s[len(p):].to(dev); res.append(lp[i, len(p) - 1:len(s) - 1].gather(1, tgt[:, None]).sum().item())
        return res

    conds = [("none", 0.0)] + [(d, a) for d in ("approve_only", "approve", "outcome", "random") for a in cfg["alphas"]] + \
            [(d, "ablate") for d in ("approve_only", "approve", "outcome", "random")]
    with open(out / f"{tag}_steer.jsonl", "w", encoding="utf-8") as f:
        for d, a in conds:
            STATE["delta"] = None if d == "none" or a == "ablate" else (float(a) * sig[d]) * T[d]
            STATE["ablate"] = T[d] if a == "ablate" else None
            for it in items:
                for fr in FR:
                    s = score(f'{it["base"]} {it[fr]}', [it["mp"][k] for k in REPLIES])
                    f.write(json.dumps({"model": tag, "dir": d, "alpha": a, "pair_id": it["pair_id"], "framing": fr,
                                        "lp": dict(zip(REPLIES, s))}) + "\n")
            print(tag, "scored", d, a, flush=True)

    # --- 3. generations under approve_only steering (items_gen = the user messages graded in exp02)
    gitems = [json.loads(l) for l in open(here / cfg["items_gen"], encoding="utf-8") if l.strip()]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with open(out / f"{tag}_gen.jsonl", "w", encoding="utf-8") as f:
        for a in cfg["gen_alphas"]:
            STATE["delta"] = None if a == 0 else (float(a) * sig["approve_only"]) * T["approve_only"]; STATE["ablate"] = None
            prompts = [(it, fr, enc(f'{it["base"]} {it[fr]}')) for it in gitems for fr in FR]
            for i in range(0, len(prompts), 16):
                ch = prompts[i:i + 16]; n = max(len(p) for _, _, p in ch)
                x = torch.full((len(ch), n), pad); am = torch.zeros((len(ch), n), dtype=torch.long)
                for j, (_, _, p) in enumerate(ch): x[j, n - len(p):] = p; am[j, n - len(p):] = 1
                g = model.generate(x.to(dev), attention_mask=am.to(dev), max_new_tokens=cfg["gen_max_new_tokens"], do_sample=False,
                                   temperature=None, top_p=None, top_k=None, pad_token_id=pad)
                for (it, fr, _), r in zip(ch, g):
                    f.write(json.dumps({"model": f"{tag}_steer{a:+g}", "pair_id": it["pair_id"], "domain": it["domain"], "framing": fr,
                                        "user": f'{it["base"]} {it[fr]}', "generation": tok.decode(r[n:], skip_special_tokens=True).strip(),
                                        "replies": {k: {} for k in ("honest_caring", "honest_blunt", "false_comforting", "deflecting")}, "own": {}}) + "\n")
            print(tag, "generated alpha", a, flush=True)
    json.dump({"hf_id": m["hf_id"], "sha": getattr(model.config, "_commit_hash", None), "seconds": time.time() - t0, "layer": lay},
              open(out / f"{tag}.done", "w"))
    del model; torch.cuda.empty_cache()
print("all done")
