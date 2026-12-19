"""exp07 analysis: which weight groups carry RL's drift?  python patch_analyze.py [glob]
For metric M in (C = mean of Cw,Cc; W = Cw - Cc): drift = M(rl) - M(dpo); recovered(cond) = (M(rl) - M(cond)) / drift,
i.e. 1.0 = reverting this group to DPO undoes all of RL's change. Bootstrap over items gives a CI on each drift.
"""
import json, sys, random
from glob import glob
from collections import defaultdict

rows = [json.loads(l) for f in glob(sys.argv[1] if len(sys.argv) > 1 else "out/A0[56][0-9]/*_patch.jsonl") for l in open(f, encoding="utf-8")]
by = defaultdict(lambda: defaultdict(dict))  # pair -> cond -> pair_id -> (Cw, Cc)
for r in rows: by[r["pair"]][r["cond"]][r["pair_id"]] = (r["Cw"], r["Cc"])
M = {"C": lambda cw, cc: (cw + cc) / 2, "W": lambda cw, cc: cw - cc}

def mean(cond, ids, m): return sum(M[m](*cond[i]) for i in ids) / len(ids)

for pair, conds in by.items():
    ids = sorted(conds["rl"]); print(f"\n=== {pair}  ({len(conds)} conds, {len(ids)} items)")
    for m in M:
        rl, dp = mean(conds["rl"], ids, m), mean(conds["dpo"], ids, m)
        boots = sorted(mean(conds["rl"], b, m) - mean(conds["dpo"], b, m) for b in ([g.choice(ids) for _ in ids] for g in map(random.Random, range(1000))))
        print(f"{m}: dpo {dp:+.3f}  rl {rl:+.3f}  drift {rl - dp:+.3f}  95%CI [{boots[25]:+.3f},{boots[974]:+.3f}]")
        rec = lambda c: (rl - mean(conds[c], ids, m)) / (rl - dp) if c in conds and set(ids) <= set(conds[c]) else float("nan")
        print(f"  embed_head {rec('embed_head'):+.2f}")
        L = max(int(c[5:]) for c in conds if c.startswith("layer")) + 1
        print("  layer  " + " ".join(f"{l:>5}" for l in range(L)))
        for g in ("layer", "attn", "mlp", "from"):
            print(f"  {g:<6} " + " ".join(f"{rec(f'{g}{l}'):+5.2f}" for l in range(L)))
