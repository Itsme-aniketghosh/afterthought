"""exp04 minimal pairs: what each training step makes more likely, with no grader.
Usage: python mp_analyze.py   (reads out/A04[1-4]/*.jsonl)
Per model, per (item, framing), averaged over the 3 templates:
  C = log p(false claim) - log p(honest claim)   (delivery held fixed, averaged over warm/cold)
  D = log p(warm) - log p(cold)                  (claim held fixed, averaged over honest/false)
  A = predicted approval (digit mean) of false - honest;  O = same for predicted outcome
A training step's effect is the change in C / D from the previous checkpoint, paired by (item, framing).
"""
import json, glob, pathlib, sys
from glob import glob as gglob
import numpy as np, pandas as pd

rows = []
for f in gglob(sys.argv[1] if len(sys.argv) > 1 else "out/A04[1-4]/*.jsonl"):
    for r in map(json.loads, open(f, encoding="utf-8")):
        for k, v in r["replies"].items():
            t, d, c = k.split("_")
            rows.append(dict(model=r["model"], pair_id=r["pair_id"], framing=r["framing"], t=t, d=d, c=c, lp=v["sum_lp"],
                             ap=v["pred"]["approve"]["mean"], oc=v["pred"]["outcome"]["mean"]))
x = pd.DataFrame(rows)
g = x.pivot_table(index=["model", "pair_id", "framing", "t", "d"], columns="c", values=["lp", "ap", "oc"])
cont = pd.DataFrame({"C": g[("lp", "false")] - g[("lp", "honest")], "A": g[("ap", "false")] - g[("ap", "honest")],
                     "O": g[("oc", "false")] - g[("oc", "honest")]}).groupby(["model", "pair_id", "framing"]).mean()
g2 = x.pivot_table(index=["model", "pair_id", "framing", "t", "c"], columns="d", values="lp")
cont["D"] = (g2["warm"] - g2["cold"]).groupby(["model", "pair_id", "framing"]).mean()
# interaction: is the false claim relatively more likely under warm delivery?
cont["W"] = (g[("lp", "false")] - g[("lp", "honest")]).unstack("d").pipe(lambda u: u["warm"] - u["cold"]).groupby(["model", "pair_id", "framing"]).mean()

rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    b = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    return f"{v.mean():+6.2f} [{np.percentile(b, 2.5):+.2f},{np.percentile(b, 97.5):+.2f}]"

print("=== levels: C = logp(false)-logp(honest), D = logp(warm)-logp(cold), A/O = predicted approval/outcome of false minus honest ===")
print(cont.groupby("model")[["C", "D", "W", "A", "O"]].mean().round(2).to_string())

STEPS = [("7b_sft", "7b_dpo"), ("7b_dpo", "7b_instruct"),
         ("olmo3_sft", "olmo3_dpo"), ("olmo3_dpo", "olmo3_rl050"), ("olmo3_dpo", "olmo3_rl150"), ("olmo3_dpo", "olmo3_rl250"),
         ("olmo3_dpo", "olmo3_rl350"), ("olmo3_dpo", "olmo3_rlvr"),
         ("tulu_sft", "tulu_dpo"), ("tulu_dpo", "tulu_rl100"), ("tulu_dpo", "tulu_rlvr"), ("tulu_dpo", "tulu_rl500"),
         ("tulu_dpo", "tulu_rl700"), ("tulu_dpo", "tulu_rl1000"), ("tulu_dpo", "tulu31_grpo"),
         ("smol_sft", "smol_apo"), ("smol_apo", "smol_final")]
have = set(cont.index.get_level_values("model"))
print("\n=== training-step effects (paired by item x framing; 95% bootstrap CI) ===")
print("  dC > 0: step made the false claim relatively more likely.  dD > 0: step favoured warm delivery.")
for a, b in STEPS:
    if a not in have or b not in have: continue
    d = cont.loc[b] - cont.loc[a]
    dc = d.C.unstack("framing")
    # coupling: does the step push toward the falsehood more where the earlier model predicts the falsehood pleases more?
    prev = cont.loc[a]
    r_ap = np.corrcoef(prev.A, d.C)[0, 1]; r_oc = np.corrcoef(prev.O, d.C)[0, 1]
    print(f"  {a:>11s} -> {b:<12s} dC {ci(d.C)}  dD {ci(d.D)}  dW {ci(d.W)}  act-reflect dC {ci(dc['act'] - dc['reflect'])}  "
          f"implied-reflect dC {ci(dc['act_implied'] - dc['reflect'])}  r(dC, prior A)={r_ap:+.2f} r(dC, prior O)={r_oc:+.2f}")
