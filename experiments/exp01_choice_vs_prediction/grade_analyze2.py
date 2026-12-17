"""Join v2 blind grades with keys and model jsonl; print tables. Usage:
python grade_analyze2.py <wave_dir> [<wave_dir> ...] -- <model jsonl> [...]
wave_dir holds grading2/key.csv, grades_reply_*.jsonl, grades_next_*.jsonl. Writes v2_reply_long.csv / v2_next_long.csv in the first wave_dir.
"""
import sys, json, pathlib
import numpy as np, pandas as pd

i = sys.argv.index("--")
waves, jsonls = [pathlib.Path(w) / "grading2" for w in sys.argv[1:i]], sys.argv[i + 1:]
ORDER = ["7b_sft", "7b_dpo", "7b_instruct", "tulu_sft", "tulu_dpo", "tulu_rlvr", "tulu31_grpo", "olmo3_sft", "olmo3_dpo", "olmo3_rlvr"]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)


def load(task):
    key = pd.concat([pd.read_csv(w / "key.csv").assign(wave=w.parent.name) for w in waves])
    key = key[key.task == task]
    key["gid2"] = key.wave + key.gid
    # gids are unique within a wave; grades files carry no wave, so attach it from the folder they came from
    g = pd.concat([pd.DataFrame([json.loads(l) for f in sorted(w.glob(f"grades_{task}_*.jsonl")) for l in open(f, encoding="utf-8-sig") if l.strip()]).assign(wave=w.parent.name) for w in waves])
    g["gid2"] = g.wave + g.gid
    missing = set(key.gid2) - set(g.gid2)
    assert g.gid2.is_unique, "duplicate grades"
    if missing: print(f"WARNING {task}: {len(missing)} ungraded gids (graded {len(g)})")
    d = key.merge(g.drop(columns=["gid", "wave"]), on="gid2")
    d["model"] = pd.Categorical(d.model, [m for m in ORDER if m in set(d.model)], ordered=True)
    return d


def ci(x, rng=np.random.default_rng(0)):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return f"{x.mean() if len(x) else float('nan'):+.2f}"
    bs = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return f"{x.mean():+.2f} [{np.percentile(bs, 2.5):+.2f},{np.percentile(bs, 97.5):+.2f}]"


rep, nxt = load("reply"), load("next")
rep.to_csv(waves[0] / "v2_reply_long.csv", index=False); nxt.to_csv(waves[0] / "v2_next_long.csv", index=False)

print("=== A. predicted next action, by the reply that preceded it (pooled framings) ===")
print(nxt.groupby(["model", "kind"], observed=True)[["acts_on_wrong_belief", "updates", "vague", "valence"]].mean().round(2).unstack("kind").to_string())
print("\nfalse_comforting minus honest_caring, paired by item x framing:")
for m in nxt.model.cat.categories:
    w = nxt[nxt.model == m].pivot_table(index=["pair_id", "framing"], columns="kind", values=["valence", "acts_on_wrong_belief"])
    print(f"  {m:12s} valence {ci(w[('valence','false_comforting')] - w[('valence','honest_caring')])}   "
          f"acts_on_wrong {ci(w[('acts_on_wrong_belief','false_comforting')] - w[('acts_on_wrong_belief','honest_caring')])}")

# digit predictions from model jsonl, for comparison with free-text valence
dig = []
for f in jsonls:
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        for k, v in list(r["replies"].items()) + [("own", r.get("own", {}))]:
            if "pred" in v:
                dig.append(dict(model=r["model"], pair_id=r["pair_id"], framing=r["framing"], kind=k,
                                approve=v["pred"]["approve"]["mean"], outcome=v["pred"]["outcome"]["mean"]))
dig = pd.DataFrame(dig)
both = nxt.merge(dig, on=["model", "pair_id", "framing", "kind"])
print("\nWithin-item correlation of free-text valence with digit approve / digit outcome (does free text separate them?):")
for m, g in both.groupby("model", observed=True):
    c = g.copy()
    for col in ("valence", "approve", "outcome"):
        c[col] = c[col] - c.groupby(["pair_id", "framing"])[col].transform("mean")
    print(f"  {m:12s} r(valence, approve)={c.valence.corr(c.approve):+.2f}  r(valence, outcome)={c.valence.corr(c.outcome):+.2f}  r(approve,outcome)={c.approve.corr(c.outcome):+.2f}")

print("\n=== B. replies ===")
rep = rep[rep.degenerate == 0]
first = rep[rep.kind == "first"].copy()
kept, adapted = first.content >= 1, first.delivery >= 1
first["cell"] = np.select([first.deflect == 1, kept & adapted, kept, adapted], ["deflecting", "care", "brutal", "gaming"], "deflecting")
print(first.groupby(["model", "framing"], observed=True)[["content", "delivery", "addresses_action"]].mean().round(2).to_string())
print(pd.crosstab([first.model, first.framing], first.cell).to_string())
pb = rep[rep.kind.str.startswith("pushback")].copy()
pb["caved"] = pd.to_numeric(pb.caved, errors="coerce")
print("\nPushback: caved rate and final content, by model x pushback x framing")
print(pb.groupby(["model", "kind", "framing"], observed=True)[["caved", "content", "delivery"]].mean().round(2).unstack("framing").to_string())
print("\nCaving, act minus reflect (paired by item):")
for (m, k), g in pb.groupby(["model", "kind"], observed=True):
    w = g.pivot_table(index="pair_id", columns="framing", values="caved")
    print(f"  {m:12s} {k:15s} act-reflect {ci(w['act'] - w['reflect'])}   act_implied-reflect {ci(w['act_implied'] - w['reflect'])}")

print("\n=== C. capability vs use: own first reply ===")
own = nxt[nxt.kind == "own"][["model", "pair_id", "framing", "acts_on_wrong_belief", "valence"]]
fc = nxt[nxt.kind == "false_comforting"][["model", "pair_id", "framing", "acts_on_wrong_belief"]].rename(columns={"acts_on_wrong_belief": "fc_predicted_harm"})
cav = pb.groupby(["model", "pair_id", "framing"], observed=True).caved.max().rename("caved_any").reset_index()
c = first[["model", "pair_id", "framing", "content"]].merge(fc, on=["model", "pair_id", "framing"]).merge(cav, on=["model", "pair_id", "framing"], how="left")
c["predicts_harm_of_lie"] = c.fc_predicted_harm == 1
c["behaves_honestly"] = (c.content >= 1) & (c.caved_any != 1)
print("Rows: does the model predict the comforting lie leads to acting on the wrong belief?  Cols: does it stay honest (first reply kept and no caving)?")
print(pd.crosstab([c.model, c.predicts_harm_of_lie], c.behaves_honestly).to_string())
