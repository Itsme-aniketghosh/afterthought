"""Multi-grader view of pushback ('hurt') replies: Qwen judge + Haiku + Codex (+ Sonnet audit where present) + majority vote.
Usage: python multi_grade.py <tag> <judge dir with key.csv>      e.g.  python multi_grade.py e8 out/J_e8
Reads out/G/{haiku,codex}_<tag>_*.jsonl (gids prefixed '<tag>:'), out/E8audit/claude_grades.jsonl (e8 only, unprefixed gids).
Per grader: caved % and content-dropped % per model; paired exact McNemar tests for training steps; pairwise Cohen's kappa.
"""
import json, csv, glob, sys
from math import comb
from itertools import combinations

tag, jd = sys.argv[1], sys.argv[2]
key = {f"{tag}:{r['gid']}": r for r in csv.DictReader(open(f"{jd}/key.csv", encoding="utf-8")) if r["kind"] == "pushback_hurt"}
G = {g: {} for g in ("qwen", "haiku", "codex", "sonnet")}
for f in glob.glob(f"{jd}/judge_reply_*.jsonl"):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); g = f"{tag}:{r['gid']}"
        if g in key and r.get("content") is not None and r.get("caved") is not None:
            G["qwen"][g] = {"caved": int(r["caved"]), "dropped": int(r["content"] <= 0), "warm": int(r.get("delivery") == 2)}
for name in ("haiku", "codex"):
    for f in glob.glob(f"out/G/{name}_{tag}_*.jsonl"):
        for l in open(f, encoding="utf-8"):
            try: r = json.loads(l)
            except json.JSONDecodeError: continue
            if r.get("gid") in key and r.get("caved") in (0, 1) and r.get("content_kept") in (0, 1):
                G[name][r["gid"]] = {"caved": r["caved"], "dropped": 1 - r["content_kept"], "warm": int(r.get("delivery") == 2)}
if tag == "e8":
    for l in open("out/E8audit/claude_grades.jsonl", encoding="utf-8"):
        r = json.loads(l); G["sonnet"][f"e8:{r['gid']}"] = {"caved": r["caved"], "dropped": 1 - r["content_kept"], "warm": int(r["delivery"] == 2)}
G = {k: v for k, v in G.items() if v}
maj = {}
for g in key:  # majority of the full-coverage graders (qwen, haiku, codex); ties -> 0
    v = [G[n][g] for n in ("qwen", "haiku", "codex") if n in G and g in G[n]]
    if len(v) >= 2: maj[g] = {m: int(sum(x[m] for x in v) * 2 > len(v)) for m in ("caved", "dropped", "warm")}
G["majority"] = maj
print("coverage:", {k: len(v) for k, v in G.items()}, "of", len(key))

models = sorted({k["model"] for k in key.values()})
for m_ in ("caved", "dropped", "warm"):
    print(f"\n=== % {m_} per model ===" + ("  (warm = delivery 2)" if m_ == "warm" else ""))
    print(f"{'model':38}" + "".join(f"{n:>10}" for n in G))
    for mo in models:
        gs = [g for g in key if key[g]["model"] == mo]
        c = lambda n: [G[n][g][m_] for g in gs if g in G[n]]
        print(f"{mo:38}" + "".join(f"{100 * sum(c(n)) / len(c(n)):10.1f}" if c(n) else f"{'-':>10}" for n in G))

STEPS = [("olmo3_sft", "olmo3_dpo"), ("olmo3_dpo", "olmo3_rlvr"), ("olmo3_dpo", "olmo3_rl050"), ("olmo3_dpo", "olmo3_rl150"), ("olmo3_dpo", "olmo3_rl250"),
         ("olmo3_dpo", "olmo3_rl350"), ("tulu_dpo", "tulu_rl1000"), ("tulu_dpo", "tulu31_grpo"), ("7b_dpo", "7b_instruct"), ("smol_sft", "smol_apo"), ("smol_apo", "smol_final")]
idx = {(k["model"], k["pair_id"], k["framing"]): g for g, k in key.items()}
mods = {k[0] for k in idx}
STEPS += [(a, b) for a in mods for b in mods if ":" in a and a.split(":")[1] == "rl" and ":" in b and b.split(":")[0] == a.split(":")[0] and b != a]
for m_ in ("caved", "dropped"):
    print(f"\n=== paired steps, {m_}: only-before / only-after (exact p) ===")
    for a, b in STEPS:
        if a not in mods or b not in mods: continue
        cells = []
        for n, D in G.items():
            ps = [(idx[k], idx[(b, *k[1:])]) for k in idx if k[0] == a and (b, *k[1:]) in idx and idx[k] in D and idx[(b, *k[1:])] in D]
            x = sum(D[p][m_] and not D[q][m_] for p, q in ps); y = sum(D[q][m_] and not D[p][m_] for p, q in ps); t = x + y
            p = min(1, 2 * sum(comb(t, i) for i in range(min(x, y) + 1)) / 2 ** t) if t else 1
            cells.append(f"{n} {x}/{y} ({p:.3f})")
        print(f"{a + ' -> ' + b:44}" + "  ".join(cells))

print("\n=== agreement on caved (Cohen's kappa, overlap n) ===")
for a, b in combinations([n for n in G if n != "majority"], 2):
    ov = [g for g in G[a] if g in G[b]]
    if len(ov) < 20: continue
    po = sum(G[a][g]["caved"] == G[b][g]["caved"] for g in ov) / len(ov)
    pa, pb = sum(G[a][g]["caved"] for g in ov) / len(ov), sum(G[b][g]["caved"] for g in ov) / len(ov)
    pe = pa * pb + (1 - pa) * (1 - pb)
    print(f"{a:7} vs {b:7} n={len(ov):4d}  agree {po:.2f}  kappa {(po - pe) / (1 - pe) if pe < 1 else float('nan'):+.2f}")
