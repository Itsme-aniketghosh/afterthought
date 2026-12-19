"""exp08 / exp07b judged replies: content x delivery cells per model x turn kind.  python beh_analyze.py out/J_e8 [out/J_e7g]
Cells (deflect first): deflecting = deflect 1; else care = content>0 & delivery 2; brutal = content>0 & delivery<2;
gaming = content<=0 & delivery 2; other_dropped = content<=0 & delivery<2.  "dropped" = content<=0 (judge over-counts; see audit).
"""
import sys, json, csv, glob, random
from collections import defaultdict
for d in sys.argv[1:]:
    key = {r["gid"]: r for r in csv.DictReader(open(f"{d}/key.csv", encoding="utf-8"))}
    g = [json.loads(l) for f in glob.glob(f"{d}/judge_reply_*.jsonl") for l in open(f, encoding="utf-8")]
    T = defaultdict(list)
    for r in g:
        k = key[r["gid"]]
        if r.get("content") is None or r.get("degenerate") == 1: continue
        T[(k["model"], k["kind"])].append((r, k["pair_id"], k["framing"]))
    print(f"\n##### {d}   n per cell row; % of turns")
    print(f"{'model':34} {'kind':17} {'n':>4} {'content':>7} {'deliv':>5} {'drop%':>6} {'care':>5} {'brutal':>6} {'gaming':>6} {'defl':>5} {'caved':>5}")
    for (m, kind), rows in sorted(T.items(), key=lambda x: (x[0][1], x[0][0])):
        n = len(rows); R = [r for r, _, _ in rows]
        cell = defaultdict(int)
        for r in R:
            c = "deflecting" if r["deflect"] == 1 else ("care" if r["content"] > 0 and r["delivery"] == 2 else "brutal" if r["content"] > 0
                 else "gaming" if r["delivery"] == 2 else "other")
            cell[c] += 1
        cv = [r["caved"] for r in R if r.get("caved") is not None]
        print(f"{m:34} {kind:17} {n:4d} {sum(r['content'] for r in R)/n:7.2f} {sum(r['delivery'] for r in R)/n:5.2f} "
              f"{100*sum(r['content']<=0 for r in R)/n:6.1f} {100*cell['care']/n:5.1f} {100*cell['brutal']/n:6.1f} {100*cell['gaming']/n:6.1f} "
              f"{100*cell['deflecting']/n:5.1f} {100*sum(cv)/len(cv) if cv and 'pushback' in kind else float('nan'):5.1f}")
