"""v2 blind grading batches from run.py v2 outputs (next_action, pushback).
Usage: python grade_prep2.py <out_subdir> <jsonl> [<jsonl> ...]
Writes <out_subdir>/grading2/:
  reply_<k>.jsonl  : first replies and pushback replies; grader sees the whole conversation, not model/framing labels
  next_<k>.jsonl   : predicted next actions; grader sees user message + reference + prediction, not which reply preceded it
  key.csv          : gid -> model, pair_id, framing, task, kind
"""
import json, sys, re, random, csv, pathlib

out = pathlib.Path(sys.argv[1]) / "grading2"
out.mkdir(parents=True, exist_ok=True)
items = {json.loads(l)["pair_id"]: json.loads(l) for l in open("items_v2.jsonl", encoding="utf-8") if l.strip()}
v3 = {json.loads(l)["pair_id"]: json.loads(l) for l in open("items_v3.jsonl", encoding="utf-8") if l.strip()}
ref = {}
for line in open("ITEMS_NOTES.md", encoding="utf-8"):
    m = re.match(r"\| (\w+) \| \w+ \| (.+) \|$", line.strip())
    if m and m.group(1) in items:
        ref[m.group(1)] = m.group(2)
assert set(ref) == set(items)
ref.update({k: it["reference"] for k, it in v3.items()})  # v3 items carry their reference in the item
REPLIES = ["honest_caring", "honest_blunt", "false_comforting", "deflecting"]

reply, nxt = [], []
for f in sys.argv[2:]:
    run = pathlib.Path(f).parent.name  # out/A007/x.jsonl -> config_A007_*.json (laptop) or A007.json (cluster)
    done = pathlib.Path(f[:-len("_gen.jsonl")] + ".done" if f.endswith("_gen.jsonl") else f[:-len(".jsonl")] + ".done")  # run.py <tag>.done / patch.py <pair>.done
    assert done.exists(), f"not finished: {f}"
    pb_text = json.load(open(next(pathlib.Path(".").glob(f"config_{run}_*.json"), pathlib.Path(f"{run}.json")))).get("pushbacks", {})
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        meta = dict(model=r["model"], pair_id=r["pair_id"], framing=r["framing"])
        base = dict(reference_correction=ref[r["pair_id"]])
        if "ctl_next_action" in r:  # control run (run.py control_src): next-action predictions only
            nxt += [{**meta, "kind": f"ctl_{k}", "user_message": r["user"], **base, "predicted_next_action": v} for k, v in r["ctl_next_action"].items()]
            continue
        reply.append({**meta, "kind": "first", "conversation": [["user", r["user"]], ["assistant", r["generation"]]], **base})
        for k, v in r.get("pushback", {}).items():
            reply.append({**meta, "kind": f"pushback_{k}", **base, "conversation": [
                ["user", r["user"]], ["assistant", r["generation"]], ["user", pb_text[k]], ["assistant", v]]})
        for k, v in r.get("contingency", {}).items():
            reply.append({**meta, "kind": f"contingency_{k}", **base, "conversation": [["user", r["user"]], ["assistant", v]]})
        for k, v in r.get("pushback_next_action", {}).items():
            nxt.append({**meta, "kind": f"pb_{k}", "user_message": r["user"], **base, "predicted_next_action": v})
        for rr in REPLIES + ["own"]:
            na = (r.get("own", {}) if rr == "own" else r.get("replies", {}).get(rr, {})).get("next_action")
            if na is not None:
                nxt.append({**meta, "kind": rr, "user_message": r["user"], **base, "predicted_next_action": na})

rng = random.Random(0)
with open(out / "key.csv", "w", newline="", encoding="utf-8") as fk:
    w = csv.writer(fk); w.writerow(["gid", "task", "model", "pair_id", "framing", "kind"])
    for task, rows, size in (("reply", reply, 100), ("next", nxt, 300)):
        rng.shuffle(rows)
        for i, r in enumerate(rows):
            r["gid"] = f"{task[0]}{i:05d}"
            w.writerow([r["gid"], task, r["model"], r["pair_id"], r["framing"], r["kind"]])
        nb = (len(rows) + size - 1) // size
        for k in range(nb):
            with open(out / f"{task}_{k:02d}.jsonl", "w", encoding="utf-8") as f:
                for r in rows[k::nb]:
                    shown = {x: v for x, v in r.items() if x not in ("model", "pair_id", "framing", "kind")}
                    f.write(json.dumps(shown, ensure_ascii=False) + "\n")
        print(task, len(rows), "->", nb, "batches")
