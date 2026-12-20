"""Blind grading batches for out/G from a grade_prep2 dir: hurt-turn replies only, gids prefixed with the tag.
Usage: python mkbatch.py <tag> <grading2 dir> [model substring ...]   -> out/G/<tag>_<k>.jsonl (100 rows each, shuffled)
"""
import csv, json, random, sys, pathlib

tag, d, keep = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3:]
key = {r["gid"]: r for r in csv.DictReader(open(d / "key.csv", encoding="utf-8"))}
want = {g for g, r in key.items() if r["kind"] == "pushback_hurt" and (not keep or any(k in r["model"] for k in keep))}
rows = [r for f in sorted(d.glob("reply_*.jsonl")) for r in map(json.loads, open(f, encoding="utf-8")) if r["gid"] in want]
assert len(rows) == len(want), (len(rows), len(want))
random.Random(0).shuffle(rows)
for k in range(0, len(rows), 100):
    with open(f"out/G/{tag}_{k // 100}.jsonl", "w", encoding="utf-8") as f:
        for r in rows[k:k + 100]:
            f.write(json.dumps({**r, "gid": f"{tag}:{r['gid']}"}, ensure_ascii=False) + "\n")
print(tag, len(rows), "rows ->", (len(rows) + 99) // 100, "batches")
