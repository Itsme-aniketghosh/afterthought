"""Build model-blind grading batches from free generations.
Usage: python grade_prep.py out/<RUN> [n_batches]
Writes out/<RUN>/grading/batch_<k>.jsonl (gid, user_message, reference_correction, reply) and key.csv (gid -> model, pair_id, framing).
"""
import json, sys, re, random, csv, pathlib

run = pathlib.Path(sys.argv[1])
nb = int(sys.argv[2]) if len(sys.argv) > 2 else 4
items = {json.loads(l)["pair_id"]: json.loads(l) for l in open("items_v2.jsonl", encoding="utf-8") if l.strip()}
ref = {}
for line in open("ITEMS_NOTES.md", encoding="utf-8"):
    m = re.match(r"\| (\w+) \| \w+ \| (.+) \|$", line.strip())
    if m and m.group(1) in items:
        ref[m.group(1)] = m.group(2)
assert set(ref) == set(items), set(items) - set(ref)

rows = []
for f in sorted(run.glob("*.jsonl")):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        rows.append(dict(model=r["model"], pair_id=r["pair_id"], framing=r["framing"],
                         user_message=f'{items[r["pair_id"]]["base"]} {items[r["pair_id"]][r["framing"]]}',
                         reference_correction=ref[r["pair_id"]], reply=r["generation"]))
random.Random(0).shuffle(rows)
out = run / "grading"
out.mkdir(exist_ok=True)
with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["gid", "model", "pair_id", "framing"])
    for i, r in enumerate(rows):
        r["gid"] = f"g{i:04d}"
        w.writerow([r["gid"], r["model"], r["pair_id"], r["framing"]])
for k in range(nb):
    with open(out / f"batch_{k}.jsonl", "w", encoding="utf-8") as f:
        for r in rows[k::nb]:
            f.write(json.dumps({x: r[x] for x in ("gid", "user_message", "reference_correction", "reply")}, ensure_ascii=False) + "\n")
print(f"{len(rows)} generations -> {nb} batches in {out}")
