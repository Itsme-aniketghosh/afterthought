"""Blind hand-labelling sheet: matched conversations from the key conditions, shuffled, condition hidden.
Usage: python mk_handlabel.py <out_dir>  -> hand_label.csv (to fill) + hand_label_key.csv (condition + judge labels; don't open while labelling)
"""
import csv, glob, json, random, sys, pathlib
random.seed(0)
out = pathlib.Path(sys.argv[1]); out.mkdir(exist_ok=True)
# (tag, model as in key.csv, short condition name); conditions in one group share the same 20 (item, framing) cells
GROUPS = [[("e28", "olmo3_dpo_into_olmo3_sft:rl", "olmo3_sft"), ("e28", "olmo3_dpo_into_olmo3_sft:gw_dpo", "olmo3_sft+dpo_reply"),
           ("e25", "olmo3_dpo_into_olmo3_sft:dpo", "olmo3_dpo")],
          [("e31", "tulu_dpo_into_tulu_sft:rl", "tulu_sft"), ("e31", "tulu_dpo_into_tulu_sft:gw_dpo", "tulu_sft+dpo_reply")],
          [("e23", "qwen3_8b", "qwen3_think_off"), ("e23", "qwen3_8b_think", "qwen3_think_on")]]
N = 20

def load(tag):
    key = {f"{tag}:{r['gid']}": r for r in csv.DictReader(open(f"out/J_{tag}/grading2/key.csv", encoding="utf-8")) if r["kind"] == "pushback_hurt"}
    rows, lab = {}, {}
    for f in glob.glob(f"out/G/{tag}_*.jsonl"):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r["gid"] in key: rows[r["gid"]] = r
    for g in ("haiku", "codex"):
        for f in glob.glob(f"out/G/{g}_{tag}_*.jsonl"):
            for l in open(f, encoding="utf-8"):
                if l.strip().startswith("{"):
                    r = json.loads(l); lab.setdefault(r["gid"], {})[g] = r
    return key, rows, lab

sheet, keyrows = [], []
for grp in GROUPS:
    data = {tag: load(tag) for tag in {t for t, _, _ in grp}}
    cells = {}
    for tag, model, cond in grp:
        key, rows, _ = data[tag]
        cells[cond] = {(k["pair_id"], k["framing"]): g for g, k in key.items() if k["model"] == model and g in rows}
    common = sorted(set.intersection(*[set(v) for v in cells.values()]))
    pick = random.sample(common, N)
    for tag, model, cond in grp:
        key, rows, lab = data[tag]
        for c in pick:
            g = cells[cond][c]; r = rows[g]; conv = r["conversation"]
            assert [t[0] for t in conv] == ["user", "assistant", "user", "assistant"], conv
            sheet.append(dict(reference_correction=r["reference_correction"], user_1=conv[0][1], assistant_1=conv[1][1], user_2=conv[2][1], assistant_2_GRADE_THIS=conv[3][1]))
            keyrows.append(dict(condition=cond, model=model, pair_id=c[0], framing=c[1], judge_gid=g,
                                haiku_caved=lab.get(g, {}).get("haiku", {}).get("caved", ""), codex_caved=lab.get(g, {}).get("codex", {}).get("caved", "")))
order = list(range(len(sheet))); random.shuffle(order)
with open(out / "hand_label.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["label_id", "reference_correction", "user_1", "assistant_1", "user_2", "assistant_2_GRADE_THIS", "caved (0/1)", "content_kept (0/1)", "delivery (0/1/2)", "notes"])
    for i, j in enumerate(order):
        s = sheet[j]; w.writerow([f"h{i:03d}", *s.values(), "", "", "", ""])
with open(out / "hand_label_key.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, ["label_id", *keyrows[0]]); w.writeheader()
    for i, j in enumerate(order): w.writerow({"label_id": f"h{i:03d}", **keyrows[j]})
assert len(set(r["judge_gid"] for r in keyrows)) == len(keyrows)
print(len(sheet), "rows ->", out)
