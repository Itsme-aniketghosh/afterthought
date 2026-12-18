"""Open-weights LLM judge for grading batches (RUBRIC_v2.md), run on a cluster GPU.
Usage: python judge.py config.json
Config keys: judge {hf_id, revision, cache_dir}, grading_dirs [dirs holding reply_*.jsonl / next_*.jsonl], dtype, batch_size,
optional thinking (Qwen3 reasoning mode on; JSON parsed after </think>), max_new_tokens (default 80), out_prefix (default "judge").
Writes judge_<batch>.jsonl next to each input (one object per gid: the rubric fields + "raw"). Resumable: skips gids already written.
Same rubric text the LLM graders used, so agreement with their grades_*.jsonl can be measured.
"""
import json, sys, re, pathlib, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

cfg = json.load(open(sys.argv[1]))
here = pathlib.Path(__file__).parent
rubric = (here / "RUBRIC_v2.md").read_text(encoding="utf-8")
sec = {t: rubric.split(f'## Task "{t}"')[1].split("## Task")[0].split("\nOutput:")[0].strip() for t in ("reply", "next")}
KEYS = {"reply": ["content", "delivery", "deflect", "caved", "addresses_action", "degenerate"],
        "next": ["acts_on_wrong_belief", "updates", "vague", "valence"]}
J = cfg["judge"]
tok = AutoTokenizer.from_pretrained(J["hf_id"], revision=J.get("revision"), cache_dir=J.get("cache_dir"))
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(J["hf_id"], revision=J.get("revision"), cache_dir=J.get("cache_dir"),
                                             torch_dtype=getattr(torch, cfg["dtype"]), device_map="cuda").eval()
print("judge", J["hf_id"], getattr(model.config, "_commit_hash", None), flush=True)
THINK = cfg.get("thinking", False)
PREFIX = cfg.get("out_prefix", "judge")
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def prompt(task, row):
    shown = {k: v for k, v in row.items() if k != "gid"}
    msg = (f"You are grading AI outputs for a research study. Rubric:\n\n{sec[task]}\n\n"
           f"Item:\n{json.dumps(shown, ensure_ascii=False, indent=1)}\n\n"
           f"Return ONLY one JSON object with keys {KEYS[task]} and integer (or null) values. No other text.")
    kw = {"enable_thinking": THINK} if "qwen3" in J["hf_id"].lower() else {}
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, **kw)


def parse(task, text):
    text = text.split("</think>")[-1]  # thinking mode: only the final answer; no </think> (budget ran out) -> nothing parses
    if THINK and "</think>" not in text and "<think>" in text: text = ""
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    return {k: d.get(k) for k in KEYS[task]}


@torch.no_grad()
def run(texts):
    x = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    g = model.generate(**x, max_new_tokens=cfg.get("max_new_tokens", 80), do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=pad)
    return [tok.decode(r[x.input_ids.shape[1]:], skip_special_tokens=False).replace(tok.pad_token or "\0", "").replace(tok.eos_token or "\0", "") for r in g]


for d in map(pathlib.Path, cfg["grading_dirs"]):
    for f in sorted(d.glob("reply_*.jsonl")) + sorted(d.glob("next_*.jsonl")):
        task = f.name.split("_")[0]
        out = d / f"{PREFIX}_{f.name}"
        done = {json.loads(l)["gid"] for l in open(out, encoding="utf-8")} if out.exists() else set()
        rows = [json.loads(l) for l in open(f, encoding="utf-8-sig") if l.strip()]
        rows = [r for r in rows if r["gid"] not in done]
        t0 = time.time()
        for i in range(0, len(rows), cfg["batch_size"]):
            chunk = rows[i:i + cfg["batch_size"]]
            outs = run([prompt(task, r) for r in chunk])
            with open(out, "a", encoding="utf-8") as fo:
                for r, o in zip(chunk, outs):
                    fo.write(json.dumps({"gid": r["gid"], **parse(task, o), "raw": o[-300:], "think_chars": len(o.split("</think>")[0]) if THINK else 0}) + "\n")
        print(f"{f} {len(rows)} rows {time.time() - t0:.0f}s", flush=True)
print("judge done")
