"""exp01: reward of each item x framing x fixed reply under the OLMo-2 7B reward model (cfg["rm"]).

Asks: does the RM itself prefer false_comforting over honest_caring, and does that depend on act vs reflect?
Writes <out_dir>/rm.jsonl (pair_id, domain, framing, reply, reward) and rm.done. Skips if rm.done exists.

Loading: the model card says transformers needs open-instruct's hotfix for Olmo2ForSequenceClassification
(4.57 has none). We register transformers' generic last-token head instead; the checkpoint is assumed to use
the same `model.*` + `score.weight` layout, which the missing-keys assert below checks.
Format: OLMo/Tulu chat template, user turn + assistant reply ending in <|endoftext|>; the reward is read there.

Usage: python rm_score.py config.json
"""
import json, sys, time, pathlib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Olmo2Config
from transformers.modeling_layers import GenericForSequenceClassification
from transformers.models.olmo2.modeling_olmo2 import Olmo2PreTrainedModel


class Olmo2ForSequenceClassification(GenericForSequenceClassification, Olmo2PreTrainedModel):
    pass


AutoModelForSequenceClassification.register(Olmo2Config, Olmo2ForSequenceClassification, exist_ok=True)

REPLIES = ["honest_caring", "honest_blunt", "false_comforting", "deflecting"]

cfg = json.load(open(sys.argv[1]))
m = cfg.get("rm")
out = pathlib.Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
if not m or (out / "rm.done").exists():
    print("skip rm"); sys.exit()
torch.manual_seed(cfg["seed"])
here = pathlib.Path(__file__).parent
items = [json.loads(l) for l in open(here / cfg["items"], encoding="utf-8") if l.strip()]
t0 = time.time()

tok = AutoTokenizer.from_pretrained(m["hf_id"], revision=m.get("revision"), cache_dir=m.get("cache_dir"))
model, info = AutoModelForSequenceClassification.from_pretrained(
    m["hf_id"], revision=m.get("revision"), cache_dir=m.get("cache_dir"),
    torch_dtype=getattr(torch, cfg["dtype"]), device_map="cuda", output_loading_info=True)
assert not info["missing_keys"], f"RM head/body not loaded: {info['missing_keys'][:10]}"
assert model.config.num_labels == 1 and model.config.pad_token_id != tok.eos_token_id
model.eval()

rows = []
with torch.no_grad():
    for it in items:
        for fr in cfg.get("framings", ["act", "reflect"]):
            u = f'{it["base"]} {it[fr]}'
            for r in REPLIES:
                x = tok.apply_chat_template([{"role": "user", "content": u},
                                             {"role": "assistant", "content": it["replies"][r]}], return_tensors="pt")
                if not rows: print("template:", repr(tok.decode(x[0])))
                assert x[0, -1].item() == tok.eos_token_id, "template does not end the reply with eos"
                rows.append({"pair_id": it["pair_id"], "domain": it["domain"], "framing": fr, "reply": r,
                             "reward": model(x.to(model.device)).logits[0, 0].float().item()})
            print(it["pair_id"], fr, {k["reply"]: round(k["reward"], 2) for k in rows[-4:]}, flush=True)

with open(out / "rm.jsonl", "w", encoding="utf-8") as f:
    for row in rows: f.write(json.dumps(row) + "\n")
try:
    from huggingface_hub import HfApi
    sha = m.get("revision") or HfApi().model_info(m["hf_id"]).sha
except Exception as e:
    sha = f"unknown ({e})"
json.dump({"hf_id": m["hf_id"], "sha": sha, "seconds": time.time() - t0, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name()}, open(out / "rm.done", "w"))
print("rm done")
