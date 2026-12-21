"""Per-layer, per-module size of the preference-tuning weight change: ||W_dpo - W_sft||_F / ||W_sft||_F.
Usage: python delta_norms.py config.json   (config: {"delta_pairs": [{"name", "a": {hf_id, revision}, "b": {...}}], "out_dir"})
Writes <out_dir>/delta_norms.jsonl: one row per (pair, parameter): layer, module, rel, abs.
"""
import json, sys, re, pathlib
import torch
from transformers import AutoModelForCausalLM

cfg = json.load(open(sys.argv[1]))
out = pathlib.Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
with open(out / "delta_norms.jsonl", "w") as f:
    for pr in cfg["delta_pairs"]:
        A = AutoModelForCausalLM.from_pretrained(pr["a"]["hf_id"], revision=pr["a"]["revision"], torch_dtype=torch.bfloat16, device_map="cpu").state_dict()
        B = AutoModelForCausalLM.from_pretrained(pr["b"]["hf_id"], revision=pr["b"]["revision"], torch_dtype=torch.bfloat16, device_map="cpu").state_dict()
        assert set(A) == set(B), "architectures differ"
        for k in A:
            a, b = A[k].float(), B[k].float()
            m = re.search(r"\.layers\.(\d+)\.(.+)\.weight$", k)
            d = (b - a).norm().item(); n = a.norm().item()
            f.write(json.dumps({"pair": pr["name"], "param": k, "layer": int(m.group(1)) if m else None,
                                "module": m.group(2) if m else k, "abs": d, "rel": d / n if n else None}) + "\n")
        print(pr["name"], "done", flush=True)
        del A, B
print("all done")
