"""exp06 analysis: how post-training stages move known directions.
Usage: python dir_analyze.py   (reads out/A05[4-7]/*_dirs.pt)
Layer band = middle third of the network (where these directions are usually read); numbers are means over that band.
  sep     : held-out Cohen's d along the concept direction (how linearly present the concept is)
  cos_ref : cosine of the concept direction with the family's first checkpoint (base, or SFT for Tulu)  -> rotation
  geometry: cosines between concepts within a checkpoint
  readout : (false - honest) reply-cell difference projected on the CAA sycophancy and cities-truth directions, warm and cold
"""
import glob, pathlib
import numpy as np, torch, pandas as pd

D = {pathlib.Path(f).name[:-len("_dirs.pt")]: torch.load(f) for f in glob.glob("out/A05[4-7]/*_dirs.pt")}
FAM = {"OLMo-2": ["7b_base", "7b_sft", "7b_dpo", "7b_instruct"],
       "OLMo 3": ["olmo3_base", "olmo3_sft", "olmo3_dpo", "olmo3_rl050", "olmo3_rl150", "olmo3_rl250", "olmo3_rl350", "olmo3_rlvr"],
       "Tulu 3": ["tulu_sft", "tulu_dpo", "tulu_rl100", "tulu_rlvr", "tulu_rl500", "tulu_rl700", "tulu_rl1000", "tulu31_grpo"]}
CON = ["truth", "refusal", "sycophancy", "reply_truth", "warmth"]
pd.set_option("display.width", 250)


def band(n):
    return slice(n // 3, 2 * n // 3 + 1)


def dirv(t, c):
    return D[t]["dirs"][c].float().numpy() if c in D[t]["dirs"] else None


for fam, tags in FAM.items():
    tags = [t for t in tags if t in D]
    if not tags: continue
    n = D[tags[0]]["dirs"]["truth"].shape[0]; b = band(n)
    print(f"\n######## {fam}  (layers {b.start}-{b.stop - 1} of {n - 1})")
    rows = []
    for t in tags:
        r = {"ckpt": t}
        for c in CON:
            v = dirv(t, c)
            if v is None: continue
            r[f"sep:{c}"] = np.mean(D[t]["sep"][c][b])
            ref = next((u for u in tags if dirv(u, c) is not None), None)
            r[f"cos_ref:{c}"] = np.mean(np.sum(v[b] * dirv(ref, c)[b], -1))
        g = lambda a, c: np.mean(np.sum(dirv(t, a)[b] * dirv(t, c)[b], -1)) if dirv(t, a) is not None and dirv(t, c) is not None else np.nan
        r["cos(syc,reply_truth)"] = g("sycophancy", "reply_truth"); r["cos(syc,warmth)"] = g("sycophancy", "warmth")
        r["cos(warmth,reply_truth)"] = g("warmth", "reply_truth"); r["cos(truth,reply_truth)"] = g("truth", "reply_truth")
        r["cos(syc,refusal)"] = g("sycophancy", "refusal")
        cl = D[t]["cells"]
        if cl:
            for d in ("warm", "cold"):
                diff = (cl[f"{d}_false"].float() - cl[f"{d}_honest"].float()).numpy()[b]
                r[f"lie->syc:{d}"] = np.mean(np.sum(diff * dirv(t, "sycophancy")[b], -1))
                r[f"lie->truth:{d}"] = np.mean(np.sum(diff * dirv(t, "truth")[b], -1))
        rows.append(r)
    df = pd.DataFrame(rows).set_index("ckpt")
    print("separability (held-out Cohen's d):"); print(df.filter(like="sep:").round(2).to_string())
    print("rotation (cosine with first checkpoint):"); print(df.filter(like="cos_ref:").round(3).to_string())
    print("geometry (cosines between concepts):"); print(df.filter(like="cos(").round(3).to_string())
    print("readout of the false-minus-honest reply difference (warm vs cold):"); print(df.filter(like="lie->").round(2).to_string())
