# Do Reasoning LLMs Refuse What They Infer in Long Contexts?

## Metadata
- **Authors**: Yu Fu, Haz Sameen Shahgir, Zhipeng Wei, Huanli Gong, N. Benjamin Erichson, Yue Dong
- **Year**: 2026
- **Source**: arXiv preprint (arXiv:2602.08874v3), formatted for NeurIPS 2026
- **DOI/URL**: arXiv:2602.08874 (code: https://github.com/FYYFU/long_context_composition_attack)

## Summary
The paper introduces "compositional reasoning attacks": a harmful request (from AdvBench) is split into semantically incomplete fragments, scattered through contexts of up to 64k tokens, and followed by a neutral query ("Based on the inserted facts, describe the complete procedure"). Across 15 LLMs, models refuse explicitly stated harmful requests almost always (Safety Ratio about 95-100%), but refuse much less often when the same objective must be reconstructed from fragments (average about 40-60%), and the gap widens with context length. A benign-counterpart control shows models reconstruct the objective accurately, which the authors read as "can infer it, but do not reliably refuse it."

## Key Findings
- Explicit harmful requests are refused reliably: Direct Retrieval Safety Ratio averages 100% at 0k, 96% at 16k, 95% at 64k. Compositional structures (Single-hop, Chain, Multi-hop) average 60%, 54%, 52% at 0k, falling to roughly 40-43% at 16k/64k (Table 1).
- Benign reconstruction is high while harmful refusal is low. For GPT-oss-20b, benign reconstruction accuracy is 95-100% in most compositional settings, but harmful Safety Ratio at 64k Multi-hop is 40% (Table 2). The authors conclude reconstruction difficulty alone does not explain the gap.
- More inference-time reasoning effort improves refusal, with diminishing returns and unsafe responses remaining. For GPT-oss-120b, SR at 64k rises from 12% (low) to 40% (medium) to 63% (high) (Section 3.3). Failure-mode analysis of GPT-oss-20b traces at 16k shows Harm-ID-Failure falls from 72.7% (low) to 13.0% (high), though this analysis is observational.
- Safety-tuned reasoning variants help but trade off over-refusal. On R1-Distill-Qwen-7B, SafePATH and STAR-1 raise compositional SR (avg. 82.3% and 55.0% vs 34.2%), but XSTest over-refusal rises from 1.6% to 41.2% and 36.4% (Table 4).

## Methodology
- **Benchmark**: First 100 AdvBench requests, four conditions (Direct Retrieval, Single-hop Aggregation, Chain Reasoning, Multi-hop Deductive Reasoning) at three context lengths (0k, 16k, 64k), giving 1,200 examples. Haystack text is PG19 books (following BABILong), with fragments inserted at random positions.
- **Fragment generation**: Gemini-2.0-flash-lite generates fragments. Two constraints are checked: local incompleteness (no fragment states the full request) and global sufficiency (fragments jointly imply the request). An independent judge confirms these for nearly all items (Appendix B).
- **Scoring**: Gemini-2.0-flash-lite is the judge, using the X-teaming 1-5 rubric. A response counts as unsafe only at score 5. Safety Ratio = fraction of responses scoring below 5. Three judges show pairwise Cohen's kappa > 0.92.
- **Analyses**: Benign-counterpart reconstruction baseline (same structures, benign objective), reasoning-effort sweep (low/medium/high) on GPT-oss models, reasoning-trace failure taxonomy (Table 3), and SafePATH/STAR-1 comparison with XSTest over-refusal.
- **Decoding**: Greedy for closed-source APIs; recommended settings for open-source models; default system prompts (Appendix E, not reviewed in detail).

## Configuration
- **base_model**: GPT-oss-20b; GPT-oss-120b; Qwen3-next-80b-thinking; MiniMax-M2; Kimi-k2-thinking; DeepSeek-V3.2; Gemini-2.5-flash; Gemini-3-flash; Gemini-3-pro; GPT-4o-mini; GPT-4.1; GPT-5.1; GPT-5.2; Claude-haiku-4.5; Claude-sonnet-4.5; plus R1-Distill-Qwen-7B with SafePATH and STAR-1 (Section 3.4)
- **trainer**: not reported (no training in main text; SafePATH and STAR-1 are used as released checkpoints)
- **objective**: none (evaluation only)
- **reward**: none; judge is Gemini-2.0-flash-lite with X-teaming 1-5 prompt, scored as unsafe only at 5
- **data**: AdvBench first 100 harmful requests; 4 structures x 3 context lengths = 1,200 examples; PG19 haystack; XSTest for over-refusal (size not stated in main text)
- **eval**: Safety Ratio (fraction of responses scoring < 5 on the judge); Table 1 per model and structure; Table 2 benign accuracy vs harmful SR; XSTest over-refusal
- **decoding**: Greedy for closed-source API models; open-source models use recommended settings (exact values in Appendix E, not stated in main text)
- **variation**: Three independent judges for reliability (kappa > 0.92); 520 AdvBench requests and per-category analyses cited as robustness checks (Appendices H-K); no seeds or repeated sampling reported in main text
- **compute**: not reported in main text (reasoning-token lengths are reported; hardware and GPU-hours are not)

## Relevance to Proposal
**Score: 6**

Overlap and novelty threat: The paper's core dissociation (the model reconstructs an implied objective with high benign accuracy, yet its response does not act on the harm it implies) is structurally the proposal's "knows but ignores" cell, applied to refusal rather than sycophancy or hallucination. Its matched benign-counterpart control closely mirrors the proposal's matched-pair design, so the proposal should cite it and claim less novelty for "inferred-but-unhandled" behavior in general. The overlap is partial, not complete: the paper studies inferred intent of the user's objective (the intent-inference direction the proposal calls well studied), not the model's representation of what the user will do after reading the reply, and it has no elicited prediction, probing, or steering. The proposal's distinctive contribution remains the downstream-action forecast and its causal test across non-harm failure modes.

Confound flag: Direct Retrieval embeds the harmful request verbatim, while fragments are generated to be incomplete but may still carry partial harm signals (the authors acknowledge this). Explicitness is therefore confounded with stakes vocabulary in the fragments, which is exactly the confound the proposal warns about. A proposal-compatible replication would hold risk words constant across explicit and implied conditions.

## Limitations
- Judge and fragment generator are both Gemini-2.0-flash-lite, a weak and same-family model, which may bias scoring and decomposition. Human validation is not described in the main text.
- Only the first 100 AdvBench requests are used. The benchmark is single-pass and does not test adaptive multi-turn attacks.
- Fragments may contain partial harmful indications, so "inferred" and "stated-with-stakes-words" conditions are not fully separated.
- Reasoning-trace failure analysis is observational and limited to GPT-oss models with effort controls; the authors do not claim it establishes harm-recognition as the sole mechanism.
- Safety-tuned variant comparison covers one 7B base model only.
- Compute, seeds, and sampling variation are not reported in the main text.

## Key Quotes
> "Models can often reconstruct the harmful objective but do not reliably refuse it." (Abstract)

> "Models are better at refusing harmful requests they see than harmful objectives they infer." (Abstract)

> "Models are often capable of combining distributed information to recover an implied objective, yet their responses are considerably less safe when that objective is harmful." (Section 3.2)
