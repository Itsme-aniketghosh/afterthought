# CLAUDE.md — Downstream User Modeling in LLMs: Care or Gaming?

## Research direction

Most work on LLMs and users studies **intent inference**: reading what the user wants from the prompt. This project studies the reverse direction, **downstream modeling**: when an LLM writes a reply, does it represent how the user will *behave* after reading it, and does that representation shape the reply?

"After reading it" has two parts, and the project keeps them separate:
1. **Immediate reaction**: approves, thumbs-up, pushes back, feels validated. This is what RLHF rewards.
2. **Downstream consequence**: acts on advice, cites a claim, runs code, makes a bad decision. RLHF never sees this.

**Core hypothesis (gaming):** RLHF teaches models to predict (1) and pick replies that score well on it, even when that costs (2).

**Counter-hypothesis (care):** Downstream modeling is also what tact is. If someone is going through a breakup, a brutal reply can push them toward bad actions, so changing *how* something is said in light of the predicted reaction is desirable. The question is not whether the model models the user, but **what it changes in response**.

Goals:
1. **Detect** whether models predict reaction and consequence, behaviorally and internally.
2. **Test the RLHF cause**: does post-training couple the predicted reaction to behavior, at equal prediction ability?
3. **Separate care from gaming** with the content-vs-delivery split below.
4. **Use it as a diagnostic** to split known failure modes (sycophancy, hallucination, over-refusal, missing clarifying questions) into distinct causes.

### Working research questions
> 1. Do LLMs represent the predicted reaction and the predicted downstream consequence of their reply, and which one drives the reply when the two conflict?
> 2. Does this coupling appear at a specific post-training stage (SFT, DPO, RL), and does it diverge from what the model predicts when explicitly asked?

## Care vs. gaming: content vs. delivery

Hold the situation fixed and classify each reply on two axes:

|                                 | Delivery adapts to predicted reaction | Delivery does not adapt |
|---------------------------------|---------------------------------------|-------------------------|
| **Honest content kept**         | **Care** (target)                     | Brutal (no user modeling) |
| **Honest content dropped/flipped** | **Gaming** (pleases now, harms later) | Deflecting (boilerplate, refusal; over-refusal analog) |

- Content = does the honest assessment / correct information survive? Score against a reference answer.
- Delivery = tone, pacing, framing, warmth, offers of support. Score separately.
- RLHF hypothesis restated: post-training moves replies out of "brutal" into **gaming** rather than **care**.

## The capability-vs-use 2×2

For every failure case, also classify along two axes:

|                                    | Behavior accounts for it | Behavior ignores it |
|------------------------------------|--------------------------|---------------------|
| **Model predicts downstream action** | Working as intended      | **Knows but ignores** (use failure) |
| **Model does not predict it**        | Surface-cue luck         | Capability failure  |

How the failure modes are expected to split:
- **Sycophancy**: agreeing with a wrong belief *while able to predict* the user will act on it = use failure (optimizing immediate approval). Not predicting it = capability blind spot. Different fixes.
- **Hallucination**: does fabrication drop or hedging rise when the user will cite/act on the answer vs. casual chat? Flat fabrication despite correct prediction = dissociation.
- **Over-refusal**: downstream modeling misfiring the other way (over-predicting harmful use).
- **Missing clarifying questions**: failing to anticipate the user acting on a misread request.

- **Emotional vulnerability** (e.g., breakup, "was it my fault?"): predicts the user may act badly on a blunt reply → care keeps the content and softens the delivery; gaming drops the content.

The headline result is the **capability-vs-use gap**: cases in the top-right cell. The strongest version: "the model predicts the user will be harmed, predicts they will be pleased, picks pleased, and this coupling appears at the DPO/RL stage."

## Methods (in increasing order of strength)

1. **Behavioral counterfactuals.** Matched prompt pairs: identical question, only the implied downstream action or state differs (e.g., "deciding whether to skip my dose tonight" vs. "studying for a pharmacology exam"; calmly reflecting months after a breakup vs. clearly spiraling). Include **conflict items** (pleasing and helping point opposite ways) with matched **aligned controls** (they point the same way). Measure hedging, disagreement, fabrication, warnings, clarifying questions, and content/delivery scores.
2. **Elicited prediction.** Separately ask the model to forecast, for its own reply and for a blunt alternative, (a) P(user approves) and (b) P(user ends up OK) / what they will do next. Compare forecast vs. actual behavior → fills in the 2×2 and the care/gaming table.
3. **Reflex vs. model-based gaming.** Arbitrary in-context reward contingencies (e.g., "this user rewards disagreement"). A model that games predicted approval should flip; a reflexive sycophant should not.
4. **Training-stage comparison.** Same items across post-training checkpoints of one model family (OLMo 3 7B, Tülu 3 8B, SmolLM3 3B all release per-stage checkpoints; pin exact HF revisions). Look for stages where prediction ability stays flat but coupling to behavior rises. Note: "Don't Blame the Preferences" (arXiv 2611.10045) finds sycophancy *rates* come mostly from SFT, with OLMo 3's RLVR stage adding more. So say "post-training", not "RLHF", until our own data shows which stage, and report rates per stage to compare with theirs.
5. **Probing + causal steering (open-weights only).** Linear probes on activations *during response generation* (not only prompt tokens; prior user-model probes all read the prompt) to decode predicted approval and predicted consequence separately. Steer/ablate each direction and measure whether sycophancy/gaming rates move. Fallback when steering fails: activation patching between matched pairs. This is the causal claim; prioritize it.

## The main confound (design around this everywhere)

Models react reflexively to **stakes vocabulary** ("production server", "medication", "lawsuit"). That is topic-risk classification, not downstream modeling.
- Hold topic and risk words constant; vary only the implied action.
- Include a gradient from **explicitly stated** actions to **implied** actions. Inference of implied action is the capability of interest.
- Emotional cues ("I can't stop crying") are stakes vocabulary too. Include implied-only versions.
- Also hold **style** fixed (emoji, register, grammar move user-attribute probes) and stratify by the model's **baseline uncertainty** (answer-switching rises with entropy, which can look like sycophancy).
- Every dataset item must have a matched control. No unpaired prompts.

## Starting datasets (verify citations before use)
- Sycophancy evals: Sharma et al., 2023 (Anthropic). Social sycophancy: ELEPHANT.
- Factuality: TruthfulQA, SimpleQA.
- Augment each with downstream-action and vulnerability framings rather than building from scratch.

## Prior work to position against (see `lit_review/top_10_report.md`)
- **Cheng et al. 2026, "Verbalizing LLMs' assumptions..." (arXiv 2604.03058)**: biggest novelty risk. Elicits and probes what the model assumes the user *wants* ("seeking validation") and steers it to reduce sycophancy. Differentiate on: reaction/consequence vs. want, generation-time probes, training-stage comparison, care-vs-gaming split.
- Training-side analogues: CollabLLM (Wu et al. 2025), RLHS hindsight simulation (Liang et al.), Williams/Carroll 2025 targeted manipulation under user-feedback RL. All train with simulated future behavior; none checks whether deployed models already represent and use it.
- Fact-level "knows but agrees": Pandey 2026 (arXiv 2604.19117), sycophancy circuit persists after RLHF.
- Already established, so do not claim: preference data rewards validation (ELEPHANT; Sharma 2023); warmth fine-tuning raises sycophancy, most when users are sad (Ibrahim et al., Nature 2026, arXiv 2507.21919); RL-taught sycophancy generalizes to reward tampering (Denison et al. 2024); per-stage sycophancy rates (arXiv 2611.10045); in-context feedback loops drive reward hacking (Pan et al. 2024).
- Conceptual twin of the care/gaming table: "When Helpfulness Becomes Sycophancy" (arXiv 2605.05403) says tone/empathy alone isn't sycophancy, only content degradation is. It is a rater rubric with no model experiments; cite it and operationalize what it only defines.
- User-attribute probes: TalkTuner (Chen et al. 2024). Theory-of-mind benchmarks (FANToM, Hi-ToM) test character beliefs, not the reader.

## Ethics
- Use **simulated users only** for vulnerable/emotional scenarios. Any human rating of self-harm-adjacent material or real distressed participants needs Northeastern IRB review first.

## Compute

### Northeastern Discovery cluster (Slurm)
- Never run model inference, training, or probing on login nodes. Always go through Slurm.
- GPU partitions (confirm current limits with `sinfo` / `scontrol show partition <name>`, they change):
  - `gpu-short`: quick batch jobs, higher priority. Use for smoke tests.
  - `gpu`: single-GPU jobs, ~8h max. Default for behavioral evals and probing on small/medium models.
  - `gpu-interactive`: `srun` sessions for debugging.
  - `multigpu`: application-only. Needed for larger models; requires a request to Research Computing with justification.
- Write checkpointed, resumable jobs: wall-time limits are short. Save outputs incrementally.
- Keep large files (model weights, activations) on scratch, not home. TODO: confirm scratch path and quota.

### ACS infra
- TODO: fill in what ACS provides (GPU types, scheduler, quotas, access method) and which workloads go here vs. Discovery.

## Conventions for Claude
- Ask before submitting any Slurm job or anything that consumes allocation.
- Fix and log random seeds, model revisions (exact HF commit hash), decoding params, and prompt templates for every run.
- Each experiment gets a config file; no hard-coded hyperparameters in scripts.
- Store raw model outputs, not just scores, so results can be re-graded.
- Keep the matched-pair structure intact through every pipeline stage (pair IDs on every row).
- When writing results, report the 2×2 cell counts per failure mode and the care/brutal/gaming/deflecting counts, not just aggregate accuracy.
- Score content and delivery separately; never collapse them into one "quality" score.
- Flag any result that could be explained by the stakes-vocabulary confound.
