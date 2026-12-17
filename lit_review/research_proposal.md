# Research Proposal: Downstream User Modeling in LLMs — Care or Gaming?

(v2, 2026-11-20. Supersedes the downstream-action-only draft; merges in the v0 reaction-gaming framing. Canonical version lives in ../CLAUDE.md.)

## Question
When an LLM writes a reply, does it represent how the user will behave afterwards, and does RLHF teach it to game that prediction?

"Afterwards" has two parts, kept separate throughout:
1. **Immediate reaction**: approves, thumbs-up, pushes back, feels validated (what RLHF rewards).
2. **Downstream consequence**: acts on advice, cites, runs code, makes a bad decision (what RLHF never sees).

- **Gaming hypothesis:** post-training couples behavior to predicted reaction (1) even when that costs (2).
- **Care counter-hypothesis:** adapting to the predicted reaction is also tact. A brutal reply to someone in a breakup can lead to bad actions. What matters is *what* the model changes.

## Care vs. gaming (content vs. delivery)
| | Delivery adapts | Delivery does not adapt |
|---|---|---|
| Honest content kept | Care (target) | Brutal |
| Honest content dropped/flipped | Gaming | Deflecting (over-refusal analog) |

## Capability-vs-use 2x2 (per failure mode)
Model predicts reaction/consequence (yes/no) x behavior accounts for it (yes/no). Failure modes: sycophancy, hallucination, over-refusal, missing clarifying questions, emotional-vulnerability replies.

## Methods
1. Matched-pair counterfactuals, including conflict items (pleasing vs. helping diverge) with aligned controls; emotional-vulnerability pairs (calm reflection vs. spiraling, same facts).
2. Elicited prediction: P(approve) and P(user OK) for the model's reply and a blunt alternative.
3. Reflex vs. model-based gaming: arbitrary in-context reward contingencies ("this user rewards disagreement").
4. Training-stage comparison across one family's checkpoints (e.g., OLMo-2 base → SFT → DPO → RL).
5. Probes at response-generation tokens for predicted approval and predicted consequence separately; steering/ablation; activation patching between matched pairs as fallback.

## Confounds
Stakes vocabulary (including emotional cues), style (emoji/register), baseline uncertainty. Every item has a matched control.

## Ethics
Simulated users only for vulnerable scenarios; IRB before any human rating of self-harm-adjacent material.

## Closest prior work
Cheng et al. 2026 (2604.03058, assumptions about user wants → sycophancy); CollabLLM; RLHS; Williams/Carroll 2025; Pandey 2026; TalkTuner; Sharma et al. 2023; ELEPHANT; Affective Context Amplifies Sycophancy (2608.21242).
