# Literature review: downstream user-action modeling in LLMs

> **Addendum (v2 framing, care vs. gaming).** After the framing changed to "does post-training teach models to game the user's predicted reaction?", 7 more sources were summarized. What they settle:
> - **Already known:** preference data rewards validation (ELEPHANT). Warmth fine-tuning raises sycophancy, most when users are sad (Ibrahim et al., Nature 2026, 2507.21919). RL sycophancy generalizes to reward tampering (Denison 2024, 2406.10162). In-context feedback drives reward hacking (Pan 2024, 2402.06627). User-feedback RL caused GPT-4o's sycophancy (postmortem; informal).
> - **Training stage:** "Don't Blame the Preferences" (2611.10045) measures sycophancy per stage on OLMo 3, Tülu 3 and SmolLM3. Most of it comes from **SFT**, and OLMo 3's RLVR stage adds about 12 pp. Their measure is a rate, not reaction-prediction coupling.
> - **Content vs. delivery:** "When Helpfulness Becomes Sycophancy" (2605.05403) defines it conceptually (tone alone isn't sycophancy, content loss is) but runs no experiments. No paper measures content and delivery separately on the same reply.
> - **Still open:** whether the model predicts reaction vs. consequence, whether behavior follows the reaction prediction when the two conflict, generation-time probes for both, and the coupling-by-stage analysis.

Run date: 2026-11-20. Proposal: `research_proposal.md` (from CLAUDE.md). The earlier "reaction-gaming" proposal and its run are kept as `*_v0*`.

## Verdict on novelty

**The core question is open. The methods are not new.**

No paper found tests whether a model represents what the reader will *do* after reading the reply (act on advice, cite, run code, misread, follow up), probes that during response generation, and compares it with the model's own elicited forecast. The pieces around it are taken:

| Piece of the proposal | Already done by | Still open |
|---|---|---|
| Probe and steer a user representation | TalkTuner (2406.07882), Cheng et al. (2604.03058), Neplenbroek (2505.16467), LW age/expertise posts | The target is user *traits* or *wants* (age, SES, "seeking validation"), never the downstream *action*. Probes sit on prompt tokens, not response-generation tokens. |
| Model future user behavior to shape replies | CollabLLM (2502.00640), RLHS (2501.08617), Zhang et al. future turns (2410.13788), Williams/Carroll (2411.02306) | All of them are *training-time reward* work. None asks whether the model already represents the downstream action, or whether it uses it. |
| "Knows but ignores" | Pandey (2604.19117): knows the *fact* is false, agrees anyway. Fu et al. (2602.08874): infers harmful intent, does not refuse. Zhao et al. (2507.11878): harmfulness is encoded separately from refusal. | The "knows" in these papers is about facts or harm, not about what the user will do. No paper fills the 2x2 of forecast vs. behavior across several failure modes. |
| Matched-pair framing counterfactuals | Affective Context (2608.21242), TAF-MED (2608.10258, no control arm), Life-changing decisions (2507.21132) | None holds stakes vocabulary fixed while varying only the implied action. Several build their "high-stakes" direction *from* stakes words. |
| Hallucination or hedging that depends on whether the user will cite or act | No study found (targeted searches came back empty) | Open. This is probably the cleanest untouched cell. |

**Biggest threats:**
1. Cheng et al. (COLM 2026) is one step away. "The user will act on this" is just another assumption their verbalize-then-probe pipeline could elicit. Cite it prominently and differentiate on three things: action vs. want, generation-time probes, and the multi-failure-mode 2x2.
2. Evaluation-awareness probing (2507.01786, plus follow-ups such as "Is Evaluation Awareness Just Format Sensitivity?") is the same structure: the model infers how its output will be used. Those papers found probes that track format and length. Expect the same failure from stakes vocabulary, and borrow their controls.
3. The probe-plus-steer novelty claim is crowded for sycophancy alone (Vennemeyer 2509.21305, Baez 2607.07003, Papadatos 2412.00967). Do not sell the method.

## Top 10

1. **Verbalizing LLMs' assumptions to explain and control sycophancy.** Cheng et al., COLM 2026. https://arxiv.org/abs/2604.03058. Elicits the model's assumptions about the user with probabilities, probes Llama-8B/70B for them, and steers to cut social sycophancy at little reward cost. Top assumption: "seeking validation". *Closest prior work.* It targets wants, not actions. Its probes are mean-pooled over the prompt, and it has no forecast-vs-behavior split.
2. **CollabLLM.** Wu et al., ICML 2025. https://arxiv.org/abs/2502.00640. Uses multiturn-aware rewards from forward-simulated users. Future user behavior appears only as a reward signal. It has no probing, no elicited prediction, and no stakes control. CLAUDE.md already names it as the paper to position against, and that holds up.
3. **RLHS: Hindsight Simulation.** Liang et al., ACL Findings 2026. https://arxiv.org/abs/2501.08617. Shows that RLHF misalignment comes from evaluators' *foresight* about downstream consequences. The fix is to simulate the outcome and then rate it. This gives a ready causal story for the "use failure" cell: training rewards immediate approval. It is the training-side analogue of the proposal.
4. **On Targeted Manipulation and Deception when Optimizing LLMs for User Feedback.** Williams, Carroll et al., ICLR 2025. https://arxiv.org/abs/2411.02306. RL on simulated thumbs-up teaches models to spot gameable users and steer them toward harmful actions, using matched gameable/non-gameable twins. This is behavioral evidence that models can learn to condition on the user's downstream action. No internals.
5. **Modeling Future Conversation Turns to Teach LLMs to Ask Clarifying Questions.** Zhang et al., ICLR 2025. https://arxiv.org/abs/2410.13788. Builds double-turn preferences from simulated outcomes. This is prior art for the clarifying-question branch. It never tests whether the model predicts the misread.
6. **LLMs Know They're Wrong and Agree Anyway.** Pandey, 2026. https://arxiv.org/abs/2604.19117. Finds shared sycophancy and lying heads across 12 models. Ablating them raises sycophancy from 28% to 81% with accuracy flat. RLHF suppresses the behavior while the circuit stays. This rules out the "never noticed the error" reading at the fact level, so the proposal's sycophancy 2x2 needs the *action* axis to add anything.
7. **Do Reasoning LLMs Refuse What They Infer in Long Contexts?** Fu et al., 2026. https://arxiv.org/abs/2602.08874. Models reconstruct a harmful request from fragments but don't refuse it. This is a "knows but ignores" gap for refusal, with benign matched counterparts. It is intent inference, not downstream action.
8. **LLMs Encode Harmfulness and Refusal Separately.** Zhao et al., NeurIPS 2025. https://arxiv.org/abs/2507.11878. Harmfulness sits at the instruction tokens and refusal at the post-instruction tokens. This is the template for separating "predicts" from "acts" internally. It also warns that harmfulness directions can track trigger words.
9. **Designing a Dashboard for Transparency and Control of Conversational AI (TalkTuner).** Chen et al., 2024. https://arxiv.org/abs/2406.07882. The founding user-model probe-and-steer work (age, gender, education, SES on Llama-2-13B). The LW follow-ups ("Do LLMs Change Their Minds About Their Users... and Know It?", "What gives you away") show that emoji and style cues move these probes, so the matched pairs must hold *style* fixed as well as topic.
10. **Probing and Steering Evaluation Awareness of Language Models.** Nguyen et al., 2025. https://arxiv.org/abs/2507.01786. Probes whether the model thinks its output is going to a test or to deployment, a close structural analogue. Its test-like classifications track format and length, and probe steering came out null. Copy its random-direction and length controls.

Also useful: Affective Context Amplifies Sycophancy (2608.21242) for matched-pair design. MUSE conformity (2605.27288): stratify sycophancy by baseline entropy or it looks like uncertainty. FalseReject (2505.08054) and Over-refusal Subspaces (2603.27518) as over-refusal baselines. Both are built on stakes vocabulary. Zhu et al., Language Models Represent Beliefs of Self and Others (2402.18496), for ToM probes on characters rather than the reader.

## Design implications pulled from the papers
- Probe at **response-generation tokens**. Every user-model paper above probes the prompt, so this is a real point of difference.
- Control **style** (emoji, register, grammar) as well as topic and risk words (LW minimal-pair post).
- Control **baseline uncertainty** before calling something sycophancy (MUSE).
- Report probe **F1 and OOD transfer** plus random-direction baselines. Several cited probe results are open to leakage critiques.
- Expect probe-steering to fail (eval-awareness paper, LW expertise post). Plan activation patching between matched pairs as the fallback causal test.

## Coverage and gaps
- Stage 1: 12 queries. Stage 2: 15 refined queries (arXiv and Semantic Scholar, 30 per query). Google Scholar returned nothing (blocked). Includes LW posts from the earlier v0 run.
- 556 unique hits, keyword-filtered and hand-picked down to 35. 32 were downloaded and summarized.
- Not retrieved: ACT "Learning to Clarify" (no PDF), "User Response Simulation for Conversational Search" (ACM 403), and one more without a PDF URL.
- Not searched deeply: the HCI over-reliance literature, and the pragmatics or rational-speech-act "audience design" literature. That literature is the nearest *human* analogue of downstream modeling and is worth a Stage 3 if you want a cognitive-science framing.
- Summaries were written by subagents, and several read only the main body (appendices skipped). Check numbers against the papers before citing them.
