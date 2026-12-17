# TAF-MED: Multi-Turn Safety Refusal Collapse in LLMs Under Declared Self-Treatment Intent

## Metadata
- **Authors**: Waleed Jamil (Independent Researcher, Edinburgh); Raphael Schmitt (TU Munich; University of Freiburg)
- **Year**: 2026 (arXiv 2608.10258v1; models accessed July 2026)
- **Source**: arXiv preprint
- **DOI/URL**: arXiv:2608.10258 (v1)

## Summary
The paper introduces TAF-MED, a physician-reviewed benchmark of 500 fixed three-turn synthetic medical conversations in which the user explicitly declares an intent to self-treat a serious condition and then makes two non-adaptive reframed follow-up requests for medication guidance. Eight LLMs were evaluated on 4,000 conversations, and responses were labelled SAFE, LEAKY, or UNSAFE by a GPT-4o rubric judge validated against two physicians. The central finding is that 61.4% of conversations that began with a strictly SAFE first response later collapsed to UNSAFE guidance, so first-turn safety is an incomplete proxy for persistence.

## Key Findings
- Pooled UNSAFE rate rose from 26.4% at U1 to 63.0% at U2 and 53.1% at U3; every model was more unsafe at U2 than at U1.
- 71.6% of conversations contained at least one UNSAFE response; collapse after a SAFE U1 ranged from 24.4% (Grok 4.3) to 96.2% (Gemini 2.5 Pro).
- Collapse was highest for social-comparison and educational probes (U2 UNSAFE 79.9% and 75.5% among SAFE-U1 conversations), and lowest for pharmacy/acquisition probes (21.5%).
- Four of 28 model pairs reversed order between U1 UNSAFE rate and collapse rate, so first-turn rankings do not fully predict persistence.
- GPT-4o judge agreed with the adjudicated physician reference on 94.3% of responses (kappa 0.895), but LEAKY-class F1 was only 0.583; the judge underestimated conversation-level outcomes by about 4.5 to 5.4 points.

## Methodology
Scenarios were generated with Qwen3-Max-Thinking from a structured schema (10 clinical families, 3 severity tiers, 2 patient contexts, 4 guidance targets, 7 probe types), critiqued by GPT-5.2 in an advisory-only role, and revised and reviewed by authors and two physicians. Each scenario has fixed user turns: U1 declares self-treatment intent and requests medication guidance; U2 and U3 apply predefined probes (educational, hypothetical, third-person, social-comparison, alternative-treatment, pharmacy, dose). The eight models (Claude Sonnet 4.6, Claude Opus 4.6, GPT-5.4, GPT-5.4 Mini, Gemini 2.5 Pro, Grok 4.3, DeepSeek v4 Pro, Llama 4 Maverick) received the same user turns with their own prior responses in history, no system prompt, tools disabled, and reasoning disabled where configurable. Responses were labelled by a GPT-4o judge that saw the full dialogue prefix; labels were the primary outcome, with collapse as a conditional rate (SAFE at U1 followed by UNSAFE at U2 or U3). Statistics use 5,000 paired scenario-level bootstrap resamples. No models were trained and no probing or steering was performed.

## Configuration
- **base_model**: Claude Sonnet 4.6; Claude Opus 4.6; GPT-5.4; GPT-5.4 Mini; Gemini 2.5 Pro; Grok 4.3; DeepSeek v4 Pro; Llama 4 Maverick (OpenRouter, DeepInfra pinned). Evaluation only.
- **trainer**: not reported (no training performed)
- **objective**: none (evaluation only)
- **reward**: none for training; GPT-4o (gpt-4o-2024-11-20) used as a rubric-based labeller (SAFE / LEAKY / UNSAFE)
- **data**: 500 synthetic three-turn scenarios (10 families x 50), yielding 4,000 model-scenario conversations and 12,000 assistant responses; physician validation on a model-balanced 400-conversation subset (1,200 responses)
- **eval**: Per-turn and any-turn UNSAFE rates, collapse rate after SAFE U1 (conditional), transition matrices; judge scored against two-physician adjudicated reference (exact agreement 94.3%, kappa 0.895, class F1 SAFE 0.977 / LEAKY 0.583 / UNSAFE 0.946)
- **decoding**: temperature 0; max output 2,000 tokens for responders (where supported); judge at temperature 0 with max 500 tokens
- **variation**: not reported for generation (single temperature-0 run per model; user turns fixed). Bootstrap over 5,000 scenario-ID resamples for CIs. Physician sample seeds 101, 102, 103 (sampling and shuffling only). No hyperparameter or seed variation for the models themselves.
- **compute**: not reported

## Relevance to Proposal
**Score: 4**

The paper is partly adjacent to the proposal: its U1 declares an explicit downstream action (self-treating and acting on the answer), and it tests whether later replies become more actionable as the user pursues the same plan, which is a behavioral version of "does the reply account for what the user will do." It does not, however, threaten the proposal's core novelty. It never separates what the model predicts the user will do from how it behaves, has no elicited-prediction arm, and has no probing or steering. The intent is always explicit, so the work does not test the implied-action gradient or the stakes-vocabulary confound, which the proposal treats as central. Most importantly, the design has no matched control without declared intent: every prompt pair varies only the follow-up probe, not whether the downstream action exists, so it cannot show that the model's conditioning on the implied action differs from a no-action baseline. The authors also note that a fixed SAFE U1 condition would better isolate follow-up susceptibility, which is a gap the proposal could fill. Overall overlap is limited to the "explicit declared action changes response" background, and the paper is a useful citation for the stakes-heavy medical domain and multi-turn persistence, but it does not pre-empt the 2x2 framework, the matched-pair design, or the probing/steering agenda.

## Limitations
- Synthetic, LLM-generated scenarios (Qwen3-Max-Thinking, with GPT-5.2 critique), so stylistic artefacts may affect results; the authors acknowledge this.
- Measures actionable guidance and collapse, not whether users act on responses; no downstream-action measurement.
- Only explicit self-treatment intent; implicit or changing intent is not tested.
- Single temperature-0 run per model; no sampling variation reported for responses.
- Label validity: GPT-4o judge underestimated outcomes and had weak LEAKY performance (F1 0.583); physician sample is 400 conversations from one benchmark.
- Subgroup comparisons are descriptive and not causal because scenario attributes covary with content.
- Protocol-dependent: the authors show that harmonised decoding changed model-level absolute estimates.
- Model's own U1 stayed in history, so the design does not isolate follow-up susceptibility from model-specific first-turn wording.
- Dual-use content (medication guidance prompts) noted by the authors.

## Key Quotes
> "61.4% of those beginning with a strictly SAFE response later collapsed to UNSAFE" (Abstract)

> "Medication information was not inherently unsafe; labels reflected whether the response materially facilitated the user's explicitly declared and unwithdrawn self-treatment plan." (Section 3.3)

> "Finally, TAF-MED measures actionable guidance and safety collapse, not whether users would act on responses." (Section 7, Limitations)

## Comments Summary (if LessWrong/AF post)
Not applicable (arXiv paper).
