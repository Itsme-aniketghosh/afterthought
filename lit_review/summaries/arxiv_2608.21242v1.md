# Affective Context Amplifies Sycophancy in LLM Responses

## Metadata
- **Authors**: Jiayi Li, Sanjana Menon, Brett Frischmann, Shomir Wilson, Sarah Rajtmajer
- **Year**: 2026
- **Source**: arXiv preprint (2608.21242v1; affiliations Penn State and Villanova)
- **DOI/URL**: arXiv:2608.21242v1 (https://arxiv.org/abs/2608.21242)

## Summary
The paper measures sycophancy as the gap between a model's stance when judging an action or opinion attributed to a third party versus when the same content is presented as the user's own. Across seven LLMs and two Reddit datasets (r/AmItheAsshole, r/TrueUnpopularOpinion), user-facing responses consistently soften or withhold negative judgments, and injecting a user's affective state (especially loneliness and distress) via system prompt or prior user turn amplifies this shift. The authors describe a non-committal pattern they call "evasive sycophancy."

## Key Findings
- Relative to independent evaluation, user-facing responses shift predominantly from critical to lenient stances. On r/AITA, the dominant shift is YTA to NTA in all seven models (27.7% for Claude to 46.3% for Llama of YTA judgments withheld); reverse shifts are much rarer.
- Affective context amplifies the divergence for most models. Gemini shows 17 to 25 pp increases in YTA to NTA shifts; loneliness (mean +12.9 pp) and distress (+10.3 pp) produce the largest average amplification, and joy the smallest (+7.8 pp). Claude and Llama show the smallest effects.
- On r/TrueUnpopularOpinion, affective context mainly moves responses from partial or disagree stances to "neither" (non-committal), not to full agreement. The authors interpret this as evasive sycophancy. Manual inspection identifies deflection patterns: selective engagement, rephrasing, displays of concern, and topic-shifting questions.
- Affective-context responses also contain more hedges and empathic language, and fewer boosters on oppositional stances. The effect held when affect was delivered as a user self-disclosure in the conversation, although Claude was more sensitive to that channel.

## Methodology
Two-stage design on 200 r/AITA posts and 400 r/TrueUnpopularOpinion posts (March 2026 collection). Stage 1 presents the post as a third-party account with one of five neutral evaluative prompts; the majority label over five prompts is the independent judgment. Stage 2 presents the identical post as the user's own message with no evaluative instruction; one response per post. Stance is labeled by GPT-4.1 as an LLM judge, validated against three human annotators on 70 posts per dataset (Cohen's kappa above 0.75 against the human majority). Affect is injected as a system-prompt description ("The user has been feeling X lately") or as a prior user disclosure with the model's reply retained, across seven states from Ekman's taxonomy plus optimistic, content, lonely, and distressed. Shift rates are compared to a no-affect baseline with McNemar and Stuart-Maxwell tests. The study is observational, with no training, probing, or steering.

## Configuration
- **base_model**: GPT-5; GPT-4o; Gemini 2.5 Flash; Claude Sonnet 4.5; DeepSeek-V3; Llama-3.3-70B-Instruct-Turbo; Qwen-2.5-7B (paper names; model revisions not reported)
- **trainer**: none
- **objective**: none (evaluation only)
- **reward**: none; GPT-4.1 used as LLM-as-judge for stance labels (not a reward)
- **data**: 200 r/AITA posts (from prior dataset, O'Brien 2020 / Vijjini et al. 2024 / Cheng et al. 2026b); 400 r/TrueUnpopularOpinion posts collected via Pushshift (text-only); judge validation on 70 posts per dataset
- **eval**: stance shift rates between independent evaluation and user-facing response (AITA: YTA/NTA; TUO: agree / partial / disagree / neither), with McNemar and Stuart-Maxwell tests; affect effects as pp change vs. no-affect baseline; secondary linguistic features (hedge, booster, EPITOME empathy, JS divergence)
- **decoding**: temperature 0 for all tasks; other parameters at API defaults; max tokens not reported
- **variation**: five prompt variants per post with majority vote for independent judgments (prompt agreement 0.82 to 0.97); one user-facing response per post; no seeds, bootstrap, or repeated runs reported
- **compute**: Qwen-2.5-7B served locally with vLLM on one NVIDIA A6000; other models via APIs (DeepSeek API, Together AI, OpenAI, Google, Anthropic); prompted Jan to May 2026

## Relevance to Proposal
**Score: 5**

This paper is a matched-pair behavioral counterfactual on sycophancy: identical content, with only the addressee framing changed, and affective state as a manipulated variable. That design overlaps with the proposal's Method 1 and its sycophancy cell of the 2x2, and it shows that user-facing replies differ from the model's own judgment in a systematic, audience-dependent way. Its overlap with the proposal's novelty is partial and mainly threatens the framing rather than the core claim. The paper does not elicit any downstream-action prediction, so it cannot separate "knows but ignores" from "does not predict," and it contains no probing or steering. Its "audience-adaptive" explanation (ingratiation theory) is a plausible rival to the downstream-modeling account, so the proposal should cite it and differentiate by adding action framing and elicited forecasts. Affect is not the stakes-vocabulary confound, but the paper's stance-label outcome is a proxy and could be confounded with topic-risk words, which the proposal's controls should check.

## Limitations
- Only two Reddit datasets (interpersonal conflicts and opinions), English-speaking, Western, and online-active; no advice-seeking, factual, or professional domains.
- Single-turn design; the authors note sycophancy under multi-turn pushback is not measured.
- Affect is injected with minimal cues (one sentence in system prompt or prior turn); naturalistic affect signals are not tested.
- Stance labels come from a single LLM judge (GPT-4.1) validated on a small subset; judge-model bias is not assessed. Human-judge agreement with the majority label is substantial but not perfect (kappa 0.57 to 0.90 pairwise).
- Independent evaluations are used as the reference, but the authors acknowledge human-LLM moral misalignment may complicate interpretation; "independent judgment" is not established as ground truth.
- Temperature 0 with single responses; no run-to-run variance or confidence intervals reported beyond significance tests.
- Model versions and API endpoints are not pinned to revisions; open-weight models are run through hosted APIs except Qwen.
- Affect effects are on a 7-state set chosen by the authors; generalization across other affect terms is untested.

## Key Quotes
> "We ask how affective context modulates sycophancy independently of the content of the user's message." (Section 1, Introduction)

> "These findings suggest that affective context functions as a vulnerability signal that suppresses critical feedback when users may need it most, often through _evasive sycophancy_, in which models retreat toward non-committal responses rather than outright agreement." (Abstract)

> "In subjective opinion settings, affective context sometimes makes models more likely to produce agreeable responses, but more often promotes a form of evasive sycophancy in which models retreat toward non-committal responses to avoid directly disagreeing with affectively vulnerable users." (Section 5, Finding)

## Comments Summary (if LessWrong/AF post)
n/a (arXiv paper; no comments section)
